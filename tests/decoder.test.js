import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as K from '../src/kernels.js';

// The layer tables run on a recording stand-in for the GPU: no numbers, but every dispatch, so a table that names
// a missing weight or buffer fails here instead of on a phone. Numerics are checked against llama.cpp in
// bench/lfm3-check.html.
globalThis.GPUBufferUsage ??= { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 };

function mockGpu() {
  const kernels = [];
  const enc = () => ({ copyBufferToBuffer() {}, finish: () => ({}) });
  return {
    kernels,
    device: { queue: { writeBuffer() {}, submit() {} }, createCommandEncoder: enc },
    buffer: (size, tag) => ({ size, tag }),
    free() {},
    beginPlan() {},
    dispatch(e, code, bind) {
      for (const b of bind) if (b === undefined) throw new Error('dispatch with a missing buffer');
      kernels.push(code);
    },
    async run(fn, e) { fn(e || enc()); return 1; },
    async done() {},
    async read(b, n) { return new ArrayBuffer(n); },
  };
}

// A tiny GGUF header (zero weights) with LFM3's or Qwen3's tensor names.
function fakeGGUF(arch, { E, n, H, kv, swa, qkNorm = true, ropeFreqs = arch === 'lfm3' }) {
  const tensors = [], size = { Q4_0: (c) => (c / 32) * 18, Q6_K: (c) => (c / 256) * 210, F32: (c) => c * 4 };
  let offset = 0;
  const t = (name, dims, typeName) => {
    const count = dims.reduce((a, b) => a * b), nbytes = size[typeName](count);
    tensors.push({ name, dims, count, typeName, offset, nbytes });
    offset += nbytes;
  };
  const F = 256, V = 256, kvAt = (i) => (Array.isArray(kv) ? kv[i] : kv);
  t('token_embd.weight', [E, V], 'Q6_K'); t('output_norm.weight', [E], 'F32');
  if (ropeFreqs) t('rope_freqs.weight', [64], 'F32');
  for (let i = 0; i < n; i++) {
    const p = `blk.${i}.`;
    for (const w of ['attn_norm', 'ffn_norm', ...(arch === 'lfm3' ? ['post_attention_norm', 'post_ffw_norm'] : [])]) t(p + w + '.weight', [E], 'F32');
    t(p + 'ffn_gate.weight', [E, F], 'Q4_0'); t(p + 'ffn_up.weight', [E, F], 'Q4_0'); t(p + 'ffn_down.weight', [F, E], 'Q4_0');
    if (kvAt(i)) {
      t(p + 'attn_q.weight', [E, H * 128], 'Q4_0'); t(p + 'attn_k.weight', [E, kvAt(i) * 128], 'Q4_0');
      t(p + 'attn_v.weight', [E, kvAt(i) * 128], 'Q4_0'); t(p + 'attn_output.weight', [H * 128, E], 'Q4_0');
      if (qkNorm) { t(p + 'attn_q_norm.weight', [128], 'F32'); t(p + 'attn_k_norm.weight', [128], 'F32'); }
      if (arch === 'lfm3') t(p + 'attn_gate.weight', [E, H], 'Q4_0');
    } else {
      t(p + 'shortconv.in_proj.weight', [E, 3 * E], 'Q4_0'); t(p + 'shortconv.conv.weight', [3, E], 'F32');
      t(p + 'shortconv.out_proj.weight', [E, E], 'Q4_0');
    }
  }
  const k = (s) => `${arch}.${s}`;
  const kvs = {
    'general.architecture': arch, [k('block_count')]: n, [k('embedding_length')]: E, [k('feed_forward_length')]: F,
    [k('attention.layer_norm_rms_epsilon')]: 1e-5, [k('rope.freq_base')]: 1e6, [k('attention.head_count')]: H,
    [k('attention.head_count_kv')]: kv, 'tokenizer.ggml.tokens': Array.from({ length: V }, (_, i) => `t${i}`),
  };
  if (swa) Object.assign(kvs, { [k('rope.freq_base_swa')]: 1e4, [k('attention.sliding_window')]: 16, [k('attention.sliding_window_pattern')]: swa });
  if (arch === 'qwen3') kvs[k('attention.key_length')] = 128;
  return { kv: kvs, tensors };
}

const src = { reads: 0, read: async (o, n) => { src.reads++; return new Uint8Array(n); } };
const count = (gpu, code) => gpu.kernels.filter((c) => c === code).length;

test('LFM3 runs its conv and gated attention layers from the table', async () => {
  const { LFM3 } = await import('../src/models/lfm3.js');
  const gpu = mockGpu();
  const m = await LFM3.load(gpu, src, { ctx: 64, chunk: 8, gguf: fakeGGUF('lfm3', { E: 2048, n: 4, H: 16, kv: [0, 4, 0, 4], swa: [0, 1, 0, 0] }) });
  assert.ok(m.a.bcx && m.a.gate);
  await m.forward([1, 2, 3]);
  await m.snapshot(); await m.forward([4]); await m.restore();
  assert.equal(count(gpu, K.shortconv), 4); // 2 conv layers × 2 forwards
  assert.equal(count(gpu, K.attnOutFor(16, 4, true)), 4);
});

test('Qwen3 runs pre-norm attention with no conv or gate buffers', async () => {
  const { Qwen3 } = await import('../src/models/qwen3.js');
  const gpu = mockGpu();
  const m = await Qwen3.load(gpu, src, { ctx: 64, chunk: 8, gguf: fakeGGUF('qwen3', { E: 1024, n: 2, H: 16, kv: 8 }) });
  assert.ok(!m.a.bcx && !m.a.gate);
  await m.forward([1, 2, 3]);
  assert.equal(count(gpu, K.attnOutFor(16, 8, false)), 2);
  assert.equal(count(gpu, K.addInto), 4);
  await assert.rejects(m.forwardEmbeds(), /text only/);
});

test('an unknown layer module fails at load, not mid-forward', async () => {
  const { Decoder } = await import('../src/models/decoder.js');
  class Bad extends Decoder { static arch = 'qwen3'; static layer = () => ['norm attn_norm', 'moe']; }
  await assert.rejects(Bad.load(mockGpu(), src, { gguf: fakeGGUF('qwen3', { E: 1024, n: 1, H: 16, kv: 8 }) }), /unknown layer module: moe/);
});

test('a Llama-style table: no q/k norm, Llama RoPE pairing', async () => {
  const { Decoder } = await import('../src/models/decoder.js');
  class Llamaish extends Decoder {
    static arch = 'qwen3'; static qkNorm = false; static rope = 'normal';
    static layer = () => ['norm attn_norm', 'attention', 'add', 'norm ffn_norm', 'swiglu', 'add'];
  }
  const gpu = mockGpu();
  const m = await Llamaish.load(gpu, src, { ctx: 64, chunk: 8, gguf: fakeGGUF('qwen3', { E: 1024, n: 2, H: 16, kv: 8, qkNorm: false }) });
  assert.ok(!m.a.qn && !m.a.kn);
  await m.forward([1, 2, 3]);
  assert.equal(count(gpu, K.ropeNormal), 4); // q and k × 2 layers
  assert.equal(count(gpu, K.rope), 0);
});

test('a table naming a tensor the file lacks fails from the header, before any weights download', async () => {
  const { Qwen3 } = await import('../src/models/qwen3.js');
  const g = fakeGGUF('qwen3', { E: 1024, n: 2, H: 16, kv: 8, qkNorm: false });
  const before = src.reads;
  await assert.rejects(Qwen3.load(mockGpu(), src, { gguf: g }), /Qwen3 needs 4 tensors this GGUF doesn't have: blk\.0\.attn_q_norm\.weight/);
  assert.equal(src.reads, before);
});

test('RoPE inputs are never filled in silently', async () => {
  const { LFM3 } = await import('../src/models/lfm3.js');
  const { Qwen3 } = await import('../src/models/qwen3.js');
  const lfm = (o) => fakeGGUF('lfm3', { E: 2048, n: 2, H: 16, kv: [0, 4], swa: [0, 1], ...o });
  await assert.rejects(LFM3.load(mockGpu(), src, { gguf: lfm({ ropeFreqs: false }) }), /rope_freqs\.weight/);
  const g = lfm(); delete g.kv['lfm3.rope.freq_base_swa'];
  await assert.rejects(LFM3.load(mockGpu(), src, { gguf: g }), /rope\.freq_base_swa/);
  await assert.rejects(Qwen3.load(mockGpu(), src, { gguf: fakeGGUF('qwen3', { E: 1024, n: 1, H: 16, kv: 8, ropeFreqs: true }) }), /doesn't apply/);
  const q = fakeGGUF('qwen3', { E: 1024, n: 1, H: 16, kv: 8 }); delete q.kv['qwen3.rope.freq_base'];
  await assert.rejects(Qwen3.load(mockGpu(), src, { gguf: q }), /qwen3\.rope\.freq_base/);
});

// Gemma 3 1B's shape, cut to 12 layers: 256-wide heads (4 query, 1 KV), hidden 1152, tied Q8_0 embedding, no
// sliding-window pattern in the file (llama.cpp hard-codes it), SentencePiece vocabulary.
function fakeGemma({ n = 12, rope } = {}) {
  const tensors = [], size = { Q4_0: (c) => (c / 32) * 18, Q8_0: (c) => (c / 32) * 34, Q4_K: (c) => (c / 256) * 144, F32: (c) => c * 4 };
  let offset = 0;
  const t = (name, dims, typeName) => {
    const count = dims.reduce((a, b) => a * b), nbytes = size[typeName](count);
    tensors.push({ name, dims, count, typeName, offset, nbytes });
    offset += nbytes;
  };
  const E = 1152, F = 6912, V = 512, H = 4, D = 256;
  t('token_embd.weight', [E, V], 'Q8_0'); t('output_norm.weight', [E], 'F32');
  for (let i = 0; i < n; i++) {
    const p = `blk.${i}.`;
    for (const w of ['attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm']) t(p + w + '.weight', [E], 'F32');
    t(p + 'attn_q.weight', [E, H * D], 'Q4_0'); t(p + 'attn_k.weight', [E, D], 'Q4_0'); t(p + 'attn_v.weight', [E, D], 'Q4_0');
    t(p + 'attn_output.weight', [H * D, E], 'Q4_0'); t(p + 'attn_q_norm.weight', [D], 'F32'); t(p + 'attn_k_norm.weight', [D], 'F32');
    t(p + 'ffn_gate.weight', [E, F], 'Q4_0'); t(p + 'ffn_up.weight', [E, F], 'Q4_0'); t(p + 'ffn_down.weight', [F, E], 'Q4_0');
  }
  const tokens = ['<pad>', '<eos>', '<bos>', '<start_of_turn>', '<end_of_turn>', ...Array.from({ length: V - 5 }, (_, i) => `t${i}`)];
  const kv = {
    'general.architecture': 'gemma3', 'gemma3.block_count': n, 'gemma3.embedding_length': E, 'gemma3.feed_forward_length': F,
    'gemma3.attention.layer_norm_rms_epsilon': 1e-6, 'gemma3.rope.freq_base': 1e6, 'gemma3.attention.head_count': H,
    'gemma3.attention.head_count_kv': 1, 'gemma3.attention.key_length': D, 'gemma3.attention.value_length': D,
    'gemma3.attention.sliding_window': 512, ...(rope && { 'gemma3.rope.scaling.factor': rope }),
    'tokenizer.ggml.model': 'llama', 'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.scores': tokens.map(() => 0),
    'tokenizer.ggml.token_type': tokens.map((_, i) => (i < 5 ? 3 : 1)), 'tokenizer.ggml.bos_token_id': 2, 'tokenizer.ggml.eos_token_id': 1,
    'tokenizer.ggml.add_space_prefix': false,
  };
  return { kv, tensors };
}

test('Gemma 3: 256-wide heads, GeGLU, scaled Q8_0 embedding and head, five sliding-window layers per global one', async () => {
  const { Gemma3 } = await import('../src/models/gemma3.js');
  const gpu = mockGpu();
  gpu.device.limits = { maxComputeWorkgroupStorageSize: 32768 }; // Apple GPUs; the 256-wide fused attention needs 25 KB
  const m = await Gemma3.load(gpu, src, { ctx: 1024, chunk: 64, gguf: fakeGemma() });
  assert.deepEqual(m.layers.map((L) => (L.swa ? 's' : 'G')).join(''), 'sssssGsssssG');
  assert.equal(m.ropeBaseSWA, 10000);
  assert.equal(m.qDim, 1024);
  await m.forward(Array.from({ length: 40 }, (_, i) => i)); // fused prompt attention
  await m.forward([7]); // decode: scores → softmax → out
  assert.equal(count(gpu, K.attnFlashFor(4, 1, false, 256)), 12);
  assert.equal(count(gpu, K.attnOutFor(4, 1, false, 256)), 12);
  assert.equal(count(gpu, K.ropeFor(256)), 48);
  assert.equal(count(gpu, K.geglu), 24);
  assert.equal(count(gpu, K.swiglu), 0);
  assert.equal(count(gpu, K.gatherQ8_0), 2);
  assert.equal(count(gpu, K.scale), 2);
  assert.equal(count(gpu, K.matmulQ8_0(1)), 2); // the tied head
  await assert.rejects(m.forwardEmbeds(), /text only/);
});

test('Gemma 3 without 25 KB of workgroup memory reads prompts without the fused attention', async () => {
  const { Gemma3 } = await import('../src/models/gemma3.js');
  const gpu = mockGpu();
  gpu.device.limits = { maxComputeWorkgroupStorageSize: 16384 };
  const m = await Gemma3.load(gpu, src, { ctx: 256, chunk: 64, gguf: fakeGemma({ n: 6 }) });
  await m.forward(Array.from({ length: 64 }, (_, i) => i));
  assert.equal(count(gpu, K.attnFlashFor(4, 1, false, 256)), 0);
  assert.equal(count(gpu, K.attnOutFor(4, 1, false, 256)), 6);
  assert.equal(m.a.S.size, 64 * 4 * 256 * 4); // scores for every token of a chunk
});

test('Gemma 3 refuses what it would get wrong: RoPE scaling (4B and up), other weight types', async () => {
  const { Gemma3 } = await import('../src/models/gemma3.js');
  await assert.rejects(Gemma3.load(mockGpu(), src, { gguf: fakeGemma({ n: 1, rope: 8 }) }), /scales RoPE by 8/);
  const g = fakeGemma({ n: 1 }); g.tensors.find((t) => t.name === 'blk.0.ffn_up.weight').typeName = 'Q4_K';
  await assert.rejects(Gemma3.load(mockGpu(), src, { gguf: g }), /Q4_0 for blk\.0\.ffn_up\.weight; this file has Q4_K/);
});

test('Gemma chat format: system folded into the first user turn, assistant as model', async () => {
  const { Gemma3 } = await import('../src/models/gemma3.js');
  const { Tilde } = await import('../src/index.js');
  const m = await Gemma3.load(mockGpu(), src, { ctx: 64, chunk: 8, gguf: fakeGemma({ n: 1 }) });
  const t = new Tilde(mockGpu(), m);
  assert.equal(t.formatChat([{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hi ' }, { role: 'assistant', content: 'Hello!' }, { role: 'user', content: 'Bye' }]),
    '<bos><start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\nHello!<end_of_turn>\n<start_of_turn>user\nBye<end_of_turn>\n<start_of_turn>model\n');
  assert.throws(() => t.formatChat([{ role: 'user', content: [{ type: 'image', image: {} }] }]), /text only/);
});
