// Records every GPU call a decoder model makes on a mock device: dispatches (kernel source hash, uniforms, buffers
// by role, workgroups), writes, copies, submits, reads and allocations. tests/decoder-trace.test.js checks the
// current code against a recording from main, so a swapped op, buffer or uniform fails even though no GPU runs.
//   node tests/trace.js <repo root> > tests/fixtures/decoder-trace.json   (records that checkout's model code)
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
globalThis.GPUBufferUsage ??= { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 };
const hash = (s) => createHash('sha1').update(s).digest('hex').slice(0, 10);

function gguf(cfg) {
  const tensors = []; let off = 0;
  const bytes = { Q4_0: (n) => (n / 32) * 18, Q6_K: (n) => (n / 256) * 210, F32: (n) => n * 4 };
  const t = (name, dims, typeName) => { const count = dims.reduce((a, b) => a * b, 1), nbytes = bytes[typeName](count); tensors.push({ name, dims, count, typeName, offset: off, nbytes }); off += nbytes; };
  const { E, F, V, n, kv, H, swa, arch } = cfg;
  t('token_embd.weight', [E, V], cfg.embd); t('output_norm.weight', [E], 'F32');
  if (cfg.output) t('output.weight', [E, V], 'Q4_0');
  if (cfg.ropeFreqs) t('rope_freqs.weight', [64], 'F32');
  const kvAt = (i) => (Array.isArray(kv) ? kv[i] : kv);
  for (let i = 0; i < n; i++) {
    const p = `blk.${i}.`;
    t(p + 'attn_norm.weight', [E], 'F32'); t(p + 'ffn_norm.weight', [E], 'F32');
    t(p + 'ffn_gate.weight', [E, F], 'Q4_0'); t(p + 'ffn_up.weight', [E, F], 'Q4_0'); t(p + 'ffn_down.weight', [F, E], 'Q4_0');
    if (arch === 'lfm3') { t(p + 'post_attention_norm.weight', [E], 'F32'); t(p + 'post_ffw_norm.weight', [E], 'F32'); }
    if (kvAt(i)) {
      t(p + 'attn_q.weight', [E, H * 128], 'Q4_0'); t(p + 'attn_k.weight', [E, kvAt(i) * 128], 'Q4_0'); t(p + 'attn_v.weight', [E, kvAt(i) * 128], 'Q4_0');
      t(p + 'attn_output.weight', [H * 128, E], 'Q4_0'); t(p + 'attn_q_norm.weight', [128], 'F32'); t(p + 'attn_k_norm.weight', [128], 'F32');
      if (arch === 'lfm3') t(p + 'attn_gate.weight', [E, H], 'Q4_0');
    } else {
      t(p + 'shortconv.in_proj.weight', [E, 3 * E], 'Q4_0'); t(p + 'shortconv.conv.weight', [3, E], 'F32'); t(p + 'shortconv.out_proj.weight', [E, E], 'Q4_0');
    }
  }
  const k = (s) => `${arch}.${s}`;
  const kvs = {
    'general.architecture': arch, [k('block_count')]: n, [k('embedding_length')]: E, [k('feed_forward_length')]: F,
    [k('attention.layer_norm_rms_epsilon')]: 1e-5, [k('rope.freq_base')]: 1e6, [k('attention.head_count')]: H, [k('attention.head_count_kv')]: kv,
    'tokenizer.ggml.tokens': Array.from({ length: V }, (_, i) => `t${i}`), 'tokenizer.ggml.merges': [], 'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.eos_token_id': 2,
  };
  if (swa) Object.assign(kvs, { [k('rope.freq_base_swa')]: 1e4, [k('attention.sliding_window')]: 16, [k('attention.sliding_window_pattern')]: swa });
  if (arch === 'qwen3') kvs[k('attention.key_length')] = 128;
  return { kv: kvs, tensors, end: off };
}

export const CONFIGS = {
  lfm3: { arch: 'lfm3', E: 2048, F: 512, V: 512, n: 6, H: 16, kv: [0, 0, 4, 0, 4, 0], swa: [0, 0, 1, 0, 0, 0], embd: 'Q6_K', ropeFreqs: true },
  qwen3: { arch: 'qwen3', E: 1024, F: 512, V: 512, n: 3, H: 16, kv: 8, embd: 'Q4_0', output: true },
  qwen3q6: { arch: 'qwen3', E: 1024, F: 512, V: 512, n: 3, H: 16, kv: 8, embd: 'Q6_K' },
};

export async function trace(root, which) {
  const allocs = [], ops = [];
  const lab = (b) => b?.__label ?? `${b.__tag}:${b.size}`;
  let plan = null;
  const queue = {
    writeBuffer: (b, off, data) => ops.push(['write', b, off, data.byteLength ?? data.length]),
    submit: (cmds) => ops.push(['submit', cmds.length]),
  };
  const encoder = () => ({ copyBufferToBuffer: (a, ao, b, bo, n) => ops.push(['copy', a, ao, b, bo, n]), finish: () => ({}) });
  const gpu = {
    device: { queue, createCommandEncoder: encoder, limits: { maxStorageBufferBindingSize: 2 ** 31 } },
    buffer(size, tag = 'misc') { const b = { size: Math.max(16, Math.ceil(size / 16) * 16), __tag: tag }; allocs.push([tag, b.size]); return b; },
    free(b) { ops.push(['free', b]); },
    beginPlan(n) { plan = n; ops.push(['plan', n]); },
    dispatch(enc, code, bind, groups) {
      ops.push(['dispatch', plan, hash(code), bind.map((x) => (ArrayBuffer.isView(x) ? [...new Uint32Array(x.buffer, x.byteOffset, x.length)] : x)), groups]);
    },
    async run(fn, enc) { const e = enc || encoder(); fn(e); ops.push(['run']); return 3; },
    async done() { ops.push(['done']); },
    async read(b, n) { ops.push(['read', b, n]); return new ArrayBuffer(n); },
  };
  const cfg = CONFIGS[which];
  const g = gguf(cfg);
  const src = { read: async (o, n) => new Uint8Array(n) };
  const mod = await import(`${root}/src/models/${cfg.arch}.js`);
  const Cls = cfg.arch === 'lfm3' ? mod.LFM3 : mod.Qwen3;
  const m = await Cls.load(gpu, src, { ctx: 96, chunk: 64, gguf: g });
  const label = () => {
    for (const [k, b] of Object.entries(m.a)) b.__label = `a.${k}`;
    for (const [k, r] of Object.entries(m.w)) r.buf.__label = k;
    m.cache.forEach((c, i) => { for (const f of ['k', 'v', 'state']) if (c[f]) c[f].__label ||= `seq${m.seq}.${i}.${f}`; });
  };
  label();
  const run = async (T) => m.forward(Array.from({ length: T }, (_, i) => i % 7));
  await run(40); await run(5); await run(1); m.decodeKernel = 'row'; await run(1); m.decodeKernel = 'wide'; await run(3);
  if (cfg.arch === 'lfm3') { const e = gpu.buffer(64 * 2048 * 4, 'emb'); e.__label = 'emb'; await m.forwardEmbeds(e, 2, 6); }
  await m.snapshot(); await run(1); await m.restore(); await run(2);
  await m.candidates(); m.cand.__label = 'cand'; await m.logits();
  const s = m.newSequence(48); const was = m.useSequence(s); label(); await run(40); await run(1); await m.snapshot(); await run(1); await m.restore();
  m.useSequence(was); await run(1); m.freeSequence(s); m.reset(); await run(1);
  const fix = (x) => (x && typeof x === 'object' && 'size' in x && '__tag' in x ? lab(x) : Array.isArray(x) ? x.map(fix) : x);
  return ({ allocs: allocs.map((a) => a.join(':')).sort(), ops: ops.map(fix), est: [...m.est], chunk: m.chunk, pos: m.pos });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const root = pathToFileURL(resolve(process.argv[2])).href;
  const out = {};
  for (const which of Object.keys(CONFIGS)) out[which] = await trace(root, which);
  console.log(JSON.stringify(out));
}
