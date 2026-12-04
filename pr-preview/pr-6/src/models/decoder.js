// What every decoder language model in Tilde shares: streaming the weights, KV and conv state per sequence,
// snapshots, submits sized by measurement, the embedding, the head, and the layer loop. A model file says what each
// layer runs, as a list of modules (see `Decoder.layer`), plus a few settings (q/k norm, RoPE pairing, RoPE
// factors, embedding scale, sliding-window pattern, chat format). That covers GQA models with 128- or 256-wide
// heads, RMSNorm and SwiGLU or GeGLU; anything else needs a new module here.

import { readGGUF, archKey } from '../gguf.js';
import { streamTensors } from '../loader.js';
import * as K from '../kernels.js';

// Prompt chunks of this many tokens or more use the fused attention kernel (K.attnFlashFor); smaller ones and decode use
// scores → softmax → out, which spreads one token's work over the keys. The score buffer only needs room for those.
const FLASH_FROM = 33;

const MM = {}; // matmul source by tokens-per-pass

const ew = (n) => [Math.min(Math.ceil(n / 256), 65535), Math.ceil(n / 256 / 65535)];

/**
 * The modules a layer can list, as 'name' or 'name tensor', and the tensors each needs from blk.N. They work on
 * three activations: x (the residual stream), h (normed input for the next module) and y (a module's output).
 * - `norm t`: h = rmsnorm(x) with blk.N.t.weight
 * - `attention`: y = GQA attention of h: per-head RMSNorm on q and k (`qkNorm`), RoPE (`rope`, with rope_freqs
 *   factors on global layers when `ropeFreqs`), sliding window on the layers the GGUF marks, output gate when
 *   blk.N.attn_gate exists
 * - `shortconv`: y = short conv of h (in_proj → B, C, X; C ⊙ conv(B ⊙ X); out_proj)
 * - `swiglu`: y = ffn_down(silu(ffn_gate h) ⊙ ffn_up h)
 * - `geglu`: y = ffn_down(gelu(ffn_gate h) ⊙ ffn_up h), tanh approximation (Gemma)
 * - `add`: x += y (pre-norm residual)
 * - `add_norm t`: x += rmsnorm(y) with blk.N.t.weight (sandwich post-norm)
 */
const wts = (...names) => names.map((n) => n + '.weight');
const MODULES = {
  norm: (t) => wts(t),
  add_norm: (t) => wts(t),
  add: () => [],
  attention: (_, C) => wts('attn_q', 'attn_k', 'attn_v', 'attn_output', ...(C.qkNorm ? ['attn_q_norm', 'attn_k_norm'] : [])),
  shortconv: () => wts('shortconv.in_proj', 'shortconv.conv', 'shortconv.out_proj'),
  swiglu: () => wts('ffn_gate', 'ffn_up', 'ffn_down'),
  geglu: () => wts('ffn_gate', 'ffn_up', 'ffn_down'),
};
const ROPE = { neox: K.ropeFor, normal: K.ropeNormalFor };
const HEAD_DIMS = [128, 256]; // the widths bench/kernel-check.html checks

export class Decoder {
  static seqs = 0;
  /** The GGUF `general.architecture` this class runs. */
  static arch = '';
  /**
   * What layer `L` runs, in order. `L` is { i, attn, swa }: attn says the GGUF gives it KV heads, swa that it
   * uses the sliding window.
   * @param {{ i: number, attn: boolean, swa: boolean }} L
   * @returns {string[]}
   */
  static layer(L) { throw new Error('a model lists its layer modules'); }
  /** Throws if Tilde can't run this file (e.g. unsupported weight formats). */
  static check(g) {}
  /** Per-head RMSNorm on q and k (blk.N.attn_q_norm, attn_k_norm) before RoPE. Llama-style models have none. */
  static qkNorm = true;
  /** RoPE pairing: 'neox' rotates dims i and i+64 of each head (Qwen3, LFM3), 'normal' 2i and 2i+1 (Llama). */
  static rope = 'neox';
  /** Global layers divide RoPE frequencies by rope_freqs.weight. The file must have it when this is set, and not otherwise. */
  static ropeFreqs = false;
  /** RoPE base of sliding-window layers when the GGUF has no rope.freq_base_swa (unset: such a file is an error). */
  static swaRopeBase = undefined;
  /** Which layers use the sliding window, (i) => boolean, when the GGUF has no attention.sliding_window_pattern. */
  static swaPattern = null;
  /** Token embeddings are multiplied by √embedding_length before the first layer (Gemma); media embeddings are not. */
  static embedScale = false;
  /** Chat format Tilde.formatChat writes: 'chatml' (<|im_start|>role …) or 'gemma' (<start_of_turn>user …). */
  static chat = 'chatml';

  /**
   * Streams a GGUF of this architecture into GPU memory.
   * @param {import('../gpu.js').Gpu} gpu
   * @param {import('../gguf.js').ByteSource} src
   * @param {{ ctx?: number, chunk?: number, maxChunk?: number, submitBudgetMs?: number, gguf?: object, onProgress?: (p: {loaded: number, total: number, tensor: string}) => void }} opts
   */
  static async load(gpu, src, { ctx = 4096, chunk = 64, maxChunk = chunk, submitBudgetMs = 1000, gguf, onProgress } = {}) {
    const g = gguf || await readGGUF(src);
    const arch = g.kv['general.architecture'];
    if (arch !== this.arch) throw new Error(`${this.name} runs ${this.arch} GGUFs; this one is ${arch}`);
    this.check(g);
    const m = new this(gpu, g, { ctx, chunk, maxChunk, submitBudgetMs });
    m.w = await streamTensors(gpu, src, g.tensors, { tag: 'weights', onProgress });
    m.#allocState();
    return m;
  }

  constructor(gpu, g, { ctx, chunk, maxChunk = chunk, submitBudgetMs = 1000 }) {
    this.gpu = gpu;
    this.gguf = g;
    this.ctx = ctx;
    /** Tokens per forward pass now; adapts between 8 and maxChunk (activations are sized for maxChunk). */
    this.chunk = chunk;
    this.maxChunk = Math.max(chunk, maxChunk);
    const C = this.constructor;
    // A missing key would otherwise turn into NaN somewhere on the GPU and come out as garbage text.
    const need = (key) => {
      const v = archKey(g, key);
      if (v === undefined) throw new Error(`this GGUF has no ${g.kv['general.architecture']}.${key}, which ${C.name} needs`);
      return v;
    };
    this.nLayer = need('block_count');
    this.nEmbd = need('embedding_length');
    this.nFF = need('feed_forward_length');
    this.eps = need('attention.layer_norm_rms_epsilon');
    this.ropeBase = need('rope.freq_base');
    this.nHead = need('attention.head_count');
    if (!ROPE[C.rope]) throw new Error(`unknown RoPE pairing: ${C.rope}`);
    // A number, or one per layer (LFM3: 0 on short-conv layers).
    const kv = need('attention.head_count_kv');
    const swa = archKey(g, 'attention.sliding_window_pattern');
    const kvAt = (i) => (Array.isArray(kv) ? kv[i] : kv);
    this.nKV = Array.isArray(kv) ? Math.max(...kv) : kv;
    const hd = archKey(g, 'attention.key_length') ?? this.nEmbd / this.nHead;
    if (!HEAD_DIMS.includes(hd)) throw new Error(`Tilde's attention kernels take ${HEAD_DIMS.join(' or ')}-wide heads; this model has ${hd}`);
    if ((archKey(g, 'attention.value_length') ?? hd) !== hd) throw new Error('keys and values must be the same width');
    if (this.nHead % this.nKV) throw new Error('query heads must be a multiple of KV heads');
    /** Head width. */
    this.hd = hd;
    this.qDim = this.nHead * hd;
    this.kvDim = this.nKV * hd;
    // The file's pattern wins: one flag per layer (LFM3), or n meaning every nth layer is global (llama.cpp's set_swa_pattern).
    const swaAt = (i) => (Array.isArray(swa) ? !!swa[i] : swa > 0 ? i % swa < swa - 1 : !!C.swaPattern?.(i));
    this.layers = Array.from({ length: this.nLayer }, (_, i) => ({ i, attn: kvAt(i) > 0, swa: swaAt(i) }));
    if (this.layers.some((L) => L.swa)) {
      this.window = need('attention.sliding_window');
      this.ropeBaseSWA = archKey(g, 'rope.freq_base_swa') ?? C.swaRopeBase;
      if (this.ropeBaseSWA === undefined) throw new Error(`this GGUF has sliding-window layers but no ${g.kv['general.architecture']}.rope.freq_base_swa`);
    }
    /** Per layer: [module, tensor] pairs from the model's table. */
    this.plan = this.layers.map((L) => C.layer(L).map((s) => {
      const [op, t] = s.split(' ');
      if (!MODULES[op]) throw new Error(`unknown layer module: ${op}`);
      return [op, t];
    }));
    this.#checkTensors();
    const H = this.nHead, KV = this.nKV;
    const attn = (gated) => ({
      kvWrite: K.kvWriteFor(KV, hd), scores: K.attnScoresFor(H, KV, hd), out: K.attnOutFor(H, KV, gated, hd), flash: K.attnFlashFor(H, KV, gated, hd),
    });
    this.K = { gated: attn(true), plain: attn(false), rope: ROPE[C.rope](hd) };
    // The fused prompt attention needs flashBytes(hd) of workgroup memory (25 KB at 256: Apple GPUs give 32 KB, WebGPU
    // only promises 16 KB). Without room, prompt chunks take the scores → softmax → out path like decode does.
    const wgMem = gpu.device.limits?.maxComputeWorkgroupStorageSize ?? 16384;
    this.flashFrom = K.flashBytes(hd) <= wgMem ? FLASH_FROM : Infinity;
    this.tokenizer = {
      tokens: g.kv['tokenizer.ggml.tokens'], merges: g.kv['tokenizer.ggml.merges'],
      bos: g.kv['tokenizer.ggml.bos_token_id'], eos: g.kv['tokenizer.ggml.eos_token_id'],
      template: g.kv['tokenizer.chat_template'],
    };
    this.vocab = this.tokenizer.tokens.length;
    this.w = {};
    this.pos = 0;
    /**
     * Each submit is sized ahead of time to stay under `submitBudgetMs`, from a running estimate of GPU ms per
     * layer per token. The estimate starts pessimistic and follows the slowest recent submit, so a cold device
     * starts with small submits instead of finding out the hard way (WebKit kills the GPU at ~3 s).
     */
    this.submitBudgetMs = submitBudgetMs;
    /** Single-token matmul: 'wide' (8 rows per workgroup) or 'row' (one workgroup per row). */
    this.decodeKernel = 'wide';
    /** Estimates by batch size (rounded up to a power of 2): cost per token is not flat in the batch size. */
    this.est = new Map();
  }

  // Every tensor the table names must be in the file, checked from the header before any weights download.
  #checkTensors() {
    const C = this.constructor, have = new Set(this.gguf.tensors.map((t) => t.name));
    const need = ['token_embd.weight', 'output_norm.weight'];
    if (C.ropeFreqs) need.push('rope_freqs.weight');
    else if (have.has('rope_freqs.weight')) throw new Error(`this GGUF scales RoPE by rope_freqs.weight, which ${C.name} doesn't apply`);
    this.plan.forEach((ops, i) => { for (const [op, t] of ops) need.push(...MODULES[op](t, C).map((n) => `blk.${i}.${n}`)); });
    const missing = need.filter((n) => !have.has(n));
    if (missing.length) throw new Error(`${C.name} needs ${missing.length} tensor${missing.length > 1 ? 's' : ''} this GGUF doesn't have: ${missing.slice(0, 4).join(', ')}${missing.length > 4 ? ', …' : ''}`);
  }

  #allocState() {
    const gpu = this.gpu, T = this.maxChunk, E = this.nEmbd, F = this.nFF;
    const f = (n, tag = 'activations') => gpu.buffer(n * 4, tag);
    const ops = new Set(this.plan.flat().map(([op]) => op));
    const gated = this.layers.some((L) => this.w[`blk.${L.i}.attn_gate.weight`]);
    this.swaSlots = this.window + T;
    this.a = {
      x: f(T * E), h: f(T * E), y: f(T * E), att: f(T * Math.max(E, this.qDim)),
      ...(ops.has('shortconv') && { bcx: f(T * 3 * E) }),
      q: f(T * this.qDim), k: f(T * this.kvDim), v: f(T * this.kvDim),
      ...(this.constructor.qkNorm && { qn: f(T * this.qDim), kn: f(T * this.kvDim) }),
      ...(gated && { gate: f(T * this.nHead) }),
      g: f(T * F), u: f(T * F), S: f(Math.min(T, this.flashFrom - 1) * this.nHead * this.ctx), headIn: f(E), logits: f(this.vocab),
      tok: gpu.buffer(T * 4, 'activations'), ones: f(this.hd / 2),
    };
    gpu.device.queue.writeBuffer(this.a.ones, 0, new Float32Array(this.hd / 2).fill(1));
    this.cache = this.#allocCache(this.ctx);
    this.seq = 0;
  }

  // Per-layer state of one sequence: KV (global layers: ctx slots; sliding-window layers: a ring) or conv state.
  #allocCache(ctx) {
    const f = (n, tag) => this.gpu.buffer(n * 4, tag);
    return this.layers.map((L) => {
      if (L.attn) {
        const slots = L.swa ? this.swaSlots : ctx;
        return { slots, swa: L.swa, k: f(slots * this.kvDim / 2, 'kv'), v: f(slots * this.kvDim / 2, 'kv') }; // f16 pairs
      }
      return { state: f(6 * this.nEmbd, 'conv-state') };
    });
  }

  /**
   * A second conversation state (its own KV and conv state, `ctx` positions) to switch to with useSequence, e.g.
   * for speech or a transcription, so the main conversation's cache survives it. Activations are shared.
   */
  newSequence(ctx) {
    if (ctx > this.ctx) throw new Error('a side sequence can be at most as long as the model\'s context');
    const s = { id: ++this.constructor.seqs, cache: this.#allocCache(ctx), ctx, pos: 0 };
    this.#zeroConv(s.cache);
    return s;
  }

  /** Switches to sequence `s` (from newSequence, or one returned here) and returns the one that was in use. */
  useSequence(s) {
    const was = { id: this.seq, cache: this.cache, ctx: this.ctx, pos: this.pos };
    Object.assign(this, { seq: s.id, cache: s.cache, ctx: s.ctx, pos: s.pos });
    return was;
  }

  /** Frees a sequence from newSequence (not the one in use). */
  freeSequence(s) {
    for (const c of s.cache) for (const b of [c.k, c.v, c.state]) if (b) this.gpu.free(b);
  }

  /**
   * Remembers the state at the current position, to come back to with restore(): the conv states and the
   * sliding-window rings (later tokens overwrite those); global KV slots up to here are never written again.
   */
  async snapshot() {
    const gpu = this.gpu;
    if (!this.snap || this.snap.seq !== this.seq) {
      if (this.snap) for (const b of this.snap.bufs) if (b) gpu.free(b);
      const bufs = this.cache.map((c) => (c.state ? gpu.buffer(c.state.size, 'kv-snapshot')
        : c.swa ? [gpu.buffer(c.k.size, 'kv-snapshot'), gpu.buffer(c.v.size, 'kv-snapshot')] : [])).flat();
      this.snap = { seq: this.seq, bufs, pos: 0 };
    }
    this.snap.pos = this.pos;
    if (!this.snap.bufs.length) return; // only global KV: the position is the whole state
    this.#copyState(true);
    await gpu.done();
  }

  /** Goes back to the last snapshot() of this sequence. */
  async restore() {
    if (!this.snap || this.snap.seq !== this.seq) throw new Error('no snapshot of this sequence');
    this.pos = this.snap.pos;
    if (!this.snap.bufs.length) return;
    this.#copyState(false);
    await this.gpu.done();
  }

  #copyState(save) {
    const enc = this.gpu.device.createCommandEncoder();
    let j = 0;
    for (const c of this.cache) {
      for (const b of c.state ? [c.state] : c.swa ? [c.k, c.v] : []) {
        const s = this.snap.bufs[j++];
        if (save) enc.copyBufferToBuffer(b, 0, s, 0, b.size); else enc.copyBufferToBuffer(s, 0, b, 0, b.size);
      }
    }
    this.gpu.device.queue.submit([enc.finish()]);
  }

  #zeroConv(cache) {
    const q = this.gpu.device.queue;
    for (const c of cache) if (c.state) q.writeBuffer(c.state, 0, new Float32Array(6 * this.nEmbd));
  }

  /** Forgets the conversation (positions, KV, conv state). */
  reset() {
    this.pos = 0;
    this.#zeroConv(this.cache);
  }

  // Uniform values for one dispatch (they go into the submit's uniform slots, see Gpu.dispatch).
  #u(...vals) { return Uint32Array.from(vals); }
  #uf(vals, floats) {
    const a = new Uint32Array(vals.length), f = new Float32Array(a.buffer);
    vals.forEach((v, i) => { if (floats.includes(i)) f[i] = v; else a[i] = v; });
    return a;
  }

  #matmul(enc, name, X, Y, T) {
    const w = this.w[name];
    const rows = w.rows;
    const u = this.#u(rows, w.K, T, w.dOff, rows, 0, w.K, 0);
    if (T >= 4) {
      // 64×64 tiles from 33 tokens up (3× gemmQ4_0 on an iPhone 16, bench/kernel-bench.html); 32×64 below.
      if (T > 32) this.gpu.dispatch(enc, K.gemmQ4_0x64, [u, w.buf, X, Y], [Math.ceil(rows / 64), Math.ceil(T / 64)]);
      else this.gpu.dispatch(enc, K.gemmQ4_0, [u, w.buf, X, Y], [Math.ceil(rows / 64), Math.ceil(T / 32)]);
      return;
    }
    if (T === 1 && this.decodeKernel === 'wide') {
      const g = Math.ceil(rows / 8);
      this.gpu.dispatch(enc, K.matvecQ4_0, [u, w.buf, X, Y], [Math.min(g, 4096), Math.ceil(g / 4096)]);
      return;
    }
    const mt = T === 1 ? 1 : K.MAXT;
    this.gpu.dispatch(enc, (MM[mt] ||= K.matmulQ4_0(mt)), [u, w.buf, X, Y], [Math.min(rows, 32768), Math.ceil(rows / 32768), Math.ceil(T / mt)]);
  }
  #norm(enc, X, w, Y, rows, N, { mode = 0, xOff = 0, yOff = 0 } = {}) {
    this.gpu.dispatch(enc, K.rmsnorm, [this.#uf([N, mode, this.eps, N, xOff, yOff, 0, 0], [2]), X, w, Y], rows);
  }

  /**
   * Runs tokens (≤ chunk) through the model at the current position.
   * Layers are split across several GPU submits; if one takes longer than `submitBudgetMs`, later forwards
   * use fewer layers per submit, so no command buffer gets near WebKit's ~3 s watchdog.
   */
  async forward(tokens) { return this.#forward(tokens.length, tokens, null); }

  /**
   * Runs precomputed input embeddings (e.g. image or audio tokens from an encoder) through the model:
   * rows row0 … row0+T-1 of `buf`, each nEmbd floats.
   */
  async forwardEmbeds(buf, row0, T) { return this.#forward(T, null, { buf, row0 }); }

  async #forward(T, tokens, embeds) {
    const E = this.nEmbd, a = this.a, gpu = this.gpu, pos0 = this.pos;
    if (T > this.maxChunk) throw new Error(`forward takes at most ${this.maxChunk} tokens`);
    if (pos0 + T > this.ctx) throw new Error('context is full');
    const bucket = 2 ** Math.ceil(Math.log2(T));
    // Unknown batch size: borrow the worst estimate from a smaller one, else start pessimistic.
    let est = this.est.get(bucket);
    if (est === undefined) est = Math.max(20, ...[...this.est].filter(([b]) => b < bucket).map(([, v]) => v));
    const per = Math.max(1, Math.min(this.nLayer, Math.floor(this.submitBudgetMs / (est * T))));
    // Decode steps repeat the same dispatches on the same buffers, so their bind groups are reused.
    gpu.beginPlan(T === 1 ? `${this.constructor.arch}-decode:${this.seq}` : null);
    let enc = gpu.device.createCommandEncoder();
    if (tokens) {
      gpu.device.queue.writeBuffer(a.tok, 0, new Uint32Array(tokens));
      const emb = this.w['token_embd.weight'];
      if (emb.type === 'Q6_K') gpu.dispatch(enc, K.embedQ6_K, [this.#u(E, T, 0, 0), emb.buf, a.tok, a.x], T);
      else if (emb.type === 'Q8_0') gpu.dispatch(enc, K.gatherQ8_0, [this.#u(E, emb.dOff, T, 0), emb.buf, a.tok, a.x], T);
      else gpu.dispatch(enc, K.embedQ4_0, [this.#u(E, emb.dOff, 0, 0), emb.buf, a.tok, a.x], T);
      if (this.constructor.embedScale) gpu.dispatch(enc, K.scale, [this.#uf([T * E, Math.sqrt(E), 0, 0], [1]), a.x], ew(T * E));
    } else {
      enc.copyBufferToBuffer(embeds.buf, embeds.row0 * E * 4, a.x, 0, T * E * 4);
    }
    let inEnc = 0;
    const learn = (ms, layers) => {
      // Follow slowdowns at once, speedups slowly (thermal throttling only goes one way at a time).
      const e = ms / (layers * T);
      est = e > est ? e : 0.8 * est + 0.2 * e;
      this.est.set(bucket, est);
    };
    for (let i = 0; i < this.nLayer; i++) {
      this.#layer(enc, i, T, pos0);
      inEnc++;
      if (inEnc === per && i + 1 < this.nLayer) {
        const ms = await this.#submit(enc);
        if (T > 1) learn(ms, inEnc);
        inEnc = 0;
        enc = gpu.device.createCommandEncoder();
      }
    }
    this.#norm(enc, a.x, this.w['output_norm.weight'].buf, a.headIn, 1, E, { xOff: (T - 1) * E });
    // Separate head, or the embedding tied as the head.
    const headName = this.w['output.weight'] ? 'output.weight' : 'token_embd.weight';
    const head = this.w[headName];
    const hg = [Math.min(head.rows, 32768), Math.ceil(head.rows / 32768)];
    if (head.type === 'Q6_K') gpu.dispatch(enc, K.matmulQ6_K, [this.#u(head.rows, E, 0, 0), head.buf, a.headIn, a.logits], hg);
    else if (head.type === 'Q8_0') gpu.dispatch(enc, (MM.q8 ||= K.matmulQ8_0(1)), [this.#u(head.rows, E, 1, head.dOff, 0, 0, 0, 0), head.buf, a.headIn, a.logits, a.ones], hg);
    else this.#matmul(enc, headName, a.headIn, a.logits, 1);
    const ms = await this.#submit(enc);
    gpu.beginPlan(null);
    if (T > 1 && inEnc) learn(ms, inEnc);
    // Even one layer per submit would be over budget: read fewer tokens at a time (and more again when it's fast).
    const big = this.est.get(2 ** Math.ceil(Math.log2(this.chunk)));
    if (big !== undefined && big * this.chunk > this.submitBudgetMs && this.chunk > 8) this.chunk >>= 1;
    else if (big !== undefined && big * this.chunk * 2 < this.submitBudgetMs / 2 && this.chunk * 2 <= this.maxChunk) this.chunk *= 2;
    this.pos += T;
  }

  async #submit(enc) {
    return this.gpu.run(() => {}, enc);
  }

  #layer(enc, i, T, pos0) {
    const E = this.nEmbd, a = this.a, p = `blk.${i}.`;
    for (const [op, t] of this.plan[i]) {
      if (op === 'norm') this.#norm(enc, a.x, this.w[p + t + '.weight'].buf, a.h, T, E);
      else if (op === 'add_norm') this.#norm(enc, a.y, this.w[p + t + '.weight'].buf, a.x, T, E, { mode: 1 });
      else if (op === 'add') this.gpu.dispatch(enc, K.addInto, [this.#u(T * E, 0, 0, 0), a.y, a.x], ew(T * E));
      else if (op === 'attention') this.#attention(enc, i, T, pos0);
      else if (op === 'shortconv') this.#shortconv(enc, i, T);
      else this.#ffn(enc, i, T, op === 'geglu' ? K.geglu : K.swiglu);
    }
  }

  #shortconv(enc, i, T) {
    const E = this.nEmbd, a = this.a, p = `blk.${i}.`;
    this.#matmul(enc, p + 'shortconv.in_proj.weight', a.h, a.bcx, T);
    this.gpu.dispatch(enc, K.shortconv, [this.#u(T, E, 0, 0), a.bcx, this.w[p + 'shortconv.conv.weight'].buf, this.cache[i].state, a.att], Math.ceil(E / 64));
    this.#matmul(enc, p + 'shortconv.out_proj.weight', a.att, a.y, T);
  }

  #attention(enc, i, T, pos0) {
    const H = this.nHead, KV = this.nKV, a = this.a, gpu = this.gpu;
    const L = this.layers[i], p = `blk.${i}.`, c = this.cache[i];
    const gated = !!this.w[p + 'attn_gate.weight'], k = gated ? this.K.gated : this.K.plain, gate = gated ? [a.gate] : [];
    this.#matmul(enc, p + 'attn_q.weight', a.h, a.q, T);
    this.#matmul(enc, p + 'attn_k.weight', a.h, a.k, T);
    this.#matmul(enc, p + 'attn_v.weight', a.h, a.v, T);
    if (gated) this.#matmul(enc, p + 'attn_gate.weight', a.h, a.gate, T);
    const C = this.constructor;
    let q = a.q, kk = a.k;
    if (C.qkNorm) {
      this.#norm(enc, a.q, this.w[p + 'attn_q_norm.weight'].buf, a.qn, T * H, this.hd);
      this.#norm(enc, a.k, this.w[p + 'attn_k_norm.weight'].buf, a.kn, T * KV, this.hd);
      q = a.qn; kk = a.kn;
    }
    const base = L.swa ? this.ropeBaseSWA : this.ropeBase;
    const factors = !L.swa && C.ropeFreqs ? this.w['rope_freqs.weight'].buf : a.ones;
    gpu.dispatch(enc, this.K.rope, [this.#uf([H, pos0, base, 0], [2]), q, factors], T * H);
    gpu.dispatch(enc, this.K.rope, [this.#uf([KV, pos0, base, 0], [2]), kk, factors], T * KV);
    gpu.dispatch(enc, k.kvWrite, [this.#u(pos0, c.slots, 0, 0), kk, a.v, c.k, c.v], T);
    const Lk = Math.min(pos0 + T, c.slots);
    const win = L.swa ? this.window : 0xffffffff;
    if (T >= this.flashFrom) {
      gpu.dispatch(enc, k.flash, [this.#u(pos0, T, c.slots, Lk, win, 0, 0, 0), q, c.k, c.v, ...gate, a.att], [Math.ceil(T / (16 / (H / KV))), KV]);
    } else {
      gpu.dispatch(enc, k.scores, [this.#u(pos0, T, c.slots, Lk, win, this.ctx, 0, 0), q, c.k, a.S], [Math.ceil(Lk / 64), T * H]);
      gpu.dispatch(enc, K.softmax, [this.#u(Lk, this.ctx, 0, 0), a.S], T * H);
      gpu.dispatch(enc, k.out, [this.#u(Lk, this.ctx, 0, 0), a.S, c.v, ...gate, a.att], T * H);
    }
    this.#matmul(enc, p + 'attn_output.weight', a.att, a.y, T);
  }

  #ffn(enc, i, T, act) {
    const a = this.a, p = `blk.${i}.`, n = T * this.nFF;
    this.#matmul(enc, p + 'ffn_gate.weight', a.h, a.g, T);
    this.#matmul(enc, p + 'ffn_up.weight', a.h, a.u, T);
    this.gpu.dispatch(enc, act, [this.#u(n, 0, 0, 0), a.g, a.u], ew(n));
    this.#matmul(enc, p + 'ffn_down.weight', a.g, a.y, T);
  }

  /**
   * Top candidates of the last token's logits, computed on the GPU: { values, ids } (16 per 256 tokens of the
   * vocabulary). Much less to read back than every logit.
   */
  async candidates() {
    const gpu = this.gpu, n = Math.ceil(this.vocab / 256);
    this.cand ||= gpu.buffer(n * 16 * 8, 'activations');
    gpu.beginPlan(`${this.constructor.arch}-topk`);
    await gpu.run((enc) => gpu.dispatch(enc, K.topk16, [this.#u(this.vocab, 0, 0, 0), this.a.logits, this.cand], n));
    gpu.beginPlan(null);
    const u = new Uint32Array(await gpu.read(this.cand, n * 16 * 8));
    const values = new Float32Array(n * 16), ids = new Uint32Array(n * 16);
    const f = new Float32Array(u.buffer);
    for (let i = 0; i < n * 16; i++) { values[i] = f[i * 2]; ids[i] = u[i * 2 + 1]; }
    return { values, ids };
  }

  /** Logits of the last token from the latest forward(). */
  async logits() {
    return new Float32Array(await this.gpu.read(this.a.logits, this.vocab * 4));
  }
}
