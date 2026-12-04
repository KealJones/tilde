// Tokenizers read from GGUF metadata, as llama.cpp runs them.
// Byte-level BPE (GPT-2 style, tokenizer.ggml.model "gpt2"), by pre-tokenizer:
// "lfm2" (and "llama-bpe"): the Llama 3 split with ignore_merges (a word that is already a token is kept whole);
// "qwen2": the same split but digits one at a time, and every word goes through the merges.
// SentencePiece (model "llama", Gemma): spaces become ▁, pieces merge by score, unknown bytes become <0xXX> tokens.

const SPLIT = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
const SPLIT_QWEN2 = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

// GPT-2's reversible byte → printable character map.
const BYTE2CHAR = (() => {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const m = new Array(256);
  bs.forEach((b, i) => { m[b] = String.fromCodePoint(cs[i]); });
  return m;
})();
const CHAR2BYTE = new Map(BYTE2CHAR.map((c, b) => [c, b]));
const ENC = new TextEncoder();

export class Tokenizer {
  /**
   * @param {{ tokens: string[], merges?: string[], types?: number[], bos?: number, eos?: number, pre?: string,
   *   model?: string, scores?: number[], addSpacePrefix?: boolean }} meta
   */
  constructor({ tokens, merges = [], types, bos, eos, pre, model = 'gpt2', scores, addSpacePrefix = true }) {
    this.tokens = tokens;
    /** SentencePiece (llama.cpp's SPM): merges by token score instead of merge rank. */
    this.spm = model === 'llama';
    if (this.spm && !scores) throw new Error('a SentencePiece vocabulary needs tokenizer.ggml.scores');
    this.scores = scores;
    this.addSpacePrefix = addSpacePrefix;
    this.split = pre === 'qwen2' ? SPLIT_QWEN2 : SPLIT;
    this.ignoreMerges = pre !== 'qwen2';
    this.bos = bos;
    this.eos = eos;
    this.ids = new Map(tokens.map((t, i) => [t, i]));
    this.ranks = new Map(merges.map((m, i) => [m, i]));
    // Control (3) and user-defined (4) tokens are matched literally in text, longest first.
    this.special = types
      ? tokens.map((t, i) => [t, i]).filter(([t, i]) => (types[i] === 3 || types[i] === 4) && t.length).sort((a, b) => b[0].length - a[0].length)
      : [];
    this.specialIds = new Set(this.special.map(([, i]) => i));
    // By first character. BPE vocabularies match only specials that start with < or [ (as before); SPM matches all
    // of them, as llama.cpp does (Gemma has user-defined pieces like runs of newlines).
    this.specialAt = new Map();
    for (const st of this.special) {
      if (!this.spm && st[0][0] !== '<' && st[0][0] !== '[') continue;
      if (!this.specialAt.has(st[0][0])) this.specialAt.set(st[0][0], []);
      this.specialAt.get(st[0][0]).push(st);
    }
    this.cache = new Map();
  }

  static fromGGUF(kv) {
    return new Tokenizer({
      tokens: kv['tokenizer.ggml.tokens'], merges: kv['tokenizer.ggml.merges'], types: kv['tokenizer.ggml.token_type'],
      bos: kv['tokenizer.ggml.bos_token_id'], eos: kv['tokenizer.ggml.eos_token_id'], pre: kv['tokenizer.ggml.pre'],
      model: kv['tokenizer.ggml.model'], scores: kv['tokenizer.ggml.scores'], addSpacePrefix: kv['tokenizer.ggml.add_space_prefix'],
    });
  }

  /** Text → token ids. With `special` (default), special-token strings in the text become their tokens. */
  encode(text, { special = true } = {}) {
    const out = [];
    const parts = special ? this.#splitSpecial(text) : [text];
    let afterSpecial = true;
    for (const part of parts) {
      if (typeof part === 'number') { out.push(part); afterSpecial = true; continue; }
      // llama.cpp's SPM puts a space before the text at the start and after each special token (add_space_prefix).
      if (this.spm) this.#spmText(((this.addSpacePrefix && afterSpecial) ? ' ' : '') + part, out);
      else for (const m of part.matchAll(this.split)) this.#word(m[0], out);
      afterSpecial = false;
    }
    return out;
  }

  /** Token ids → text. */
  decode(ids, { special = true } = {}) {
    return new TextDecoder().decode(this.#bytes(ids, special));
  }

  /**
   * For streaming: returns a function that takes one token id at a time and gives back the text it adds.
   * A character whose bytes are split across tokens (an emoji often is) comes out whole with the token that
   * finishes it, instead of as U+FFFD and a stray half.
   */
  decoder({ special = true } = {}) {
    const dec = new TextDecoder();
    return (id) => dec.decode(this.#bytes([id], special), { stream: true });
  }

  #bytes(ids, special) {
    const bytes = [];
    for (const id of ids) {
      const t = this.tokens[id];
      if (t === undefined) continue;
      if (this.specialIds.has(id)) { if (special) bytes.push(...ENC.encode(t)); continue; }
      if (this.spm) {
        const byte = /^<0x([0-9A-F]{2})>$/.exec(t);
        if (byte) bytes.push(parseInt(byte[1], 16)); else bytes.push(...ENC.encode(t.replaceAll('\u2581', ' ')));
        continue;
      }
      for (const ch of t) { const b = CHAR2BYTE.get(ch); if (b !== undefined) bytes.push(b); else bytes.push(...ENC.encode(ch)); }
    }
    return new Uint8Array(bytes);
  }

  #splitSpecial(text) {
    if (!this.special.length) return [text];
    const out = [];
    let i = 0, start = 0;
    while (i < text.length) {
      const at = this.specialAt.get(text[i]);
      if (at) {
        const hit = at.find(([t]) => text.startsWith(t, i));
        if (hit) { if (i > start) out.push(text.slice(start, i)); out.push(hit[1]); i += hit[0].length; start = i; continue; }
      }
      i++;
    }
    if (start < text.length) out.push(text.slice(start));
    return out;
  }

  #word(word, out) {
    let ids = this.cache.get(word);
    if (!ids) {
      const chars = [...ENC.encode(word)].map((b) => BYTE2CHAR[b]);
      const whole = this.ignoreMerges ? this.ids.get(chars.join('')) : undefined;
      ids = whole !== undefined ? [whole] : this.#bpe(chars);
      if (this.cache.size < 50000) this.cache.set(word, ids);
    }
    out.push(...ids);
  }

  // llama.cpp's llm_tokenizer_spm: start from single characters and keep merging the adjacent pair whose joined
  // text is the highest-scoring token (ties: leftmost). Every merge makes a token, so what's left is tokens and
  // characters the vocabulary lacks, which become <0xXX> byte tokens.
  #spmText(text, out) {
    const sym = [...text.replaceAll(' ', '\u2581')].map((s, i, a) => ({ s, prev: i - 1, next: i + 1 < a.length ? i + 1 : -1 }));
    if (!sym.length) return;
    const heap = new Heap((a, b) => a.score > b.score || (a.score === b.score && a.left < b.left));
    const pair = (l, r) => {
      if (l < 0 || r < 0) return;
      const s = sym[l].s + sym[r].s, id = this.ids.get(s);
      if (id !== undefined) heap.push({ left: l, right: r, score: this.scores[id], len: s.length });
    };
    for (let i = 1; i < sym.length; i++) pair(i - 1, i);
    while (heap.size) {
      const { left, right, len } = heap.pop();
      const L = sym[left], R = sym[right];
      if (!L.s || !R.s || L.s.length + R.s.length !== len) continue; // one side was merged since
      L.s += R.s; R.s = '';
      L.next = R.next;
      if (R.next >= 0) sym[R.next].prev = left;
      pair(L.prev, left); pair(left, L.next);
    }
    for (let i = 0; i !== -1; i = sym[i].next) {
      const id = this.ids.get(sym[i].s);
      if (id !== undefined) { out.push(id); continue; }
      for (const b of ENC.encode(sym[i].s)) {
        const bt = this.ids.get(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`);
        if (bt === undefined) throw new Error(`no token for "${sym[i].s}" and no byte-fallback tokens`);
        out.push(bt);
      }
    }
  }

  #bpe(parts) {
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      parts.splice(best, 2, parts[best] + parts[best + 1]);
    }
    return parts.map((p) => {
      const id = this.ids.get(p);
      if (id === undefined) throw new Error(`no token for "${p}"`);
      return id;
    });
  }
}

// Binary heap; `before(a, b)` says a comes out first.
class Heap {
  constructor(before) { this.a = []; this.before = before; }
  get size() { return this.a.length; }
  push(x) {
    const a = this.a; a.push(x);
    for (let i = a.length - 1; i > 0;) { const p = (i - 1) >> 1; if (!this.before(a[i], a[p])) break; [a[i], a[p]] = [a[p], a[i]]; i = p; }
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last;
      for (let i = 0; ;) {
        const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < a.length && this.before(a[l], a[m])) m = l;
        if (r < a.length && this.before(a[r], a[m])) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]]; i = m;
      }
    }
    return top;
  }
}
