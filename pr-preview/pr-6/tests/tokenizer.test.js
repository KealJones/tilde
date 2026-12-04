import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync, openSync, readSync } from 'node:fs';
import { readGGUF } from '../src/gguf.js';
import { Tokenizer } from '../src/tokenizer.js';

const MODEL = process.env.TILDE_GGUF || '/home/claude/models/LFM3-1.7B-QAD-Q4_0.gguf';
const cases = JSON.parse(readFileSync(new URL('./fixtures/tokenize.json', import.meta.url)));

test('tokenizes like llama.cpp', { skip: !existsSync(MODEL) && 'model file not present' }, async () => {
  const fd = openSync(MODEL, 'r');
  const g = await readGGUF({ read: async (o, n) => { const b = Buffer.alloc(n); readSync(fd, b, 0, n, o); return new Uint8Array(b.buffer, b.byteOffset, n); } });
  const tok = Tokenizer.fromGGUF(g.kv);
  for (const { text, ids } of cases) {
    assert.deepEqual(tok.encode(text), ids, JSON.stringify(text));
    assert.equal(tok.decode(ids), text, 'decode ' + JSON.stringify(text));
  }
});

test('streaming decode keeps an emoji split across tokens whole', () => {
  // GPT-2 byte-level strings: 👋 is F0 9F 91 8B, split here into two tokens of two bytes each.
  const tok = new Tokenizer({ tokens: ['Hi', 'Ġ', 'ðŁ', 'ĳĭ', '!'], merges: [] });
  assert.equal(tok.decode([0, 1, 2, 3, 4]), 'Hi 👋!');
  const next = tok.decoder();
  assert.deepEqual([0, 1, 2, 3, 4].map(next), ['Hi', ' ', '', '👋', '!']);
});

// SentencePiece (llama.cpp's SPM, Gemma's tokenizer.ggml.model "llama") on a small made-up vocabulary.
function spm(extra = {}) {
  const v = [
    ['<unk>', 0, 2], ['<bos>', 0, 3], ['<start_of_turn>', 0, 3], ['\n\n', 0, 4], ['<0xC3>', 0, 6], ['<0xA9>', 0, 6],
    ['h', -10, 1], ['e', -10, 1], ['l', -10, 1], ['o', -10, 1], ['a', -10, 1], ['b', -10, 1], ['▁', -10, 1], ['\n', -10, 1],
    ['he', -3, 1], ['ll', -2, 1], ['lo', -1, 1], ['llo', -1.5, 1], ['aa', -1, 1], ['▁b', -2, 1], ['▁h', -9, 1],
    ...(extra.hello ? [['hello', -0.5, 1]] : []),
  ];
  return new Tokenizer({ model: 'llama', tokens: v.map((x) => x[0]), scores: v.map((x) => x[1]), types: v.map((x) => x[2]), bos: 1, addSpacePrefix: false, ...extra.opts });
}
const pieces = (tok, ids) => ids.map((i) => tok.tokens[i]);

test('SPM merges the highest-scoring pair first, leftmost on ties', () => {
  // lo (-1) → l·lo = llo (-1.5) → he (-3); the stale ll (-2) is skipped. With "hello" in the vocab it merges once more.
  assert.deepEqual(pieces(spm(), spm().encode('hello')), ['he', 'llo']);
  assert.deepEqual(pieces(spm({ hello: true }), spm({ hello: true }).encode('hello')), ['hello']);
  assert.deepEqual(pieces(spm(), spm().encode('aaa')), ['aa', 'a']);
});

test('SPM writes spaces as ▁, falls back to bytes, and matches specials anywhere', () => {
  const tok = spm();
  assert.deepEqual(pieces(tok, tok.encode('a b')), ['a', '▁b']);
  assert.deepEqual(pieces(tok, tok.encode('hé')), ['h', '<0xC3>', '<0xA9>']);
  assert.deepEqual(pieces(tok, tok.encode('<bos><start_of_turn>he\n\nb')), ['<bos>', '<start_of_turn>', 'he', '\n\n', 'b']);
  assert.equal(tok.decode(tok.encode('he b é')), 'he b é');
  // add_space_prefix: a space before the text at the start and after each special token.
  const pre = spm({ opts: { addSpacePrefix: true } });
  assert.deepEqual(pieces(pre, pre.encode('b<bos>b')), ['▁b', '<bos>', '▁b']);
});
