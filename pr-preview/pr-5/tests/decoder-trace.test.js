import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { trace, CONFIGS } from './trace.js';

// The GPU calls of LFM3 and Qwen3 (fake weights, prompt, decode, embeds, snapshots, a side sequence) recorded from
// main before the shared decoder (33401f9). Re-record only for an intended change: node tests/trace.js . | gzip -9n > tests/fixtures/decoder-trace.json.gz
const golden = JSON.parse(gunzipSync(readFileSync(new URL('fixtures/decoder-trace.json.gz', import.meta.url))));
const root = new URL('..', import.meta.url).href.replace(/\/$/, '');

for (const which of Object.keys(CONFIGS)) {
  test(`${which} makes exactly the GPU calls it made on main`, async () => {
    const now = await trace(root, which), was = golden[which];
    assert.deepEqual(now.allocs, was.allocs);
    const i = now.ops.findIndex((op, j) => JSON.stringify(op) !== JSON.stringify(was.ops[j]));
    assert.equal(i, -1, i < 0 ? '' : `first different call (#${i}): ${JSON.stringify(now.ops[i])} vs main ${JSON.stringify(was.ops[i])}`);
    assert.equal(now.ops.length, was.ops.length);
    assert.deepEqual({ est: now.est, chunk: now.chunk, pos: now.pos }, { est: was.est, chunk: was.chunk, pos: was.pos });
  });
}
