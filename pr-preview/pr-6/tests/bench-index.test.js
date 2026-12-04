import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';

// bench/index.html is the folder's front page on the site; a page missing from it can't be found from there (local-only pages are listed by name).
test('bench/index.html links every bench page', () => {
  const dir = new URL('../bench/', import.meta.url);
  const index = readFileSync(new URL('index.html', dir), 'utf8');
  const missing = readdirSync(dir).filter((f) => f.endsWith('.html') && f !== 'index.html' && !index.includes(f));
  assert.deepEqual(missing, []);
});
