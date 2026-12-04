// Where a bench page gets its weights: the copy a dev server mounts at /models/ (TILDE_MOUNTS, see CLAUDE.md) when
// there is one, otherwise the hosted file on Hugging Face, so the pages also run on the deployed site and PR previews.
const REPO = {
  'LFM3-1.7B-QAD-Q4_0.gguf': 'LiquidAI/LFM3-1.7B-GGUF',
  'LFM3-Omni-2B-Q4_0.gguf': 'LiquidAI/LFM3-Omni-2B-GGUF',
  'mmproj-LFM3-Omni-2B-Q8_0.gguf': 'LiquidAI/LFM3-Omni-2B-GGUF',
};
export async function weights(file) {
  const local = new URL('/models/' + file, location.href).href;
  const r = await fetch(local, { method: 'HEAD' }).catch(() => null);
  // A server that answers every path with a page (the phone relay, a 404 page sent as 200) doesn't count.
  const isFile = r?.ok && !/text\/html/.test(r.headers.get('content-type') || '');
  return isFile ? local : `https://huggingface.co/${REPO[file]}/resolve/main/${file}`;
}
