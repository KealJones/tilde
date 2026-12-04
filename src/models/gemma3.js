// Gemma 3 (text): sandwich-normed GQA attention with per-head RMSNorm on q and k, NeoX RoPE, GeGLU FFN, 256-wide
// heads, five sliding-window layers to every global one, embeddings scaled by √E, tied Q8_0 or Q4_0 embedding/head.
// Runs on src/models/decoder.js like LFM3 and Qwen3. Matches llama.cpp's gemma3.cpp (Gemma 3 1B; see check()).

import { Decoder } from './decoder.js';
import { archKey } from '../gguf.js';

export class Gemma3 extends Decoder {
  static arch = 'gemma3';
  // x += post_attention_norm(attention(attn_norm(x))), then x += post_ffw_norm(geglu(ffn_norm(x))): the same
  // sandwich as LFM3. The GGUF's norm weights already include Gemma's +1.
  static layer = () => [
    'norm attn_norm', 'attention', 'add_norm post_attention_norm',
    'norm ffn_norm', 'geglu', 'add_norm post_ffw_norm',
  ];
  static embedScale = true;
  // llama.cpp hard-codes both for gemma3 instead of reading them from the GGUF: set_swa_pattern(6) (layers 5, 11,
  // 17, … are global) and rope_freq_base_train_swa = 10000.
  static swaPattern = (i) => i % 6 < 5;
  static swaRopeBase = 10000;
  static chat = 'gemma';

  /** Layer weights must be Q4_0; the tied embedding/head Q4_0, Q8_0 or Q6_K; no RoPE scaling (Gemma 3 1B). */
  static check(g) {
    for (const t of g.tensors) {
      const want = t.name === 'token_embd.weight' || t.name === 'output.weight' ? ['Q4_0', 'Q8_0', 'Q6_K'] : t.dims.length > 1 ? ['Q4_0'] : ['F32'];
      if (!want.includes(t.typeName)) throw new Error(`Tilde runs Gemma 3 with ${want.join(' or ')} for ${t.name}; this file has ${t.typeName} (a Q4_0 GGUF works, e.g. unsloth/gemma-3-1b-it-GGUF)`);
    }
    // 4B and up stretch global RoPE by a linear factor of 8; the kernels take a base and per-dim factors, not a scale.
    const f = archKey(g, 'rope.scaling.factor');
    if (f !== undefined && f !== 1) throw new Error(`this Gemma 3 scales RoPE by ${f}, which Tilde doesn't apply yet (Gemma 3 1B doesn't)`);
    // llama.cpp scales 27B's queries by 1/√(E/H) = 1/√168 instead of 1/√256; the attention kernels use 1/√head width.
    if (archKey(g, 'block_count') === 62) throw new Error('Gemma 3 27B scales attention differently; Tilde runs Gemma 3 1B');
  }

  /** Gemma 3 1B has no media input. */
  async forwardEmbeds() { throw new Error('Gemma 3 1B takes text only'); }
}
