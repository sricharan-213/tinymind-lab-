/* TinyMind JS engine: the same Transformer forward pass as
   tinymind_lab/model.py, in plain JavaScript. Weights come from
   model.bin (float32, MANIFEST order). No training here, inference only.
   LayerNorm eps 1e-5, GELU is the exact erf version (PyTorch default),
   causal mask by looping only over c <= r (equivalent to tril +
   masked_fill(-inf) when dropout is off).
   Works in the browser (window.TinyMindJS) and in Node (module.exports).
*/
(function (root, factory) {
  if (typeof module !== "undefined" && module.exports) module.exports = factory();
  else root.TinyMindJS = factory();
})(typeof self !== "undefined" ? self : this, function () {
  function erf(x) { // Abramowitz-Stegun 7.1.26, |eps| < 1.5e-7
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  function gelu(x) { return 0.5 * x * (1 + erf(x / Math.SQRT2)); }
  function softmax(arr) {
    const m = Math.max.apply(null, arr);
    const ex = arr.map(v => Math.exp(v - m));
    const s = ex.reduce((a, b) => a + b, 0);
    return ex.map(v => v / s);
  }
  class TinyMindJS {
    constructor(config, tensors) {
      this.config = config; this.t = tensors; // name -> {data: Float32Array, shape: [...]}
      this.dim = config.dim; this.nLayer = config.n_layer;
      this.nHead = config.n_head; this.headDim = config.dim / config.n_head;
      this.block = config.block_size; this.vocab = config.vocab_size;
    }
    linear(w, b, x) { // w: [out, in], x: [in] -> [out]
      const out = new Float64Array(w.shape[0]);
      for (let i = 0; i < w.shape[0]; i++) {
        let s = b ? b.data[i] : 0;
        const row = i * w.shape[1];
        for (let j = 0; j < w.shape[1]; j++) s += w.data[row + j] * x[j];
        out[i] = s;
      }
      return out;
    }
    layerNorm(w, b, x) {
      const n = x.length; let mean = 0;
      for (let i = 0; i < n; i++) mean += x[i];
      mean /= n;
      let varr = 0; for (let i = 0; i < n; i++) varr += (x[i] - mean) ** 2;
      varr /= n;
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) out[i] = (x[i] - mean) / Math.sqrt(varr + 1e-5) * w.data[i] + b.data[i];
      return out;
    }
    attention(block, x) { // x: [T, dim] -> [T, dim]
      const T = x.length, H = this.nHead, D = this.headDim;
      const Q = [], K = [], V = [];
      for (let t = 0; t < T; t++) {
        Q.push(this.linear(block.Wq, null, x[t]));
        K.push(this.linear(block.Wk, null, x[t]));
        V.push(this.linear(block.Wv, null, x[t]));
      }
      const out = [];
      for (let t = 0; t < T; t++) {
        const joined = new Float64Array(this.dim);
        for (let h = 0; h < H; h++) {
          const scores = [];
          for (let c = 0; c <= t; c++) {
            let s = 0;
            for (let d = 0; d < D; d++) s += Q[t][h * D + d] * K[c][h * D + d];
            scores.push(s / Math.sqrt(D));
          }
          const wts = softmax(scores);
          for (let d = 0; d < D; d++) {
            let s = 0;
            for (let c = 0; c <= t; c++) s += wts[c] * V[c][h * D + d];
            joined[h * D + d] = s;
          }
        }
        out.push(this.linear(block.proj, null, joined));
      }
      return out;
    }
    // Full forward. Returns {logits: [T, vocab], attention: [layer][head][T][T]}
    forward(ids, wantAttention) {
      const T = ids.length;
      let x = [];
      for (let t = 0; t < T; t++) {
        const row = new Float64Array(this.dim);
        const te = this.t["token_embed.weight"], pe = this.t["pos_embed.weight"];
        for (let d = 0; d < this.dim; d++) row[d] = te.data[ids[t] * this.dim + d] + pe.data[t * this.dim + d];
        x.push(row);
      }
      const allAttn = [];
      for (let l = 0; l < this.nLayer; l++) {
        const p = "blocks." + l + ".";
        const g = n => this.t[p + n];
        // attention sub-block
        const attnIn = x.map(v => this.layerNorm(g("norm1.weight"), g("norm1.bias"), v));
        const attnOut = this.attention({
          Wq: g("attn.Wq.weight"), Wk: g("attn.Wk.weight"),
          Wv: g("attn.Wv.weight"), proj: g("attn.proj.weight"),
        }, attnIn);
        // capture attention weights for this layer (recompute cheaply)
        if (wantAttention) allAttn.push(this.attentionWeights(l, attnIn));
        x = x.map((v, t) => { const o = new Float64Array(this.dim); for (let d = 0; d < this.dim; d++) o[d] = v[d] + attnOut[t][d]; return o; });
        const mlpIn = x.map(v => this.layerNorm(g("norm2.weight"), g("norm2.bias"), v));
        x = x.map((v, t) => {
          const h1 = this.linear(g("mlp.0.weight"), g("mlp.0.bias"), mlpIn[t]).map(gelu);
          const h2 = this.linear(g("mlp.2.weight"), g("mlp.2.bias"), h1);
          const o = new Float64Array(this.dim);
          for (let d = 0; d < this.dim; d++) o[d] = v[d] + h2[d];
          return o;
        });
      }
      const logits = [];
      for (let t = 0; t < T; t++) {
        const n = this.layerNorm(this.t["norm.weight"], this.t["norm.bias"], x[t]);
        logits.push(this.linear(this.t["head.weight"], this.t["head.bias"], n));
      }
      return { logits, attention: allAttn };
    }
    attentionWeights(layer, attnIn) {
      const p = "blocks." + layer + ".";
      const g = n => this.t[p + n];
      const T = attnIn.length, H = this.nHead, D = this.headDim;
      const Q = [], K = [];
      for (let t = 0; t < T; t++) {
        Q.push(this.linear(g("attn.Wq.weight"), null, attnIn[t]));
        K.push(this.linear(g("attn.Wk.weight"), null, attnIn[t]));
      }
      const out = [];
      for (let h = 0; h < H; h++) {
        const mat = [];
        for (let t = 0; t < T; t++) {
          const scores = [];
          for (let c = 0; c <= t; c++) {
            let s = 0;
            for (let d = 0; d < D; d++) s += Q[t][h * D + d] * K[c][h * D + d];
            scores.push(s / Math.sqrt(D));
          }
          const row = new Array(T).fill(0);
          softmax(scores).forEach((v, c) => row[c] = v);
          mat.push(row);
        }
        out.push(mat);
      }
      return out;
    }
    // Logits for the next character after ids (last position only).
    nextLogits(ids) { return this.forward(ids, false).logits[ids.length - 1]; }
  }
  function applyTopKTopP(logits, topK, topP) {
    let arr = Array.from(logits);
    if (topK && topK > 0 && topK < arr.length) {
      const thr = arr.slice().sort((a, b) => b - a)[topK - 1];
      arr = arr.map(v => v < thr ? -Infinity : v);
    }
    if (topP && topP > 0 && topP < 1) {
      const probs = softmax(arr.map(v => v === -Infinity ? -1e30 : v));
      const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
      let cum = 0; const keep = new Set();
      for (const [p, i] of order) { keep.add(i); cum += p; if (cum >= topP) break; }
      arr = arr.map((v, i) => keep.has(i) ? v : -Infinity);
    }
    return arr;
  }
  return { TinyMindJS, softmax, applyTopKTopP, erf, gelu };
});
