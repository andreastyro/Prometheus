#include "../../ops_internal.hpp"
#include "ml/nn/nlp/gpt.hpp"
#include "ml/ops.hpp"
#include "ml/loss.hpp"
#include "ml/autograd.hpp"
#include "ml/matmul_backend.hpp"
#include "ml/cuda.hpp"
#include <cmath>
#include <string>
#include <stdexcept>
#include <algorithm>

using namespace std;

// ── Inference helpers (no autograd) ──────────────────────────────────────────

static void ln_arr(const float* x, float* y, const float* gamma, const float* beta,
                   int N, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < N; i++) mean += x[i];
    mean /= N;
    float var = 0.0f;
    for (int i = 0; i < N; i++) { float d = x[i] - mean; var += d*d; }
    var /= N;
    float is = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < N; i++)
        y[i] = gamma[i] * (x[i] - mean) * is + beta[i];
}

static void gelu_arr(const float* x, float* y, int n) {
    const float k = 0.7978845608028654f;
    for (int i = 0; i < n; i++) {
        float v = x[i];
        float t = tanhf(k * (v + 0.044715f * v*v*v));
        y[i] = 0.5f * v * (1.0f + t);
    }
}

// y = x @ W + b,  W stored as [in, out] (Linear convention), single-row x [in]
// y = x @ W + b for one token, W [in, out] row-major. Rows of W are read in
// order (a column-at-a-time loop missed the cache on nearly every read: a 1B
// model took seconds a token), output blocks split across cores.
static void linear_arr(const float* x, float* y, const float* W, const float* b,
                        int in_dim, int out_dim) {
    constexpr int BLK = 256;
    const int nblk = (out_dim + BLK - 1) / BLK;
    #pragma omp parallel for schedule(static) if((long long)in_dim * out_dim >= (1 << 18))
    for (int ob = 0; ob < nblk; ob++) {
        const int o0 = ob * BLK, o1 = std::min(out_dim, o0 + BLK);
        float acc[BLK];
        for (int o = o0; o < o1; o++) acc[o - o0] = b ? b[o] : 0.0f;
        for (int i = 0; i < in_dim; i++) {
            const float xi = x[i];
            const float* w = W + (size_t)i * out_dim;
            for (int o = o0; o < o1; o++) acc[o - o0] += xi * w[o];
        }
        for (int o = o0; o < o1; o++) y[o] = acc[o - o0];
    }
}

// Rotate a single D-length vector by RoPE at position `pos`
static void rope_rotate(float* v, int D, int pos) {
    for (int i = 0; i < D / 2; i++) {
        float theta = powf(10000.0f, -2.0f * i / D);
        float angle = pos * theta;
        float c = cosf(angle), s = sinf(angle);
        float v0 = v[2*i], v1 = v[2*i + 1];
        v[2*i]     = v0*c - v1*s;
        v[2*i + 1] = v0*s + v1*c;
    }
}

// ─────────────────────────────────────────────────────────────────────────────

GPT::GPT(int vocab_size, int max_seq_len, int embed_dim,
         int num_heads, int num_layers, int ff_dim, bool rope)
    : vocab_size_(vocab_size),
      max_seq_len_(max_seq_len),
      embed_dim_(embed_dim),
      num_heads_(num_heads),
      num_layers_(num_layers),
      rope_(rope),
      tok_emb(vocab_size, embed_dim),
      pos_emb(max_seq_len, embed_dim),
      ln_f(embed_dim) {

    if (embed_dim % num_heads != 0)
        throw runtime_error("GPT: embed_dim must be divisible by num_heads");
    if (max_seq_len <= 0)
        throw runtime_error("GPT: max_seq_len must be positive");

    int ffn_dim = (ff_dim > 0) ? ff_dim : 4 * embed_dim;
    blocks.reserve(num_layers);
    for (int i = 0; i < num_layers; i++)
        blocks.emplace_back(embed_dim, num_heads, ffn_dim, /*causal=*/true, rope);

    // Token and position embeddings at N(0, 0.02), as GPT-2. Embedding's own
    // default is N(0, 1) (as nn.Embedding), but the token table doubles as the
    // output layer here, and at N(0, 1) the first logits had a spread of
    // sqrt(embed_dim): a starting loss of ~45 on a 2048-token vocabulary.
    for (float& v : tok_emb.weight->values()) v *= 0.02f;
    for (float& v : pos_emb.weight->values()) v *= 0.02f;

    // Scale down weight init for residual paths (GPT-2 paper, §2.3):
    // W_o and ff2 weights divided by sqrt(2 * num_layers) so that at
    // initialisation the residual stream variance stays ≈1.
    float residual_scale = 1.0f / sqrtf(2.0f * (float)num_layers);
    for (auto& blk : blocks) {
        for (float& v : blk.attn.W_o->values()) v *= residual_scale;
        for (float& v : blk.ff2.weights->values()) v *= residual_scale;
    }
}

// The GPU forward up to the output layer: embeddings, blocks, final LayerNorm
// (in the autocast dtype, as it feeds only the output gemm). With RoPE there
// is no position table -- the rotation in attention is the position signal,
// as in forward_cached.
TensorPtr GPT::hidden_gpu(const TensorPtr& token_ids, int B, int S, bool batched) {
    const int E = embed_dim_;
    const Shape xshape = batched ? Shape{B, S, E} : Shape{S, E};
    // ids read where they are -- never copied back to the host
    auto ids_dev = token_ids->device() == Device::CUDA ? token_ids : token_ids->to(Device::CUDA);
    auto h = cuda_ops::embedding_device(tok_emb.weight, ids_dev, 0, (long long)B * S, xshape);
    if (!rope_) {
        auto pw = pos_emb.weight->device() == Device::CUDA ? pos_emb.weight : pos_emb.weight->to(Device::CUDA);
        h = add(h, cuda_ops::embedding_device(pw, nullptr, S, (long long)B * S, xshape));
    }
    for (auto& blk : blocks) h = blk.forward(h);
    const DType ac = autocast_dtype();
    const DType lo = (ac == DType::BFloat16 && cuda::has_bf16()) || ac == DType::Float16 ? ac : DType::Float32;
    return ln_f.forward_as(h, lo);
}

TensorPtr GPT::forward_loss(TensorPtr token_ids, TensorPtr targets) {
    if (tok_emb.weight->device() != Device::CUDA)
        return cross_entropy_sparse_seq(forward(token_ids), targets);
    if (token_ids->dim() != 1 && token_ids->dim() != 2)
        throw runtime_error("GPT::forward_loss: token ids must be [batch, seq] or [seq]");
    const bool batched = token_ids->dim() == 2;
    const int B = batched ? (int)token_ids->size(0) : 1;
    const int S = (int)token_ids->size(-1);
    if (S > max_seq_len_)
        throw runtime_error("GPT::forward_loss: sequence length " + to_string(S)
                            + " exceeds max_seq_len " + to_string(max_seq_len_));
    return cuda_ops::linear_cross_entropy(hidden_gpu(token_ids, B, S, batched), tok_emb.weight, targets, 0);
}

TensorPtr GPT::forward(TensorPtr token_ids) {
    if (token_ids->dim() != 1 && token_ids->dim() != 2)
        throw runtime_error("GPT::forward: token ids must be [batch, seq] or [seq]");
    const bool batched = token_ids->dim() == 2;
    const int B = batched ? (int)token_ids->size(0) : 1;
    const int S = (int)token_ids->size(-1);
    int E = embed_dim_;
    int V = vocab_size_;

    if (S > max_seq_len_)
        throw runtime_error("GPT::forward: sequence length " + to_string(S)
                            + " exceeds max_seq_len " + to_string(max_seq_len_));

    if (tok_emb.weight->device() == Device::CUDA)
        return matmul(hidden_gpu(token_ids, B, S, batched), transpose(tok_emb.weight));   // weight-tied output



    // exact for any dtype: int64 ids are not rounded through a float
    const vector<int64_t> ids = index_values(token_ids, "GPT::forward");

    // ── Input embedding (fused tok + pos, with gradient tracking) ────────────
    // Out[b, t, d] = tok_emb.weight[tok_id, d] + pos_emb.weight[t, d]
    // Position restarts at every sequence, so pos_emb is indexed by t, not by
    // the folded row.
    auto x = batched ? make_shared<Tensor>(Shape{B, S, E}) : make_shared<Tensor>(Shape{S, E});
    vector<int> tok_ids(B * S);
    for (int r = 0; r < B * S; r++) {
        const int t = r % S;
        tok_ids[r] = (int)ids[r];
        int tid    = tok_ids[r];
        if (tid < 0 || tid >= V)
            throw runtime_error("GPT: token id " + to_string(tid) + " out of range");
        for (int d = 0; d < E; d++)
            x->data()[r*E + d] = tok_emb.weight->data()[tid*E + d]
                              + (rope_ ? 0.0f : pos_emb.weight->data()[t  *E + d]);
    }

    {
        auto tw = tok_emb.weight;
        auto pw = rope_ ? TensorPtr() : pos_emb.weight;      // RoPE: no position table
        auto node = rope_ ? make_node(x, {tw}) : make_node(x, {tw, pw});
        node->name = "GPT::forward";
        autograd::attach_reference(*node, [tok_ids, S, E, xshape = x->shape()](const std::vector<TensorPtr>& in) -> TensorPtr {
            // tok_emb[id] + pos_emb[position within its sequence]
            auto ti = make_shared<vector<int64_t>>(tok_ids.size() * (size_t)E);
            auto pi = make_shared<vector<int64_t>>(tok_ids.size() * (size_t)E);
            for (size_t r = 0; r < tok_ids.size(); r++)
                for (int d = 0; d < E; d++) {
                    (*ti)[r * E + d] = (int64_t)tok_ids[r] * E + d;
                    (*pi)[r * E + d] = (int64_t)(r % S) * E + d;
                }
            if (in.size() < 2) return gather_flat(in[0], ti, xshape);
            return add(gather_flat(in[0], ti, xshape), gather_flat(in[1], pi, xshape));
        });
        node->backward_fn = [tw, pw, tok_ids, S, E](const TensorPtr& x) {
            for (int r = 0; r < (int)tok_ids.size(); r++) {
                const int t   = r % S;          // position inside its sequence
                const int tid = tok_ids[r];
                for (int d = 0; d < E; d++) {
                    float g = x->grad()[r*E + d];
                    tw->grad()[tid*E + d] += g;
                    if (pw) pw->grad()[t  *E + d] += g;   // accumulates across the batch
                }
            }
        };
    }

    // ── Transformer blocks ────────────────────────────────────────────────────
    for (auto& blk : blocks)
        x = blk.forward(x);

    // ── Final LayerNorm ───────────────────────────────────────────────────────
    x = ln_f.forward(x);

    // ── Output projection (weight-tied to tok_emb) ────────────────────────────
    // logits[t, v] = Σ_d x[t, d] * tok_emb.weight[v, d]
    //              = x @ tok_emb.weight^T,   tok_emb.weight [V, E]
    // Implemented as: logits = x @ W_T  where W_T = tok_emb.weight^T [E, V]
    const int rows = B * S;
    auto logits = batched ? make_shared<Tensor>(Shape{B, S, V})
                          : make_shared<Tensor>(Shape{S, V});

    auto tw = tok_emb.weight;

    // logits = x @ tok_emb.weight^T, computed with the transpose as a flag.
    // This used to materialise W^T into an E*V buffer every forward pass --
    // 24.6 MB of copying on a 16000x384 table, measured at 29.5 ms, with a
    // second transpose of the same size in the backward. Neither is needed:
    // the gemm reads the weight transposed while striding over its own memory.
    matmul_forward_bt(rows, V, E, x->data(), tw->data(),
                      logits->data());

    // Register backward for the weight-tied projection
    {
        auto node = make_node(logits, {x, tw});
        node->name = "GPT::forward";
        autograd::attach_reference(*node, [](const std::vector<TensorPtr>& in) -> TensorPtr {
            // the weight-tied output projection
            return matmul(in[0], transpose(in[1]));
        });
        node->backward_fn = [x, tw, rows, E, V](const TensorPtr& logits) {
            const float* gl = logits->grad();

            // logits = x @ W^T  =>  grad_x += grad_logits @ W
            if (x->requires_grad())
                matmul_accumulate(rows, E, V, gl, tw->data(), x->grad());

            // and grad_W += grad_logits^T @ x, straight into tw->grad with no
            // intermediate transpose
            if (tw->requires_grad())
                matmul_backward_b(rows, V, E, x->data(), gl, tw->grad());
        };
    }

    return logits;
}

vector<TensorPtr> GPT::parameters() {
    vector<TensorPtr> params;
    params.push_back(tok_emb.weight);
    if (!rope_) params.push_back(pos_emb.weight);
    for (auto& blk : blocks)
        for (auto& p : blk.parameters())
            params.push_back(p);
    for (auto& p : ln_f.parameters())
        params.push_back(p);
    // lm_head weight is tok_emb.weight — already listed above (weight tying)
    return params;
}

// ── KV-cache inference ────────────────────────────────────────────────────────
//
// Processes one token at a time without autograd.  Each call:
//   1. Embeds token + position (or just token when using RoPE)
//   2. For each block: applies norm → computes new Q/K/V → appends K,V to cache
//      → attends new Q against full K_cache → applies W_o → residual → FFN
//   3. Final norm → weight-tied output projection
//   4. Returns [vocab_size] logits; cache.past_len is incremented.
//
// KV cache memory per layer: 2 × embed_dim × past_len × 4 bytes.
TensorPtr GPT::forward_cached(int token_id, KVCache& cache) {
    int E = embed_dim_;
    int V_sz = vocab_size_;
    int H = num_heads_;
    int D = embed_dim_ / H;
    int pos = cache.past_len;

    if (pos >= max_seq_len_)
        throw runtime_error("GPT::forward_cached: KV cache full (max_seq_len="
                            + to_string(max_seq_len_) + ")");
    if (token_id < 0 || token_id >= V_sz)
        throw runtime_error("GPT::forward_cached: token id " + to_string(token_id)
                            + " out of range");

    // ── Embedding ─────────────────────────────────────────────────────────────
    vector<float> x(E);
    const float* tw = tok_emb.weight->data();
    for (int d = 0; d < E; d++) x[d] = tw[token_id * E + d];

    if (!rope_) {
        const float* pw = pos_emb.weight->data();
        for (int d = 0; d < E; d++) x[d] += pw[pos * E + d];
    }

    // ── Transformer blocks ────────────────────────────────────────────────────
    vector<float> x_norm(E), Q(E), K_new(E), V_new(E), concat(E), attn_proj(E);

    for (int l = 0; l < num_layers_; l++) {
        auto& blk   = blocks[l];
        auto& Kcache = cache.K[l];
        auto& Vcache = cache.V[l];

        const float* Wq = blk.attn.W_q->data();
        const float* Wk = blk.attn.W_k->data();
        const float* Wv = blk.attn.W_v->data();
        const float* Wo = blk.attn.W_o->data();

        // Pre-norm 1
        ln_arr(x.data(), x_norm.data(),
               blk.norm1.gamma->data(), blk.norm1.beta->data(),
               E, blk.norm1.eps);

        // Q, K, V projections for this single token  (W is [E, E] = [in, out])
        linear_arr(x_norm.data(), Q.data(),     Wq, nullptr, E, E);
        linear_arr(x_norm.data(), K_new.data(), Wk, nullptr, E, E);
        linear_arr(x_norm.data(), V_new.data(), Wv, nullptr, E, E);

        // Apply RoPE per head to Q and K_new at position `pos`
        if (rope_) {
            for (int h = 0; h < H; h++) {
                rope_rotate(Q.data()     + h*D, D, pos);
                rope_rotate(K_new.data() + h*D, D, pos);
            }
        }

        // Append new K and V to the cache
        Kcache.insert(Kcache.end(), K_new.begin(), K_new.end());
        Vcache.insert(Vcache.end(), V_new.begin(), V_new.end());
        int cache_len = pos + 1; // total tokens in cache after appending

        // Per-head attention: Q [D] × K_cache [cache_len, D] → O_h [D]
        float attn_scale = 1.0f / sqrtf((float)D);
        fill(concat.begin(), concat.end(), 0.0f);

        for (int h = 0; h < H; h++) {
            // scores[t] = (Q_h · K_cache_h[t]) * attn_scale
            vector<float> scores(cache_len, 0.0f);
            for (int t = 0; t < cache_len; t++) {
                float dot = 0.0f;
                for (int d = 0; d < D; d++)
                    dot += Q[h*D + d] * Kcache[t*E + h*D + d];
                scores[t] = dot * attn_scale;
            }

            // Softmax
            float max_v = *max_element(scores.begin(), scores.end());
            float sum = 0.0f;
            for (float& sc : scores) { sc = expf(sc - max_v); sum += sc; }
            for (float& sc : scores) sc /= sum;

            // O_h [D] = Σ_t scores[t] * V_cache_h[t]
            for (int t = 0; t < cache_len; t++)
                for (int d = 0; d < D; d++)
                    concat[h*D + d] += scores[t] * Vcache[t*E + h*D + d];
        }

        // Output projection: attn_proj = concat @ W_o  (W_o is [E, E] = [in, out])
        linear_arr(concat.data(), attn_proj.data(), Wo, nullptr, E, E);

        // Residual: x = x + attn_proj
        for (int d = 0; d < E; d++) x[d] += attn_proj[d];

        // Pre-norm 2
        ln_arr(x.data(), x_norm.data(),
               blk.norm2.gamma->data(), blk.norm2.beta->data(),
               E, blk.norm2.eps);

        // FFN: ff1 [E → ff_dim], gelu, ff2 [ff_dim → E], residual
        int ff_dim = blk.ff1.weights->shape()[1]; // ff1.weights is [E, ff_dim]
        vector<float> ff1_out(ff_dim), ff1_act(ff_dim), ff2_out(E);

        linear_arr(x_norm.data(), ff1_out.data(),
                   blk.ff1.weights->data(), blk.ff1.bias->data(), E, ff_dim);
        gelu_arr(ff1_out.data(), ff1_act.data(), ff_dim);
        linear_arr(ff1_act.data(), ff2_out.data(),
                   blk.ff2.weights->data(), blk.ff2.bias->data(), ff_dim, E);

        for (int d = 0; d < E; d++) x[d] += ff2_out[d];
    }

    // ── Final LayerNorm ───────────────────────────────────────────────────────
    ln_arr(x.data(), x.data(),
           ln_f.gamma->data(), ln_f.beta->data(), E, ln_f.eps);

    // ── Weight-tied output projection: logits[v] = Σ_d x[d] * tok_emb.weight[v, d] ─
    auto logits = make_shared<Tensor>(Shape{V_sz});
    const float* tw2 = tok_emb.weight->data();
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < V_sz; v++) {
        float dot = 0.0f;
        for (int d = 0; d < E; d++) dot += x[d] * tw2[v*E + d];
        logits->data()[v] = dot;
    }

    cache.past_len++;
    return logits;
}
