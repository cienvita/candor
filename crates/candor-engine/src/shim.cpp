// Thin C interface over llama.cpp (MIT) for candor-engine. Everything that
// depends on llama.cpp struct layouts lives here, so the Rust side only sees
// opaque pointers and plain buffers. Checked against llama.cpp fc504f91d.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct cd_model {
    llama_model * model;
    const llama_vocab * vocab;
};

struct cd_ctx {
    llama_context * ctx;
    cd_model * m;
    int n_layer, n_embd, n_ctx;
    float * capture;   // n_layer * n_embd, or null when not capturing
    int seen;          // distinct layers captured in the last decode
    std::vector<unsigned char> got;   // per layer: captured in the last decode
    int bad;           // tensors with an unexpected type or shape
    llama_batch batch;
};

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// Evaluation callback (DESIGN.md section 4): llama.cpp names each layer's
// residual output "l_out-<layer>". The last layer holds only the tokens marked
// as outputs, so the last row is always the prompt's last token.
static bool on_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    cd_ctx * x = (cd_ctx *) user_data;
    const bool ours = x->capture && strncmp(t->name, "l_out-", 6) == 0;
    if (ask) return ours;
    if (!ours) return true;
    char * end = nullptr;
    const long il = strtol(t->name + 6, &end, 10);
    // Expect [n_embd, n_rows] contiguous f32 with at least one row.
    if (end == t->name + 6 || *end != 0 || il < 0 || il >= x->n_layer ||
        t->type != GGML_TYPE_F32 || ggml_n_dims(t) > 2 || t->ne[0] != x->n_embd || t->ne[1] < 1 ||
        t->nb[0] != sizeof(float)) {
        x->bad++;
        return true;
    }
    ggml_backend_tensor_get(t, x->capture + (size_t) il * x->n_embd,
                            (size_t) (t->ne[1] - 1) * t->nb[1], (size_t) x->n_embd * sizeof(float));
    if (!x->got[il]) {
        x->got[il] = 1;
        x->seen++;
    }
    return true;
}

extern "C" {

cd_model * cd_load(const char * path, int n_gpu_layers, int verbose) {
    if (!verbose) llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params p = llama_model_default_params();
    p.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(path, p);
    if (!model) return nullptr;
    return new cd_model{model, llama_model_get_vocab(model)};
}

void cd_model_free(cd_model * m) { llama_model_free(m->model); delete m; }
int cd_n_layer(const cd_model * m) { return llama_model_n_layer(m->model); }
int cd_n_embd(const cd_model * m) { return llama_model_n_embd(m->model); }
int cd_n_vocab(const cd_model * m) { return llama_vocab_n_tokens(m->vocab); }

int cd_meta(const cd_model * m, const char * key, char * buf, int len) {
    return llama_model_meta_val_str(m->model, key, buf, (size_t) len);
}

// Returns the token count, or the negated count needed when `max` is too small.
int cd_tokenize(const cd_model * m, const char * text, int text_len, int * out, int max, int special) {
    return llama_tokenize(m->vocab, text, text_len, out, max, special != 0, special != 0);
}

int cd_piece(const cd_model * m, int token, char * buf, int len) {
    return llama_token_to_piece(m->vocab, token, buf, len, 0, false);
}

int cd_is_eog(const cd_model * m, int token) { return llama_vocab_is_eog(m->vocab, token); }

cd_ctx * cd_ctx_new(cd_model * m, int n_ctx) {
    cd_ctx * x = new cd_ctx{};
    x->m = m;
    x->n_layer = cd_n_layer(m);
    x->n_embd = cd_n_embd(m);
    x->n_ctx = n_ctx;
    x->got.assign(x->n_layer, 0);
    llama_context_params p = llama_context_default_params();
    p.n_ctx = n_ctx;
    p.n_batch = n_ctx;
    p.n_ubatch = n_ctx;   // one physical batch per prompt, so each layer is seen once
    p.cb_eval = on_eval;
    p.cb_eval_user_data = x;
    x->ctx = llama_init_from_model(m->model, p);
    if (!x->ctx) { delete x; return nullptr; }
    x->batch = llama_batch_init(n_ctx, 0, 1);
    return x;
}

void cd_ctx_free(cd_ctx * x) { llama_batch_free(x->batch); llama_free(x->ctx); delete x; }

static int decode(cd_ctx * x, const int * tokens, int n, int pos0) {
    for (int i = 0; i < n; i++) {
        x->batch.token[i] = tokens[i];
        x->batch.pos[i] = pos0 + i;
        x->batch.n_seq_id[i] = 1;
        x->batch.seq_id[i][0] = 0;
        x->batch.logits[i] = i == n - 1;   // only the last token is an output
    }
    x->batch.n_tokens = n;
    return llama_decode(x->ctx, x->batch);
}

// One forward pass over a fresh context. Writes the last token's logits
// (n_vocab) to `logits` and, if `capture` is not null, its residual at every
// layer (n_layer * n_embd). Returns 0, or a negative code: -1 prompt too long,
// -2 decode failed, -3 capture incomplete, -4 logits not finite.
int cd_eval(cd_ctx * x, const int * tokens, int n, float * capture, float * logits) {
    if (n < 1 || n > x->n_ctx) return -1;
    llama_memory_clear(llama_get_memory(x->ctx), true);
    x->capture = capture;
    x->seen = 0;
    x->bad = 0;
    std::fill(x->got.begin(), x->got.end(), 0);
    const int rc = decode(x, tokens, n, 0);
    x->capture = nullptr;
    if (rc != 0) return -2;
    if (capture && (x->seen != x->n_layer || x->bad)) return -3;
    const float * l = llama_get_logits_ith(x->ctx, -1);
    const int n_vocab = cd_n_vocab(x->m);
    for (int i = 0; i < n_vocab; i++) if (!std::isfinite(l[i])) return -4;
    if (logits) memcpy(logits, l, sizeof(float) * n_vocab);
    return 0;
}

// Greedy continuation of the context left by cd_eval over `n_prompt` tokens.
// Returns the number of new tokens written to `out`, or a negative code:
// -2 decode failed, -4 logits not finite.
int cd_generate(cd_ctx * x, int n_prompt, int * out, int max_new) {
    const int n_vocab = cd_n_vocab(x->m);
    int n = 0;
    while (n < max_new && n_prompt + n < x->n_ctx) {
        const float * l = llama_get_logits_ith(x->ctx, -1);
        int best = 0;
        for (int i = 1; i < n_vocab; i++) if (l[i] > l[best]) best = i;
        if (!std::isfinite(l[best])) return -4;   // also catches all-NaN logits
        if (llama_vocab_is_eog(x->m->vocab, best)) break;
        out[n] = best;
        if (decode(x, &out[n], 1, n_prompt + n) != 0) return -2;
        n++;
    }
    return n;
}

llama_adapter_lora * cd_adapter_load(cd_model * m, const char * path) {
    return llama_adapter_lora_init(m->model, path);
}

// Applies one adapter at `scale`, or none when `adapter` is null.
int cd_set_adapter(cd_ctx * x, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(x->ctx, adapter ? &adapter : nullptr, adapter ? 1 : 0, &scale);
}

// ---- GGUF weights -----------------------------------------------------------

struct cd_gguf {
    gguf_context * g;
    ggml_context * data;
};

// Opens a GGUF and loads its tensor data into host memory.
cd_gguf * cd_gguf_open(const char * path) {
    cd_gguf * h = new cd_gguf{};
    gguf_init_params p = { /*.no_alloc =*/ false, /*.ctx =*/ &h->data };
    h->g = gguf_init_from_file(path, p);
    if (!h->g) { delete h; return nullptr; }
    return h;
}

void cd_gguf_free(cd_gguf * h) { gguf_free(h->g); ggml_free(h->data); delete h; }

// Shape of a 2D weight: dims[0] = d_out (rows), dims[1] = d_in. ggml stores the
// dimensions the other way round: ne[0] = d_in. Returns 0, or -1 if absent.
int cd_gguf_dims(const cd_gguf * h, const char * name, long long * dims) {
    const ggml_tensor * t = ggml_get_tensor(h->data, name);
    if (!t || ggml_n_dims(t) != 2) return -1;
    dims[0] = t->ne[1];
    dims[1] = t->ne[0];
    return 0;
}

// Dequantizes a tensor to f32, d_out rows of d_in. `out` holds d_out * d_in.
int cd_gguf_read(const cd_gguf * h, const char * name, float * out) {
    const ggml_tensor * t = ggml_get_tensor(h->data, name);
    if (!t) return -1;
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out, t->data, (size_t) n * sizeof(float));
        return 0;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) return -2;
    tr->to_float(t->data, out, n);
    return 0;
}

// ---- LoRA adapter writer ----------------------------------------------------
// Layout required by llama.cpp's adapter loader (src/llama-adapter.cpp):
// "<tensor>.lora_a" with ne = [d_in, rank] and "<tensor>.lora_b" with
// ne = [rank, d_out]; general.type = "adapter", adapter.type = "lora", and the
// base model's general.architecture. adapter.lora.alpha = 0 makes llama.cpp
// use the runtime scale as given.

struct cd_lora {
    gguf_context * g;
    ggml_context * data;
};

cd_lora * cd_lora_new(const char * arch, size_t data_bytes, int n_tensors) {
    cd_lora * w = new cd_lora{};
    ggml_init_params ip = { data_bytes + (size_t) n_tensors * 2 * (ggml_tensor_overhead() + 64) + 1024, nullptr, false };
    w->data = ggml_init(ip);
    w->g = gguf_init_empty();
    gguf_set_val_str(w->g, "general.type", "adapter");
    gguf_set_val_str(w->g, "general.architecture", arch);
    gguf_set_val_str(w->g, "adapter.type", "lora");
    gguf_set_val_f32(w->g, "adapter.lora.alpha", 0.0f);
    return w;
}

// Adds a rank-1 pair: a has d_in values, b has d_out values.
int cd_lora_add(cd_lora * w, const char * tensor, const float * a, long long d_in, const float * b, long long d_out) {
    ggml_tensor * ta = ggml_new_tensor_2d(w->data, GGML_TYPE_F32, d_in, 1);
    ggml_tensor * tb = ggml_new_tensor_2d(w->data, GGML_TYPE_F32, 1, d_out);
    if (!ta || !tb) return -1;
    memcpy(ta->data, a, (size_t) d_in * sizeof(float));
    memcpy(tb->data, b, (size_t) d_out * sizeof(float));
    ggml_set_name(ta, (std::string(tensor) + ".lora_a").c_str());
    ggml_set_name(tb, (std::string(tensor) + ".lora_b").c_str());
    gguf_add_tensor(w->g, ta);
    gguf_add_tensor(w->g, tb);
    return 0;
}

int cd_lora_write(cd_lora * w, const char * path) {
    const bool ok = gguf_write_to_file(w->g, path, false);
    gguf_free(w->g);
    ggml_free(w->data);
    delete w;
    return ok ? 0 : -1;
}

} // extern "C"
