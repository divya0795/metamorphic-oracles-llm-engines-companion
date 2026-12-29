// Greedy runner over the libllama C API of late-2024 llama.cpp trees (historical replays
// B1/B5, which are kernel bugs, so the server is not involved). Reads one prompt per input
// line as space-separated token ids; writes one JSON line per prompt with, per generated
// position, the chosen token, its log-probability and the top-K (id, log-probability).
// End-of-generation tokens are never chosen (as llama-server's ignore_eos does) but are
// reported in the top-K. Usage: mr_greedy MODEL.gguf NGL FA(0|1) N_PREDICT [THREADS] < prompts.txt
// NaN log-probabilities are printed as the JSON token NaN (Python json accepts it).
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void fmt(char *buf, size_t n, int comma, double v) {
    if (std::isnan(v)) snprintf(buf, n, comma ? ",NaN" : "NaN");
    else snprintf(buf, n, comma ? ",%.6f" : "%.6f", v);
}

static void quiet(enum ggml_log_level, const char *, void *) {}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model ngl fa n_predict\n", argv[0]); return 1; }
    const int ngl = atoi(argv[2]), fa = atoi(argv[3]), n_predict = atoi(argv[4]), K = 5;
    const int nth = argc > 5 ? atoi(argv[5]) : 4;
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model *model = llama_load_model_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const int n_vocab = llama_n_vocab(model);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::vector<llama_token> toks;
        std::istringstream ss(line);
        int t;
        while (ss >> t) toks.push_back(t);
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 512; cp.flash_attn = fa != 0;
        cp.n_threads = nth; cp.n_threads_batch = nth;
        llama_context *ctx = llama_new_context_with_model(model, cp);
        std::vector<llama_token> cur = toks;
        printf("{\"tokens\":[");
        std::string ids, lps, ch;
        for (int step = 0; step < n_predict; ++step) {
            llama_batch b = llama_batch_get_one(cur.data(), (int32_t)cur.size());
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 2; }
            const float *lg = llama_get_logits_ith(ctx, -1);
            double mx = -INFINITY;
            for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, (double)lg[i]);
            double s = 0; for (int i = 0; i < n_vocab; ++i) s += std::exp((double)lg[i] - mx);
            const double lse = mx + std::log(s);
            std::vector<int> idx(n_vocab);
            for (int i = 0; i < n_vocab; ++i) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                              [&](int a, int c) { return lg[a] > lg[c]; });
            int best = -1;
            for (int j = 0; j < 64; ++j) if (!llama_token_is_eog(model, idx[j])) { best = idx[j]; break; }
            printf(step ? ",%d" : "%d", best);
            char buf[64];
            ids += step ? ",[" : "["; lps += step ? ",[" : "[";
            for (int j = 0; j < K; ++j) {
                snprintf(buf, sizeof buf, j ? ",%d" : "%d", idx[j]); ids += buf;
                fmt(buf, sizeof buf, j, lg[idx[j]] - lse); lps += buf;
            }
            ids += "]"; lps += "]";
            fmt(buf, sizeof buf, step, best >= 0 ? lg[best] - lse : NAN); ch += buf;
            cur.assign(1, best);
        }
        printf("],\"top_ids\":[%s],\"top_lp\":[%s],\"chosen_lp\":[%s]}\n", ids.c_str(), lps.c_str(), ch.c_str());
        fflush(stdout);
        llama_free(ctx);
    }
    llama_free_model(model);
    return 0;
}
