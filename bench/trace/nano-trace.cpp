// Runs llama.cpp on real prompts and reports speed, memory and SSD reads of this process only.
// With --trace it also records the experts the router picks, as input for bench/sim_cache.py.
//
// Trace lines: "<prompt> <P|D> <token position> <layer> <expert>:<weight> ..." (P = prefill, D = decode).
// Tracing makes the scheduler stop at every router, so never take speed numbers from a traced run.

#include "ggml-backend.h"
#include "llama.h"

#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string model;
    std::string trace;
    std::vector<std::string> prompts;
    int n_gen = 128;
    size_t cache_mib = 0;
    float cpu_share = 0.0f;
    bool verbose = false;
};

struct Tracer {
    FILE * out = nullptr;
    std::string prompt;
    char phase = 'P';
    int position = 0; // position of the first token of the current ubatch
    int layer = -1;
    std::vector<int32_t> ids; // experts of the current layer, n_used per token
    int64_t n_used = 0;
};

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

rusage_info_v4 process_usage() {
    rusage_info_v4 info{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&info)) != 0) {
        throw std::runtime_error("proc_pid_rusage failed");
    }
    return info;
}

// Layer of a tensor called exactly "<name>-<layer>", or -1 for any other tensor.
// ggml derives names such as "ffn_moe_weights-3 (reshaped)": those must not match.
int layer_of(const ggml_tensor * t, const char * name) {
    const size_t n = std::strlen(name);
    if (std::strncmp(t->name, name, n) != 0 || t->name[n] != '-') {
        return -1;
    }
    char * end = nullptr;
    const long layer = std::strtol(t->name + n + 1, &end, 10);
    return end != t->name + n + 1 && *end == '\0' ? (int) layer : -1;
}

std::vector<uint8_t> read_tensor(const ggml_tensor * t) {
    std::vector<uint8_t> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    return data;
}

bool on_tensor(ggml_tensor * t, bool ask, void * user_data) {
    auto & tracer = *static_cast<Tracer *>(user_data);
    const int topk = layer_of(t, "ffn_moe_topk");
    const int weights = layer_of(t, "ffn_moe_weights");
    if (ask) {
        return topk >= 0 || weights >= 0;
    }
    if (topk >= 0) {
        // a view of the full argsort: rows are not contiguous
        const auto data = read_tensor(t);
        tracer.layer = topk;
        tracer.n_used = t->ne[0];
        tracer.ids.resize(t->ne[0]*t->ne[1]);
        for (int64_t i = 0; i < t->ne[1]; ++i) {
            std::memcpy(&tracer.ids[i*t->ne[0]], data.data() + i*t->nb[1], t->ne[0]*sizeof(int32_t));
        }
    } else if (weights >= 0) {
        if (weights != tracer.layer || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                ggml_nelements(t) != (int64_t) tracer.ids.size()) {
            std::fprintf(stderr, "unexpected router tensor %s\n", t->name);
            std::exit(1);
        }
        const auto data = read_tensor(t);
        const auto * w = reinterpret_cast<const float *>(data.data());
        for (size_t i = 0; i < tracer.ids.size(); ++i) {
            if (i % tracer.n_used == 0) {
                std::fprintf(tracer.out, "%s%s %c %d %d", i ? "\n" : "", tracer.prompt.c_str(), tracer.phase,
                        tracer.position + int(i/tracer.n_used), weights);
            }
            std::fprintf(tracer.out, " %d:%.5g", tracer.ids[i], w[i]);
        }
        std::fputc('\n', tracer.out);
    }
    return true;
}

Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-v") {
            o.verbose = true;
            continue;
        }
        if (i + 1 >= argc) {
            throw std::runtime_error("missing value or unknown option: " + arg);
        }
        const std::string value = argv[++i];
        if      (arg == "-m")          o.model = value;
        else if (arg == "-f")          o.prompts.push_back(value);
        else if (arg == "-n")          o.n_gen = std::stoi(value);
        else if (arg == "--trace")     o.trace = value;
        else if (arg == "--cache-mib") o.cache_mib = std::stoull(value);
        else if (arg == "--cpu-share") o.cpu_share = std::stof(value);
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (o.model.empty() || o.prompts.empty() || o.n_gen < 1) {
        throw std::runtime_error("usage: nano-trace -m model.gguf -f prompt.txt [-f ...] [-n 128] "
                                 "[--cache-mib N] [--cpu-share F] [--trace out.txt] [-v]");
    }
    return o;
}

std::string read_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    std::string text{std::istreambuf_iterator<char>(in), {}};
    while (!text.empty() && text.back() == '\n') {
        text.pop_back();
    }
    return text;
}

std::string base_name(const std::string & path) {
    const std::string name = path.substr(path.find_last_of('/') + 1);
    return name.substr(0, name.find('.'));
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 8);
    const int n = llama_tokenize(vocab, text.data(), (int) text.size(), tokens.data(), (int) tokens.size(), true, true);
    if (n <= 0) {
        throw std::runtime_error("tokenization failed");
    }
    tokens.resize(n);
    return tokens;
}

void decode(llama_context * ctx, llama_batch_ext * batch, const std::vector<llama_token> & tokens, llama_pos pos) {
    llama_batch_ext_clear(batch);
    int32_t last = -1;
    for (const llama_token token : tokens) {
        last = llama_batch_ext_add_token(batch, 0, token);
        if (last < 0) {
            throw std::runtime_error("cannot add a token to the batch");
        }
        llama_batch_ext_set_pos(batch, last, &pos);
        ++pos;
    }
    llama_batch_ext_set_output_logits(batch, last, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("llama_process failed");
    }
    llama_synchronize(ctx);
}

void run(const Options & o) {
    if (!o.verbose) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                std::fputs(text, stderr);
            }
        }, nullptr);
    }
    llama_backend_init();

    const llama_model_tensor_buft_override overrides[] = {
        { "\\.ffn_(up|down)_exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.tensor_buft_overrides = overrides;
    // repacking copies the 48 GB of experts to anonymous memory and swaps the machine to death
    mparams.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mparams);
    if (!model) {
        throw std::runtime_error("cannot load " + o.model);
    }

    Tracer tracer;
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 2048; // up to 2048 positions the sparse-attention indexer is not used
    cparams.n_batch = 2048;
    cparams.n_ubatch = 512;
    cparams.n_threads = cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.moe_cache_size = o.cache_mib << 20;
    cparams.moe_cache_cpu_share = o.cpu_share;
    if (!o.trace.empty()) {
        tracer.out = std::fopen(o.trace.c_str(), "w");
        if (!tracer.out) {
            throw std::runtime_error("cannot write " + o.trace);
        }
        cparams.cb_eval = on_tensor;
        cparams.cb_eval_user_data = &tracer;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        throw std::runtime_error("cannot create the context");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    std::printf("| prompt | prompt tok | prefill tok/s | decoded tok | decode tok/s | prefill read GB | decode read MB/tok | footprint GB |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for (const std::string & path : o.prompts) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler, llama_sampler_init_min_p(0.005f, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(1.0f));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(1));

        // the model's chat template for a single user turn
        const auto tokens = tokenize(vocab, "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]" +
                read_file(path) + "[/INST]");
        if (tokens.size() + o.n_gen > llama_n_ctx(ctx) || tokens.size() > cparams.n_ubatch*4) {
            throw std::runtime_error("prompt too long: " + path);
        }
        tracer.prompt = base_name(path);
        tracer.phase = 'P';
        tracer.position = 0;

        const auto usage0 = process_usage();
        const double t0 = now();
        // one ubatch per call, so that the tracer knows the position of every token
        for (size_t i = 0; i < tokens.size(); i += cparams.n_ubatch) {
            tracer.position = (int) i;
            const size_t end = std::min(tokens.size(), i + cparams.n_ubatch);
            decode(ctx, batch, {tokens.begin() + i, tokens.begin() + end}, tracer.position);
        }
        const double t1 = now();
        const auto usage1 = process_usage();

        tracer.phase = 'D';
        std::string text;
        int n = 0;
        for (; n < o.n_gen; ++n) {
            const llama_token token = llama_sampler_sample(sampler, ctx, -1);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            char piece[256];
            const int len = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
            text.append(piece, len > 0 ? len : 0);
            tracer.position = (int) tokens.size() + n;
            decode(ctx, batch, {token}, tracer.position);
        }
        const double t2 = now();
        const auto usage2 = process_usage();

        std::printf("| %s | %zu | %.2f | %d | %.2f | %.1f | %.0f | %.1f |\n", tracer.prompt.c_str(), tokens.size(),
                tokens.size()/(t1 - t0), n, n/(t2 - t1),
                (usage1.ri_diskio_bytesread - usage0.ri_diskio_bytesread)/1e9,
                n ? (usage2.ri_diskio_bytesread - usage1.ri_diskio_bytesread)/1e6/n : 0.0,
                usage2.ri_lifetime_max_phys_footprint/1e9);
        std::fflush(stdout);
        std::fprintf(stderr, "--- %s\n%s\n", tracer.prompt.c_str(), text.c_str());
        llama_sampler_free(sampler);
    }

    if (tracer.out && std::fclose(tracer.out) != 0) {
        throw std::runtime_error("cannot write " + o.trace);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

} // namespace

int main(int argc, char ** argv) {
    try {
        run(parse(argc, argv));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "nano-trace: %s\n", e.what());
        // skip static destructors: Metal asserts when the context is still alive
        std::_Exit(1);
    }
}
