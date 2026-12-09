#include "llama.h"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf tokens.txt out.bin\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 2;
    }

    auto cparams = llama_context_default_params();
    cparams.embeddings = true;
    cparams.n_ctx      = 512;
    cparams.n_batch    = 512;
    cparams.n_ubatch   = 512;

    auto * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to init context\n");
        return 3;
    }

    std::vector<llama_token> tokens;
    {
        FILE * f = fopen(argv[2], "r");
        if (!f) {
            fprintf(stderr, "failed to open tokens\n");
            return 4;
        }
        long v;
        while (fscanf(f, "%ld", &v) == 1) {
            tokens.push_back((llama_token) v);
        }
        fclose(f);
    }
    fprintf(stderr, "tokens: %zu\n", tokens.size());

    auto * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        llama_pos pos = (llama_pos) i;
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            fprintf(stderr, "failed to add token\n");
            return 5;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_embd(batch, idx, true);
        llama_batch_ext_set_output_logits(batch, idx, true);
    }

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "decode failed\n");
        return 6;
    }

    const float * emb = llama_get_embeddings(ctx);
    if (!emb) {
        fprintf(stderr, "no embeddings\n");
        return 7;
    }

    const bool dump_logits = argc > 4 && strcmp(argv[4], "log") == 0;
    const float * logits = nullptr;
    if (dump_logits) {
        logits = llama_get_logits(ctx);
        if (!logits) {
            fprintf(stderr, "no logits\n");
            return 7;
        }
    }

    if (dump_logits) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const size_t n_vocab = llama_vocab_n_tokens(vocab);
        FILE * out = fopen(argv[3], "wb");
        if (!out) {
            fprintf(stderr, "failed to open output\n");
            return 8;
        }
        fwrite(logits, sizeof(float), tokens.size() * n_vocab, out);
        fclose(out);
        printf("wrote %zu x %zu logits\n", tokens.size(), n_vocab);
    } else {
    const size_t n_embd = llama_model_n_embd(model);
    FILE * out = fopen(argv[3], "wb");
    if (!out) {
        fprintf(stderr, "failed to open output\n");
        return 8;
    }
    fwrite(emb, sizeof(float), tokens.size() * n_embd, out);
    fclose(out);
    printf("wrote %zu x %zu floats\n", tokens.size(), n_embd);
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
