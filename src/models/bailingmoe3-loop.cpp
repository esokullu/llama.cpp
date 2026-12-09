#include <cmath>
#include <cstdlib>
#include "models.h"
#include "llama-ext.h"

int llama_model_bailingmoe3_loop::layer_phys(int il) const {
    return il < n_phys ? il : (int) core_start + (il - n_phys) % (int) (core_end - core_start);
}

void llama_model_bailingmoe3_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_bailingmoe3::load_arch_hparams(ml);
    {
        const LLM_TN tn(LLM_ARCH_BAILINGMOE3_LOOP);
        if (ml.get_weight(tn(LLM_TENSOR_DECISION_QUERY, "weight").str().c_str()) != nullptr) {
            hparams.n_embd_out_impl = 1;
        }
    }

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);

    n_phys = (int) hparams.n_layer();
    if (n_passes < 1u || !gate_rank || core_start >= core_end || core_end > (uint32_t) n_phys || hparams.n_layer_nextn) {
        throw std::runtime_error(format("bailingmoe3_loop: invalid loop core [%u, %u) with %u passes or gate rank %u for %d layers",
                core_start, core_end, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = (size_t) n_phys + (size_t) (n_passes - 1) * (core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("bailingmoe3_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = (uint32_t) n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]         = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]      = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]           = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]       = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il]  = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]        = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]       = hparams.is_recr_impl[p];
        hparams.swiglu_clamp_exp[il]   = hparams.swiglu_clamp_exp[p];
        hparams.swiglu_clamp_shexp[il] = hparams.swiglu_clamp_shexp[p];
    }
}

void llama_model_bailingmoe3_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_bailingmoe3::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_ATTN_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_ATTN_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_ATTN_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    {
        const auto * w_q = ml.get_weight(tn(LLM_TENSOR_DECISION_QUERY, "weight").str().c_str());
        if (w_q != nullptr) {
            const int64_t n_embd_h = w_q->tensor->ne[1];
            decision_query   = create_tensor(tn(LLM_TENSOR_DECISION_QUERY, "weight"), {hparams.n_embd, n_embd_h}, 0);
            decision_query_b = create_tensor(tn(LLM_TENSOR_DECISION_QUERY, "bias"),   {n_embd_h}, 0);
            decision_key     = create_tensor(tn(LLM_TENSOR_DECISION_KEY,   "weight"), {hparams.n_embd, n_embd_h}, 0);
            decision_key_b   = create_tensor(tn(LLM_TENSOR_DECISION_KEY,   "bias"),   {n_embd_h}, 0);
        }
    }

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_bailingmoe3_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and recurrent state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}


struct lingdt_rows {
    std::vector<int32_t> options;
    int32_t query = 0;
    bool valid = false;
};

static lingdt_rows lingdt_get_rows(const llama_ubatch & ubatch) {
    lingdt_rows res;
    const int32_t n_tokens = ubatch.n_tokens;
    bool ok = ubatch.decision_order != nullptr && ubatch.n_seqs_unq == 1;
    std::vector<int32_t> rows(n_tokens, -1);
    for (int32_t i = 0, n = 0; i < n_tokens; i++) {
        if (ubatch.output[i]) {
            rows[i] = n++;
        }
    }
    int32_t n_questions = 0;
    for (int32_t i = 0; ok && i < n_tokens;) {
        const int32_t order = ubatch.decision_order[i];
        int32_t end = i + 1;
        while (end < n_tokens && ubatch.decision_order[end] == order) {
            end++;
        }
        switch (order) {
            case LLAMA_DECISION_ORDER_NONE:
                break;
            case LLAMA_DECISION_ORDER_QUESTION_NOUL:
            case LLAMA_DECISION_ORDER_QUESTION_CHOICE:
            case LLAMA_DECISION_ORDER_QUESTION_SCORE:
                res.query = rows[end - 1];
                n_questions++;
                break;
            case LLAMA_DECISION_ORDER_OPTION:
                res.options.push_back(rows[end - 1]);
                break;
            default:
                ok = false;
        }
        ok = ok && (order == LLAMA_DECISION_ORDER_NONE || rows[end - 1] >= 0);
        i = end;
    }
    res.valid = ok && n_questions == 1 && !res.options.empty();
    if (!res.valid) {
        res.options.assign(1, 0);
        res.query = 0;
    }
    return res;
}

class input_lingdt_decision : public llm_graph_input_i {
public:
    input_lingdt_decision(const llama_ubatch & ubatch, uint32_t n_outputs)
        : n_options(ubatch.decision_order ? lingdt_get_rows(ubatch).options.size() : std::max<uint32_t>(n_outputs, 1)) {}

    void set_input(const llama_ubatch * ubatch) override {
        auto rows = lingdt_get_rows(*ubatch);
        GGML_ASSERT(rows.options.size() <= n_options);
        rows.options.resize(n_options, 0);
        const float status_data = rows.valid || ubatch->decision_order == nullptr ? 0.0f : NAN;
        ggml_backend_tensor_set(options, rows.options.data(), 0, ggml_nbytes(options));
        ggml_backend_tensor_set(query,   &rows.query,         0, ggml_nbytes(query));
        ggml_backend_tensor_set(status,  &status_data,        0, ggml_nbytes(status));
    }

    bool can_reuse(const llm_graph_params & params) override {
        const size_t want = params.ubatch.decision_order ? lingdt_get_rows(params.ubatch).options.size() : std::max<uint32_t>(params.n_outputs, 1);
        return want == n_options;
    }

    ggml_tensor * options = nullptr;
    ggml_tensor * query   = nullptr;
    ggml_tensor * status  = nullptr;
    const size_t n_options;
};

std::unique_ptr<llm_graph_context> llama_model_bailingmoe3_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_bailingmoe3_loop::graph::graph(const llm_graph_params & params) :
    llama_model_bailingmoe3::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_bailingmoe3_loop &>(model);
    const int start = (int) m.core_start;
    const int end   = (int) m.core_end;

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid_k();

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    GGML_ASSERT(ubatch.n_seqs > 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens * ubatch.n_seqs);

    const int64_t n_embd = hparams.n_embd;

    // Prelude layers 0..core_start-1
    for (int il = 0; il < start; ++il) {
        inpL = build_layer(il, il, inpL, inp_pos, inp, inp_out_ids, false);
    }

    // Every pass restarts from the prelude output
    ggml_tensor * h_prelude = inpL;
    std::vector<ggml_tensor *> prev_states;
    ggml_tensor * cur = h_prelude;
    const bool msg_dump = getenv("LINGLOOP_MSGDUMP") != nullptr;
    ggml_tensor * dbg_messages = nullptr;
    ggml_tensor * dbg_state    = nullptr;
    ggml_tensor * dbg_scores   = nullptr;

    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        cur = h_prelude;
        ggml_tensor * key_stack   = nullptr;
        ggml_tensor * raw_stack_t = nullptr;

        if (pass > 0) {
            GGML_ASSERT(!prev_states.empty());
            ggml_tensor * raw_stack = ggml_reshape_3d(ctx0, prev_states[0], n_embd, 1, n_tokens);
            for (size_t s = 1; s < prev_states.size(); ++s) {
                raw_stack = ggml_concat(ctx0, raw_stack, ggml_reshape_3d(ctx0, prev_states[s], n_embd, 1, n_tokens), 1);
            }
            key_stack   = ggml_rms_norm(ctx0, raw_stack, 1e-6f);
            raw_stack_t = ggml_cont(ctx0, ggml_transpose(ctx0, raw_stack));
        }

        std::vector<ggml_tensor *> cur_states;
        cur_states.reserve((size_t) (end - start));

        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (int) (pass - 1) * (end - start) + (ip - start);
            if (pass == 0) {
                cur = build_layer(il, ip, cur, inp_pos, inp, inp_out_ids, false);
                if (msg_dump && dbg_state == nullptr && getenv("LINGLOOP_STATEDUMP")) {
                    dbg_state = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
                }
            } else {
                const auto & loop = m.loop_layers[(size_t) (ip - start)];
                ggml_tensor * messages = mix(key_stack, raw_stack_t, loop.msg_query, msg_dump ? &dbg_scores : nullptr);
                if (msg_dump && dbg_messages == nullptr) {
                    dbg_messages = messages;
                }
                cur = build_layer(il, ip, cur, inp_pos, inp, inp_out_ids, false, messages, &loop);
            }
            cur_states.push_back(cur);
        }
        prev_states = std::move(cur_states);
    }

    inpL = cur;

    // Coda layers core_end..n_phys-1
    for (int il = end; il < m.n_phys; ++il) {
        inpL = build_layer(il, il, inpL, inp_pos, inp, inp_out_ids, il == m.n_phys - 1);
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (msg_dump && getenv("LINGLOOP_CTRL_INDEX") && dbg_control != nullptr) {
        res->t_embd = ggml_reshape_2d(ctx0, ggml_cont(ctx0, dbg_control), n_embd, n_tokens);
        cb(res->t_embd, "dbg_control", -1);
    } else if (msg_dump && dbg_scores != nullptr) {
        ggml_tensor * w0 = ggml_cont(ctx0, ggml_view_3d(ctx0, dbg_scores, dbg_scores->ne[0], 1, n_tokens, dbg_scores->nb[1], dbg_scores->nb[2], 0));
        ggml_tensor * w0_16 = ggml_reshape_2d(ctx0, w0, dbg_scores->ne[0], n_tokens);
        ggml_tensor * w0_emb = ggml_repeat(ctx0, w0_16, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens));
        res->t_embd = w0_emb;
        cb(res->t_embd, "dbg_scores", -1);
    } else if (msg_dump && dbg_state != nullptr) {
        res->t_embd = ggml_reshape_2d(ctx0, ggml_cont(ctx0, dbg_state), n_embd, n_tokens);
        cb(res->t_embd, "dbg_state", -1);
    } else if (msg_dump && dbg_messages != nullptr) {
        ggml_tensor * m0 = ggml_view_3d(ctx0, dbg_messages, 1, n_embd, n_tokens,
            dbg_messages->nb[1], dbg_messages->nb[2], 0);
        res->t_embd = ggml_reshape_2d(ctx0, ggml_cont(ctx0, m0), n_embd, n_tokens);
        cb(res->t_embd, "dbg_messages", -1);
    }

    if (m.decision_query != nullptr && m.decision_key != nullptr && ubatch.decision_order != nullptr) {
        auto inp_dec_ptr = std::make_unique<input_lingdt_decision>(ubatch, n_outputs);
        auto * inp_dec   = inp_dec_ptr.get();
        res->add_input(std::move(inp_dec_ptr));

        inp_dec->options = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp_dec->n_options);
        inp_dec->query   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        inp_dec->status  = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
        for (ggml_tensor * t : { inp_dec->options, inp_dec->query, inp_dec->status }) {
            ggml_set_input(t);
        }

        ggml_tensor * opts_h  = ggml_get_rows(ctx0, cur, inp_dec->options);
        ggml_tensor * query_h = ggml_get_rows(ctx0, cur, inp_dec->query);

        ggml_tensor * k = ggml_add(ctx0, build_lora_mm(m.decision_key,   opts_h),  m.decision_key_b);
        ggml_tensor * q = ggml_add(ctx0, build_lora_mm(m.decision_query, query_h), m.decision_query_b);
        ggml_tensor * scores = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, q));
        scores = ggml_scale(ctx0, scores, 1.0f / sqrtf((float) k->ne[0]));
        scores = ggml_pad(ctx0, scores, 0, n_outputs - scores->ne[1], 0, 0);
        scores = ggml_add(ctx0, scores, inp_dec->status);
        cb(scores, "result_decision", -1);
        res->t_embd = scores;
    }

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
