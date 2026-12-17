#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kRingMaxBs = 8;
constexpr int kRingMaxWidth = 8;
constexpr int kMaxTiers = 16;

struct alignas(64) DSparkMappedRingHeader {
    volatile int32_t gpu_done_step;
    volatile int32_t exit_reason;  // 0=running, 1=max_steps, 2=stopped, 3=page_limit
    int32_t max_steps;
    int32_t max_bs;
    int32_t width;
    int32_t pad[11];
};

struct alignas(64) DSparkMappedStepSlot {
    int64_t tokens[kRingMaxBs * kRingMaxWidth];  // 512 B
    int32_t eff_counts[kRingMaxBs];              // 32 B
    int32_t raw_counts[kRingMaxBs];              // 32 B
    int32_t verify_lens[kRingMaxBs];             // 32 B
    int32_t verify_rows;
    int32_t tier_idx;
    float min_margin;
    int32_t pad[5];                              // total = 640 B
};

struct DSparkMappedRing {
    DSparkMappedRingHeader header;
    DSparkMappedStepSlot steps[1];  // flexible tail
};

// Dynamic libcudart.so.12 dispatch so graph API calls use PyTorch's active CUDA 12 runtime.
struct Cudart12Api {
    bool initialized = false;
    void* handle = nullptr;

    using FnGraphCreate = cudaError_t (*)(cudaGraph_t*, unsigned int);
    using FnGraphDestroy = cudaError_t (*)(cudaGraph_t);
    using FnCondHandleCreate = cudaError_t (*)(cudaGraphConditionalHandle*, cudaGraph_t, unsigned int, unsigned int);
    using FnGraphAddNode = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t, cudaGraphNodeParams*);
    using FnGraphAddChild = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t, cudaGraph_t);
    using FnGraphInstantiate = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
    using FnGraphLaunch = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
    using FnGraphExecDestroy = cudaError_t (*)(cudaGraphExec_t);
    using FnStreamBeginCaptureToGraph = cudaError_t (*)(cudaStream_t, cudaGraph_t, const cudaGraphNode_t*, const cudaGraphEdgeData*, size_t, cudaStreamCaptureMode);
    using FnStreamEndCapture = cudaError_t (*)(cudaStream_t, cudaGraph_t*);
    using FnHostAlloc = cudaError_t (*)(void**, size_t, unsigned int);
    using FnHostGetDevicePtr = cudaError_t (*)(void**, void*, unsigned int);
    using FnFreeHost = cudaError_t (*)(void*);

    FnGraphCreate graphCreate = nullptr;
    FnGraphDestroy graphDestroy = nullptr;
    FnCondHandleCreate condHandleCreate = nullptr;
    FnGraphAddNode graphAddNode = nullptr;
    FnGraphAddChild graphAddChild = nullptr;
    FnGraphInstantiate graphInstantiate = nullptr;
    FnGraphLaunch graphLaunch = nullptr;
    FnGraphExecDestroy graphExecDestroy = nullptr;
    FnStreamBeginCaptureToGraph streamBeginCaptureToGraph = nullptr;
    FnStreamEndCapture streamEndCapture = nullptr;
    FnHostAlloc hostAlloc = nullptr;
    FnHostGetDevicePtr hostGetDevicePtr = nullptr;
    FnFreeHost freeHost = nullptr;

    bool load() {
        if (initialized) return graphAddNode != nullptr;
        initialized = true;
        handle = dlopen("libcudart.so.12", RTLD_NOLOAD | RTLD_NOW);
        if (!handle) handle = dlopen("libcudart.so.12", RTLD_NOW);
        void* sym_src = handle ? handle : RTLD_DEFAULT;

        auto sym = [sym_src](const char* name) { return dlsym(sym_src, name); };
        graphCreate = reinterpret_cast<FnGraphCreate>(sym("cudaGraphCreate"));
        graphDestroy = reinterpret_cast<FnGraphDestroy>(sym("cudaGraphDestroy"));
        condHandleCreate = reinterpret_cast<FnCondHandleCreate>(sym("cudaGraphConditionalHandleCreate"));
        graphAddNode = reinterpret_cast<FnGraphAddNode>(sym("cudaGraphAddNode"));
        graphAddChild = reinterpret_cast<FnGraphAddChild>(sym("cudaGraphAddChildGraphNode"));
        graphInstantiate = reinterpret_cast<FnGraphInstantiate>(sym("cudaGraphInstantiate"));
        graphLaunch = reinterpret_cast<FnGraphLaunch>(sym("cudaGraphLaunch"));
        graphExecDestroy = reinterpret_cast<FnGraphExecDestroy>(sym("cudaGraphExecDestroy"));
        streamBeginCaptureToGraph = reinterpret_cast<FnStreamBeginCaptureToGraph>(sym("cudaStreamBeginCaptureToGraph"));
        streamEndCapture = reinterpret_cast<FnStreamEndCapture>(sym("cudaStreamEndCapture"));
        hostAlloc = reinterpret_cast<FnHostAlloc>(sym("cudaHostAlloc"));
        hostGetDevicePtr = reinterpret_cast<FnHostGetDevicePtr>(sym("cudaHostGetDevicePointer"));
        freeHost = reinterpret_cast<FnFreeHost>(sym("cudaFreeHost"));
        return graphCreate && graphDestroy && condHandleCreate && graphAddNode &&
               graphAddChild && graphInstantiate && graphLaunch && graphExecDestroy &&
               streamBeginCaptureToGraph && streamEndCapture &&
               hostAlloc && hostGetDevicePtr && freeHost;
    }
};

Cudart12Api g_rt;

struct DSparkPersistentGraphObj {
    cudaGraph_t root_graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
};

__global__ void dspark_gpu_tier_select_kernel(
    const float* __restrict__ conf,             // [bs, gamma]
    const int64_t* __restrict__ req_slots,      // [bs]
    const uint8_t* __restrict__ stopped,        // [max_batch]
    const int32_t* __restrict__ tiers,          // [num_tiers]
    const float* __restrict__ tier_sps,         // [num_tiers]
    const int32_t* __restrict__ force_tier_idx, // [1] (<0 means dynamic SPS)
    int32_t* __restrict__ selected_tier_out,    // [1]
    cudaGraphConditionalHandle switch_handle,
    int bs,
    int gamma,
    int num_tiers) {
    if (threadIdx.x != 0) return;

    int best_k = num_tiers - 1;
    const int forced = force_tier_idx[0];
    if (forced >= 0) {
        best_k = forced < num_tiers ? forced : (num_tiers - 1);
    } else if (num_tiers > 1) {
        float gains[kRingMaxBs * (kRingMaxWidth - 1)];
        int n_gains = 0;
        int n_active = 0;
        for (int b = 0; b < bs; ++b) {
            const int slot = static_cast<int>(req_slots[b]);
            if (stopped != nullptr && stopped[slot] != 0) continue;
            n_active += 1;
            float surv = 1.0f;
            for (int j = 0; j < gamma; ++j) {
                float c = conf[b * gamma + j];
                c = c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c);
                surv *= c;
                gains[n_gains++] = surv;
            }
        }
        if (n_active == 0) {
            best_k = 0;
        } else {
            // Descending insertion sort (<= 56 elements).
            for (int i = 1; i < n_gains; ++i) {
                const float key = gains[i];
                int j = i - 1;
                while (j >= 0 && gains[j] < key) {
                    gains[j + 1] = gains[j];
                    --j;
                }
                gains[j + 1] = key;
            }
            float best_score = -1.0f;
            for (int k = 0; k < num_tiers; ++k) {
                const int total_rows = tiers[k];
                const int extra = total_rows > bs ? (total_rows - bs) : 0;
                const int take = extra < n_gains ? extra : n_gains;
                float expected_emit = static_cast<float>(n_active);
                for (int i = 0; i < take; ++i) {
                    expected_emit += gains[i];
                }
                const float score = expected_emit * tier_sps[k];
                if (score > best_score) {
                    best_score = score;
                    best_k = k;
                }
            }
        }
    }

    selected_tier_out[0] = best_k;
    cudaGraphSetConditional(switch_handle, static_cast<unsigned int>(best_k));
}

__global__ void dspark_while_loop_ctrl_kernel(
    const int64_t* __restrict__ out_tokens,      // [bs, width]
    const int32_t* __restrict__ raw_counts,      // [bs]
    const int32_t* __restrict__ eff_counts,      // [bs]
    const int32_t* __restrict__ verify_lens,     // [bs]
    const float* __restrict__ out_margins,       // [max_bs * width]
    const int64_t* __restrict__ req_slots,       // [bs]
    const int64_t* __restrict__ context_len,     // [max_batch]
    const uint8_t* __restrict__ stopped,         // [max_batch]
    const int64_t* __restrict__ alloc_tokens,    // [bs]
    const int32_t* __restrict__ tiers,           // [num_tiers]
    const int32_t* __restrict__ selected_tier,   // [1]
    int32_t* __restrict__ step_idx_dev,          // [1]
    const int32_t* __restrict__ max_steps_dev,   // [1]
    DSparkMappedRing* __restrict__ ring_dev,
    cudaGraphConditionalHandle while_handle,
    int bs,
    int width) {
    if (threadIdx.x != 0) return;

    const int s = step_idx_dev[0];
    const int max_s = max_steps_dev[0];
    const int tier_k = selected_tier[0];
    const int vrows = tiers[tier_k];

    if (ring_dev != nullptr && s < ring_dev->header.max_steps) {
        DSparkMappedStepSlot* slot_dst = &ring_dev->steps[s];
        for (int b = 0; b < bs; ++b) {
            const int32_t ec = eff_counts[b];
            slot_dst->eff_counts[b] = ec;
            slot_dst->raw_counts[b] = raw_counts[b];
            slot_dst->verify_lens[b] = verify_lens[b];
            for (int c = 0; c < width; ++c) {
                slot_dst->tokens[b * width + c] = out_tokens[b * width + c];
            }
        }
        float min_m = vrows > 0 ? out_margins[0] : 0.0f;
        for (int r = 1; r < vrows; ++r) {
            const float v = out_margins[r];
            if (v < min_m) min_m = v;
        }
        slot_dst->verify_rows = vrows;
        slot_dst->tier_idx = tier_k;
        slot_dst->min_margin = min_m;
    }

    const int next_s = s + 1;
    step_idx_dev[0] = next_s;

    bool any_stopped = false;
    bool page_short = false;
    for (int b = 0; b < bs; ++b) {
        const int req_s = static_cast<int>(req_slots[b]);
        if (stopped != nullptr && stopped[req_s] != 0) {
            any_stopped = true;
        }
        if (context_len[req_s] + width > alloc_tokens[b]) {
            page_short = true;
        }
    }
    const bool hit_limit = (next_s >= max_s);
    const bool keep_going = !(any_stopped || page_short || hit_limit);
    const int32_t reason = any_stopped ? 2 : (page_short ? 3 : (hit_limit ? 1 : 0));

    if (ring_dev != nullptr) {
        if (!keep_going) {
            ring_dev->header.exit_reason = reason;
        }
        __threadfence_system();
        ring_dev->header.gpu_done_step = next_s;
    } else {
        __threadfence_system();
    }

    cudaGraphSetConditional(while_handle, keep_going ? 1u : 0u);
}

}  // namespace

extern "C" int finfer_dspark_ring_alloc(
    int max_steps,
    int max_bs,
    int width,
    void** host_ptr_out,
    void** dev_ptr_out) {
    if (!g_rt.load()) return -1;
    if (max_steps <= 0 || max_bs <= 0 || max_bs > kRingMaxBs || width <= 0 || width > kRingMaxWidth) {
        return -2;
    }
    const size_t bytes =
        sizeof(DSparkMappedRingHeader) + static_cast<size_t>(max_steps) * sizeof(DSparkMappedStepSlot);
    void* hptr = nullptr;
    if (g_rt.hostAlloc(&hptr, bytes, cudaHostAllocMapped) != cudaSuccess || !hptr) {
        return -3;
    }
    void* dptr = nullptr;
    if (g_rt.hostGetDevicePtr(&dptr, hptr, 0) != cudaSuccess || !dptr) {
        g_rt.freeHost(hptr);
        return -4;
    }
    auto* hdr = reinterpret_cast<DSparkMappedRingHeader*>(hptr);
    hdr->gpu_done_step = 0;
    hdr->exit_reason = 0;
    hdr->max_steps = max_steps;
    hdr->max_bs = max_bs;
    hdr->width = width;
    *host_ptr_out = hptr;
    *dev_ptr_out = dptr;
    return 0;
}

extern "C" int finfer_dspark_ring_free(void* host_ptr) {
    if (!host_ptr) return 0;
    if (!g_rt.load()) return -1;
    return g_rt.freeHost(host_ptr) == cudaSuccess ? 0 : -2;
}

extern "C" int finfer_dspark_persistent_graph_create(
    void* g_draft_raw,
    void* const* g_branch_raws,
    int num_tiers,
    const void* conf_ptr,
    const void* req_slots_ptr,
    void* stopped_ptr,
    const void* tiers_ptr,
    const void* tier_sps_ptr,
    const void* force_tier_ptr,
    void* selected_tier_ptr,
    const void* out_tokens_ptr,
    const void* raw_counts_ptr,
    const void* eff_counts_ptr,
    const void* verify_lens_ptr,
    const void* out_margins_ptr,
    const void* context_len_ptr,
    const void* alloc_tokens_ptr,
    void* step_idx_ptr,
    const void* max_steps_ptr,
    void* ring_dev_ptr,
    int bs,
    int gamma,
    int width,
    void* cap_stream_raw,
    void** handle_out) {
    if (!g_rt.load()) return -1;
    if (!g_draft_raw || !g_branch_raws || num_tiers <= 0 || num_tiers > kMaxTiers || !cap_stream_raw || !handle_out) {
        return -2;
    }

    cudaGraph_t root = nullptr;
    if (g_rt.graphCreate(&root, 0) != cudaSuccess || !root) return -10;

    cudaGraphConditionalHandle while_handle = 0;
    if (g_rt.condHandleCreate(&while_handle, root, 1u, cudaGraphCondAssignDefault) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -11;
    }

    cudaGraphNodeParams while_params{};
    while_params.type = cudaGraphNodeTypeConditional;
    while_params.conditional.handle = while_handle;
    while_params.conditional.type = cudaGraphCondTypeWhile;
    while_params.conditional.size = 1;
    cudaGraphNode_t node_while = nullptr;
    if (g_rt.graphAddNode(&node_while, root, nullptr, 0, &while_params) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -12;
    }
    cudaGraph_t while_body = while_params.conditional.phGraph_out[0];

    cudaGraphConditionalHandle switch_handle = 0;
    if (g_rt.condHandleCreate(&switch_handle, root, 0u, 0u) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -13;
    }

    // [1] Draft child graph node inside while_body.
    cudaGraphNode_t node_draft = nullptr;
    if (g_rt.graphAddChild(&node_draft, while_body, nullptr, 0, static_cast<cudaGraph_t>(g_draft_raw)) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -14;
    }

    // [2] Capture GPU real-time tier selector directly onto while_body after node_draft.
    cudaStream_t cap_stream = static_cast<cudaStream_t>(cap_stream_raw);
    if (g_rt.streamBeginCaptureToGraph(cap_stream, while_body, &node_draft, nullptr, 1, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -15;
    }
    dspark_gpu_tier_select_kernel<<<1, 32, 0, cap_stream>>>(
        static_cast<const float*>(conf_ptr),
        static_cast<const int64_t*>(req_slots_ptr),
        static_cast<const uint8_t*>(stopped_ptr),
        static_cast<const int32_t*>(tiers_ptr),
        static_cast<const float*>(tier_sps_ptr),
        static_cast<const int32_t*>(force_tier_ptr),
        static_cast<int32_t*>(selected_tier_ptr),
        switch_handle,
        bs,
        gamma,
        num_tiers);
    cudaGraph_t cap_out = nullptr;
    if (g_rt.streamEndCapture(cap_stream, &cap_out) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -16;
    }

    // Query leaf node of while_body to depend SWITCH node cleanly on tier selector.
    // Wait: we can query all nodes in while_body; since node_draft is node 0, the newly captured node is last!
    // Even cleaner: cudaGraphNodeParams/cudaGraphGetNodes or simply get leaf nodes.
    using FnGetNodes = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*);
    auto fnGetNodes = reinterpret_cast<FnGetNodes>(
        dlsym(g_rt.handle ? g_rt.handle : RTLD_DEFAULT, "cudaGraphGetNodes"));
    if (!fnGetNodes) {
        g_rt.graphDestroy(root);
        return -17;
    }
    size_t n_nodes = 0;
    if (fnGetNodes(while_body, nullptr, &n_nodes) != cudaSuccess || n_nodes < 2) {
        g_rt.graphDestroy(root);
        return -18;
    }
    std::vector<cudaGraphNode_t> wb_nodes(n_nodes);
    if (fnGetNodes(while_body, wb_nodes.data(), &n_nodes) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -19;
    }
    cudaGraphNode_t node_tier_sel = nullptr;
    for (size_t i = n_nodes; i-- > 0;) {
        if (wb_nodes[i] != node_draft) {
            node_tier_sel = wb_nodes[i];
            break;
        }
    }
    if (!node_tier_sel) {
        g_rt.graphDestroy(root);
        return -20;
    }

    // [3] SWITCH node depending on node_tier_sel.
    cudaGraphNodeParams sw_params{};
    sw_params.type = cudaGraphNodeTypeConditional;
    sw_params.conditional.handle = switch_handle;
    sw_params.conditional.type = cudaGraphCondTypeSwitch;
    sw_params.conditional.size = static_cast<unsigned int>(num_tiers);
    cudaGraphNode_t node_switch = nullptr;
    if (g_rt.graphAddNode(&node_switch, while_body, &node_tier_sel, 1, &sw_params) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -21;
    }
    for (int k = 0; k < num_tiers; ++k) {
        cudaGraphNode_t dummy_child = nullptr;
        if (g_rt.graphAddChild(
                &dummy_child,
                sw_params.conditional.phGraph_out[k],
                nullptr,
                0,
                static_cast<cudaGraph_t>(g_branch_raws[k])) != cudaSuccess) {
            g_rt.graphDestroy(root);
            return -22 - k;
        }
    }

    // [4] Capture WHILE loop control + mapped-ring publisher kernel onto while_body after node_switch.
    if (g_rt.streamBeginCaptureToGraph(cap_stream, while_body, &node_switch, nullptr, 1, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -40;
    }
    dspark_while_loop_ctrl_kernel<<<1, 32, 0, cap_stream>>>(
        static_cast<const int64_t*>(out_tokens_ptr),
        static_cast<const int32_t*>(raw_counts_ptr),
        static_cast<const int32_t*>(eff_counts_ptr),
        static_cast<const int32_t*>(verify_lens_ptr),
        static_cast<const float*>(out_margins_ptr),
        static_cast<const int64_t*>(req_slots_ptr),
        static_cast<const int64_t*>(context_len_ptr),
        static_cast<const uint8_t*>(stopped_ptr),
        static_cast<const int64_t*>(alloc_tokens_ptr),
        static_cast<const int32_t*>(tiers_ptr),
        static_cast<const int32_t*>(selected_tier_ptr),
        static_cast<int32_t*>(step_idx_ptr),
        static_cast<const int32_t*>(max_steps_ptr),
        static_cast<DSparkMappedRing*>(ring_dev_ptr),
        while_handle,
        bs,
        width);
    if (g_rt.streamEndCapture(cap_stream, &cap_out) != cudaSuccess) {
        g_rt.graphDestroy(root);
        return -41;
    }

    cudaGraphExec_t exec = nullptr;
    if (g_rt.graphInstantiate(&exec, root, 0) != cudaSuccess || !exec) {
        g_rt.graphDestroy(root);
        return -42;
    }

    auto* obj = new DSparkPersistentGraphObj{root, exec};
    *handle_out = obj;
    return 0;
}

extern "C" int finfer_dspark_persistent_graph_launch(void* handle, void* stream_raw) {
    if (!handle || !g_rt.load()) return -1;
    auto* obj = static_cast<DSparkPersistentGraphObj*>(handle);
    return g_rt.graphLaunch(obj->graph_exec, static_cast<cudaStream_t>(stream_raw)) == cudaSuccess ? 0 : -2;
}

extern "C" int finfer_dspark_persistent_graph_destroy(void* handle) {
    if (!handle) return 0;
    auto* obj = static_cast<DSparkPersistentGraphObj*>(handle);
    if (g_rt.load()) {
        if (obj->graph_exec) g_rt.graphExecDestroy(obj->graph_exec);
        if (obj->root_graph) g_rt.graphDestroy(obj->root_graph);
    }
    delete obj;
    return 0;
}
