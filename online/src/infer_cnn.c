/*
 * infer_cnn.c - XNNPACK-backed CharCNN1D inference (binary benign/dga).
 *
 * Float32 XNNPACK Subgraph API, mirroring the already-working pattern in
 * bench/inference/src/mlp_bench.c's build_xnnpack_runtime()
 * (xnn_create_subgraph / xnn_define_* / xnn_create_runtime_v2 /
 * xnn_setup_runtime / xnn_invoke_runtime). INT8 (qc8) is a fast-follow once
 * this path is proven; model_cnn_binary_weights_int8.h is already exported
 * and staged in models/ for that later step.
 *
 * IMPORTANT: unlike mlp_bench.c (a single-threaded benchmark, where a static
 * global xnn_runtime_t is safe), this model runs concurrently on up to 16
 * worker lcores. Each worker's model_runtime.predict call receives its OWN
 * per-worker `model_scratch` (allocated once per worker in main.c, same as
 * mlp/bnn already do) -- this file builds one independent XNNPACK subgraph +
 * runtime + single-thread pthreadpool PER WORKER, stored in that worker's
 * scratch, and never touches a static/global XNNPACK object. Do not "clean
 * up" this per-worker construction by hoisting it into a shared global --
 * that would silently reintroduce a data race across cores.
 *
 * XNNPACK conv1d/global-pool note: XNNPACK has no native 1D convolution --
 * it's modeled here as a 2D convolution with kernel_height=1 (the exported
 * weights are already OHWI-converted to [out_ch, 1, kernel, in_ch] for this).
 * The XNNPACK subgraph covers conv1->relu->conv2->relu->maxpool->conv3->relu
 * (this is where nearly all the FLOPs are, and where XNNPACK's NEON kernels
 * matter); the trailing global max-pool + fully-connected classifier are a
 * ~256-multiply reduction done in plain scalar C after xnn_invoke_runtime,
 * same style as the scalar argmax tail in infer_mlp.c -- avoids relying on
 * XNNPACK's spatial-tensor-into-fully-connected reshape semantics, which
 * this integration could not verify against the exact XNNPACK version
 * installed on the target BF3 build from this environment.
 *
 * VERIFY BEFORE COMPILING ON THE BF3: the xnn_define_convolution_2d and
 * xnn_define_max_pooling_2d call signatures below match the XNNPACK Subgraph
 * API generation this project already depends on (same generation as
 * xnn_define_fully_connected, used successfully in mlp_bench.c), but the
 * public Subgraph API has had minor signature/flag churn across XNNPACK
 * versions and this could not be checked against the actual xnnpack.h on the
 * BF3 from this sandbox (no XNNPACK checkout available here). Check the
 * installed header's declarations for these two functions and adjust
 * argument order/count if they differ.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef HAVE_XNNPACK
/* Built with `make XNN=0`: the CNN needs XNNPACK. model_runtime_init() in
 * inference.c rejects --model cnn at startup, so these stubs never run. */
#include "inference.h"
size_t cnn_scratch_bytes(void) { return 0; }
int cnn_predict_entry(const struct model_runtime *m, const float *x, void *scratch)
{
    (void)m; (void)x; (void)scratch;
    return -1;
}
#else

#include <xnnpack.h>
#include <pthreadpool.h>
#include "inference.h"
#include "../models/model_cnn_binary_meta.h"
#include "../models/model_cnn_binary_weights_fp32.h"

/* Derived from the exported FC weight shape [CNN_NUM_CLASSES, K] rather than
 * hardcoded, so this keeps working if the student architecture's conv3 width
 * ever changes without needing a matching edit here. */
#define CNN_FC_INPUT_DIM \
    ((int)((sizeof(CNN_FC_WEIGHT) / sizeof(CNN_FC_WEIGHT[0])) / CNN_NUM_CLASSES))

/* Pass-through: char-ids aren't normalized like the MLP's flow-stat features
 * are -- the embedding table (below) is what turns them into something the
 * conv stack can use. model_prepare_input() computes (x - mean) / std, so
 * mean=0/std=1 makes that a no-op and x stays the raw char-id value. */
const float CNN_FEATURE_MEAN[CNN_SEQ_LEN] = {0};
const float CNN_FEATURE_STD[CNN_SEQ_LEN] = {[0 ... CNN_SEQ_LEN - 1] = 1.0f};

struct cnn_scratch {
    bool initialized;
    xnn_subgraph_t subgraph;
    xnn_runtime_t runtime;
    pthreadpool_t threadpool;
    float *input_buf;     /* NHWC [1,1,CNN_SEQ_LEN,CNN_EMBED_DIM], post-embedding-gather */
    float *conv_out_buf;  /* NHWC [1,1,CNN_POOLED_LEN,CNN_FC_INPUT_DIM], conv3's output */
};

size_t cnn_scratch_bytes(void)
{
    return sizeof(struct cnn_scratch);
}

static void cnn_build_runtime(struct cnn_scratch *s)
{
    enum xnn_status st = xnn_initialize(NULL);
    if (st != xnn_status_success) { fprintf(stderr, "xnn_initialize failed\n"); exit(1); }

    st = xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0, &s->subgraph);
    if (st != xnn_status_success) { fprintf(stderr, "xnn_create_subgraph failed\n"); exit(1); }

    uint32_t input_id;
    size_t in_dims[4] = {1, 1, CNN_SEQ_LEN, CNN_EMBED_DIM};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, in_dims, NULL,
                            /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id);

    /* --- conv1: CNN_EMBED_DIM -> 64, kernel_width=3, "same" padding, ReLU --- */
    uint32_t conv1_w_id, conv1_b_id, conv1_out_id;
    size_t conv1_w_dims[4] = {64, 1, 3, CNN_EMBED_DIM};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, conv1_w_dims, CNN_CONV1_WEIGHT_OHWI,
                            XNN_INVALID_VALUE_ID, 0, &conv1_w_id);
    size_t conv1_b_dims[1] = {64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 1, conv1_b_dims, CNN_CONV1_BIAS,
                            XNN_INVALID_VALUE_ID, 0, &conv1_b_id);
    size_t conv1_out_dims[4] = {1, 1, CNN_SEQ_LEN, 64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, conv1_out_dims, NULL,
                            XNN_INVALID_VALUE_ID, 0, &conv1_out_id);
    xnn_define_convolution_2d(s->subgraph,
        /*input_padding_top=*/0, /*input_padding_right=*/1, /*input_padding_bottom=*/0, /*input_padding_left=*/1,
        /*kernel_height=*/1, /*kernel_width=*/3,
        /*subsampling_height=*/1, /*subsampling_width=*/1,
        /*dilation_height=*/1, /*dilation_width=*/1,
        /*groups=*/1, /*group_input_channels=*/CNN_EMBED_DIM, /*group_output_channels=*/64,
        /*output_min=*/0.0f, /*output_max=*/INFINITY, /* ReLU fused, same as hidden MLP layers */
        input_id, conv1_w_id, conv1_b_id, conv1_out_id, /*flags=*/0);

    /* --- conv2: 64 -> 64, same shape rules, ReLU --- */
    uint32_t conv2_w_id, conv2_b_id, conv2_out_id;
    size_t conv2_w_dims[4] = {64, 1, 3, 64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, conv2_w_dims, CNN_CONV2_WEIGHT_OHWI,
                            XNN_INVALID_VALUE_ID, 0, &conv2_w_id);
    size_t conv2_b_dims[1] = {64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 1, conv2_b_dims, CNN_CONV2_BIAS,
                            XNN_INVALID_VALUE_ID, 0, &conv2_b_id);
    size_t conv2_out_dims[4] = {1, 1, CNN_SEQ_LEN, 64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, conv2_out_dims, NULL,
                            XNN_INVALID_VALUE_ID, 0, &conv2_out_id);
    xnn_define_convolution_2d(s->subgraph,
        0, 1, 0, 1, 1, 3, 1, 1, 1, 1,
        /*groups=*/1, /*group_input_channels=*/64, /*group_output_channels=*/64,
        0.0f, INFINITY,
        conv1_out_id, conv2_w_id, conv2_b_id, conv2_out_id, 0);

    /* --- maxpool: kernel_width=2, stride_width=2 -> width CNN_SEQ_LEN/2 --- */
    uint32_t pool_out_id;
    size_t pool_out_dims[4] = {1, 1, CNN_POOLED_LEN, 64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, pool_out_dims, NULL,
                            XNN_INVALID_VALUE_ID, 0, &pool_out_id);
    xnn_define_max_pooling_2d(s->subgraph,
        /*input_padding_top=*/0, /*right=*/0, /*bottom=*/0, /*left=*/0,
        /*pooling_height=*/1, /*pooling_width=*/2,
        /*stride_height=*/1, /*stride_width=*/2,
        /*dilation_height=*/1, /*dilation_width=*/1,
        /*output_min=*/-INFINITY, /*output_max=*/INFINITY,
        conv2_out_id, pool_out_id, /*flags=*/0);

    /* --- conv3: 64 -> CNN_FC_INPUT_DIM, ReLU. This is the subgraph's external
     * output -- the global max-pool + FC classifier run in scalar C below,
     * see the file header comment for why. --- */
    uint32_t conv3_w_id, conv3_b_id, conv3_out_id;
    size_t conv3_w_dims[4] = {CNN_FC_INPUT_DIM, 1, 3, 64};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, conv3_w_dims, CNN_CONV3_WEIGHT_OHWI,
                            XNN_INVALID_VALUE_ID, 0, &conv3_w_id);
    size_t conv3_b_dims[1] = {CNN_FC_INPUT_DIM};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 1, conv3_b_dims, CNN_CONV3_BIAS,
                            XNN_INVALID_VALUE_ID, 0, &conv3_b_id);
    size_t conv3_out_dims[4] = {1, 1, CNN_POOLED_LEN, CNN_FC_INPUT_DIM};
    xnn_define_tensor_value(s->subgraph, xnn_datatype_fp32, 4, conv3_out_dims, NULL,
                            /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &conv3_out_id);
    xnn_define_convolution_2d(s->subgraph,
        0, 1, 0, 1, 1, 3, 1, 1, 1, 1,
        /*groups=*/1, /*group_input_channels=*/64, /*group_output_channels=*/CNN_FC_INPUT_DIM,
        0.0f, INFINITY,
        pool_out_id, conv3_w_id, conv3_b_id, conv3_out_id, 0);

    size_t num_threads = 1;
    s->threadpool = pthreadpool_create(num_threads);
    st = xnn_create_runtime_v2(s->subgraph, s->threadpool, /*flags=*/0, &s->runtime);
    if (st != xnn_status_success) { fprintf(stderr, "xnn_create_runtime failed\n"); exit(1); }

    posix_memalign((void **)&s->input_buf, 16, (size_t)CNN_SEQ_LEN * CNN_EMBED_DIM * sizeof(float));
    posix_memalign((void **)&s->conv_out_buf, 16, (size_t)CNN_POOLED_LEN * CNN_FC_INPUT_DIM * sizeof(float));

    struct xnn_external_value ext[2] = {
        {0, s->input_buf},
        {1, s->conv_out_buf},
    };
    xnn_setup_runtime(s->runtime, 2, ext);
}

int cnn_predict_entry(const struct model_runtime *m, const float *x, void *scratch)
{
    (void)m;
    struct cnn_scratch *s = (struct cnn_scratch *)scratch;
    if (!s->initialized) {
        cnn_build_runtime(s);
        s->initialized = true;
    }

    /* Embedding lookup: x[i] holds the trained char-id (0..vocab-1) as a
     * float (see features_dns.c) -- gather CNN_EMBED_DIM floats per position
     * into NHWC layout. This is the "embedding op" XNNPACK doesn't have. */
    for (int w = 0; w < CNN_SEQ_LEN; w++) {
        int char_id = (int)(x[w] + 0.5f);
        memcpy(&s->input_buf[w * CNN_EMBED_DIM],
               &CNN_EMBEDDING_TABLE[char_id * CNN_EMBED_DIM],
               CNN_EMBED_DIM * sizeof(float));
    }

    xnn_invoke_runtime(s->runtime);

    /* Global max-pool over the CNN_POOLED_LEN positions, per channel. */
    float pooled[CNN_FC_INPUT_DIM];
    for (int c = 0; c < CNN_FC_INPUT_DIM; c++) {
        float best = s->conv_out_buf[c];
        for (int wpos = 1; wpos < CNN_POOLED_LEN; wpos++) {
            float v = s->conv_out_buf[wpos * CNN_FC_INPUT_DIM + c];
            if (v > best) best = v;
        }
        pooled[c] = best;
    }

    /* Fully-connected classifier + argmax (CNN_FC_WEIGHT is [CNN_NUM_CLASSES,
     * CNN_FC_INPUT_DIM] row-major, same layout PyTorch's nn.Linear.weight
     * already uses -- no transpose needed). Argmax of logits == argmax of
     * softmax, same reasoning as mlp_predict_entry, so softmax is skipped. */
    int best_c = 0;
    float best_v = -INFINITY;
    for (int c = 0; c < CNN_NUM_CLASSES; c++) {
        float acc = CNN_FC_BIAS[c];
        const float *w_row = &CNN_FC_WEIGHT[c * CNN_FC_INPUT_DIM];
        for (int k = 0; k < CNN_FC_INPUT_DIM; k++) acc += pooled[k] * w_row[k];
        if (acc > best_v) { best_v = acc; best_c = c; }
    }
    return best_c;
}

#endif /* HAVE_XNNPACK */
