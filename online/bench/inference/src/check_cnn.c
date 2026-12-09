/*
 * check_cnn.c - correctness check for the XNNPACK CharCNN1D binary classifier
 * against real PyTorch predictions, no DPDK required (XNNPACK works on
 * either platform per mlp_bench.c's build notes, so this also runs on x86
 * for a first functional check before ever touching the BF3).
 *
 * Build:
 *   gcc -O3 -DMODEL_HEADER='"model_cnn_binary_meta.h"' check_cnn.c \
 *       -I../../../models -o check_cnn -lXNNPACK -lpthreadpool -lpthread -lm
 *
 * Run from this directory (reads cnn_check_domains.csv, generated from the
 * real trained model's held-out test-adjacent domains -- see
 * ieee-letter-repo/training/ for how it was produced):
 *   ./check_cnn
 *
 * Reports, for each row: the true label, PyTorch's fp32 prediction (already
 * in the CSV), and this C/XNNPACK implementation's prediction -- then an
 * overall agreement count. A mismatch here means either a bug in this file's
 * embedding/graph-construction logic, or (more likely, per the disclaimers in
 * infer_cnn.c) an XNNPACK Subgraph API signature mismatch against the
 * version actually installed -- check xnn_define_convolution_2d and
 * xnn_define_max_pooling_2d in <xnnpack.h> first.
 *
 * This intentionally duplicates infer_cnn.c's logic rather than including it,
 * since infer_cnn.c pulls in inference.h -> common.h -> DPDK headers that
 * aren't needed (or available) for this standalone check.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <xnnpack.h>
#include <pthreadpool.h>

#include "../../../models/model_cnn_binary_meta.h"
#include "../../../models/model_cnn_binary_weights_fp32.h"

#define CNN_FC_INPUT_DIM \
    ((int)((sizeof(CNN_FC_WEIGHT) / sizeof(CNN_FC_WEIGHT[0])) / CNN_NUM_CLASSES))

static xnn_subgraph_t g_subgraph;
static xnn_runtime_t g_runtime;
static float *g_input_buf;
static float *g_conv_out_buf;

static void build_runtime(void)
{
    enum xnn_status st = xnn_initialize(NULL);
    if (st != xnn_status_success) { fprintf(stderr, "xnn_initialize failed\n"); exit(1); }

    st = xnn_create_subgraph(2, 0, &g_subgraph);
    if (st != xnn_status_success) { fprintf(stderr, "xnn_create_subgraph failed\n"); exit(1); }

    uint32_t input_id;
    size_t in_dims[4] = {1, 1, CNN_SEQ_LEN, CNN_EMBED_DIM};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, in_dims, NULL,
                            0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id);

    uint32_t conv1_w_id, conv1_b_id, conv1_out_id;
    size_t conv1_w_dims[4] = {64, 1, 3, CNN_EMBED_DIM};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, conv1_w_dims, CNN_CONV1_WEIGHT_OHWI,
                            XNN_INVALID_VALUE_ID, 0, &conv1_w_id);
    size_t conv1_b_dims[1] = {64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 1, conv1_b_dims, CNN_CONV1_BIAS,
                            XNN_INVALID_VALUE_ID, 0, &conv1_b_id);
    size_t conv1_out_dims[4] = {1, 1, CNN_SEQ_LEN, 64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, conv1_out_dims, NULL,
                            XNN_INVALID_VALUE_ID, 0, &conv1_out_id);
    xnn_define_convolution_2d(g_subgraph, 0, 1, 0, 1, 1, 3, 1, 1, 1, 1,
        1, CNN_EMBED_DIM, 64, 0.0f, INFINITY,
        input_id, conv1_w_id, conv1_b_id, conv1_out_id, 0);

    uint32_t conv2_w_id, conv2_b_id, conv2_out_id;
    size_t conv2_w_dims[4] = {64, 1, 3, 64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, conv2_w_dims, CNN_CONV2_WEIGHT_OHWI,
                            XNN_INVALID_VALUE_ID, 0, &conv2_w_id);
    size_t conv2_b_dims[1] = {64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 1, conv2_b_dims, CNN_CONV2_BIAS,
                            XNN_INVALID_VALUE_ID, 0, &conv2_b_id);
    size_t conv2_out_dims[4] = {1, 1, CNN_SEQ_LEN, 64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, conv2_out_dims, NULL,
                            XNN_INVALID_VALUE_ID, 0, &conv2_out_id);
    xnn_define_convolution_2d(g_subgraph, 0, 1, 0, 1, 1, 3, 1, 1, 1, 1,
        1, 64, 64, 0.0f, INFINITY,
        conv1_out_id, conv2_w_id, conv2_b_id, conv2_out_id, 0);

    uint32_t pool_out_id;
    size_t pool_out_dims[4] = {1, 1, CNN_POOLED_LEN, 64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, pool_out_dims, NULL,
                            XNN_INVALID_VALUE_ID, 0, &pool_out_id);
    xnn_define_max_pooling_2d(g_subgraph, 0, 0, 0, 0, 1, 2, 1, 2, 1, 1,
        -INFINITY, INFINITY, conv2_out_id, pool_out_id, 0);

    uint32_t conv3_w_id, conv3_b_id, conv3_out_id;
    size_t conv3_w_dims[4] = {CNN_FC_INPUT_DIM, 1, 3, 64};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, conv3_w_dims, CNN_CONV3_WEIGHT_OHWI,
                            XNN_INVALID_VALUE_ID, 0, &conv3_w_id);
    size_t conv3_b_dims[1] = {CNN_FC_INPUT_DIM};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 1, conv3_b_dims, CNN_CONV3_BIAS,
                            XNN_INVALID_VALUE_ID, 0, &conv3_b_id);
    size_t conv3_out_dims[4] = {1, 1, CNN_POOLED_LEN, CNN_FC_INPUT_DIM};
    xnn_define_tensor_value(g_subgraph, xnn_datatype_fp32, 4, conv3_out_dims, NULL,
                            1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &conv3_out_id);
    xnn_define_convolution_2d(g_subgraph, 0, 1, 0, 1, 1, 3, 1, 1, 1, 1,
        1, 64, CNN_FC_INPUT_DIM, 0.0f, INFINITY,
        pool_out_id, conv3_w_id, conv3_b_id, conv3_out_id, 0);

    pthreadpool_t threadpool = pthreadpool_create(1);
    st = xnn_create_runtime_v2(g_subgraph, threadpool, 0, &g_runtime);
    if (st != xnn_status_success) { fprintf(stderr, "xnn_create_runtime failed\n"); exit(1); }

    posix_memalign((void **)&g_input_buf, 16, (size_t)CNN_SEQ_LEN * CNN_EMBED_DIM * sizeof(float));
    posix_memalign((void **)&g_conv_out_buf, 16, (size_t)CNN_POOLED_LEN * CNN_FC_INPUT_DIM * sizeof(float));

    struct xnn_external_value ext[2] = {{0, g_input_buf}, {1, g_conv_out_buf}};
    xnn_setup_runtime(g_runtime, 2, ext);
}

static int predict(const char *domain)
{
    int ids[CNN_SEQ_LEN];
    size_t len = strlen(domain);
    for (int i = 0; i < CNN_SEQ_LEN; i++) {
        unsigned char c = (i < (int)len) ? (unsigned char)domain[i] : 0;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        ids[i] = CNN_BYTE_TO_CHAR_ID[c];
    }
    for (int w = 0; w < CNN_SEQ_LEN; w++) {
        memcpy(&g_input_buf[w * CNN_EMBED_DIM], &CNN_EMBEDDING_TABLE[ids[w] * CNN_EMBED_DIM],
               CNN_EMBED_DIM * sizeof(float));
    }

    xnn_invoke_runtime(g_runtime);

    float pooled[CNN_FC_INPUT_DIM];
    for (int c = 0; c < CNN_FC_INPUT_DIM; c++) {
        float best = g_conv_out_buf[c];
        for (int wpos = 1; wpos < CNN_POOLED_LEN; wpos++) {
            float v = g_conv_out_buf[wpos * CNN_FC_INPUT_DIM + c];
            if (v > best) best = v;
        }
        pooled[c] = best;
    }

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

int main(void)
{
    build_runtime();

    FILE *f = fopen("cnn_check_domains.csv", "r");
    if (!f) { perror("fopen cnn_check_domains.csv"); return 1; }

    char line[512];
    fgets(line, sizeof(line), f); /* header */

    int total = 0, agree = 0;
    while (fgets(line, sizeof(line), f)) {
        char domain[256], true_label[32], pytorch_pred[32];
        line[strcspn(line, "\r\n")] = 0;
        if (sscanf(line, "%255[^,],%31[^,],%31s", domain, true_label, pytorch_pred) != 3) continue;

        int c_pred = predict(domain);
        const char *c_label = CNN_CLASS_NAMES[c_pred];
        int matches_pytorch = (strcmp(c_label, pytorch_pred) == 0);
        total++;
        agree += matches_pytorch;
        printf("%-30s true=%-8s pytorch=%-8s c/xnnpack=%-8s %s\n",
               domain, true_label, pytorch_pred, c_label,
               matches_pytorch ? "OK" : "MISMATCH");
    }
    fclose(f);

    printf("\n%d/%d C/XNNPACK predictions agree with the PyTorch fp32 model\n", agree, total);
    return (agree == total) ? 0 : 1;
}
