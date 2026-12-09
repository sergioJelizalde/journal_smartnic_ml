#include <string.h>
#include <rte_malloc.h>
#include "worker.h"
#include "profiles.h"
#include "packet_parser.h"
#include "../models/model_cnn_binary_meta.h"

_Static_assert(CNN_SEQ_LEN <= APP_MAX_FEATURES,
               "CNN_SEQ_LEN must fit in feature_vector.v[APP_MAX_FEATURES]");

/* Stateless, unlike iot/doh/ics: classification is per-DNS-message, not
 * per-aggregated-flow, so there is no flow_pool/hash table here at all. */
struct dns_cnn_state {
    struct feature_queue q;
};

static int dns_cnn_init_worker(struct worker_ctx *w)
{
    struct dns_cnn_state *s = rte_zmalloc_socket("dns_cnn_state", sizeof(*s),
                                                 RTE_CACHE_LINE_SIZE,
                                                 rte_lcore_to_socket_id(w->lcore_id));
    if (!s) return -1;
    feature_queue_init(&s->q);
    w->profile_state = s;
    return 0;
}

static void dns_cnn_free_worker(struct worker_ctx *w)
{
    struct dns_cnn_state *s = (struct dns_cnn_state *)w->profile_state;
    if (!s) return;
    rte_free(s);
    w->profile_state = NULL;
}

static int dns_cnn_process_packet(struct worker_ctx *w, struct rte_mbuf *m,
                                  uint64_t now_tsc)
{
    (void)now_tsc;
    struct dns_cnn_state *s = (struct dns_cnn_state *)w->profile_state;
    struct packet_view p;
    if (!packet_parse_ipv4_udp(m, &p)) return 0;
    if (p.src_port != 53 && p.dst_port != 53) return 0;

    char qname[256];
    if (!dns_extract_qname(p.payload, p.payload_len, qname, sizeof(qname))) return 0;

    struct feature_vector fv;
    struct feature_id id;
    memset(&fv, 0, sizeof(fv));
    memset(&id, 0, sizeof(id));

    fv.n = CNN_SEQ_LEN;
    size_t qlen = strlen(qname);
    for (uint16_t i = 0; i < CNN_SEQ_LEN; i++) {
        uint8_t c = (i < qlen) ? (uint8_t)qname[i] : 0; /* pad with byte 0 -> CNN_PAD_ID */
        /* domains are ASCII; lowercase A-Z to match the training-time preprocessing */
        if (c >= 'A' && c <= 'Z') c = (uint8_t)(c - 'A' + 'a');
        fv.v[i] = (float)CNN_BYTE_TO_CHAR_ID[c];
    }

    id.type = FEATURE_ID_FLOW5;
    id.u.flow.src_ip = p.src_ip;
    id.u.flow.dst_ip = p.dst_ip;
    id.u.flow.src_port = p.src_port;
    id.u.flow.dst_port = p.dst_port;
    id.u.flow.proto = p.proto;

    feature_queue_push(&s->q, &fv, &id);
    return 0;
}

static int dns_cnn_next_feature(struct worker_ctx *w,
                                struct feature_vector *fv,
                                struct feature_id *id)
{
    struct dns_cnn_state *s = (struct dns_cnn_state *)w->profile_state;
    return feature_queue_pop(&s->q, fv, id);
}

const struct profile_ops dns_cnn_profile_ops = {
    .name = "dns_cnn",
    .type = APP_PROFILE_DNS_CNN,
    .feature_count = CNN_SEQ_LEN,
    .init_worker = dns_cnn_init_worker,
    .free_worker = dns_cnn_free_worker,
    .process_packet = dns_cnn_process_packet,
    .next_feature = dns_cnn_next_feature,
};
