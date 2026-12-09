#ifndef PACKET_PARSER_H
#define PACKET_PARSER_H

#include "common.h"

int packet_parse_ipv4_tcp(struct rte_mbuf *m, struct packet_view *out);
int packet_parse_ipv4_udp(struct rte_mbuf *m, struct packet_view *out);

/* Extracts the QNAME from the Question section of a DNS message (works for
 * both queries and responses -- both carry it there, and it never uses
 * compression pointers since nothing precedes it to point at). Writes a
 * dotted-form, NUL-terminated name (e.g. "example.com") to `out`. Returns 1
 * on success, 0 if the message is truncated, malformed, or has no question. */
int dns_extract_qname(const uint8_t *payload, uint32_t payload_len,
                      char *out, size_t out_cap);

#endif
