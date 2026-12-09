#include <string.h>
#include <netinet/in.h>
#include <rte_byteorder.h>
#include <rte_ether.h>
#include <rte_ip.h>
#include <rte_tcp.h>
#include <rte_udp.h>
#include "packet_parser.h"

int packet_parse_ipv4_tcp(struct rte_mbuf *m, struct packet_view *out)
{
    memset(out, 0, sizeof(*out));
    uint32_t pkt_len = rte_pktmbuf_pkt_len(m);
    if (unlikely(pkt_len < sizeof(struct rte_ether_hdr))) return 0;

    uint8_t *base = rte_pktmbuf_mtod(m, uint8_t *);
    struct rte_ether_hdr *eth = (struct rte_ether_hdr *)base;
    uint16_t ether_type = rte_be_to_cpu_16(eth->ether_type);
    uint32_t l2_len = sizeof(struct rte_ether_hdr);

    /* Support one or two VLAN tags. */
    for (int i = 0; i < 2; i++) {
        if (ether_type == RTE_ETHER_TYPE_VLAN || ether_type == RTE_ETHER_TYPE_QINQ) {
            if (pkt_len < l2_len + sizeof(struct rte_vlan_hdr)) return 0;
            struct rte_vlan_hdr *vh = (struct rte_vlan_hdr *)(base + l2_len);
            ether_type = rte_be_to_cpu_16(vh->eth_proto);
            l2_len += sizeof(struct rte_vlan_hdr);
        }
    }

    if (ether_type != RTE_ETHER_TYPE_IPV4) return 0;
    if (pkt_len < l2_len + sizeof(struct rte_ipv4_hdr)) return 0;

    struct rte_ipv4_hdr *ip4 = (struct rte_ipv4_hdr *)(base + l2_len);
    uint8_t ihl = ip4->version_ihl & RTE_IPV4_HDR_IHL_MASK;
    uint32_t ip_hlen = (uint32_t)ihl * RTE_IPV4_IHL_MULTIPLIER;
    if (ip_hlen < sizeof(struct rte_ipv4_hdr)) return 0;
    if (pkt_len < l2_len + ip_hlen) return 0;
    if (ip4->next_proto_id != IPPROTO_TCP) return 0;

    uint32_t tcp_off = l2_len + ip_hlen;
    if (pkt_len < tcp_off + sizeof(struct rte_tcp_hdr)) return 0;

    struct rte_tcp_hdr *tcp = (struct rte_tcp_hdr *)(base + tcp_off);
    uint32_t tcp_hlen = (uint32_t)((tcp->data_off >> 4) & 0x0f) * 4;
    if (tcp_hlen < sizeof(struct rte_tcp_hdr)) return 0;
    if (pkt_len < tcp_off + tcp_hlen) return 0;

    uint32_t payload_off = tcp_off + tcp_hlen;
    out->eth = eth;
    out->ip4 = ip4;
    out->tcp = tcp;
    out->payload = base + payload_off;
    out->packet_len = pkt_len;
    out->l2_len = l2_len;
    out->ip_hlen = ip_hlen;
    out->tcp_hlen = tcp_hlen;
    out->payload_len = (pkt_len > payload_off) ? (pkt_len - payload_off) : 0;
    out->src_ip = rte_be_to_cpu_32(ip4->src_addr);
    out->dst_ip = rte_be_to_cpu_32(ip4->dst_addr);
    out->src_port = rte_be_to_cpu_16(tcp->src_port);
    out->dst_port = rte_be_to_cpu_16(tcp->dst_port);
    out->proto = ip4->next_proto_id;
    out->tcp_flags = tcp->tcp_flags;
    return 1;
}

int packet_parse_ipv4_udp(struct rte_mbuf *m, struct packet_view *out)
{
    memset(out, 0, sizeof(*out));
    uint32_t pkt_len = rte_pktmbuf_pkt_len(m);
    if (unlikely(pkt_len < sizeof(struct rte_ether_hdr))) return 0;

    uint8_t *base = rte_pktmbuf_mtod(m, uint8_t *);
    struct rte_ether_hdr *eth = (struct rte_ether_hdr *)base;
    uint16_t ether_type = rte_be_to_cpu_16(eth->ether_type);
    uint32_t l2_len = sizeof(struct rte_ether_hdr);

    /* Support one or two VLAN tags. */
    for (int i = 0; i < 2; i++) {
        if (ether_type == RTE_ETHER_TYPE_VLAN || ether_type == RTE_ETHER_TYPE_QINQ) {
            if (pkt_len < l2_len + sizeof(struct rte_vlan_hdr)) return 0;
            struct rte_vlan_hdr *vh = (struct rte_vlan_hdr *)(base + l2_len);
            ether_type = rte_be_to_cpu_16(vh->eth_proto);
            l2_len += sizeof(struct rte_vlan_hdr);
        }
    }

    if (ether_type != RTE_ETHER_TYPE_IPV4) return 0;
    if (pkt_len < l2_len + sizeof(struct rte_ipv4_hdr)) return 0;

    struct rte_ipv4_hdr *ip4 = (struct rte_ipv4_hdr *)(base + l2_len);
    uint8_t ihl = ip4->version_ihl & RTE_IPV4_HDR_IHL_MASK;
    uint32_t ip_hlen = (uint32_t)ihl * RTE_IPV4_IHL_MULTIPLIER;
    if (ip_hlen < sizeof(struct rte_ipv4_hdr)) return 0;
    if (pkt_len < l2_len + ip_hlen) return 0;
    if (ip4->next_proto_id != IPPROTO_UDP) return 0;

    uint32_t udp_off = l2_len + ip_hlen;
    if (pkt_len < udp_off + sizeof(struct rte_udp_hdr)) return 0;

    struct rte_udp_hdr *udp = (struct rte_udp_hdr *)(base + udp_off);
    uint32_t payload_off = udp_off + sizeof(struct rte_udp_hdr);

    out->eth = eth;
    out->ip4 = ip4;
    out->tcp = NULL;
    out->payload = base + payload_off;
    out->packet_len = pkt_len;
    out->l2_len = l2_len;
    out->ip_hlen = ip_hlen;
    out->tcp_hlen = 0;
    out->payload_len = (pkt_len > payload_off) ? (pkt_len - payload_off) : 0;
    out->src_ip = rte_be_to_cpu_32(ip4->src_addr);
    out->dst_ip = rte_be_to_cpu_32(ip4->dst_addr);
    out->src_port = rte_be_to_cpu_16(udp->src_port);
    out->dst_port = rte_be_to_cpu_16(udp->dst_port);
    out->proto = ip4->next_proto_id;
    out->tcp_flags = 0;
    return 1;
}

int dns_extract_qname(const uint8_t *payload, uint32_t payload_len,
                      char *out, size_t out_cap)
{
    if (!payload || !out || out_cap == 0) return 0;

    /* DNS header: ID(2) FLAGS(2) QDCOUNT(2) ANCOUNT(2) NSCOUNT(2) ARCOUNT(2) */
    if (payload_len < 12) return 0;
    uint16_t qdcount = ((uint16_t)payload[4] << 8) | payload[5];
    if (qdcount == 0) return 0;

    uint32_t pos = 12;
    size_t out_len = 0;
    int first_label = 1;

    while (pos < payload_len) {
        uint8_t label_len = payload[pos];
        if (label_len == 0) {
            pos += 1;
            break; /* end of QNAME */
        }
        if (label_len & 0xC0) return 0; /* compression pointer: not expected in a Question QNAME */
        if (pos + 1 + label_len > payload_len) return 0; /* truncated */

        if (!first_label) {
            if (out_len + 1 >= out_cap) return 0;
            out[out_len++] = '.';
        }
        if (out_len + label_len >= out_cap) return 0;
        memcpy(out + out_len, payload + pos + 1, label_len);
        out_len += label_len;
        first_label = 0;

        pos += 1 + label_len;
    }

    if (first_label) return 0; /* zero-length QNAME (root) -- nothing to classify */
    out[out_len] = '\0';
    return 1;
}
