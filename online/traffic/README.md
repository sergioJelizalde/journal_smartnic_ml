# online/traffic/ — traffic generation for live experiments

`pktgen.txt` collects the commands used on the traffic-generator node (DPDK Pktgen and the
latency generator) and on the DPU host (tmfifo address, hugepages) during live runs. The
generator node sends through the BlueField-3, which runs `online/` and forwards the traffic back.
