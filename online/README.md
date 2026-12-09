# online/ — data plane on the BlueField-3

Everything in this folder builds and runs on the BlueField-3 DPU (Arm cores, plus the DPA for
`flexio/`). Clone only this folder onto the DPU; see the top-level README.

| Path | What it is |
|---|---|
| `Makefile`, `src/`, `include/` | `smartnic_ad`, the DPDK inference application (one traffic profile and one model kernel, chosen at runtime) |
| `models/` | C model headers compiled into the application and benches. Generated offline by `offline/training/` |
| `env.sh` | Environment for DOCA/DPDK/FlexIO pkg-config paths and 2 MB hugepages |
| `bench/` | Microbenchmarks without live traffic: inference kernels, stateful packet processing, ONNX Runtime baseline. See `bench/README.md` |
| `flexio/` | DPA (FlexIO) programs: packet processor, RPC sample, DPA flow inference |
| `doca_flow/` | DOCA Flow sample comparing match configurations on the embedded switch |
| `traffic/` | Traffic-generator commands (Pktgen, latency generator) for the live experiments |

## Prerequisites (on the DPU)

- BF-Bundle with DOCA 3.x (Ubuntu 24.04). DPDK comes from `/opt/mellanox/dpdk`.
- `build-essential`, `pkg-config`; `meson` and `ninja-build` for `flexio/` and `doca_flow/`;
  `cmake` to build XNNPACK.
- XNNPACK built for aarch64 at `~/XNNPACK` (needed by `--model cnn` and the XNNPACK benches).
  Build without it with `make XNN=0`.

```bash
sudo apt-get install -y build-essential cmake meson ninja-build
git clone --depth 1 https://github.com/google/XNNPACK.git ~/XNNPACK      # tested: commit 026c5e5
cmake -S ~/XNNPACK -B ~/XNNPACK/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DXNNPACK_BUILD_TESTS=OFF -DXNNPACK_BUILD_BENCHMARKS=OFF
ninja -C ~/XNNPACK/build          # about 4,100 steps, roughly 10 minutes on 16 Arm cores

source env.sh        # pkg-config paths + 1024 x 2 MB hugepages (uses sudo)
```

The DPU reaches the internet through its host over the rshim (`tmfifo_net0`) link once the
host forwards and NATs IPv6 for it; then `git clone` and `git pull` work directly on the DPU.

## Build

```bash
make perf            # no logs, timing or feature contracts
make log             # async logging and instrumentation
make XNN=0 perf      # without XNNPACK (no --model cnn)
```

The binary is `build/smartnic_ad`.

## Run examples

DPDK EAL arguments go before `--`, application arguments after it.

IoT TCP profile with the NEON MLP:

```bash
sudo ./build/smartnic_ad -l 0-7 -n 4 -- --profile iot --model mlp --kernel neon --window 8 --port 0 --swap-mac 1 --allow-feature-pad 1
```

DoH/DGA/tunneling profile with async logging on a reserved lcore:

```bash
sudo ./build/smartnic_ad -l 0-7 -n 4 -- --profile doh --model mlp --kernel neon --window 16 --log-mode async --log-file doh_predictions.csv --port 0 --swap-mac 1
```

Modbus profile with a random forest:

```bash
sudo ./build/smartnic_ad -l 0-7 -n 4 -- --profile ics --model rf --ics-window 32 --port 0 --swap-mac 1
```

Binarized network:

```bash
sudo ./build/smartnic_ad -l 0-7 -n 4 -- --profile doh --model bnn --window 16 --port 0 --swap-mac 1
```

DNS names with the CNN, 16 worker cores:

```bash
sudo ./build/smartnic_ad -l 0-16 -n 4 -- --profile dns_cnn --model cnn --main-worker 1 --port 0 --swap-mac 1
```

## Profiles and models

- `--profile iot`: TCP flow statistics for IoT and botnet attacks.
- `--profile doh`: bidirectional TLS Application Data features for DoH, encrypted DGA and DNS tunneling.
- `--profile ics`: Modbus/TCP request-response parsing and sensor-window features.
- `--profile dns_cnn`: UDP/53 DNS QNAME extraction, stateless and per message, for the CNN.
- `--model mlp` (scalar or NEON), `--model rf` (static tree arrays), `--model bnn`
  (XNOR-popcount), `--model cnn` (CharCNN1D distilled from DomURLs-BERT, XNNPACK fp32
  Subgraph API; pairs with `--profile dns_cnn`).

The hot path is worker-local: RX burst, parse, profile feature update, feature-contract check,
normalization, inference, action, TX burst. `make perf` compiles out logging, timing and
contract checks.

### DNS + CNN

`dns_cnn` extracts the QNAME from the Question section of queries and responses and classifies
it with `--model cnn`. Each worker lcore builds its own XNNPACK subgraph and runtime lazily on
its first inference; no XNNPACK object is shared (see the note at the top of `src/infer_cnn.c`).
Before running on hardware, check that `bench/inference/src/check_cnn.c` passes: it compares the
C/XNNPACK predictions with the PyTorch fp32 model on real domains. Int8 (qc8) weights are in
`models/model_cnn_binary_weights_int8.h`.

## Models

`models/model_mlp.h`, `model_rf.h` and `model_bnn.h` are **placeholders**: they compile but are
not trained. Generate real headers with `offline/training/` (run from the repository root):

```bash
python3 offline/training/export_mlp.py --csv features.csv --label label --features f0,...,f7 --hidden 64,32 --epochs 30 --out online/models/model_mlp.h
python3 offline/training/export_rf.py  --csv features.csv --label label --trees 25 --max-depth 8 --out online/models/model_rf.h
python3 offline/training/export_bnn.py --csv features.csv --label label --hidden 64,32 --epochs 30 --out online/models/model_bnn.h
```

The model input dimension must match the profile; the application checks it at startup.
`--allow-feature-pad 1` is for smoke tests only.

## Feature schemas

**IoT TCP (8):** `pkt_size_min`, `pkt_size_max`, `pkt_size_mean`, `iat_min_us`, `iat_max_us`,
`iat_mean_us`, `total_bytes`, `tcp_flag_bits_sum`.

**DoH bidirectional (16):** `client_pkt_max`, `n_client`, `bytes_fraction_client`, `n_server`,
`pkt_fraction_client`, `client_bytes`, `server_pkt_max`, `size_min`, `size_mean`,
`server_pkt_mean`, `direction_switches`, `server_bytes`, `size_max`, `client_pkt_min`,
`server_pkt_min`, `client_pkt_mean`.

**Modbus sensor (16):** `min`, `max`, `mean`, `iat_min_us`, `iat_max_us`, `mean_iat_us`, `range`,
`slope`, `ewma_value`, `ewma_deviation`, `ewma_relative`, `cusum_positive`,
`cusum_negative_abs`, `cusum_max`, `cusum_alarm`, `trend_consistency`.

## Operational notes

- DoH and Modbus request-response matching need symmetric RSS (or flow steering) so both
  directions of a flow reach the same queue. The code canonicalizes the 5-tuple, but the NIC
  must deliver both directions to the same worker.
- The flow table (`src/flow_pool.c`) hands out slots without reclaiming them; at campus arrival
  rates it fills within minutes. Slot recycling and idle eviction are pending.
- The RF kernel uses static arrays and iterative traversal. The BNN kernel masks tail bits, and
  the NEON MLP has scalar tails, so layer sizes need not be multiples of 64 or 4.
