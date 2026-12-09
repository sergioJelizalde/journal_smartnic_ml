# offline/ — training, export and analysis

Everything in this folder runs on a training or analysis machine, never on the DPU. Its
outputs reach the DPU as C headers in `online/models/` or as numbers in plots.

| Path | What it is |
|---|---|
| `training/` | Train and export models to C headers: MLP, random forest, BNN, hard-coded MLP, and the DPA forest |
| `notebooks/` | Feature engineering and training notebooks for the IoT, DoH and Modbus use cases, and result plots |
| `onnx/` | PCAP-to-features and PyTorch-to-ONNX pipeline (see `onnx/README.md`) |
| `bench_x86/` | CPU baseline: the same MLP kernels (scalar, AVX2, XNNPACK) on an x86 host |
| `plots/` | Aggregates benchmark CSVs into one summary table |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt
```

## Data and results

Datasets, captures and benchmark results are not tracked. Put datasets under `offline/data/`
and benchmark CSVs under `offline/results/` (both ignored by git). The notebooks read their
input paths from the first cell; adjust them to your machine.
