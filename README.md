# Cost-aware flow inference on BlueField-3 DPUs

Code for classifying encrypted flows and detecting intrusions on the Arm cores of an NVIDIA
BlueField-3 DPU. Models are trained offline and served online inside DPDK through SIMD
backends (scalar, NEON, generated microkernels, XNNPACK), with no general-purpose inference
runtime in the data path.

The repository is split by **where the code runs**:

| Folder | Runs on | What it holds |
|---|---|---|
| [`online/`](online/) | BlueField-3 Arm cores (and the DPA) | DPDK inference application, inference and packet-processing microbenchmarks, ONNX Runtime baseline, FlexIO (DPA) programs, DOCA Flow sample, traffic-generator commands, and the C model headers the device code compiles against |
| [`offline/`](offline/) | A training or analysis machine | Training and export scripts that generate the model headers, notebooks, the ONNX pipeline, the x86 CPU baseline benchmark, and plotting scripts |

Datasets, captures, trained weights larger than a header, and benchmark results are not
tracked. Each folder's README says where they go and how to regenerate them.

## Getting only the online part onto a DPU

The DPU needs `online/` only. A partial, sparse clone downloads nothing else:

```bash
git clone --filter=blob:none --sparse https://github.com/sergioJelizalde/journal_smartnic_ml.git
cd journal_smartnic_ml
git sparse-checkout set online
git pull            # later updates
```

Then follow [`online/README.md`](online/README.md) to set up the environment, build and run.

## Model flow

```
offline/training/*.py  ──►  online/models/*.h  ──►  online/ (make)  ──►  BlueField-3
   (train, export)            (C headers)            (DPDK app, benches)
```

## Prior work

This code extends our earlier SmartNIC detectors for IoT attacks (IEEE GLOBECOM 2025
Workshops), encrypted DNS abuse (IEEE BlackSeaCom 2026) and Modbus anomalies (IEEE CCNC 2026
Workshops).
