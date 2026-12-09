# offline/training/ — train and export models to C headers

Run these from the repository root; outputs go to `online/models/` by default.

| Script | Output | Used by |
|---|---|---|
| `export_mlp.py` | `online/models/model_mlp.h` | `--model mlp` |
| `export_rf.py` | `online/models/model_rf.h` | `--model rf` |
| `export_bnn.py` | `online/models/model_bnn.h` | `--model bnn` |
| `train_export_hardcoded.py` | `mlp_hardcoded.h` | `online/bench/inference/src/check_hardcoded.c` |
| `export_forest.py` | forest table header | `online/flexio/dpa_inference/dev/flow_ml_model.h` (DPA) |

```bash
pip install -r offline/training/requirements.txt
python3 offline/training/export_mlp.py --csv features.csv --label label --features f0,f1,f2,f3,f4,f5,f6,f7 --hidden 64,32 --epochs 30
```

The input dimension of each exported model must match the traffic profile it serves (8 for
`iot`, 16 for `doh` and `ics`).
