# offline/bench_x86/ — CPU baseline

Runs the MLP kernels on an x86 host (scalar, AVX2/FMA, XNNPACK) for comparison with the
BlueField-3 numbers from `online/bench/inference/`.

```bash
make all        # build
make run        # build and run; CSVs go to ../results/x86/
```

Set the XNNPACK paths at the top of the `Makefile` if it is not installed system-wide.
