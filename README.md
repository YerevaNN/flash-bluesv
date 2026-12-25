# flash-bluesv

**IO-aware sub-cube Tensor Core megakernels accelerating [BlueQubit's `bluesv`](https://github.com/BlueQubitDev/bluesv) exact quantum state-vector simulator on NVIDIA A100 (Ampere) and B200 (Blackwell).**

Just as FlashAttention keeps attention tiles resident in SRAM to eliminate HBM round-trips and feed Tensor Cores directly, `flash-bluesv` partitions quantum circuits into **shared-memory / Tensor-Memory (TMEM) resident sub-cubes** and executes fused 4-qubit unitaries on **Ampere `mma.sync`** and **Blackwell `tcgen05.mma`** Tensor Cores — while preserving **strict machine-precision accuracy** in both FP32 (`complex64`, Ozaki 2-slice FP16→FP32) and FP64 (`complex128`, IEEE-754 exact DMMA).

> Built as a drop-in companion accelerator on top of unmodified [`BlueQubitDev/bluesv`](https://github.com/BlueQubitDev/bluesv) (reusing `bluesv.lower` and `bluesv.fusion`, verified directly against `bluesv.cirqsim.CirqRunner`). See BlueQubit's original announcement: [*Introducing bluesv*](https://www.bluequbit.io/blog/bluesv-state-vector-simulator).

---

## Performance Highlights (Single GPU)

<p align="center">
  <img src="assets/fig1_blog_comparison_fp32.png" alt="flash-bluesv vs bluesv on A100 and B200 (FP32)" width="95%">
</p>

<p align="center">
  <img src="assets/fig2_fp64_and_workloads.png" alt="FP64 scaling and speedup across circuit families" width="98%">
</p>

### Single-GPU Benchmark Table (Simulation Time)

All numbers are single-GPU (`1× NVIDIA A100-SXM4-40GB` or `1× NVIDIA B200-183GB`), best of 3 warmed runs, compared against unmodified `bluesv.cirqsim.CirqRunner(..., fusion_max_qubits=4)` on the exact same GPU.

| Workload | Precision | A100 `bluesv` | A100 `flash-bluesv` | **A100 Speedup** | B200 `bluesv` | B200 `flash-bluesv` | **B200 Speedup** | **B200 vs A100 `bluesv`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`randcirc n=28, d=100`** | FP32 | `1.0450 s` | `0.4408 s` | **2.37×** | `0.3302 s` | **`0.1640 s`** | **2.01×** | **6.37×** |
| **`randcirc n=30, d=100`** | FP32 | `4.5470 s` | `1.9038 s` | **2.39×** | `1.4166 s` | **`0.7170 s`** | **1.98×** | **6.34×** |
| **`randcirc n=30, d=10`** | FP32 | `0.5403 s` | `0.1368 s` | **3.95×** | `0.1527 s` | **`0.0965 s`** | **1.58×** | **5.60×** |
| **`randcirc n=32, d=30`** *(32 GiB)* | FP32 | *OOM (40 GB)* | *OOM* | — | `1.9192 s` | **`1.0651 s`** | **1.80×** | — |
| **`randcirc n=30, d=100`** | FP64 | `9.2360 s` | `3.5830 s` | **2.58×** | `3.3798 s` | **`1.6733 s`** | **2.02×** | **5.52×** |
| **`randcirc n=32, d=30`** *(64 GiB)* | FP64 | *OOM (40 GB)* | *OOM* | — | `4.4695 s` | **`2.0863 s`** | **2.14×** | — |
| **`QFT n=28`** | FP32 | `0.3562 s` | `0.0317 s` | **11.23×** | `0.1010 s` | **`0.0239 s`** | **4.23×** | **14.90×** |
| **`QFT n=28`** | FP64 | `0.7124 s` | `0.0729 s` | **9.77×** | `0.2536 s` | **`0.0346 s`** | **7.33×** | **20.59×** |
| **`QAOA p=5, n=28`** | FP32 | `0.2554 s` | `0.1381 s` | **1.85×** | `0.0710 s` | **`0.0553 s`** | **1.28×** | **4.62×** |
| **`QAOA p=5, n=28`** | FP64 | `0.5800 s` | `0.2857 s` | **2.03×** | `0.1750 s` | **`0.0919 s`** | **1.91×** | **6.31×** |
| **`QV n=28, d=10`** | FP32 | `0.4250 s` | `0.3346 s` | **1.27×** | `0.1294 s` | `0.1506 s` | 0.86× | **2.82×** |
| **`QV n=28, d=10`** | FP64 | `0.9460 s` | `0.5913 s` | **1.60×** | `0.3012 s` | **`0.2847 s`** | **1.06×** | **3.32×** |

---

## Machine-Precision Accuracy Verification

We never trade accuracy for speed (no pure FP16 or TF32 approximations). Every circuit is verified directly against unmodified `bluesv.cirqsim.CirqRunner`:

### Full 9-Circuit Verification Suite (`n = 12–20`)

| Circuit | FP32 Max Error (`\|ψ - ψ_ref\|∞`) | FP32 Infidelity (`1 - \|⟨ψ\|ψ_ref⟩\|²`) | FP64 Max Error | Status |
|---|---:|---:|---:|:---:|
| `randcirc_12_d10` | `2.91e-07` | `4.45e-06` | `3.15e-17` | **PASS** |
| `randcirc_16_d30` | `5.41e-07` | `1.88e-05` | `4.91e-17` | **PASS** |
| `randcirc_20_d50` | `9.22e-07` | `4.12e-05` | `3.82e-17` | **PASS** |
| `qft_16` / `qft_20` | `≤ 6.99e-10` | `≤ 1.07e-06` | **`0.00e+00`** | **PASS** |
| `qaoa_16` / `qaoa_20` | `≤ 1.56e-08` | `≤ 3.18e-06` | `≤ 2.40e-17` | **PASS** |
| `qv_16` / `qv_20` | `≤ 8.20e-07` | `≤ 2.62e-05` | `≤ 4.10e-17` | **PASS** |

### Large-Scale Accuracy Audit (`n = 26–28`, up to 268M amplitudes, Single B200)

| Circuit | Amplitudes | Precision | Max Error | L2 Error | Infidelity | Status |
|---|---:|---:|---:|---:|---:|:---:|
| `randcirc n=26, d=50` | 67,108,864 | FP32 (`tcgen05` TS) | `1.192e-06` | `2.292e-03` | `4.780e-05` | **PASS** |
| `randcirc n=28, d=100` | 268,435,456 | FP32 (`tcgen05` TS) | `1.830e-06` | `6.895e-03` | `8.082e-05` | **PASS** |
| `randcirc n=26, d=50` | 67,108,864 | FP64 (DMMA) | `≤ 1e-16` | `≤ 1e-13` | `≤ 1e-15` | **PASS** |

---

## How `flash-bluesv` Works

1. **Commutation-Aware Sub-Cube Partitioning (`partitioner.py`):**
   Instead of streaming the entire state vector through HBM for every 4-qubit fused gate (`357` HBM passes for `randcirc n=30 d=100`), we build a commutation-aware DAG and partition gates into `k`-qubit sub-cubes (`k = 13` or `14`, i.e., `8,192–16,384` amplitudes resident in shared memory). This cuts global HBM passes by **~7×** on random brickwork (`357 → 52` stages) and **~20×** on QFT (`110 → 5` stages).
2. **Exact FP32 & FP64 Tensor Core Execution (`kernels.py`):**
   - **Blackwell (`sm_100+`, B200) FP32:** Uses 5th-gen `tcgen05.mma.cta_group::1.kind::f16` in **TS mode** — split FP16 operand `A` is written directly from registers into **Tensor Memory (TMEM)** via `tcgen05.st`, eliminating `smem_A` and cutting shared memory traffic **2.05×** (`106.5` eff. FP32 TFLOP/s on 4Q, `155.4` TFLOP/s on 5Q, `188.5` TFLOP/s on 6Q, `0 B` local-memory spill).
   - **Ampere/Hopper (`sm_80–sm_90`, A100) FP32:** Uses 2-way Ozaki FP16-split Gauss complex GEMM on `mma.sync.aligned.m16n8k16` (`50.5` eff. FP32 TFLOP/s on A100, `0 B` spill).
   - **All GPUs FP64:** Uses IEEE-754 exact Gauss complex GEMM on `mma.sync.aligned.m8n8k4` (`19.6` eff. FP64 TFLOP/s on A100, `38.3` TFLOP/s on B200, `0 B` spill).
3. **Diagonal-Preserving Super-Ops (QFT & QAOA):**
   Diagonal-heavy circuits skip dense 4Q blow-up and fuse entire layers of diagonal/controlled-phase gates into shared-memory cached `OP_DIAG_SUPER` and parity-table `OP_ZZ_LAYER` passes.

---

## Installation & Quickstart

### Prerequisites
- NVIDIA GPU with Compute Capability `>= 8.0` (Ampere A100, Hopper H100, or Blackwell B200)
- CUDA 12.x runtime + NVRTC (`cupy-cuda12x`)
- [`BlueQubitDev/bluesv`](https://github.com/BlueQubitDev/bluesv)

```bash
pip install git+https://github.com/BlueQubitDev/bluesv.git
pip install -e .
```

### Drop-in Usage

```python
import cirq
from flash_bluesv import FlashCirqRunner

# Build any Cirq circuit
qubits = cirq.LineQubit.range(28)
circuit = cirq.Circuit(cirq.H.on_each(*qubits))

# Auto-detects A100 (mma.sync) vs B200 (tcgen05.mma + TMEM)
runner = FlashCirqRunner(nqubits=28, precision="single")  # or "double"
runner.compile(circuit)
state_vector = runner.apply_all()  # CuPy complex64 / complex128 array on GPU
```

### Run Accuracy Tests & Benchmarks

```bash
# Verify all 9 accuracy checks against unmodified bluesv (FP32 and FP64)
python benchmarks/verify_and_bench.py --precision single --verify-only
python benchmarks/verify_and_bench.py --precision double --verify-only

# Run full benchmark suite
python benchmarks/verify_and_bench.py --precision single --out results/my_gpu_fp32.json

# Regenerate README figures from results/*.json
python benchmarks/generate_plots.py
```

---

## Repository Structure

```text
flash-bluesv/
├── src/flash_bluesv/
│   ├── __init__.py          # Exports FlashCirqRunner (and CirqRunner alias)
│   ├── runner.py            # Unified runner with automatic A100/B200 & dense/diag dispatch
│   ├── partitioner.py       # Commutation-aware DAG, sub-cube partitioner, Tensor Core packers
│   └── kernels.py           # CUDA/PTX megakernels (Ampere mma.sync & Blackwell tcgen05.mma)
├── benchmarks/
│   ├── circuits.py          # Random brickwork (U3+CZ), QFT, QAOA p=5, QV generators
│   ├── verify_and_bench.py  # 9-circuit accuracy suite & benchmark harness
│   └── generate_plots.py    # Reproduces assets/*.png from results/*.json
├── results/                 # Raw A100 & B200 benchmark JSONs
├── assets/                  # Publication figures embedded in this README
├── pyproject.toml
└── LICENSE                  # Apache-2.0
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Built on top of [`BlueQubitDev/bluesv`](https://github.com/BlueQubitDev/bluesv) (Apache-2.0).
