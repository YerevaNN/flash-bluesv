# flash-bluesv

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-blue.svg)](LICENSE)

**Source-available IO-aware sub-cube Tensor Core megakernels accelerating [BlueQubit's `bluesv`](https://github.com/BlueQubitDev/bluesv) quantum state-vector simulator on NVIDIA A100 (Ampere) and B200 (Blackwell).**

Just as FlashAttention keeps attention tiles resident in SRAM to eliminate HBM round-trips and feed Tensor Cores directly, `flash-bluesv` partitions quantum circuits into **shared-memory / Tensor-Memory (TMEM) resident sub-cubes** and executes fused 4-qubit unitaries on **Ampere `mma.sync`** and **Blackwell `tcgen05.mma`** Tensor Cores.

It supports three precision modes:
- **`precision="double"` (FP64):** IEEE-754 exact `complex128` via FP64 Tensor Cores (DMMA).
- **`precision="single"` (FP32):** Machine-precision `complex64` via exact 2-slice Ozaki FP16→FP32 Tensor Cores.
- **`precision="half"` (FP16, B200):** Ultrafast scaled `half2` (`4 B/amp`, **4.50×–4.80×** over B200 `bluesv` / **14.5×–15.2×** over A100 `bluesv`, up to **35 qubits / 34.4B amplitudes** on a single B200) via 6-qubit (`m128n128k16`, **812 TFLOP/s**) Blackwell Tensor Core megakernels with **99.998%+ state fidelity** on 100-depth random circuits.

> Built as a drop-in companion accelerator on top of unmodified [`BlueQubitDev/bluesv`](https://github.com/BlueQubitDev/bluesv) (reusing `bluesv.lower` and `bluesv.fusion`, verified directly against `bluesv.cirqsim.CirqRunner`). See BlueQubit's original post: [*Introducing bluesv*](https://www.bluequbit.io/blog/bluesv-state-vector-simulator).

---

## Performance Highlights (Single GPU)

<p align="center">
  <img src="assets/fig1_blog_comparison_fp32.png" alt="flash-bluesv vs bluesv on A100 and B200" width="95%">
</p>

<p align="center">
  <img src="assets/fig2_fp64_and_workloads.png" alt="FP64 scaling and speedup across circuit families" width="98%">
</p>

### Single-GPU Benchmark Table (Simulation Time)

All numbers are single-GPU (`1× NVIDIA A100-SXM4-40GB` or `1× NVIDIA B200-183GB`), best of 3 warmed runs, compared against unmodified `bluesv.cirqsim.CirqRunner(..., fusion_max_qubits=4)` on the exact same GPU.

| Workload | Precision | A100 `bluesv` | A100 `flash-bluesv` | **A100 Speedup** | B200 `bluesv` | B200 `flash-bluesv` | **B200 Speedup** | **B200 vs A100 `bluesv`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`randcirc n=28, d=100`** | FP16 *(vs FP32)* | `1.0450 s` | — | — | `0.3302 s` | **`0.0688 s`** | **4.80×** | **15.19×** |
| **`randcirc n=30, d=100`** | FP16 *(vs FP32)* | `4.5470 s` | — | — | `1.4166 s` | **`0.3147 s`** | **4.50×** | **14.45×** |
| **`randcirc n=32, d=30`** *(16 GiB)* | FP16 *(vs FP32)* | *OOM* | — | — | `1.8459 s` | **`0.4654 s`** | **3.97×** | — |
| **`randcirc n=34, d=30`** *(64 GiB, 17.2B amps)* | FP16 *(vs FP32)* | *OOM* | — | — | `7.8764 s` | **`1.8612 s`** | **4.23×** | — |
| **`randcirc n=35, d=30`** *(128 GiB, 34.4B amps)* | FP16 | *OOM* | — | — | *OOM (256 GiB)* | **`4.8291 s`** | — | — |
| **`randcirc n=28, d=100`** | FP32 | `1.0450 s` | `0.4408 s` | **2.37×** | `0.3302 s` | **`0.1640 s`** | **2.01×** | **6.37×** |
| **`randcirc n=30, d=100`** | FP32 | `4.5470 s` | `1.9038 s` | **2.39×** | `1.4166 s` | **`0.7170 s`** | **1.98×** | **6.34×** |
| **`randcirc n=32, d=30`** *(32 GiB)* | FP32 | *OOM* | *OOM* | — | `1.9192 s` | **`1.0651 s`** | **1.80×** | — |
| **`randcirc n=30, d=100`** | FP64 | `9.2360 s` | `3.5830 s` | **2.58×** | `3.3798 s` | **`1.6733 s`** | **2.02×** | **5.52×** |
| **`randcirc n=32, d=30`** *(64 GiB)* | FP64 | *OOM* | *OOM* | — | `4.4695 s` | **`2.0863 s`** | **2.14×** | — |
| **`QFT n=28`** | FP32 | `0.3562 s` | `0.0317 s` | **11.23×** | `0.1010 s` | **`0.0239 s`** | **4.23×** | **14.90×** |
| **`QFT n=28`** | FP64 | `0.7124 s` | `0.0729 s` | **9.77×** | `0.2536 s` | **`0.0346 s`** | **7.33×** | **20.59×** |
| **`QAOA p=5, n=28`** | FP32 | `0.2554 s` | `0.1381 s` | **1.85×** | `0.0710 s` | **`0.0553 s`** | **1.28×** | **4.62×** |
| **`QAOA p=5, n=28`** | FP64 | `0.5800 s` | `0.2857 s` | **2.03×** | `0.1750 s` | **`0.0919 s`** | **1.91×** | **6.31×** |
| **`QV n=28, d=10`** | FP32 | `0.4250 s` | `0.3346 s` | **1.27×** | `0.1294 s` | `0.1506 s` | 0.86× | **2.82×** |
| **`QV n=28, d=10`** | FP64 | `0.9460 s` | `0.5913 s` | **1.60×** | `0.3012 s` | **`0.2847 s`** | **1.06×** | **3.32×** |

### Large-Scale Single-B200 Scaling (`n = 31–35`, `randcirc`, `depth = 30`)

| Qubits ($n$) | Amplitudes | FP16 Size | FP32 Size | B200 `bluesv` (FP32) | B200 `flash-bluesv` (FP32) | **B200 `flash-bluesv` (FP16)** |
|---:|---:|---:|---:|---:|---:|---:|
| **31** | 2.15B | 8 GiB | 16 GiB | `0.8877 s` | `0.4628 s` (**1.92×**) | **`0.2278 s`** (**3.90×**) |
| **32** | 4.29B | 16 GiB | 32 GiB | `1.8459 s` | `1.0717 s` (**1.72×**) | **`0.4654 s`** (**3.97×**) |
| **33** | 8.59B | 32 GiB | 64 GiB | `3.7829 s` | `1.9545 s` (**1.94×**) | **`1.0264 s`** (**3.69×**) |
| **34** | 17.18B | 64 GiB | 128 GiB | `7.8764 s` | `4.2439 s` (**1.86×**) | **`1.8612 s`** (**4.23×**) |
| **35** | **34.36B** | **128 GiB** | *256 GiB* | *OOM* | *OOM* | **`4.8291 s`** *(16 stages)* |

---

## Accuracy Verification

Every mode is verified directly against unmodified `bluesv.cirqsim.CirqRunner`.

### Exact Modes: FP32 & FP64 (9-Circuit Suite + Large-Scale Audit)

| Circuit | FP32 Max Error (`\|ψ - ψ_ref\|∞`) | FP32 Infidelity (`1 - F`) | FP64 Max Error | Status |
|---|---:|---:|---:|:---:|
| `randcirc_12_d10` | `2.91e-07` | `4.45e-06` | `3.15e-17` | **PASS** |
| `randcirc_16_d30` | `5.41e-07` | `1.88e-05` | `4.91e-17` | **PASS** |
| `randcirc_20_d50` | `9.22e-07` | `4.12e-05` | `3.82e-17` | **PASS** |
| `randcirc_26_d50` *(67.1M amps)* | `1.19e-06` | `4.78e-05` | `≤ 1e-16` | **PASS** |
| `randcirc_28_d100` *(268.4M amps)* | `1.83e-06` | `8.08e-05` | — | **PASS** |
| `qft_16` / `qft_20` | `≤ 6.99e-10` | `≤ 1.07e-06` | **`0.00e+00`** | **PASS** |
| `qaoa_16` / `qaoa_20` | `≤ 1.56e-08` | `≤ 3.18e-06` | `≤ 2.40e-17` | **PASS** |
| `qv_16` / `qv_20` | `≤ 8.20e-07` | `≤ 2.62e-05` | `≤ 4.10e-17` | **PASS** |

### Fast Mode: FP16 (`precision="half"`, B200)

FP16 stores the state vector as scaled `half2` (`S = 2^min(14, n//2)` keeps amplitudes $O(1)$ to prevent FP16 subnormal underflow even at 34 qubits) and accumulates in FP32 inside TMEM.

| Circuit | State Fidelity ($F$) | Infidelity ($1 - F$) | Prob. TVD | Linear XEB (vs exact) |
|---|---:|---:|---:|---:|
| `randcirc n=16, d=10` | `0.999998` | `1.61e-06` | `0.0006` | `4.7383` (`4.7385`) |
| `randcirc n=20, d=100` | `0.999981` | `1.87e-05` | `0.0022` | `1.0000` (`1.0000`) |
| `randcirc n=26, d=100` | `0.999976` | `2.44e-05` | `0.0025` | `1.0007` (`1.0007`) |
| `randcirc n=28, d=100` *(268.4M amps)* | **`0.999983`** | **`1.66e-05`** | **`0.0021`** | **`1.0006` (`1.0006`)** |

*When to use FP16:* Ideal for random circuit sampling (XEB), hardware/MPS validation, and 34–35-qubit single-GPU runs where 99.998%+ fidelity and ~0.21% TVD are far tighter than experimental or tensor-network noise. Use `precision="single"` or `"double"` for high-precision phase estimation or quantum chemistry.

---

## How `flash-bluesv` Works

1. **Commutation-Aware Sub-Cube Partitioning (`partitioner.py`):**
   Partitions fused gates into `k`-qubit sub-cubes (`k = 13`–`15`, i.e., `8,192–32,768` amplitudes resident in shared memory), cutting global HBM passes by **~7×–10×** on random brickwork (`357 → 37–52` stages) and **~20×** on QFT (`110 → 5` stages).
2. **Native Ampere & Blackwell Tensor Core Kernels (`kernels.py`):**
   - **Blackwell (`sm_100a`, B200):** Uses 5th-gen `tcgen05.mma.cta_group::1.kind::f16` in **TS mode** — operand `A` is written directly from registers into **Tensor Memory (TMEM)** via `tcgen05.st`, eliminating `smem_A` and cutting SMEM traffic **2.05×** (`0 B` spill). In FP16 mode, all 512 TMEM columns are double-buffered to execute fused **6-qubit (`64×64`, `m128n128k16`)** unitaries at **812 TFLOP/s** (automatically switching to 4-qubit fusion at `n ≥ 35` to minimize HBM passes on 128 GiB state vectors).
   - **Ampere/Hopper (`sm_80–sm_90`, A100):** Uses zero-spill 2-way Ozaki Gauss `mma.sync.m16n8k16` for FP32 (`50.5` eff. TFLOP/s) and IEEE-754 exact `mma.sync.m8n8k4` DMMA for FP64 (`19.6` TFLOP/s on A100, `38.3` TFLOP/s on B200).
3. **Diagonal-Preserving Super-Ops (QFT & QAOA):**
   Fuses entire layers of diagonal/controlled-phase gates into shared-memory cached `OP_DIAG_SUPER` and parity-table `OP_ZZ_LAYER` passes.

---

## Supported GPUs & Precision Modes

| GPU Architecture | Tested Hardware | Supported Precisions | Tensor Core Backend |
|---|---|---|---|
| **Ampere / Hopper** (`sm_80`–`sm_90`) | `1× NVIDIA A100-SXM4-40GB` | `"double"` (FP64), `"single"` (FP32) | `mma.sync` (`m8n8k4` DMMA, 2-slice Ozaki `m16n8k16`) |
| **Blackwell** (`sm_100a`) | `1× NVIDIA B200-183GB` | `"double"` (FP64), `"single"` (FP32), `"half"` (FP16) | `tcgen05.mma` + TMEM (`m128n128k16` 6Q FP16, `m64n64k16` Ozaki FP32, DMMA FP64) |

*Requirements:* Linux with NVIDIA CUDA 12.x (`cupy-cuda12x>=13.0`), Python ≥ 3.10. Blackwell `precision="half"` requires CUDA 12.8+ / NVRTC with `sm_100a` support and `n ≥ 13` qubits.

## Installation & Quickstart

```bash
# 1. Install external upstream bluesv (Apache-2.0)
pip install git+https://github.com/BlueQubitDev/bluesv.git

# 2. Install flash-bluesv (add [plots] to regenerate README figures)
pip install -e .
# or: pip install -e ".[plots]"
```

```python
import cirq
from flash_bluesv import FlashCirqRunner

qubits = cirq.LineQubit.range(28)
circuit = cirq.Circuit(cirq.H.on_each(*qubits))

# Auto-detects A100 (mma.sync) vs B200 (tcgen05.mma + TMEM)
runner = FlashCirqRunner(nqubits=28, precision="single")  # "double", "single", or "half" (B200)
runner.compile(circuit)
state_vector = runner.apply_all()  # for precision="half", call runner.to_complex64() to read out
```

### Run Accuracy Tests & Benchmarks

```bash
# Verify accuracy against unmodified bluesv (9-circuit suite)
python benchmarks/verify_and_bench.py --precision single --verify-only
python benchmarks/verify_and_bench.py --precision double --verify-only
python benchmarks/verify_and_bench.py --precision half --verify-only  # Blackwell (B200) only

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
│   ├── runner.py            # Unified runner (auto-dispatches A100/B200, FP64/FP32/FP16, dense/diag)
│   ├── partitioner.py       # Commutation-aware DAG, sub-cube partitioners, Tensor Core packers
│   └── kernels.py           # CUDA/PTX megakernels (Ampere mma.sync & Blackwell tcgen05.mma)
├── benchmarks/
│   ├── circuits.py          # Random brickwork (U3+CZ), QFT, QAOA p=5, QV generators
│   ├── verify_and_bench.py  # 9-circuit accuracy suite & benchmark harness
│   └── generate_plots.py    # Reproduces assets/*.png from results/*.json
├── results/                 # Raw A100 & B200 benchmark JSONs
├── assets/                  # Publication figures embedded in this README
├── pyproject.toml
├── NOTICE                   # Required copyright & upstream attribution notice
└── LICENSE                  # PolyForm Noncommercial 1.0.0
```

## License

`flash-bluesv` is **source-available** software (not open source). All YerevaNN-owned code in this repository is licensed under the **PolyForm Noncommercial License 1.0.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)):

- **Noncommercial use:** Free for academic research, personal study, non-profit organizations, and other noncommercial purposes permitted under the PolyForm Noncommercial License 1.0.0.
- **Commercial use:** Available under a separate commercial license agreement with YerevaNN. For commercial licensing inquiries, please contact **partnerships@yerevann.com**.
- **Upstream attribution:** `flash-bluesv` contains no copied upstream `bluesv` source files; it operates as a companion accelerator on top of external, unmodified [`BlueQubitDev/bluesv`](https://github.com/BlueQubitDev/bluesv), which is installed separately and remains licensed under the **Apache License 2.0**.
