# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Verify machine-precision accuracy and benchmark FlashCirqRunner vs unmodified bluesv."""
import argparse
import json
import time
import numpy as np
import cupy as cp

from bluesv.cirqsim import CirqRunner as BaselineCirqRunner
from flash_bluesv import FlashCirqRunner
from circuits import (
    build_random_circuit,
    build_qft_circuit,
    build_qaoa_circuit,
    build_qv_circuit,
)


def verify_accuracy(precision: str):
    ref_prec = "single" if precision == "half" else precision
    tol_max = 2e-5 if precision == "single" else (1e-12 if precision == "double" else None)
    tol_infid = 1e-4 if precision == "single" else (1e-12 if precision == "double" else 5e-3)

    cases = [
        ("randcirc_12_d10", 12, build_random_circuit(12, 10, seed=42)),
        ("randcirc_16_d30", 16, build_random_circuit(16, 30, seed=42)),
        ("randcirc_20_d50", 20, build_random_circuit(20, 50, seed=42)),
        ("qft_16",          16, build_qft_circuit(16)),
        ("qft_20",          20, build_qft_circuit(20)),
        ("qaoa_16",         16, build_qaoa_circuit(16, p=5, seed=42)),
        ("qaoa_20",         20, build_qaoa_circuit(20, p=5, seed=42)),
        ("qv_16",           16, build_qv_circuit(16, depth=10, seed=42)),
        ("qv_20",           20, build_qv_circuit(20, depth=10, seed=42)),
    ]

    if precision == "half":
        cases = [c for c in cases if c[1] >= 13]

    print(f"\n=== Accuracy Verification (flash-bluesv, precision={precision}) ===", flush=True)
    for name, n, circ in cases:
        base = BaselineCirqRunner(n, precision=ref_prec, fusion_max_qubits=4)
        base.compile(circ)
        sv_ref = base.apply_all()
        cp.cuda.Device().synchronize()

        flash = FlashCirqRunner(n, precision=precision)
        stages = flash.compile(circ)
        sv_out = flash.apply_all()
        sv_got = flash.to_complex64() if precision == "half" else sv_out
        cp.cuda.Device().synchronize()

        diff = sv_got - sv_ref
        max_err = float(cp.max(cp.abs(diff)).get())
        l2_err = float(cp.linalg.norm(diff).get())
        ov = cp.sum(cp.conj(sv_ref) * sv_got)
        infid = abs(1.0 - float(cp.abs(ov).get()) ** 2)
        ok = (infid <= tol_infid) and (tol_max is None or max_err <= tol_max)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:16s} | stages={len(stages):3d} | "
            f"max_err={max_err:.3e} | l2={l2_err:.3e} | infid={infid:.3e}",
            flush=True,
        )
        assert ok, f"Accuracy check failed on {name}: max_err={max_err}, infid={infid}"
        del base, flash, sv_ref, sv_got, diff
        cp.get_default_memory_pool().free_all_blocks()
    print(f"ALL {len(cases)} ACCURACY CHECKS PASSED!", flush=True)


def run_bench(precision: str, out_json: str, repeats: int = 3):
    ref_prec = "single" if precision == "half" else precision
    results = []
    suites = (
        [("randcirc", n, d, build_random_circuit(n, d, seed=1234)) for n in (22, 26, 28, 30) for d in (10, 30, 50, 100)]
        + [("qft", n, 0, build_qft_circuit(n)) for n in (26, 28)]
        + [("qaoa_p5", n, 0, build_qaoa_circuit(n, p=5, seed=1234)) for n in (26, 28)]
        + [("qv", n, 0, build_qv_circuit(n, depth=10, seed=1234)) for n in (26, 28)]
    )

    print(f"\n=== Benchmark: FlashCirqRunner vs bluesv ({precision}) ===", flush=True)
    for suite, n, d, circ in suites:
        base = BaselineCirqRunner(n, precision=ref_prec, fusion_max_qubits=4)
        base.compile(circ)
        base.apply_all(); cp.cuda.Device().synchronize()
        base_times = []
        for _ in range(repeats):
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record(); base.apply_all(); e1.record(); e1.synchronize()
            base_times.append(cp.cuda.get_elapsed_time(e0, e1) / 1000.0)
        base_s = min(base_times)
        del base; cp.get_default_memory_pool().free_all_blocks()

        flash = FlashCirqRunner(n, precision=precision)
        t0 = time.perf_counter()
        stages = flash.compile(circ)
        compile_s = time.perf_counter() - t0
        flash.apply_all(); cp.cuda.Device().synchronize()
        flash_times = []
        for _ in range(repeats):
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record(); flash.apply_all(); e1.record(); e1.synchronize()
            flash_times.append(cp.cuda.get_elapsed_time(e0, e1) / 1000.0)
        flash_s = min(flash_times)
        del flash; cp.get_default_memory_pool().free_all_blocks()

        sp = base_s / flash_s
        results.append({
            "suite": suite, "n": n, "depth": d, "precision": precision,
            "stages": len(stages), "compile_s": round(compile_s, 4),
            "run_s": round(flash_s, 6), "base_s": round(base_s, 6), "speedup": round(sp, 3),
        })
        tag = f"{suite:8s} n={n:2d} d={d:3d}" if d else f"{suite:8s} n={n:2d}      "
        print(f"  {tag} | stages={len(stages):3d} | flash={flash_s:.4f}s vs bluesv={base_s:.4f}s | SPEEDUP={sp:5.2f}x", flush=True)

    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print("Saved:", out_json, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["single", "double", "half"], default="single")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not args.skip_verify:
        verify_accuracy(args.precision)
    if not args.verify_only:
        run_bench(args.precision, args.out)


if __name__ == "__main__":
    main()
