# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unified FlashCirqRunner: IO-aware sub-cube Tensor Core megakernel simulator.

Automatically selects the optimal backend for the current GPU and circuit:
- Blackwell (sm_100+) FP32 dense circuits: tcgen05.mma + TMEM TS-mode (k=14, 512 thr/CTA, 0 B spill)
- Ampere/Hopper (sm_80-sm_90) FP32 dense circuits: mma.sync Gauss Ozaki FP16->FP32 (k=13, 0 B spill)
- All GPUs FP64 dense circuits: IEEE-754 exact mma.sync DMMA m8n8k4 (k=12, 0 B spill)
- Diagonal-heavy circuits (QFT, QAOA): OP_DIAG_SUPER + OP_ZZ_LAYER + PAIR_1Q lightweight sub-cube kernel
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import cupy as cp

from bluesv.lower import lower_circuit
from bluesv.fusion import fuse as bluesv_fuse

from flash_bluesv.partitioner import (
    _DIAG_ATOL,
    BMAP_DTYPE,
    DIAG_OP_DTYPE,
    OP_DESC_DTYPE,
    TC4_OP_DTYPE,
    TC6_OP_DTYPE,
    GateNode,
    embed_to_4q,
    embed_to_6q,
    is_diagonal_dominated,
    is_zz_like,
    pack_u16_fp16,
    pack_u16_gauss,
    pack_u16_tcgen05,
    pack_u64_fp16,
    partition_subcubes,
    partition_subcubes_dense,
    split_controls,
)
from flash_bluesv.kernels import (
    get_amp_kernel,
    get_blackwell_fp16_6q_kernel,
    get_blackwell_fp16_kernel,
    get_blackwell_tc_kernel,
    smem_bytes_amp,
    smem_bytes_bw,
    smem_bytes_bw_fp16,
)


def _device_cc() -> int:
    try:
        return int(cp.cuda.Device().compute_capability)
    except Exception:
        return 80


@dataclass
class CompiledStage:
    kind: str  # "tc4q_bw", "tc4q_amp", or "general"
    k_total: int
    n_ops: int
    ops_dev: cp.ndarray
    params_dev: cp.ndarray
    tc_u_dev: cp.ndarray
    diag_dev: cp.ndarray
    zz_edges_dev: cp.ndarray
    bmap_np: np.ndarray
    grid: int
    nt: int
    smem_bytes: int


def _compile_stage(
    loc_qubits: List[int],
    gate_nodes: List[GateNode],
    nqubits: int,
    dtype,
    nt_tc: int,
    nt_gen: int,
    is_diag_dom: bool,
    use_blackwell_ts: bool,
) -> CompiledStage:
    k_total = len(loc_qubits)
    loc_map = {q: i for i, q in enumerate(loc_qubits)}
    ext_qubits = [q for q in range(nqubits) if q not in loc_map]
    is_f32 = dtype == np.complex64

    n_low = 0
    while n_low < k_total and loc_qubits[n_low] == n_low:
        n_low += 1
    hi_start = -1
    if n_low < k_total:
        hi = loc_qubits[n_low:]
        if all(hi[i] == hi[0] + i for i in range(len(hi))):
            hi_start = hi[0]

    bmap = np.zeros(1, dtype=BMAP_DTYPE)
    bmap["n_ext"][0] = len(ext_qubits)
    for i, q in enumerate(ext_qubits):
        bmap["ext_pos"][0, i] = q
    for i, q in enumerate(loc_qubits):
        bmap["loc_pos"][0, i] = q
    bmap["n_low_contig"][0] = n_low
    bmap["hi_contig_start"][0] = hi_start

    can_tc4q = (
        (not is_diag_dom)
        and k_total >= 4
        and all(
            len(nd.controls) == 0 and all(q in loc_map for q in nd.targets) and len(nd.targets) <= 4
            for nd in gate_nodes
        )
    )

    # Path 1: Blackwell sm_100a tcgen05.mma + TMEM TS mode (FP32, k in {12, 13, 14})
    if can_tc4q and is_f32 and use_blackwell_ts and k_total in (12, 13, 14):
        op_list = []
        b_chunks = []
        b_off = 0
        for nd in gate_nodes:
            if len(nd.targets) == 4:
                mat16 = nd.matrix
                lt = tuple(loc_map[q] for q in nd.targets)
            else:
                mat16, lt = embed_to_4q(nd, loc_map, k_total)
            st = sorted(lt)
            b_chunks.append(pack_u16_tcgen05(mat16))
            op_list.append((b_off, lt[0], lt[1], lt[2], lt[3], st[0], st[1], st[2], st[3]))
            b_off += 2048

        _, nt_bw, smem_bw = get_blackwell_tc_kernel(k_total)
        ops_np = np.array(op_list, dtype=TC4_OP_DTYPE)
        b_np = np.concatenate(b_chunks) if b_chunks else np.zeros(2048, dtype=np.float16)
        return CompiledStage(
            kind="tc4q_bw",
            k_total=k_total,
            n_ops=len(op_list),
            ops_dev=cp.asarray(ops_np),
            params_dev=cp.zeros(1, dtype=dtype),
            tc_u_dev=cp.asarray(b_np),
            diag_dev=cp.zeros(1, dtype=DIAG_OP_DTYPE),
            zz_edges_dev=cp.zeros(1, dtype=np.int32),
            bmap_np=bmap,
            grid=1 << (nqubits - k_total),
            nt=nt_bw,
            smem_bytes=smem_bw,
        )

    # Path 2: Ampere/Hopper/Blackwell mma.sync (Gauss Ozaki FP32 or IEEE-754 exact DMMA FP64)
    if can_tc4q:
        tc_ops = []
        tc_chunks = []
        param_chunks = []
        off = 0
        for nd in gate_nodes:
            if len(nd.targets) == 4:
                mat16 = nd.matrix
                lt = tuple(loc_map[q] for q in nd.targets)
            else:
                mat16, lt = embed_to_4q(nd, loc_map, k_total)
            st = sorted(lt)
            if is_f32:
                packed = pack_u16_gauss(mat16)
                tc_chunks.append(packed)
                tc_ops.append((off, lt[0], lt[1], lt[2], lt[3], st[0], st[1], st[2], st[3]))
                off += packed.size
            else:
                m_flat = mat16.astype(dtype).reshape(-1)
                param_chunks.append(m_flat)
                tc_ops.append((off, lt[0], lt[1], lt[2], lt[3], st[0], st[1], st[2], st[3]))
                off += m_flat.size

        ops_np = np.array(tc_ops, dtype=TC4_OP_DTYPE)
        params_np = np.concatenate(param_chunks).astype(dtype) if param_chunks else np.zeros(1, dtype=dtype)
        tc_np = np.concatenate(tc_chunks).astype(np.uint32) if tc_chunks else np.zeros(1, dtype=np.uint32)
        return CompiledStage(
            kind="tc4q_amp",
            k_total=k_total,
            n_ops=len(tc_ops),
            ops_dev=cp.asarray(ops_np),
            params_dev=cp.asarray(params_np),
            tc_u_dev=cp.asarray(tc_np),
            diag_dev=cp.zeros(1, dtype=DIAG_OP_DTYPE),
            zz_edges_dev=cp.zeros(1, dtype=np.int32),
            bmap_np=bmap,
            grid=1 << (nqubits - k_total),
            nt=nt_tc,
            smem_bytes=smem_bytes_amp("tc4q", dtype, k_total),
        )

    # Path 3: General / Diagonal-Heavy Sub-Cube Kernel (QFT, QAOA, controlled gates)
    op_list = []
    param_chunks = []
    param_offset = 0
    diag_list = []
    zz_edges_list = []
    pending_diags = []
    pending_zz: List[Tuple[int, int]] = []
    pending_zz_key: Optional[Tuple[complex, complex]] = None
    pending_1q = []

    def emit_op(opcode, poff, tcoff, ndiag, qs, lcm, lcv, ecm, ecv):
        q_arr = np.zeros(5, dtype=np.int32)
        sq_arr = np.zeros(5, dtype=np.int32)
        for i, qv in enumerate(qs):
            q_arr[i] = qv
        for i, qv in enumerate(sorted(qs)):
            sq_arr[i] = qv
        op_list.append((
            opcode, poff, tcoff, ndiag, q_arr, sq_arr, lcm, lcv,
            int(ecm & 0xFFFFFFFF), int((ecm >> 32) & 0xFFFFFFFF),
            int(ecv & 0xFFFFFFFF), int((ecv >> 32) & 0xFFFFFFFF),
        ))

    def flush_zz():
        nonlocal pending_zz, pending_zz_key, param_offset
        if not pending_zz:
            return
        ps, pd = pending_zz_key
        ne = len(pending_zz)
        tab = np.array([(ps ** (ne - c)) * (pd ** c) for c in range(ne + 1)], dtype=dtype)
        p_off = param_offset
        param_chunks.append(tab)
        param_offset += ne + 1
        e_off = len(zz_edges_list)
        for q0, q1 in pending_zz:
            zz_edges_list.append(q0 | (q1 << 8))
        emit_op(8, p_off, e_off, ne, (), 0, 0, 0, 0)
        pending_zz = []
        pending_zz_key = None

    def flush_diags():
        nonlocal pending_diags
        flush_zz()
        if pending_diags:
            off = len(diag_list)
            diag_list.extend(pending_diags)
            emit_op(6, off, 0, len(pending_diags), (), 0, 0, 0, 0)
            pending_diags = []

    def flush_1q():
        nonlocal pending_1q, param_offset
        if not pending_1q:
            return
        idx = 0
        while idx + 2 <= len(pending_1q):
            (q0, m0), (q1, m1) = pending_1q[idx], pending_1q[idx + 1]
            mats = np.concatenate([m0.astype(dtype).reshape(-1), m1.astype(dtype).reshape(-1)])
            param_chunks.append(mats)
            emit_op(7, param_offset, 0, 2, (q0, q1), 0, 0, 0, 0)
            param_offset += 8
            idx += 2
        if idx < len(pending_1q):
            q0, m0 = pending_1q[idx]
            param_chunks.append(m0.astype(dtype).reshape(-1))
            emit_op(0, param_offset, 0, 0, (q0,), 0, 0, 0, 0)
            param_offset += 4
        pending_1q = []

    def add_diag(arity, poff, q0, q1, lcm, lcv, ecm, ecv):
        pending_diags.append((
            arity, poff, q0, q1, lcm, lcv,
            int(ecm & 0xFFFFFFFF), int((ecm >> 32) & 0xFFFFFFFF),
            int(ecv & 0xFFFFFFFF), int((ecv >> 32) & 0xFFFFFFFF),
        ))

    for nd in gate_nodes:
        if nd.is_diag and len(nd.targets) == 2 and not all(q in loc_map for q in nd.targets):
            flush_1q()
            diag = np.diag(nd.matrix).astype(dtype)
            t0, t1 = nd.targets
            lcm, lcv, ecm, ecv = split_controls(nd.controls, nd.control_values, loc_map)
            if t0 in loc_map:
                q_loc = loc_map[t0]
                for ext_v, sl in ((0, diag[0:2]), (1, diag[2:4])):
                    if np.allclose(sl, [1.0, 1.0], atol=_DIAG_ATOL):
                        continue
                    param_chunks.append(sl)
                    add_diag(1, param_offset, q_loc, 0, lcm, lcv, ecm | (1 << t1), ecv | (ext_v << t1))
                    param_offset += 2
            else:
                q_loc = loc_map[t1]
                for ext_v, sl in ((0, diag[0::2]), (1, diag[1::2])):
                    if np.allclose(sl, [1.0, 1.0], atol=_DIAG_ATOL):
                        continue
                    param_chunks.append(sl)
                    add_diag(1, param_offset, q_loc, 0, lcm, lcv, ecm | (1 << t0), ecv | (ext_v << t0))
                    param_offset += 2
            continue

        lcm, lcv, ecm, ecv = split_controls(nd.controls, nd.control_values, loc_map)
        lt = tuple(loc_map[q] for q in nd.targets)

        if nd.is_diag and len(lt) <= 2:
            flush_1q()
            if len(lt) == 2 and lcm == 0 and ecm == 0:
                zz = is_zz_like(np.diag(nd.matrix))
                if zz is not None:
                    if pending_zz_key is not None and (
                        abs(zz[0] - pending_zz_key[0]) > _DIAG_ATOL
                        or abs(zz[1] - pending_zz_key[1]) > _DIAG_ATOL
                        or len(pending_zz) >= 64
                    ):
                        flush_zz()
                    pending_zz_key = zz
                    pending_zz.append((lt[0], lt[1]))
                    continue

            if nd.cz_pair is not None and nd.cz_pair[0] in loc_map and nd.cz_pair[1] in loc_map and ecm == 0:
                add_diag(3, 0, loc_map[nd.cz_pair[0]], loc_map[nd.cz_pair[1]], 0, 0, 0, 0)
            else:
                d = np.diag(nd.matrix).astype(dtype)
                param_chunks.append(d)
                if len(lt) == 1:
                    add_diag(1, param_offset, lt[0], 0, lcm, lcv, ecm, ecv)
                    param_offset += 2
                else:
                    add_diag(2, param_offset, lt[0], lt[1], lcm, lcv, ecm, ecv)
                    param_offset += 4
            continue

        flush_diags()
        if len(lt) == 1 and lcm == 0 and ecm == 0:
            q0 = lt[0]
            if any(pq == q0 for pq, _ in pending_1q):
                flush_1q()
            pending_1q.append((q0, nd.matrix))
            continue

        flush_1q()
        m_flat = nd.matrix.astype(dtype).reshape(-1)
        param_chunks.append(m_flat)
        emit_op(len(lt) - 1, param_offset, 0, 0, lt, lcm, lcv, ecm, ecv)
        param_offset += m_flat.size

    flush_1q()
    flush_diags()

    ops_np = np.array(op_list, dtype=OP_DESC_DTYPE)
    params_np = np.concatenate(param_chunks).astype(dtype) if param_chunks else np.zeros(1, dtype=dtype)
    diag_np = np.array(diag_list, dtype=DIAG_OP_DTYPE) if diag_list else np.zeros(1, dtype=DIAG_OP_DTYPE)
    zz_np = np.array(zz_edges_list, dtype=np.int32) if zz_edges_list else np.zeros(1, dtype=np.int32)

    return CompiledStage(
        kind="general",
        k_total=k_total,
        n_ops=len(op_list),
        ops_dev=cp.asarray(ops_np),
        params_dev=cp.asarray(params_np),
        tc_u_dev=cp.zeros(1, dtype=np.uint32),
        diag_dev=cp.asarray(diag_np),
        zz_edges_dev=cp.asarray(zz_np),
        bmap_np=bmap,
        grid=1 << (nqubits - k_total),
        nt=nt_gen,
        smem_bytes=smem_bytes_amp("general", dtype, k_total),
    )


class FlashCirqRunner:
    """Drop-in GPU-accelerated Cirq state-vector simulator built on top of BlueQubit's bluesv.

    Automatically dispatches to:
    - Blackwell (sm_100+) `tcgen05.mma` + TMEM TS mode for FP32 dense circuits
    - Ampere/Hopper `mma.sync` Gauss Ozaki (FP32) and IEEE-754 exact DMMA (FP64)
    - Fused diagonal/ZZ-layer sub-cube kernels for QFT & QAOA
    """

    def __init__(
        self,
        nqubits: int,
        precision: str = "single",
        k_total: Optional[int] = None,
        n_low_contig: Optional[int] = None,
        nt: Optional[int] = None,
        use_blackwell_tcgen05: Optional[bool] = None,
    ):
        self.nqubits = int(nqubits)
        self.precision = precision
        self.cc = _device_cc()
        self.use_blackwell_ts = (self.cc >= 100) if use_blackwell_tcgen05 is None else bool(use_blackwell_tcgen05)

        if precision == "half":
            if not self.use_blackwell_ts:
                raise RuntimeError("precision='half' requires a Blackwell (sm_100+) GPU.")
            self.dtype = np.dtype(np.uint32)  # packed half2 {re, im}
            self.scale = float(1 << min(14, self.nqubits // 2))
            if k_total is None:
                k_total = 15
            self.k_total = min(int(k_total), self.nqubits)
            if n_low_contig is None:
                n_low_contig = 3
            self.n_low_contig = min(int(n_low_contig), self.k_total)
            self.nt_tc = 512
            self.nt_gen = 256
            self.sv = cp.empty(1 << self.nqubits, dtype=cp.uint32)
        else:
            self.dtype = np.dtype(np.complex64 if precision == "single" else np.complex128)
            self.scale = 1.0
            if k_total is None:
                if precision == "single":
                    k_total = 14 if self.use_blackwell_ts else 13
                else:
                    k_total = 12
            self.k_total = min(int(k_total), self.nqubits)

            if n_low_contig is None:
                n_low_contig = 3 if precision == "single" else 2
            self.n_low_contig = min(int(n_low_contig), self.k_total)

            if nt is None:
                self.nt_tc = 512 if precision == "single" else 256
            else:
                self.nt_tc = int(nt)
            self.nt_gen = 256
            self.sv = cp.empty(1 << self.nqubits, dtype=self.dtype)

        self.stages: List[CompiledStage] = []
        self.measured = []

    def compile(self, circuit):
        raw_ops, self.measured = lower_circuit(circuit, self.nqubits, np.dtype(np.complex128), fusion_max_qubits=0)
        if self.precision == "half":
            use_6q = self.nqubits <= 34 and self.k_total >= 13
            max_q = 6 if use_6q else 4
            ops_fq = bluesv_fuse(raw_ops, self.nqubits, max_qubits=max_q, dtype=np.dtype(np.complex128))
            raw_stages = partition_subcubes_dense(ops_fq, self.nqubits, self.k_total, self.n_low_contig)
            self.stages = []
            for loc_q, g_nodes in raw_stages:
                k = len(loc_q)
                loc_map = {q: i for i, q in enumerate(loc_q)}
                ext_q = [q for q in range(self.nqubits) if q not in loc_map]
                n_low = 0
                while n_low < k and loc_q[n_low] == n_low:
                    n_low += 1
                hi_start = -1
                if n_low < k:
                    hi = loc_q[n_low:]
                    if all(hi[i] == hi[0] + i for i in range(len(hi))):
                        hi_start = hi[0]
                bmap = np.zeros(1, dtype=BMAP_DTYPE)
                bmap["n_ext"][0] = len(ext_q)
                for i, q in enumerate(ext_q):
                    bmap["ext_pos"][0, i] = q
                for i, q in enumerate(loc_q):
                    bmap["loc_pos"][0, i] = q
                bmap["n_low_contig"][0] = n_low
                bmap["hi_contig_start"][0] = hi_start

                op_list, b_chunks, b_off = [], [], 0
                if use_6q:
                    for nd in g_nodes:
                        if len(nd.targets) == 6:
                            mat64 = nd.matrix
                            lt = tuple(loc_map[q] for q in nd.targets)
                        else:
                            mat64, lt = embed_to_6q(nd, loc_map, k)
                        st = sorted(lt)
                        b_chunks.append(pack_u64_fp16(mat64))
                        op_list.append((
                            b_off,
                            lt[0], lt[1], lt[2], lt[3], lt[4], lt[5],
                            st[0], st[1], st[2], st[3], st[4], st[5],
                        ))
                        b_off += 16384
                    _, nt_fp16, smem_fp16 = get_blackwell_fp16_6q_kernel(k)
                    stage_kind = "tc6q_bw_fp16"
                    ops_dtype = TC6_OP_DTYPE
                else:
                    for nd in g_nodes:
                        if len(nd.targets) == 4:
                            mat16 = nd.matrix
                            lt = tuple(loc_map[q] for q in nd.targets)
                        else:
                            mat16, lt = embed_to_4q(nd, loc_map, k)
                        st = sorted(lt)
                        b_chunks.append(pack_u16_fp16(mat16))
                        op_list.append((b_off, lt[0], lt[1], lt[2], lt[3], st[0], st[1], st[2], st[3]))
                        b_off += 1024
                    _, nt_fp16, smem_fp16 = get_blackwell_fp16_kernel(k)
                    stage_kind = "tc4q_bw_fp16"
                    ops_dtype = TC4_OP_DTYPE

                self.stages.append(CompiledStage(
                    kind=stage_kind,
                    k_total=k,
                    n_ops=len(op_list),
                    ops_dev=cp.asarray(np.array(op_list, dtype=ops_dtype)),
                    params_dev=cp.zeros(1, dtype=np.float16),
                    tc_u_dev=cp.asarray(np.concatenate(b_chunks)),
                    diag_dev=cp.zeros(1, dtype=DIAG_OP_DTYPE),
                    zz_edges_dev=cp.zeros(1, dtype=np.int32),
                    bmap_np=bmap,
                    grid=1 << (self.nqubits - k),
                    nt=nt_fp16,
                    smem_bytes=smem_fp16,
                ))
            return self.stages

        diag_dom = is_diagonal_dominated(raw_ops)
        if diag_dom:
            ops_to_pack = raw_ops
        else:
            ops_to_pack = bluesv_fuse(raw_ops, self.nqubits, max_qubits=4, dtype=np.dtype(np.complex128))

        raw_stages = partition_subcubes(ops_to_pack, self.nqubits, self.k_total, self.n_low_contig)
        self.stages = [
            _compile_stage(
                loc_q, g_nodes, self.nqubits, self.dtype,
                self.nt_tc, self.nt_gen, diag_dom, self.use_blackwell_ts,
            )
            for loc_q, g_nodes in raw_stages
        ]
        for st in self.stages:
            if st.kind == "tc4q_bw":
                get_blackwell_tc_kernel(st.k_total)
            elif st.kind == "tc4q_amp":
                get_amp_kernel("tc4q", self.dtype, st.k_total, st.nt)
            else:
                get_amp_kernel("general", self.dtype, st.k_total, st.nt)
        return self.stages

    def apply_all(self, initial_state=None):
        if self.precision == "half":
            if initial_state is None:
                self.sv.fill(0)
                h0 = int(np.array([self.scale, 0.0], dtype=np.float16).view(np.uint32)[0])
                self.sv[0] = h0
            else:
                arr = np.asarray(initial_state, dtype=np.complex64)
                h2 = np.empty((arr.size, 2), dtype=np.float16)
                h2[:, 0] = (arr.real * self.scale).astype(np.float16)
                h2[:, 1] = (arr.imag * self.scale).astype(np.float16)
                self.sv[:] = cp.asarray(h2.view(np.uint32).reshape(-1))
            for st in self.stages:
                if st.kind == "tc6q_bw_fp16":
                    kern, nt, smem = get_blackwell_fp16_6q_kernel(st.k_total)
                else:
                    kern, nt, smem = get_blackwell_fp16_kernel(st.k_total)
                kern(
                    (st.grid,),
                    (nt,),
                    (self.sv, st.ops_dev, np.int32(st.n_ops), st.tc_u_dev, st.bmap_np),
                    shared_mem=smem,
                )
            return self.sv

        if initial_state is None:
            self.sv.fill(0)
            self.sv[0] = 1.0
        else:
            self.sv[:] = cp.asarray(initial_state, dtype=self.dtype)

        is_f32 = self.dtype == np.complex64
        for st in self.stages:
            if st.kind == "tc4q_bw":
                kern, nt, smem = get_blackwell_tc_kernel(st.k_total)
                kern(
                    (st.grid,),
                    (nt,),
                    (self.sv, st.ops_dev, np.int32(st.n_ops), st.tc_u_dev, st.bmap_np),
                    shared_mem=smem,
                )
            elif st.kind == "tc4q_amp":
                kern = get_amp_kernel("tc4q", self.dtype, st.k_total, st.nt)
                buf = st.tc_u_dev if is_f32 else st.params_dev
                kern(
                    (st.grid,),
                    (st.nt,),
                    (self.sv, st.ops_dev, np.int32(st.n_ops), buf, st.bmap_np),
                    shared_mem=st.smem_bytes,
                )
            else:
                kern = get_amp_kernel("general", self.dtype, st.k_total, st.nt)
                kern(
                    (st.grid,),
                    (st.nt,),
                    (
                        self.sv, st.ops_dev, np.int32(st.n_ops),
                        st.params_dev, st.diag_dev, st.zz_edges_dev, st.bmap_np,
                    ),
                    shared_mem=st.smem_bytes,
                )
        return self.sv

    def to_complex64(self) -> cp.ndarray:
        """Convert scaled FP16 (half2) state vector on GPU to normalized complex64."""
        if self.precision != "half":
            return self.sv.astype(cp.complex64)
        h = self.sv.view(cp.float16).reshape(-1, 2).astype(cp.float32) * np.float32(1.0 / self.scale)
        return (h[:, 0] + 1j * h[:, 1]).astype(cp.complex64)
