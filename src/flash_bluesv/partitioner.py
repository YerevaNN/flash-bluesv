# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Gate classification, commutation-aware DAG sub-cube partitioning, and Tensor Core matrix packers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

_DIAG_ATOL = 1e-12

# ---------------------------------------------------------------------------
# Structured NumPy dtypes matching CUDA C++ structs byte-for-byte
# ---------------------------------------------------------------------------

TC4_OP_DTYPE = np.dtype([
    ("tc_off", np.int32),
    ("q0", np.int32), ("q1", np.int32), ("q2", np.int32), ("q3", np.int32),
    ("s0", np.int32), ("s1", np.int32), ("s2", np.int32), ("s3", np.int32),
])

TC6_OP_DTYPE = np.dtype([
    ("tc_off", np.int32),
    ("q0", np.int32), ("q1", np.int32), ("q2", np.int32), ("q3", np.int32), ("q4", np.int32), ("q5", np.int32),
    ("s0", np.int32), ("s1", np.int32), ("s2", np.int32), ("s3", np.int32), ("s4", np.int32), ("s5", np.int32),
])

OP_DESC_DTYPE = np.dtype([
    ("opcode", np.int32),
    ("param_off", np.int32),
    ("tc_off", np.int32),
    ("n_diag", np.int32),
    ("q", np.int32, 5),
    ("sorted_q", np.int32, 5),
    ("loc_cmask", np.int32),
    ("loc_cval", np.int32),
    ("ext_cmask_lo", np.int32),
    ("ext_cmask_hi", np.int32),
    ("ext_cval_lo", np.int32),
    ("ext_cval_hi", np.int32),
])

DIAG_OP_DTYPE = np.dtype([
    ("arity", np.int32),
    ("param_off", np.int32),
    ("q0", np.int32),
    ("q1", np.int32),
    ("loc_cmask", np.int32),
    ("loc_cval", np.int32),
    ("ext_cmask_lo", np.int32),
    ("ext_cmask_hi", np.int32),
    ("ext_cval_lo", np.int32),
    ("ext_cval_hi", np.int32),
])

BMAP_DTYPE = np.dtype([
    ("n_ext", np.int32),
    ("ext_pos", np.int32, 40),
    ("loc_pos", np.int32, 16),
    ("n_low_contig", np.int32),
    ("hi_contig_start", np.int32),
])


# ---------------------------------------------------------------------------
# Gate Classification & DAG Construction
# ---------------------------------------------------------------------------

def is_diagonal(mat: np.ndarray) -> bool:
    off = mat - np.diag(np.diag(mat))
    return bool(np.max(np.abs(off)) <= _DIAG_ATOL)


def is_cz(mat: np.ndarray, targets: tuple, controls: tuple, control_values: tuple) -> Optional[Tuple[int, int]]:
    if len(targets) == 1 and len(controls) == 1 and control_values == (1,):
        if np.allclose(mat, np.array([[1.0, 0.0], [0.0, -1.0]]), atol=_DIAG_ATOL, rtol=0):
            return (targets[0], controls[0])
    if len(targets) == 2 and len(controls) == 0:
        if np.allclose(mat, np.diag([1.0, 1.0, 1.0, -1.0]), atol=_DIAG_ATOL, rtol=0):
            return (targets[0], targets[1])
    return None


def is_zz_like(diag: np.ndarray) -> Optional[Tuple[complex, complex]]:
    """Return (p_same, p_diff) if 4-entry diagonal satisfies d[0]==d[3] and d[1]==d[2] (e.g. ZZ**t)."""
    if abs(diag[0] - diag[3]) <= _DIAG_ATOL and abs(diag[1] - diag[2]) <= _DIAG_ATOL:
        return complex(diag[0]), complex(diag[1])
    return None


def is_diagonal_dominated(raw_ops) -> bool:
    """Detect circuits like QFT and QAOA where keeping diagonal layers intact beats 4Q dense fusion."""
    n_1q = 0
    n_2q_diag = 0
    n_2q_dense = 0
    for m, t, c, _v in raw_ops:
        dim = 1 << len(t)
        mat = np.asarray(m, dtype=np.complex128).reshape(dim, dim)
        if len(t) == 1 and len(c) == 0:
            n_1q += 1
        elif len(t) + len(c) >= 2:
            if is_diagonal(mat):
                n_2q_diag += 1
            else:
                n_2q_dense += 1
    return (n_2q_diag > 0) and (n_2q_dense <= 0.2 * n_2q_diag) and (n_2q_diag >= 0.85 * max(1, n_1q))


def split_controls(
    controls: Tuple[int, ...],
    control_values: Tuple[int, ...],
    loc_map: Dict[int, int],
) -> Tuple[int, int, int, int]:
    loc_cmask = 0
    loc_cval = 0
    ext_cmask = 0
    ext_cval = 0
    for cq, cv in zip(controls, control_values):
        if cq in loc_map:
            bit = 1 << loc_map[cq]
            loc_cmask |= bit
            if cv:
                loc_cval |= bit
        else:
            bit = 1 << cq
            ext_cmask |= bit
            if cv:
                ext_cval |= bit
    return loc_cmask, loc_cval, ext_cmask, ext_cval


@dataclass
class GateNode:
    idx: int
    matrix: np.ndarray
    targets: Tuple[int, ...]
    controls: Tuple[int, ...]
    control_values: Tuple[int, ...]
    is_diag: bool
    cz_pair: Optional[Tuple[int, int]]
    non_diag_qubits: frozenset
    all_qubits: frozenset


def build_dag(raw_ops):
    nodes: List[GateNode] = []
    for i, (m, t, c, v) in enumerate(raw_ops):
        t = tuple(int(x) for x in t)
        c = tuple(int(x) for x in c)
        v = tuple(int(x) for x in v)
        dim = 1 << len(t)
        m = np.asarray(m, dtype=np.complex128).reshape(dim, dim)
        diag = is_diagonal(m)
        cz = is_cz(m, t, c, v) if diag else None
        ndq = frozenset() if diag else frozenset(t)
        allq = frozenset(t) | frozenset(c)
        nodes.append(GateNode(i, m, t, c, v, diag, cz, ndq, allq))

    n = len(nodes)
    preds = [set() for _ in range(n)]
    succs = [set() for _ in range(n)]
    last_nondiag: Dict[int, int] = {}
    pending_diag: Dict[int, List[int]] = {}

    for i, nd in enumerate(nodes):
        for q in nd.all_qubits:
            if q in nd.non_diag_qubits:
                if q in last_nondiag:
                    p = last_nondiag[q]
                    if p not in preds[i]:
                        preds[i].add(p)
                        succs[p].add(i)
                for p in pending_diag.get(q, ()):
                    if p not in preds[i]:
                        preds[i].add(p)
                        succs[p].add(i)
                pending_diag[q] = []
                last_nondiag[q] = i
            else:
                if q in last_nondiag:
                    p = last_nondiag[q]
                    if p not in preds[i]:
                        preds[i].add(p)
                        succs[p].add(i)
                pending_diag.setdefault(q, []).append(i)

    return nodes, preds, succs


def _gate_fits(nd: GateNode, loc_set: set) -> bool:
    if len(nd.targets) <= 4 and all(q in loc_set for q in nd.targets):
        return True
    if nd.is_diag and len(nd.targets) == 2:
        if sum(1 for q in nd.targets if q in loc_set) == 1:
            return True
    return False


def _simulate_pull(nodes, in_deg, succs, ready_list, loc_set):
    local_in_deg = {}
    pulled = []
    queue = [g for g in ready_list if _gate_fits(nodes[g], loc_set)]
    head = 0
    visited = set(queue)
    while head < len(queue):
        g = queue[head]
        head += 1
        pulled.append(g)
        for s in succs[g]:
            d = local_in_deg.get(s, in_deg[s]) - 1
            local_in_deg[s] = d
            if d == 0 and s not in visited and _gate_fits(nodes[s], loc_set):
                visited.add(s)
                queue.append(s)
    return pulled


def partition_subcubes(ops_records, nqubits: int, k_total: int, n_low_contig: int):
    """Fine-grained (step=1) contiguous-window + data-driven sub-cube partitioner."""
    k_total = min(k_total, nqubits)
    n_low_contig = min(n_low_contig, k_total)
    low_fixed = set(range(n_low_contig))

    nodes, preds, succs = build_dag(ops_records)
    n = len(nodes)
    in_deg = [len(preds[i]) for i in range(n)]
    done = [False] * n
    ready = sorted(i for i in range(n) if in_deg[i] == 0)

    stages = []
    remaining = n

    base_windows = [frozenset(range(k_total))]
    k_high = k_total - n_low_contig
    if k_high > 0 and nqubits > k_total:
        for start in range(n_low_contig, nqubits - k_high + 1):
            base_windows.append(frozenset(low_fixed | set(range(start, start + k_high))))

    while remaining > 0:
        candidates = list(base_windows)
        for seed_idx in range(min(8, len(ready))):
            s_set = set(low_fixed) | set(nodes[ready[seed_idx]].targets)
            if len(s_set) > k_total:
                continue
            changed = True
            while changed and len(s_set) < k_total:
                changed = False
                best_g, best_add = None, 999
                for g in ready:
                    add = len(set(nodes[g].targets) - s_set)
                    if 0 < add <= k_total - len(s_set) and add < best_add:
                        best_add = add
                        best_g = g
                if best_g is not None:
                    s_set.update(nodes[best_g].targets)
                    changed = True
            for q in range(nqubits):
                if len(s_set) >= k_total:
                    break
                s_set.add(q)
            if len(s_set) == k_total:
                candidates.append(frozenset(s_set))

        uniq_cands = list(dict.fromkeys(candidates))
        best_loc, best_pulled, best_score = None, [], -1
        for cand in uniq_cands:
            pulled = _simulate_pull(nodes, in_deg, succs, ready, cand)
            if len(pulled) > best_score:
                best_score = len(pulled)
                best_loc = cand
                best_pulled = pulled

        if not best_pulled:
            g0 = ready[0]
            s_set = set(low_fixed) | set(nodes[g0].targets)
            for q in range(nqubits):
                if len(s_set) >= k_total:
                    break
                s_set.add(q)
            best_loc = frozenset(s_set)
            best_pulled = _simulate_pull(nodes, in_deg, succs, ready, best_loc)

        for g in best_pulled:
            done[g] = True
            remaining -= 1
            for s in succs[g]:
                in_deg[s] -= 1
        ready = sorted(i for i in range(n) if not done[i] and in_deg[i] == 0)
        stages.append((sorted(best_loc), [nodes[g] for g in best_pulled]))

    return stages


def partition_subcubes_dense(ops_records, nqubits: int, k_total: int, n_low_contig: int):
    """Dense-only sub-cube partitioner: every target of every gate must be local."""
    k_total = min(k_total, nqubits)
    n_low_contig = min(n_low_contig, k_total)
    low_fixed = set(range(n_low_contig))

    nodes, preds, succs = build_dag(ops_records)
    n = len(nodes)
    in_deg = [len(preds[i]) for i in range(n)]
    done = [False] * n
    ready = sorted(i for i in range(n) if in_deg[i] == 0)

    stages = []
    remaining = n
    base_windows = [frozenset(range(k_total))]
    k_high = k_total - n_low_contig
    if k_high > 0 and nqubits > k_total:
        for start in range(n_low_contig, nqubits - k_high + 1):
            base_windows.append(frozenset(low_fixed | set(range(start, start + k_high))))

    def pull(loc_set):
        local_in = {}
        queue = [g for g in ready if all(q in loc_set for q in nodes[g].targets)]
        visited = set(queue)
        head = 0
        while head < len(queue):
            g = queue[head]
            head += 1
            for s in succs[g]:
                d = local_in.get(s, in_deg[s]) - 1
                local_in[s] = d
                if d == 0 and s not in visited and all(q in loc_set for q in nodes[s].targets):
                    visited.add(s)
                    queue.append(s)
        return queue

    while remaining > 0:
        best_loc, best_pulled = None, []
        for cand in base_windows:
            pulled = pull(cand)
            if len(pulled) > len(best_pulled):
                best_loc, best_pulled = cand, pulled
        if not best_pulled:
            s_set = set(low_fixed) | set(nodes[ready[0]].targets)
            for q in range(nqubits):
                if len(s_set) >= k_total:
                    break
                s_set.add(q)
            best_loc = frozenset(s_set)
            best_pulled = pull(best_loc)
        for g in best_pulled:
            done[g] = True
            remaining -= 1
            for s in succs[g]:
                in_deg[s] -= 1
        ready = sorted(i for i in range(n) if not done[i] and in_deg[i] == 0)
        stages.append((sorted(best_loc), [nodes[g] for g in best_pulled]))
    return stages


def embed_to_4q(nd: GateNode, loc_map: dict, k_total: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Pad an uncontrolled 1Q/2Q/3Q local gate to 4Q by tensoring with I on unused local qubits."""
    lt = [loc_map[q] for q in nd.targets]
    mat = nd.matrix
    used = set(lt)
    for q in range(k_total):
        if len(lt) == 4:
            break
        if q not in used:
            mat = np.kron(np.eye(2, dtype=np.complex128), mat)
            lt.append(q)
            used.add(q)
    return mat, tuple(lt)


def embed_to_6q(nd: GateNode, loc_map: dict, k_total: int) -> Tuple[np.ndarray, Tuple[int, int, int, int, int, int]]:
    """Pad an uncontrolled <=5Q local gate to 6Q by tensoring with I on unused local qubits."""
    lt = [loc_map[q] for q in nd.targets]
    mat = nd.matrix
    used = set(lt)
    for q in range(k_total):
        if len(lt) == 6:
            break
        if q not in used:
            mat = np.kron(np.eye(2, dtype=np.complex128), mat)
            lt.append(q)
            used.add(q)
    return mat, tuple(lt)


# ---------------------------------------------------------------------------
# Tensor Core Matrix Packers (Ampere mma.sync & Blackwell tcgen05.mma)
# ---------------------------------------------------------------------------

def pack_u16_gauss(U16: np.ndarray) -> np.ndarray:
    """Pack 16x16 complex128 unitary U16 into 2-way Ozaki Gauss slices for mma.sync.m16n8k16:
    [2 slices, 3 (Ur, Ui, Ur+Ui), 32 lanes, 4 u32s] -> 768 u32s.
    """
    out = np.zeros((2, 3, 32, 4), dtype=np.uint32)
    lanes = np.arange(32)
    gid = lanes >> 2
    tig = lanes & 3
    r0, r1 = gid, gid + 8
    c0, c1 = tig * 2, tig * 2 + 8

    for comp, arr in ((0, U16.real), (1, U16.imag), (2, U16.real + U16.imag)):
        pairs = np.empty((32, 4, 2), dtype=np.float64)
        pairs[:, 0, 0] = arr[r0, c0]
        pairs[:, 0, 1] = arr[r0, c0 + 1]
        pairs[:, 1, 0] = arr[r1, c0]
        pairs[:, 1, 1] = arr[r1, c0 + 1]
        pairs[:, 2, 0] = arr[r0, c1]
        pairs[:, 2, 1] = arr[r0, c1 + 1]
        pairs[:, 3, 0] = arr[r1, c1]
        pairs[:, 3, 1] = arr[r1, c1 + 1]

        h0 = pairs.astype(np.float16)
        h1 = (pairs - h0.astype(np.float64)).astype(np.float16)
        for s, h in ((0, h0), (1, h1)):
            u16 = h.view(np.uint16).astype(np.uint32)
            out[s, comp, :, :] = u16[:, :, 0] | (u16[:, :, 1] << 16)

    return out.reshape(-1)


_N_IDX = np.arange(32)[:, None]
_K_IDX = np.arange(16)[None, :]
_CORE_DST = (((_N_IDX >> 3) * 2 + (_K_IDX >> 3)) * 64 + (_N_IDX & 7) * 8 + (_K_IDX & 7)).reshape(-1)


def pack_u16_tcgen05(U16: np.ndarray) -> np.ndarray:
    """Pack 16x16 complex128 unitary U16 into 4 core-matrix [32, 16] FP16 blocks (2048 halves = 4096 B)
    for Blackwell tcgen05.mma TS mode:
      +0    (512 halves): [Ur0; Ui0]
      +512  (512 halves): [-Ui0; Ur0]
      +1024 (512 halves): [Ur1; Ui1]
      +1536 (512 halves): [-Ui1; Ur1]
    """
    Ur = U16.real.astype(np.float64)
    Ui = U16.imag.astype(np.float64)
    Ur0 = Ur.astype(np.float16)
    Ur1 = (Ur - Ur0.astype(np.float64)).astype(np.float16)
    Ui0 = Ui.astype(np.float16)
    Ui1 = (Ui - Ui0.astype(np.float64)).astype(np.float16)

    out = np.empty((4, 512), dtype=np.float16)
    mats = (
        np.vstack([Ur0, Ui0]),
        np.vstack([-Ui0, Ur0]),
        np.vstack([Ur1, Ui1]),
        np.vstack([-Ui1, Ur1]),
    )
    for i, m in enumerate(mats):
        out[i, _CORE_DST] = m.reshape(-1)
    return out.reshape(-1)


def pack_u16_fp16(U16: np.ndarray) -> np.ndarray:
    """Pack 16x16 complex128 unitary U16 into 2 core-matrix [32, 16] FP16 blocks (1024 halves = 2048 B)
    for Blackwell pure-FP16 tcgen05.mma TS mode:
      +0   (512 halves): [Ur0; Ui0]
      +512 (512 halves): [-Ui0; Ur0]
    """
    Ur0 = U16.real.astype(np.float16)
    Ui0 = U16.imag.astype(np.float16)
    out = np.empty((2, 512), dtype=np.float16)
    out[0, _CORE_DST] = np.vstack([Ur0, Ui0]).reshape(-1)
    out[1, _CORE_DST] = np.vstack([-Ui0, Ur0]).reshape(-1)
    return out.reshape(-1)


_N128_IDX = np.arange(128)[:, None]
_K16_IDX = np.arange(16)[None, :]
_CORE128_DST = (((_N128_IDX >> 3) * 2 + (_K16_IDX >> 3)) * 64 + (_N128_IDX & 7) * 8 + (_K16_IDX & 7)).reshape(-1)


def pack_u64_fp16(U64: np.ndarray) -> np.ndarray:
    """Pack 64x64 complex128 unitary U64 into 8 core-matrix [128, 16] FP16 blocks (16384 halves = 32768 B)
    for Blackwell pure-FP16 6Q tcgen05.mma (m128n128k16) TS mode.
    """
    Ur = U64.real.astype(np.float16)
    Ui = U64.imag.astype(np.float16)
    out = np.empty((8, 2048), dtype=np.float16)
    for c in range(4):
        out[c,     _CORE128_DST] = np.vstack([Ur[:, c * 16:(c + 1) * 16], Ui[:, c * 16:(c + 1) * 16]]).reshape(-1)
        out[4 + c, _CORE128_DST] = np.vstack([-Ui[:, c * 16:(c + 1) * 16], Ur[:, c * 16:(c + 1) * 16]]).reshape(-1)
    return out.reshape(-1)
