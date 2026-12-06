"""Summarize DiT forward GPU intervals from an Nsight Systems SQLite export."""

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def classify(name):
    if "dequant_i8_to_f16" in name:
        return "int8_weight_unpack"
    if "convrot_fwht" in name:
        return "convrot_with_situ" if "<(bool)1>" in name or "<true>" in name else "convrot"
    if "situ" in name:
        return "situ"
    if "rope_4d" in name:
        return "qk_norm_rope"
    if any(word in name for word in ("qkv_absmax", "pack_qkv_heads")):
        return "flash_input_pack"
    if "flash_attn_mma884" in name:
        return "flash_mma"
    if any(word in name for word in ("softmax", "extract_head", "scatter_head")):
        return "reference_attention_aux"
    if "to_f16_row_scaled" in name:
        return "row_conversion"
    if any(word in name for word in ("linear_epilogue", "rescale_rows", "scale_rows_cols", "add_bias")):
        return "linear_epilogue"
    if any(word in name.lower() for word in ("kernel2", "gemm", "gemv", "splitkreduce")):
        return "gemm_with_reductions"
    return "other"


def total_union(intervals):
    duration = cursor = 0
    for start, end in sorted(intervals):
        duration += max(0, end - max(start, cursor))
        cursor = max(cursor, end)
    return duration


def summarize(database):
    tables = {name for (name,) in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kernels = database.execute("""
        SELECT k.start, k.end, s.value, d.value, k.graphNodeId, k.correlationId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
        JOIN StringIds d ON d.id=k.demangledName
        ORDER BY k.start
    """).fetchall()
    ranges = []
    gemm_ranges = {}
    range_source = "NVTX DiT forward"
    if "NVTX_EVENTS" in tables:
        ranges = database.execute("""
            SELECT e.start, e.end
            FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id=e.textId
            WHERE COALESCE(e.text,s.value)='DiT forward' AND e.end IS NOT NULL
            ORDER BY e.start
        """).fetchall()
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            names = {"DiT INT8 to FP16 Tensor Core GEMM": "int8_fp16_tc_gemm",
                     "DiT FP16 Tensor Core GEMM": "dense_fp16_tc_gemm"}
            launches = database.execute("""
                SELECT r.correlationId, COALESCE(e.text,s.value)
                FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id=e.textId
                JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid=e.globalTid AND r.start BETWEEN e.start AND e.end
                WHERE COALESCE(e.text,s.value) IN (?,?)
            """, tuple(names))
            gemm_ranges = {correlation: names[label] for correlation, label in launches}
    if not ranges:
        # M3 was measured as one dit-step per process. Its first latent-layout
        # kernel follows input transfer and the small text/time projections.
        first = next(k for k in kernels if "nchw_to_nhwc" in k[2])
        ranges = [(first[0], max(k[1] for k in kernels))]
        range_source = "legacy window from latent-layout kernel through last kernel"
    copies = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        copies.extend((start, end, f"memcpy_{direction.lower()}", size) for start, end, size, direction in database.execute("""
            SELECT m.start, m.end, m.bytes, COALESCE(e.label,'Unknown')
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON e.id=m.copyKind
        """))
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        copies.extend((start, end, "memset", 0) for start, end in database.execute(
            "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET"
        ))

    results = []
    for begin, finish in ranges:
        rows = [k for k in kernels if k[0] >= begin and k[1] <= finish]
        if not rows:
            continue
        work = collections.defaultdict(lambda: {"calls": 0, "sum_ms": 0.0})
        intervals = []
        for start, end, name, qualified, graph_node, correlation in rows:
            group = classify(qualified if "convrot_fwht" in name else name)
            if group == "gemm_with_reductions" and not graph_node:
                group = gemm_ranges.get(correlation, group)
            work[group]["calls"] += 1
            work[group]["sum_ms"] += (end - start) / 1e6
            intervals.append((start, end))
        for start, end, label, size in copies:
            if start >= begin and end <= finish:
                work[label]["calls"] += 1
                work[label]["sum_ms"] += (end - start) / 1e6
                if size:
                    work[label]["bytes"] = work[label].get("bytes", 0) + size
                intervals.append((start, end))
        span = max(e for _, e in intervals) - min(s for s, _ in intervals)
        active = total_union(intervals)
        results.append({
            "range_ms": (finish - begin) / 1e6,
            "gpu_span_ms": span / 1e6,
            "gpu_active_ms": active / 1e6,
            "gpu_gap_ms": (span - active) / 1e6,
            "kernels": len(rows),
            "graph_kernels": sum(bool(k[4]) for k in rows),
            "operators": dict(work),
        })
    return {"range_source": range_source, "forwards": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, help="nsys export --type sqlite output")
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as database:
        print(json.dumps(summarize(database), indent=2))


if __name__ == "__main__":
    main()
