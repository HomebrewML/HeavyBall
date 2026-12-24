"""Generate clean, accessible PNG benchmark charts for HeavyBall 4 from `bench_compare.py`,
`bench_dist.py`, and `bench_stats.py` JSONL logs (3 fresh processes per configuration).

Usage:
    python3 heavyball/tests/plot_benchmarks.py \\
        --single results/single_gpu.jsonl \\
        --storage results/storage.jsonl \\
        --dist results/dist.jsonl \\
        --stats results/stats.jsonl \\
        --out-dir assets
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# Colorblind-safe, high-contrast palette rendered on an opaque white canvas
# so figures stay crisp in both light and dark UI themes.
TEAL = "#147a76"
BLUE = "#2b5c8f"
PLUM = "#7a5195"
AMBER = "#c87d1a"
CORAL = "#c0392b"
SLATE = "#6b7280"
MINT = "#3fa796"
INK = "#1f2328"
MUTED = "#57606a"
GRID = "#d0d7de"


def _setup_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 9.8,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#57606a",
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": "#424a53",
            "ytick.color": "#424a53",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.55,
            "grid.linewidth": 0.6,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "legend.fontsize": 8.4,
        }
    )


def _load_jsonl(path: Path, prefix: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(prefix):
            line = line[len(prefix) :]
        records.append(json.loads(line))
    return records


def _med_minmax(values: list[float]) -> tuple[float, float, float]:
    return statistics.median(values), min(values), max(values)


def _footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.015, 0.012, text, fontsize=8.0, color=MUTED)


def _plot_portfolio(single_rows: list[dict[str, Any]], out_path: Path) -> None:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in single_rows:
        if row.get("cache_warm"):
            continue
        opt_label = row["optimizer"]
        if row["backend"] == "heavyball" and row["optimizer"] == "SOAP" and row.get("max_precond_dim"):
            opt_label = f"SOAP (d≤{row['max_precond_dim']})"
        by_key[(row["backend"], opt_label)].append(row)

    preferred = [
        "SGD",
        "AdamW",
        "LaProp",
        "SFAdamW",
        "AdEMAMix",
        "MuonAdamW",
        "SPlus",
        "SOAP (d≤1024)",
        "SOAP",
        "OnlineKLShampoo",
        "PSGDKron",
        "PSGDNS4",
    ]
    opts = [o for o in preferred if ("heavyball", o) in by_key]
    if not opts:
        raise ValueError("No heavyball optimizer records found in --single JSONL")

    fig, (ax_lat, ax_kern) = plt.subplots(1, 2, figsize=(13.6, 5.8), sharey=True)
    y = np.arange(len(opts))
    h = 0.58

    meds, lo_err, hi_err, kernels, train_meds = [], [], [], [], []
    for opt in opts:
        rows = by_key[("heavyball", opt)]
        m, lo, hi = _med_minmax([r["opt_ms_median"] for r in rows])
        meds.append(m)
        lo_err.append(m - lo)
        hi_err.append(hi - m)
        kernels.append(statistics.median(r["cuda_kernels_one_step"] for r in rows))
        train_meds.append(statistics.median(r["train_ms_median"] for r in rows))

    first_order = {"SGD", "AdamW", "LaProp", "SFAdamW", "AdEMAMix"}
    colors = [TEAL if o in first_order else BLUE for o in opts]
    edges = ["#0e5754" if o in first_order else "#1c3e63" for o in opts]

    ax_lat.barh(y, meds, height=h, color=colors, edgecolor=edges, linewidth=0.8, zorder=3)
    ax_lat.errorbar(meds, y, xerr=[lo_err, hi_err], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.8, zorder=4)

    family_handles = [
        Patch(facecolor=TEAL, edgecolor="#0e5754", linewidth=0.8, label="Elementwise & modal"),
        Patch(facecolor=BLUE, edgecolor="#1c3e63", linewidth=0.8, label="Matrix / second-order"),
    ]

    adamw_idx = opts.index("AdamW") if "AdamW" in opts else 0
    if ("torch_foreach", "AdamW") in by_key:
        tf_ms = statistics.median(r["opt_ms_median"] for r in by_key[("torch_foreach", "AdamW")])
        tf_k = statistics.median(r["cuda_kernels_one_step"] for r in by_key[("torch_foreach", "AdamW")])
        ax_lat.scatter(
            [tf_ms],
            [adamw_idx],
            marker="D",
            s=62,
            color=AMBER,
            edgecolor="white",
            linewidth=0.9,
            label=f"PyTorch AdamW foreach ({tf_ms:.2f} ms)",
            zorder=5,
        )
        ax_kern.scatter(
            [tf_k],
            [adamw_idx],
            marker="D",
            s=62,
            color=AMBER,
            edgecolor="white",
            linewidth=0.9,
            label=f"PyTorch AdamW foreach ({tf_k:.0f} kernels)",
            zorder=5,
        )
    if ("torch_fused", "AdamW") in by_key:
        tfu_ms = statistics.median(r["opt_ms_median"] for r in by_key[("torch_fused", "AdamW")])
        tfu_k = statistics.median(r["cuda_kernels_one_step"] for r in by_key[("torch_fused", "AdamW")])
        ax_lat.scatter(
            [tfu_ms],
            [adamw_idx],
            marker="^",
            s=76,
            color=PLUM,
            edgecolor="white",
            linewidth=0.9,
            label=f"PyTorch AdamW fused ({tfu_ms:.2f} ms)",
            zorder=5,
        )
        ax_kern.scatter(
            [tfu_k],
            [adamw_idx],
            marker="^",
            s=76,
            color=PLUM,
            edgecolor="white",
            linewidth=0.9,
            label=f"PyTorch AdamW fused ({tfu_k:.0f} kernels)",
            zorder=5,
        )

    ax_lat.set_xscale("log")
    max_x = max(meds)
    ax_lat.set_xlim(min(meds) * 0.52, max_x * 9.0)
    for i, (m, h_e, tm) in enumerate(zip(meds, hi_err, train_meds)):
        ax_lat.text(
            (m + h_e) * 1.12,
            i,
            f"{m:.2f} ms  (step {tm:.1f} ms)",
            va="center",
            ha="left",
            fontsize=8.4,
            color=INK,
        )
    ax_lat.set_yticks(y)
    ax_lat.set_yticklabels(opts, fontweight="medium")
    ax_lat.invert_yaxis()
    ax_lat.set_xlabel("Optimizer step latency (ms, log scale, lower is faster)")
    ax_lat.set_title("A. Steady-State Optimizer Step Latency")
    h_lat, _ = ax_lat.get_legend_handles_labels()
    ax_lat.legend(handles=family_handles + h_lat, loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    ax_lat.grid(True, axis="x", which="major")
    ax_lat.grid(False, axis="y")

    ax_kern.barh(y, kernels, height=h, color=colors, edgecolor=edges, linewidth=0.8, alpha=0.88, zorder=3)
    ax_kern.set_xscale("log")
    max_k = max(kernels)
    ax_kern.set_xlim(1.0, max_k * 4.2)
    for i, k in enumerate(kernels):
        ax_kern.text(k * 1.14, i, f"{k:.0f}", va="center", ha="left", fontsize=8.5, color=INK)
    ax_kern.set_xlabel("CUDA kernel launches per optimizer.step() (log scale)")
    ax_kern.set_title("B. Compiled Graph Fusion (CUDA Kernels / Step)")
    ax_kern.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    ax_kern.grid(True, axis="x", which="major")
    ax_kern.grid(False, axis="y")

    sample = by_key[("heavyball", opts[0])][0]
    fig.suptitle(
        f"HeavyBall 4 Optimizer Portfolio — {sample['layers']}×{sample['width']} Transformer ({sample['dtype']}, fp32 state)",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    _footer(
        fig,
        f"Hardware: 1× {sample['device']} | PyTorch {sample['torch']} (CUDA {sample['cuda']}) | "
        f"mode={sample['mode']} | Median and min–max across 3 fresh processes per configuration.",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.935))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_storage_precision(storage_rows: list[dict[str, Any]], out_path: Path) -> None:
    by_key: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in storage_rows:
        by_key[(row["optimizer"], row["dtype"], row["storage"], row.get("master_weights", "none"))].append(row)

    opts = [o for o in ("AdamW", "MuonAdamW", "SOAP") if any(k[0] == o for k in by_key)]
    if not opts:
        raise ValueError("No storage precision records found in --storage JSONL")

    modes = [
        ("bfloat16", "float32", "none", "fp32 state", SLATE),
        ("bfloat16", "bfloat16+8", "bfloat16+16", "bf16+8 + master(bf16+16)", BLUE),
        ("bfloat16", "bfloat16+8", "bfloat16+8", "bf16+8 + master(bf16+8)", PLUM),
        ("bfloat16", "bfloat16+8", "none", "bf16+8 (SR)", TEAL),
        ("bfloat16", "bfloat16", "none", "bf16 (SR)", MINT),
        ("bfloat16", "float16", "none", "fp16 (SR)", AMBER),
    ]
    active_modes = [m for m in modes if any((o, m[0], m[1], m[2]) in by_key for o in opts)]

    fig, (ax_mem, ax_lat) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    x = np.arange(len(opts))
    n_m = len(active_modes)
    w = 0.78 / n_m

    for j, (dt, st, mw, label, color) in enumerate(active_modes):
        offset = (j - (n_m - 1) / 2.0) * w
        mems, lats, lo_e, hi_e = [], [], [], []
        for opt in opts:
            rows = by_key.get((opt, dt, st, mw), [])
            if not rows:
                mems.append(0.0)
                lats.append(0.0)
                lo_e.append(0.0)
                hi_e.append(0.0)
                continue
            mems.append(statistics.median(r["state_mem_mb"] for r in rows))
            m, lo, hi = _med_minmax([r["opt_ms_median"] for r in rows])
            lats.append(m)
            lo_e.append(m - lo)
            hi_e.append(hi - m)
        bars_m = ax_mem.bar(
            x + offset, mems, width=w * 0.92, color=color, edgecolor="white", linewidth=0.6, label=label, zorder=3
        )
        for bar, val in zip(bars_m, mems):
            if val > 0:
                ax_mem.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + max(mems) * 0.015,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    color=INK,
                )
        bars_l = ax_lat.bar(
            x + offset, lats, width=w * 0.92, color=color, edgecolor="white", linewidth=0.6, label=label, zorder=3
        )
        ax_lat.errorbar(
            x + offset, lats, yerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=4
        )
        for bar, val, hi_err in zip(bars_l, lats, hi_e):
            if val > 0:
                ax_lat.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    (val + hi_err) * 1.12,
                    f"{val:.1f}" if val >= 10 else f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    color=INK,
                )

    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(opts, fontweight="medium")
    ax_mem.set_ylabel("Persistent optimizer state memory (MiB, lower is smaller)")
    ax_mem.set_title("A. Optimizer State Footprint (incl. param.ecc)")
    ax_mem.set_ylim(0, ax_mem.get_ylim()[1] * 1.18)
    ax_mem.grid(True, axis="y")
    ax_mem.grid(False, axis="x")

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(opts, fontweight="medium")
    ax_lat.set_yscale("log")
    ax_lat.set_ylabel("Optimizer step latency (ms, log scale, lower is faster)")
    ax_lat.set_title("B. Optimizer Step Latency by Storage & Master Precision")
    ax_lat.set_ylim(0.8, ax_lat.get_ylim()[1] * 4.5)
    ax_lat.grid(True, axis="y", which="major")
    ax_lat.grid(False, axis="x")
    ax_lat.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, ncol=2)

    sample = storage_rows[0]
    fig.suptitle(
        f"HeavyBall 4 Storage Precision & Transparent Master Weights — {sample['layers']}×{sample['width']} Transformer ({sample['dtype']} weights)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    _footer(
        fig,
        f"Hardware: 1× {sample['device']} | PyTorch {sample['torch']} (CUDA {sample['cuda']}) | "
        f"mode={sample['mode']} | Median and min–max across 3 fresh processes per configuration.",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_distributed(dist_rows: list[dict[str, Any]], out_path: Path) -> None:
    opt_rows = [r for r in dist_rows if r.get("kind") == "optimizer"]
    snat_rows = [r for r in dist_rows if r.get("kind") == "snat"]
    if not opt_rows:
        raise ValueError("No distributed optimizer records found in --dist JSONL")

    fig, (ax_opt, ax_snat) = plt.subplots(1, 2, figsize=(13.8, 5.3), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: MuonAdamW & SOAP across hsdp2x2 / fsdp4 x (shard, world, False)
    opt_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in opt_rows:
        cls_val = r["cross_layer_sharding"]
        mode_str = "false" if cls_val is False else ("world" if cls_val in (True, "world") else str(cls_val))
        opt_by_key[(r["optimizer"], r["setting"], mode_str)].append(r)

    groups = [
        (o, s)
        for o in ("MuonAdamW", "SOAP")
        for s in ("hsdp2x2", "fsdp4")
        if any((o, s, m) in opt_by_key for m in ("shard", "world", "false"))
    ]
    x = np.arange(len(groups))
    modes = [
        ("shard", "cross_layer='shard' (default)", TEAL),
        ("world", "cross_layer='world'", BLUE),
        ("false", "cross_layer=False", SLATE),
    ]
    w = 0.25
    for j, (m_key, m_label, color) in enumerate(modes):
        off = (j - 1) * w
        meds, lo_e, hi_e = [], [], []
        for o, s in groups:
            rows = opt_by_key.get((o, s, m_key), [])
            if not rows:
                meds.append(0.0)
                lo_e.append(0.0)
                hi_e.append(0.0)
                continue
            m, lo, hi = _med_minmax([r["optimizer_ms"] for r in rows])
            meds.append(m)
            lo_e.append(m - lo)
            hi_e.append(hi - m)
        bars = ax_opt.bar(
            x + off, meds, width=w * 0.92, color=color, edgecolor="white", linewidth=0.6, label=m_label, zorder=3
        )
        ax_opt.errorbar(x + off, meds, yerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5, zorder=4)
        for bar, val, hi_err in zip(bars, meds, hi_e):
            if val > 0:
                ax_opt.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + hi_err + max(meds) * 0.025,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=INK,
                )

    ax_opt.set_xticks(x)
    ax_opt.set_xticklabels([f"{o}\n{s}" for o, s in groups], fontweight="medium")
    ax_opt.set_ylabel("Optimizer step latency (ms, lower is faster)")
    ax_opt.set_title("A. 4-GPU Cross-Layer Sharding (MuonAdamW & SOAP)")
    ax_opt.set_ylim(0, ax_opt.get_ylim()[1] * 1.18)
    ax_opt.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
    ax_opt.grid(True, axis="y")
    ax_opt.grid(False, axis="x")

    # Panel B: Distributed SNAT global vs local
    if snat_rows:
        sn_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in snat_rows:
            sn_by_key[(r["setting"], r["distributed"])].append(r)
        s_settings = [s for s in ("hsdp2x2", "fsdp4") if any((s, d) in sn_by_key for d in ("global", "local"))]
        xs = np.arange(len(s_settings))
        ws = 0.34
        for j, (d_key, d_label, color) in enumerate(
            (("global", "SNAT global (1 solve / layer)", TEAL), ("local", "SNAT local (all ranks solve)", SLATE))
        ):
            off = (j - 0.5) * ws
            meds, lo_e, hi_e, solves = [], [], [], []
            for s in s_settings:
                rows = sn_by_key.get((s, d_key), [])
                if not rows:
                    meds.append(0.0)
                    lo_e.append(0.0)
                    hi_e.append(0.0)
                    solves.append(0)
                    continue
                m, lo, hi = _med_minmax([r["bwd_ms"] for r in rows])
                meds.append(m)
                lo_e.append(m - lo)
                hi_e.append(hi - m)
                solves.append(int(statistics.median(r["solves_rank0"] for r in rows)))
            bars = ax_snat.bar(
                xs + off, meds, width=ws * 0.92, color=color, edgecolor="white", linewidth=0.6, label=d_label, zorder=3
            )
            ax_snat.errorbar(
                xs + off, meds, yerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5, zorder=4
            )
            for bar, val, hi_err, slv in zip(bars, meds, hi_e, solves):
                if val > 0:
                    ax_snat.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + hi_err + max(meds) * 0.025,
                        f"{val:.1f} ms\n({slv} solves/r0)",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        color=INK,
                    )
        ax_snat.set_xticks(xs)
        ax_snat.set_xticklabels(s_settings, fontweight="medium")
        ax_snat.set_ylabel("Backward + SNAT latency (ms, lower is faster)")
        ax_snat.set_title("B. 4-GPU Distributed SNAT (Owner-Sharded Global vs Local)")
        ax_snat.set_ylim(0, ax_snat.get_ylim()[1] * 1.24)
        ax_snat.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
        ax_snat.grid(True, axis="y")
        ax_snat.grid(False, axis="x")

    sample = opt_rows[0]
    fig.suptitle(
        f"HeavyBall 4 Native PyTorch Distributed Scaling — {sample['world']}× {sample['device']} ({sample['layers']}×{sample['side']} bf16)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    _footer(
        fig,
        f"Hardware: {sample['world']}× {sample['device']} | PyTorch {sample['torch']} (CUDA {sample['cuda']}) | "
        f"mode={sample['mode']} | Median and min–max across 3 fresh processes per configuration.",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_stats(stats_rows: list[dict[str, Any]], out_path: Path) -> None:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in stats_rows:
        by_key[(row["case"], row["mode"])].append(row)

    cases = [
        c
        for c in ("transformer", "tied", "conv2d", "dual")
        if any((c, m) in by_key for m in ("none", "truegrad", "snat", "both"))
    ]
    if not cases:
        raise ValueError("No stats benchmark records found in --stats JSONL")

    case_labels = {
        "transformer": "Transformer\n(4×256)",
        "tied": "Tied Head\n(4096×256)",
        "conv2d": "Conv2d Stack\n(4×32, 16×16)",
        "dual": "Dual Norm\n(6×128, S=512)",
    }
    modes = [
        ("none", "Plain backward", SLATE),
        ("truegrad", "TrueGrad", TEAL),
        ("snat", "SNAT", BLUE),
        ("both", "TrueGrad + SNAT", PLUM),
    ]
    fig, (ax_lat, ax_mem) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    x = np.arange(len(cases))
    w = 0.19

    for j, (m_key, m_label, color) in enumerate(modes):
        off = (j - 1.5) * w
        lats, lo_e, hi_e, mems = [], [], [], []
        for c in cases:
            rows = by_key.get((c, m_key), [])
            if not rows:
                lats.append(0.0)
                lo_e.append(0.0)
                hi_e.append(0.0)
                mems.append(0.0)
                continue
            m, lo, hi = _med_minmax([r["bwd_ms_median"] for r in rows])
            lats.append(m)
            lo_e.append(m - lo)
            hi_e.append(hi - m)
            mems.append(statistics.median(r["peak_mem_mb"] for r in rows))
        bars_l = ax_lat.bar(
            x + off, lats, width=w * 0.92, color=color, edgecolor="white", linewidth=0.6, label=m_label, zorder=3
        )
        ax_lat.errorbar(x + off, lats, yerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=4)
        for bar, val, hi_err in zip(bars_l, lats, hi_e):
            if val > 0:
                ax_lat.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + hi_err + max(lats) * 0.02,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    color=INK,
                )
        bars_m = ax_mem.bar(
            x + off, mems, width=w * 0.92, color=color, edgecolor="white", linewidth=0.6, label=m_label, zorder=3
        )
        for bar, val in zip(bars_m, mems):
            if val > 0:
                ax_mem.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + max(mems) * 0.015,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    color=INK,
                )

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([case_labels.get(c, c) for c in cases], fontweight="medium")
    ax_lat.set_ylabel("Forward + backward latency (ms, lower is faster)")
    ax_lat.set_title("A. Analytical TrueGrad & SNAT Backward Overhead")
    ax_lat.set_ylim(0, ax_lat.get_ylim()[1] * 1.24)
    ax_lat.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    ax_lat.grid(True, axis="y")
    ax_lat.grid(False, axis="x")

    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels([case_labels.get(c, c) for c in cases], fontweight="medium")
    ax_mem.set_ylabel("Peak GPU memory (MiB, lower is smaller)")
    ax_mem.set_title("B. Peak GPU Memory During Observed Backward")
    ax_mem.set_ylim(0, ax_mem.get_ylim()[1] * 1.22)
    ax_mem.grid(True, axis="y")
    ax_mem.grid(False, axis="x")

    sample = stats_rows[0]
    fig.suptitle(
        f"HeavyBall 4 Backward Statistics — Analytical Factored TrueGrad & Dual/Cross-Gram SNAT ({sample['dtype']})",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    _footer(
        fig,
        f"Hardware: 1× {sample['device']} | PyTorch {sample['torch']} (CUDA {sample['cuda']}) | "
        f"Median and min–max across 3 fresh processes per configuration.",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_ablations(ablation_rows: list[dict[str, Any]], out_path: Path) -> None:
    prec_rows = [r for r in ablation_rows if r.get("track") == "precision"]
    opt_rows = [r for r in ablation_rows if r.get("track") == "optimizers"]
    if not prec_rows and not opt_rows:
        raise ValueError("No precision or optimizer ablation records found in --ablations JSONL")

    fig, (ax_p, ax_o) = plt.subplots(1, 2, figsize=(14.4, 5.6))

    prec_styles = [
        ("fp32_baseline", "fp32 weights + fp32 state (ref)", INK, "--", 2.3),
        ("torch_bf16_fused", "PyTorch bf16 AdamW fused", CORAL, "-", 2.0),
        ("hb_bf16_sr", "HB4 bf16 (SR)", MINT, "-", 1.8),
        ("hb_fp16_sr", "HB4 fp16 (SR)", AMBER, "-", 1.8),
        ("hb_bf16+8_sr", "HB4 bf16+8 (SR)", SLATE, "-.", 1.8),
        ("hb_bf16+8_mw8", "HB4 bf16+8 + master(bf16+8)", PLUM, "-", 2.0),
        ("hb_bf16+8_mw16", "HB4 bf16+8 + master(bf16+16)", TEAL, "-", 2.2),
    ]
    prec_map = {r["name"]: r for r in prec_rows}
    for key, label, color, ls, lw in prec_styles:
        rec = prec_map.get(key)
        if not rec:
            continue
        xs = [pt["step"] for pt in rec["curve"]]
        ys = [pt["val_loss"] for pt in rec["curve"]]
        ax_p.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{label}  ({rec['final_val_loss']:.4f}, {rec['total_mem_mb']:.1f} MiB)",
        )
    ax_p.set_xlabel("Training step")
    ax_p.set_ylabel("Held-out validation cross-entropy loss (lower is better)")
    ax_p.set_title("A. Low-LR Precision & Transparent Master-Weight Ablation (lr=3e-4 → 3e-5)")
    ax_p.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    ax_p.grid(True)

    opt_styles = [
        ("SOAP", TEAL, "-", 2.2),
        ("PSGDNS4", "#a855f7", "--", 1.9),
        ("PSGDKron", PLUM, "-", 1.9),
        ("AdEMAMix", "#9ca3af", "-.", 1.7),
        ("AdamW", SLATE, "--", 2.0),
        ("AdamW+TrueGrad", MINT, "-", 1.9),
        ("AdamW+SNAT", CORAL, "-", 1.9),
        ("OnlineKLShampoo", "#0ea5e9", "-.", 1.7),
        ("SFAdamW", "#4b5563", ":", 1.8),
        ("MuonAdamW", BLUE, "-", 2.0),
        ("SPlus", AMBER, "-", 1.8),
    ]
    opt_map = {r["name"]: r for r in opt_rows}
    for name, color, ls, lw in opt_styles:
        rec = opt_map.get(name)
        if not rec:
            continue
        xs = [pt["step"] for pt in rec["curve"]]
        ys = [pt["val_loss"] for pt in rec["curve"]]
        ax_o.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{name}  (best {rec['best_val_loss']:.3f})",
        )
    ax_o.axvline(128, color="#cbd5e1", linestyle=":", linewidth=1.1, zorder=1)
    ax_o.axvline(256, color="#cbd5e1", linestyle=":", linewidth=1.1, zorder=1)
    ax_o.text(124, 3.60, "1 ep", fontsize=7.6, color=MUTED, va="bottom", ha="right")
    ax_o.text(252, 3.60, "2 ep", fontsize=7.6, color=MUTED, va="bottom", ha="right")
    ax_o.set_xlabel("Training step (4,096 seqs, batch=32 → 128 steps/epoch)")
    ax_o.set_ylabel("Held-out validation cross-entropy loss (lower is better)")
    ax_o.set_title("B. Multi-Family Optimizer + TrueGrad / SNAT Convergence (bf16+8, master=True)")
    ax_o.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)
    ax_o.grid(True)

    sample = (prec_rows or opt_rows)[0]
    fig.suptitle(
        f"HeavyBall 4 Convergence Ablations — 4×256 SwiGLU Causal LM ({sample['params'] / 1e6:.1f}M params)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    _footer(
        fig,
        f"Hardware: 1× {sample['device']} | PyTorch {sample['torch']} (CUDA {sample['cuda']}) | "
        f"mode={sample['mode']} | Identical seed, data stream, and warmup+cosine schedule.",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=Path, default=None)
    parser.add_argument("--storage", type=Path, default=None)
    parser.add_argument("--dist", type=Path, default=None)
    parser.add_argument("--stats", type=Path, default=None)
    parser.add_argument("--ablations", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    _setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.single:
        _plot_portfolio(_load_jsonl(args.single, "HB_BENCH_COMPARE="), args.out_dir / "optimizer_portfolio.png")
    if args.storage:
        _plot_storage_precision(_load_jsonl(args.storage, "HB_BENCH_COMPARE="), args.out_dir / "storage_precision.png")
    if args.dist:
        _plot_distributed(_load_jsonl(args.dist, "BENCH_DIST_JSON="), args.out_dir / "distributed_scaling.png")
    if args.stats:
        _plot_stats(_load_jsonl(args.stats, "BENCH_STATS="), args.out_dir / "stats_benchmarks.png")
    if args.ablations:
        _plot_ablations(_load_jsonl(args.ablations, "HB_ABLATION="), args.out_dir / "convergence_ablations.png")


if __name__ == "__main__":
    main()
