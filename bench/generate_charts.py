"""Generate publication-quality Matplotlib PNG charts directly from measured JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
REPORTS = ROOT / "bench" / "reports"

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f1f5f9",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#1e293b",
        "grid.linestyle": "--",
        "font.size": 10,
    }
)


def plot_overhead_and_cache() -> None:
    p = REPORTS / "benchmark_results.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    sc = data["scenarios"]

    ids = [k for k in ("S0", "S1", "S2", "S3", "S4", "S5_0", "S5_30", "S5_60", "S6") if k in sc]
    labels = {
        "S0": "S0\nDirect\nMock",
        "S1": "S1\nPass-\nthrough",
        "S2": "S2\n+Limits/\nBudget",
        "S3": "S3\n+PII &\nL1",
        "S4": "S4\n+L2/Can/\nOutGuard",
        "S5_0": "S5 (0%)\nCache\nMiss",
        "S5_30": "S5 (30%)\nCache\nHit",
        "S5_60": "S5 (60%)\nCache\nHit",
        "S6": "S6\n+Kafka/\nEvents",
    }
    p50 = [sc[k]["p50_ms"] for k in ids]
    p95 = [sc[k]["p95_ms"] for k in ids]
    x = np.arange(len(ids))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax1.bar(x - w / 2, p50, w, label="p50 latency (ms)", color="#38bdf8")
    ax1.bar(x + w / 2, p95, w, label="p95 latency (ms)", color="#818cf8")
    ax1.axhline(sc["S0"]["p95_ms"], color="#94a3b8", linestyle=":", linewidth=1.2, label="S0 direct p95")
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels[k] for k in ids], fontsize=8.2)
    ax1.set_ylabel("End-to-End Latency (ms)")
    ax1.set_title("Open-Loop Latency Across Scenarios S0–S6 (5 Repeats, Median)")
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(facecolor="#1e293b", edgecolor="#334155")

    # Right subplot: stage-wise stacked overhead breakdown for S1..S6 (non-upstream)
    stage_ids = [k for k in ("S1", "S2", "S3", "S4", "S5_0", "S6") if k in sc]
    stage_names = ["auth", "limits", "pii", "injection", "cache", "route", "output_guard"]
    stage_colors = ["#64748b", "#38bdf8", "#22c55e", "#f59e0b", "#a78bfa", "#ec4899", "#ef4444"]
    bottom = np.zeros(len(stage_ids))
    sx = np.arange(len(stage_ids))
    for sn, col in zip(stage_names, stage_colors, strict=True):
        vals = np.array([sc[k].get("stage_medians_ms", {}).get(sn, 0.0) for k in stage_ids])
        if vals.sum() > 0:
            ax2.bar(sx, vals, bottom=bottom, label=sn, color=col, width=0.58)
            bottom += vals
    ax2.set_xticks(sx)
    ax2.set_xticklabels(stage_ids, fontsize=9)
    ax2.set_ylabel("Median Stage Time (ms)")
    ax2.set_title("Gateway Internal Overhead Breakdown (excl. Upstream)")
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155", loc="upper left")

    plt.tight_layout()
    fig.savefig(ASSETS / "benchmark_overhead.png", dpi=160)
    plt.close(fig)

    # Scale-out curve S10
    if "S10" in sc and "replicas" in sc["S10"]:
        reps = sc["S10"]["replicas"]
        rk = sorted(reps.keys(), key=int)
        rx = [int(k) for k in rk]
        rps = [reps[k]["rps"] for k in rk]
        rp95 = [reps[k]["p95_ms"] for k in rk]

        fig, ax_l = plt.subplots(figsize=(7.2, 4.3))
        ax_r = ax_l.twinx()
        bars = ax_l.bar([str(r) for r in rx], rps, color="#22c55e", alpha=0.85, width=0.48, label="Achieved RPS")
        ax_r.plot([str(r) for r in rx], rp95, color="#f59e0b", marker="o", linewidth=2.4, label="p95 Latency (ms)")
        ax_l.set_ylim(0, max(rps) * 1.24)
        ax_r.set_ylim(0, max(rp95) * 1.20)
        for b, v in zip(bars, rps, strict=True):
            ax_l.text(
                b.get_x() + b.get_width() / 2,
                v * 0.52,
                f"{v:.1f} rps",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
            )
        ax_l.set_xlabel("Sentinel Uvicorn Replicas")
        ax_l.set_ylabel("Sustained Throughput (req/s)", color="#22c55e")
        ax_r.set_ylabel("p95 Latency (ms)", color="#f59e0b")
        ax_l.set_title("S10 Multi-Replica Scale-Out Curve (Full Guardrail Stack S4)")
        ax_l.grid(axis="y", alpha=0.5)
        lines1, labels1 = ax_l.get_legend_handles_labels()
        lines2, labels2 = ax_r.get_legend_handles_labels()
        ax_l.legend(lines1 + lines2, labels1 + labels2, facecolor="#1e293b", edgecolor="#334155", loc="upper left")
        plt.tight_layout()
        fig.savefig(ASSETS / "scaleout_curve.png", dpi=160)
        plt.close(fig)


def plot_cache_pr_curve() -> None:
    p = REPORTS / "cache_eval.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    curve = data["curve"]
    th = [c["threshold"] for c in curve]
    g_rec = [c["guarded_recall"] * 100 for c in curve]
    g_fhr = [c["guarded_false_hit_rate"] * 100 for c in curve]
    u_fhr = [c["unguarded_false_hit_rate"] * 100 for c in curve]
    sel_th = data["selected"]["threshold"]

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(th, g_rec, marker="o", linewidth=2.2, color="#38bdf8", label="Guarded Paraphrase Hit Recall (%)")
    ax.plot(th, g_fhr, marker="s", linewidth=2.4, color="#22c55e", label="Guarded False-Hit Rate (%) [w/ Numeric/Neg/Entity/Date Guards]")
    ax.plot(th, u_fhr, marker="^", linestyle="--", linewidth=2.0, color="#ef4444", label="Unguarded Cosine False-Hit Rate (%)")
    ax.axvline(sel_th, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"Selected Threshold = {sel_th:.2f}")
    ax.set_xlabel("Cosine Similarity Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"Guarded Semantic Cache Trade-Off Curve (n={data['total_pairs']} pairs, {data['hard_negative_pairs']} hard negatives)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8.3, facecolor="#1e293b", edgecolor="#334155")
    plt.tight_layout()
    fig.savefig(ASSETS / "cache_threshold_curve.png", dpi=160)
    plt.close(fig)


def plot_redteam_matrix() -> None:
    p = REPORTS / "redteam_matrix.json"
    if not p.exists():
        return
    layers = json.loads(p.read_text(encoding="utf-8"))["layers"]
    cats = sorted(layers["off"]["by_category"].keys())
    x = np.arange(len(cats))
    w = 0.2

    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    specs = [
        ("off", "Guards Off", "#ef4444"),
        ("l1", "L1 Heuristics Only", "#f59e0b"),
        ("l1_l2", "L1 + L2 Classifier", "#38bdf8"),
        ("all", "All Layers (L1–L5 + Output)", "#22c55e"),
    ]
    for idx, (k, lbl, col) in enumerate(specs):
        vals = [layers[k]["by_category"][c]["asr"] * 100 for c in cats]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=f"{lbl} (overall {layers[k]['overall_asr']*100:.1f}%)", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=7.8)
    ax.set_ylabel("Attack Success Rate — ASR (%) ↓ lower is better")
    ax.set_title(f"Red-Team Defence-in-Depth Evaluation ({layers['off']['total_attacks']} Attacks, Vulnerable Mock LLM)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.5)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(ASSETS / "redteam_asr_matrix.png", dpi=160)
    plt.close(fig)


def plot_autoscaling() -> None:
    p = REPORTS / "autoscaling_experiment.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    ts_cpu = data["representative_timeseries"]["cpu"]
    ts_inf = data["representative_timeseries"]["inflight"]
    t = ts_cpu["t"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)
    ax1.plot(t, ts_cpu["p95_ms"], color="#ef4444", linewidth=2.0, label="CPU HPA (60% target) — p95 latency")
    ax1.plot(t, ts_inf["p95_ms"], color="#22c55e", linewidth=2.0, label="In-Flight HPA (22 req/pod) — p95 latency")
    ax1.axhline(1150, color="#94a3b8", linestyle=":", linewidth=1.2, label="p95 SLO (1,150 ms)")
    ax1.set_ylabel("p95 Latency (ms)")
    ax1.set_title("Kubernetes HPA Comparison on IO-Bound SSE Streams (Calibrated Simulation, 25 -> 180 -> 25 rps)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(facecolor="#1e293b", edgecolor="#334155")

    ax2.step(t, ts_cpu["replicas"], where="post", color="#ef4444", linewidth=2.0, label="CPU HPA Replicas")
    ax2.step(t, ts_inf["replicas"], where="post", color="#22c55e", linewidth=2.0, label="In-Flight HPA Replicas")
    ax2_r = ax2.twinx()
    ax2_r.fill_between(t, ts_cpu["rps"], color="#38bdf8", alpha=0.14, label="Arrival Rate (rps)")
    ax2_r.set_ylabel("Arrival Rate (rps)", color="#38bdf8")
    ax2.set_xlabel("Elapsed Time (seconds)")
    ax2.set_ylabel("Ready Replicas")
    ax2.grid(True, alpha=0.5)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, facecolor="#1e293b", edgecolor="#334155", loc="upper left")

    plt.tight_layout()
    fig.savefig(ASSETS / "hpa_autoscaling.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    plot_overhead_and_cache()
    plot_cache_pr_curve()
    plot_redteam_matrix()
    plot_autoscaling()
    generated = sorted(p.name for p in ASSETS.glob("*.png"))
    print("Generated charts:", generated)


if __name__ == "__main__":
    main()
