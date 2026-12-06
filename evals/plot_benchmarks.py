"""Generate publication-grade single-panel benchmark charts for s2gate from saved JSON evals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "evals" / "results"
ASSETS_DIR = ROOT / "assets"

BG_CANVAS = "#0B1020"
BG_PANEL = "#11182C"
BG_CALLOUT = "#0D1426"
BORDER = "#24324D"
GRID = "#1C2740"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"

CYAN = "#22D3EE"
SKY = "#38BDF8"
GOLD = "#FBBF24"
EMERALD = "#34D399"
VIOLET = "#A78BFA"
VIOLET_BAR = "#8B5CF6"
ROSE = "#FB7185"
ROSE_DEEP = "#E11D48"
SLATE = "#64748B"

TIERS: list[tuple[str, str, float, float]] = [
    ("Top-Tier Reasoning", "$8 / $40 MTok · Astra, Fable 5.2", 8.0, 40.0),
    ("Flagship Coding *", "$4 / $20 MTok · Opus 5.5, Gemini 4 Carbon", 4.0, 20.0),
    ("Mid-High", "$3 / $15 MTok · Gemini 4 Neon", 3.0, 15.0),
    ("Everyday Coding", "$2 / $10 MTok · GPT-6.2 Sol, Sonnet 5.5", 2.0, 10.0),
]


@dataclass(frozen=True)
class ParetoCallouts:
    """Layout coordinates for single-panel Pareto annotations."""

    s1_xytext: tuple[float, float]
    cas06_xytext: tuple[float, float]
    flu_only_xytext: tuple[float, float]
    flu_dec_xytext: tuple[float, float]
    s2_xytext: tuple[float, float]
    pre_xytext: tuple[float, float]
    rand_label_pos: tuple[float, float, float]
    thresh_offsets: dict[float, tuple[int, int, str]]


def _configure_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "figure.facecolor": BG_CANVAS,
            "savefig.facecolor": BG_CANVAS,
            "savefig.edgecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT_SECONDARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "text.parse_math": False,
            "axes.unicode_minus": False,
        }
    )


def _style_axes(ax: Axes, *, grid_axis: str = "both", tick_size: float = 10.2) -> None:
    ax.set_facecolor(BG_PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=tick_size, length=4, width=0.85)


def _add_header(
    fig: Figure,
    title: str,
    subtitle: str,
    *,
    left: float = 0.08,
    title_size: float = 16.0,
    subtitle_size: float = 10.3,
    title_y: float = 0.945,
    subtitle_y: float = 0.885,
) -> None:
    fig.text(
        left,
        title_y,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=TEXT_PRIMARY,
        ha="left",
        va="top",
    )
    fig.text(
        left,
        subtitle_y,
        subtitle,
        fontsize=subtitle_size,
        color=TEXT_MUTED,
        ha="left",
        va="top",
    )


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def _callout(
    ax: Axes,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    text: str,
    *,
    edge: str,
    text_color: str = TEXT_PRIMARY,
    ha: str = "left",
    va: str = "center",
    rad: float = 0.0,
) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va=va,
        fontsize=9.6,
        fontweight="semibold",
        color=text_color,
        linespacing=1.36,
        bbox={
            "boxstyle": "round,pad=0.45,rounding_size=0.22",
            "facecolor": BG_CALLOUT,
            "edgecolor": edge,
            "linewidth": 1.3,
            "alpha": 0.97,
        },
        arrowprops={
            "arrowstyle": "-|>,head_length=0.45,head_width=0.25",
            "color": edge,
            "linewidth": 1.2,
            "connectionstyle": f"arc3,rad={rad}",
            "shrinkA": 2,
            "shrinkB": 6,
        },
        zorder=8,
    )


def plot_pareto_single(
    pooled: dict[str, Any],
    model_label: str,
    cfg: ParetoCallouts,
    out_path: Path,
) -> None:
    """Plot a full-width single-panel Cost vs. Solve Rate Pareto chart."""
    summary = pooled["summary"]
    policies = summary["policies"]
    sweep = summary["pareto_sweep"]

    n_tasks = summary["tasks"]
    s1_resolved = summary["system1_only"]["resolved"]
    s1_rate = 100.0 * s1_resolved / n_tasks
    s2_usd = summary["system2_only"]["usd"]
    s2_resolved = summary["system2_only"]["resolved"]
    s2_rate = 100.0 * s2_resolved / n_tasks

    def _pct(row: dict[str, Any]) -> float:
        # The saved resolve_rate is rounded to four places, which can tip a label over (78.95 -> 79.0).
        return 100.0 * row["resolved"] / n_tasks

    cascade_pts = sorted(sweep["cascade"], key=lambda r: r["total_usd_est"])
    pre_pts = sorted(sweep["pre_route"], key=lambda r: r["total_usd_est"])
    flu_only = policies["fluency_only"]
    flu_dec = policies["fluency_plus_decision"]
    pre_def = policies["pre_route_default"]
    cas_06 = next(r for r in cascade_pts if r["escalate_threshold"] == 0.6)
    cas06_net_saved = (1.0 - cas_06["total_usd_est"] / s2_usd) * 100.0

    fig, ax = plt.subplots(figsize=(10.6, 6.6), dpi=200)
    _style_axes(ax, grid_axis="both", tick_size=10.5)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.81, bottom=0.225)
    _add_header(
        fig,
        f"Cost vs. Solve Rate \u2014 {model_label} + Claude Opus 5.5",
        f"{n_tasks} SWE-bench Verified tasks, agents without network  \u00b7  "
        f"Local {model_label} \u2192 Decision-1 \u2192 Claude Opus 5.5  \u00b7  "
        f"{cas06_net_saved:.1f}% saved at {cas_06['resolved']}/{n_tasks}",
        left=0.08,
        title_size=16.5,
        subtitle_size=10.5,
        title_y=0.955,
        subtitle_y=0.895,
    )

    ax.set_xlim(-0.40, 11.20)
    lowest = min([s1_rate] + [r["resolve_rate"] * 100.0 for r in cascade_pts + pre_pts])
    first_tick = int(5 * np.floor(lowest / 5.0))
    ax.set_ylim(first_tick - 4.5, 97.5)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xticklabels([f"${x}" for x in range(0, 11, 2)])
    ax.set_yticks(range(first_tick, 96, 5))
    ax.set_yticklabels([f"{y}%" for y in range(first_tick, 96, 5)])
    ax.set_xlabel(f"Total Cloud Spend for {n_tasks} Tasks (USD)", fontsize=11.5, labelpad=8)
    ax.set_ylabel("Solve Rate (%)", fontsize=11.5, labelpad=8)

    rand_x = np.array([0.0, s2_usd])
    rand_y = np.array([s1_rate, s2_rate])
    ax.plot(
        rand_x,
        rand_y,
        color=SLATE,
        linestyle="--",
        linewidth=1.7,
        label="Random Escalation Baseline",
        zorder=2,
    )
    rx, ry, rrot = cfg.rand_label_pos
    ax.text(
        rx,
        ry,
        "Random Escalation",
        color=TEXT_MUTED,
        fontsize=9.2,
        rotation=rrot,
        ha="left",
        va="top",
        zorder=2,
    )

    cas_x = np.array([r["total_usd_est"] for r in cascade_pts])
    cas_y = np.array([r["resolve_rate"] * 100.0 for r in cascade_pts])
    rand_interp = np.interp(cas_x, rand_x, rand_y)
    ax.fill_between(
        cas_x,
        rand_interp,
        cas_y,
        color=CYAN,
        alpha=0.10,
        label="Gain over Random Escalation",
        zorder=1,
    )

    pre_x = [r["total_usd_est"] for r in pre_pts]
    pre_y = [r["resolve_rate"] * 100.0 for r in pre_pts]
    ax.plot(
        pre_x,
        pre_y,
        color=ROSE,
        linestyle="--",
        linewidth=2.0,
        marker="o",
        markersize=5.6,
        markeredgecolor=BG_CANVAS,
        markeredgewidth=0.95,
        label="Judging Task Text Only (No Attempt)",
        zorder=3,
    )

    ax.plot(
        cas_x,
        cas_y,
        color=CYAN,
        linewidth=2.9,
        marker="o",
        markersize=7.6,
        markeredgecolor=BG_CANVAS,
        markeredgewidth=1.2,
        label="s2gate (Decision Threshold Sweep)",
        zorder=5,
    )

    ax.scatter(
        [0.0],
        [s1_rate],
        s=100,
        color=TEXT_SECONDARY,
        edgecolors=BG_CANVAS,
        linewidths=1.4,
        zorder=7,
    )
    ax.scatter(
        [cas_06["total_usd_est"]],
        [cas_06["resolve_rate"] * 100.0],
        s=310,
        marker="*",
        color=GOLD,
        edgecolors=BG_CANVAS,
        linewidths=1.1,
        label="s2gate, Saving Most (Threshold 0.60)",
        zorder=9,
    )
    ax.scatter(
        [flu_only["total_usd_est"]],
        [flu_only["resolve_rate"] * 100.0],
        s=115,
        marker="D",
        color=EMERALD,
        edgecolors=BG_CANVAS,
        linewidths=1.3,
        label="Token Cap Only (Benchmark Setting)",
        zorder=8,
    )
    ax.scatter(
        [flu_dec["total_usd_est"]],
        [flu_dec["resolve_rate"] * 100.0],
        s=120,
        marker="^",
        color=SKY,
        edgecolors=BG_CANVAS,
        linewidths=1.3,
        label="s2gate, Solving Most (Cap 4,500 + 0.55)",
        zorder=8,
    )
    ax.scatter(
        [s2_usd],
        [s2_rate],
        s=125,
        marker="s",
        color=VIOLET,
        edgecolors=BG_CANVAS,
        linewidths=1.4,
        label="Claude Opus 5.5 Alone",
        zorder=8,
    )

    for row in cascade_pts:
        t = row["escalate_threshold"]
        if t in cfg.thresh_offsets:
            dx, dy, ha = cfg.thresh_offsets[t]
            ax.annotate(
                f"t={t:.2f}",
                xy=(row["total_usd_est"], row["resolve_rate"] * 100.0),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=9.4,
                fontweight="semibold",
                color=CYAN,
                zorder=7,
            )

    _callout(
        ax,
        (0.0, s1_rate),
        cfg.s1_xytext,
        f"Local Model Alone\n{s1_resolved}/{n_tasks} ({s1_rate:.1f}%) \u00b7 $0.00",
        edge=TEXT_MUTED,
        ha="left",
        va="center",
    )
    _callout(
        ax,
        (cas_06["total_usd_est"], cas_06["resolve_rate"] * 100.0),
        cfg.cas06_xytext,
        "s2gate, Saving Most\n"
        f"{cas_06['resolved']}/{n_tasks} ({_pct(cas_06):.1f}%) \u00b7 "
        f"${cas_06['total_usd_est']:.2f} ({cas06_net_saved:.1f}% saved)",
        edge=GOLD,
        ha="left",
        va="center",
    )
    flu_only_saved = (1.0 - flu_only["total_usd_est"] / s2_usd) * 100.0
    _callout(
        ax,
        (flu_only["total_usd_est"], flu_only["resolve_rate"] * 100.0),
        cfg.flu_only_xytext,
        "Token Cap Only (benchmark)\n"
        f"{flu_only['resolved']}/{n_tasks} ({_pct(flu_only):.1f}%) \u00b7 "
        f"${flu_only['total_usd_est']:.2f} ({flu_only_saved:.1f}% saved)",
        edge=EMERALD,
        ha="center",
        va="center",
        rad=0.10,
    )
    flu_dec_saved = (1.0 - flu_dec["total_usd_est"] / s2_usd) * 100.0
    _callout(
        ax,
        (flu_dec["total_usd_est"], flu_dec["resolve_rate"] * 100.0),
        cfg.flu_dec_xytext,
        "s2gate, Solving Most\n"
        f"{flu_dec['resolved']}/{n_tasks} ({_pct(flu_dec):.1f}%) \u00b7 "
        f"${flu_dec['total_usd_est']:.2f} ({flu_dec_saved:.1f}% saved)",
        edge=SKY,
        ha="center",
        va="center",
        rad=-0.08,
    )
    _callout(
        ax,
        (s2_usd, s2_rate),
        cfg.s2_xytext,
        "Claude Opus 5.5 Alone\n"
        f"{s2_resolved}/{n_tasks} ({s2_rate:.1f}%) \u00b7 ${s2_usd:.2f}",
        edge=VIOLET,
        ha="center",
        va="center",
        rad=-0.10,
    )
    _callout(
        ax,
        (pre_def["total_usd_est"], pre_def["resolve_rate"] * 100.0),
        cfg.pre_xytext,
        "Judging Task Text Only\n"
        f"{pre_def['resolved']}/{n_tasks} ({_pct(pre_def):.1f}%) \u00b7 "
        f"${pre_def['total_usd_est']:.2f} (+{pre_def['delta_vs_random']:.1f} vs rand)",
        edge=ROSE,
        ha="center",
        va="center",
        rad=-0.10,
    )

    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.015),
        ncol=3,
        fontsize=9.2,
        frameon=True,
        facecolor=BG_CALLOUT,
        edgecolor=BORDER,
        labelcolor=TEXT_SECONDARY,
        borderpad=0.65,
        handlelength=2.1,
        columnspacing=1.3,
    )
    leg.set_zorder(9)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _extract_cascade_tokens(pooled: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    items = pooled["items"]
    base_in = sum(it["system2"]["tokens_in"] for it in items)
    base_out = sum(it["system2"]["tokens_out"] for it in items)
    escalated = [
        it
        for it in items
        if it["system1"]["patch_chars"] == 0
        or it["system1"]["exit_status"] != "Submitted"
        or it["post_eval"]["p_fails"] >= 0.60
    ]
    cas_in = sum(it["system2"]["tokens_in"] for it in escalated)
    cas_out = sum(it["system2"]["tokens_out"] for it in escalated)
    dec_in = sum(
        it["post_eval"]["usage"]["input_tokens"]
        for it in items
        if not (it["system1"]["patch_chars"] == 0 or it["system1"]["exit_status"] != "Submitted")
    )
    return base_in, base_out, cas_in, cas_out, dec_in, len(escalated)


def plot_savings_single(
    qwen_pooled: dict[str, Any],
    inkling_pooled: dict[str, Any],
    *,
    cached: bool,
    out_path: Path,
) -> None:
    """Plot a full-width single-panel 1,000-task spend projection (uncached or 80% cached)."""
    q_base_in, q_base_out, q_cas_in, q_cas_out, q_dec_in, q_esc = _extract_cascade_tokens(qwen_pooled)
    i_base_in, i_base_out, i_cas_in, i_cas_out, i_dec_in, i_esc = _extract_cascade_tokens(inkling_pooled)

    assert (i_base_in, i_base_out, i_cas_in, i_cas_out, i_esc, i_dec_in) == (
        2_081_898,
        91_635,
        595_489,
        29_800,
        15,
        158_556,
    )
    assert (q_base_in, q_base_out, q_cas_in, q_cas_out, q_esc, q_dec_in) == (
        2_081_898,
        91_635,
        1_285_287,
        52_909,
        24,
        118_242,
    )

    n_tasks = len(qwen_pooled["items"])
    scale = 1000.0 / n_tasks
    q_dec_1k = (q_dec_in * 0.042 / 1_000_000.0) * scale
    i_dec_1k = (i_dec_in * 0.042 / 1_000_000.0) * scale
    dec_range = f"${min(q_dec_1k, i_dec_1k):.2f}\u2013${max(q_dec_1k, i_dec_1k):.2f}"
    in_factor = 0.28 if cached else 1.0  # 20% uncached + 80% cached reads at 10% of list price

    rows: list[tuple[str, float, float, float, float, float, float, float]] = []
    for title, sub, p_in, p_out in TIERS:
        s2 = (i_base_in * in_factor * p_in + i_base_out * p_out) / 1_000_000.0 * scale
        ink = (i_cas_in * in_factor * p_in + i_cas_out * p_out) / 1_000_000.0 * scale + i_dec_1k
        qwn = (q_cas_in * in_factor * p_in + q_cas_out * p_out) / 1_000_000.0 * scale + q_dec_1k
        i_sav = s2 - ink
        q_sav = s2 - qwn
        rows.append(
            (
                f"{title}\n{sub}",
                s2,
                ink,
                i_sav,
                (i_sav / s2) * 100.0,
                qwn,
                q_sav,
                (q_sav / s2) * 100.0,
            )
        )

    fig, ax = plt.subplots(figsize=(10.8, 6.2), dpi=200)
    _style_axes(ax, grid_axis="x", tick_size=10.2)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.735, bottom=0.185)

    mode_title = (
        "Projected Cloud Spend per 1,000 Tasks \u2014 With 80% Prompt Caching"
        if cached
        else "Projected Cloud Spend per 1,000 Tasks \u2014 Uncached List Pricing"
    )
    mode_sub = (
        f"Scaled from {n_tasks} SWE-bench Verified tasks ('saving most' preset  \u00b7  "
        + ("80% cached input at 10% read rate" if cached else "Dec 2026 uncached list prices")
        + f"  \u00b7  incl. {dec_range} / 1k for Decision-1)"
    )
    _add_header(
        fig,
        mode_title,
        mode_sub,
        left=0.04,
        title_size=15.8,
        subtitle_size=10.1,
        title_y=0.955,
        subtitle_y=0.895,
    )

    y_idx = np.arange(len(TIERS))[::-1]
    bar_h = 0.24
    offset = 0.27

    s2_vals = [r[1] for r in rows]
    ink_vals = [r[2] for r in rows]
    i_savs = [r[3] for r in rows]
    i_pcts = [r[4] for r in rows]
    qwn_vals = [r[5] for r in rows]
    q_savs = [r[6] for r in rows]
    q_pcts = [r[7] for r in rows]

    ax.barh(
        y_idx + offset,
        s2_vals,
        height=bar_h,
        color=VIOLET_BAR,
        edgecolor=BG_CANVAS,
        linewidth=0.85,
        label="Cloud Model Alone",
        zorder=4,
    )
    ax.barh(
        y_idx,
        ink_vals,
        height=bar_h,
        color=SKY,
        edgecolor=BG_CANVAS,
        linewidth=0.85,
        label="s2gate \u00b7 Inkling-2-Mini",
        zorder=4,
    )
    ax.barh(
        y_idx - offset,
        qwn_vals,
        height=bar_h,
        color=GOLD,
        edgecolor=BG_CANVAS,
        linewidth=0.85,
        label="s2gate \u00b7 Qwen4-35B-A3B-FP8",
        zorder=4,
    )

    max_x = max(s2_vals)
    ax.set_xlim(0, max_x * 1.46)
    for y, s2_v, ink_v, i_sav, i_pct, qwn_v, q_sav, q_pct in zip(
        y_idx, s2_vals, ink_vals, i_savs, i_pcts, qwn_vals, q_savs, q_pcts, strict=True
    ):
        ax.text(
            s2_v + max_x * 0.018,
            y + offset,
            f"${s2_v:,.0f}",
            color=TEXT_SECONDARY,
            fontsize=10.2,
            fontweight="semibold",
            va="center",
            ha="left",
            zorder=5,
        )
        for row_y, val, sav, pct, col, bg, ec in [
            (y, ink_v, i_sav, i_pct, SKY, "#0D223A", "#1E5F8A"),
            (y - offset, qwn_v, q_sav, q_pct, GOLD, "#0B2922", "#1D6B55"),
        ]:
            ax.text(
                val + max_x * 0.018,
                row_y,
                f"${val:,.0f}",
                color=col,
                fontsize=10.2,
                fontweight="bold",
                va="center",
                ha="left",
                zorder=5,
            )
            ax.text(
                val + max_x * 0.145,
                row_y,
                f"saves ${sav:,.0f} ({pct:.1f}%)",
                color=EMERALD if col == GOLD else SKY,
                fontsize=9.4,
                fontweight="bold",
                va="center",
                ha="left",
                bbox={
                    "boxstyle": "round,pad=0.20,rounding_size=0.16",
                    "facecolor": bg,
                    "edgecolor": ec,
                    "linewidth": 0.9,
                },
                zorder=6,
            )

    ax.set_yticks(y_idx)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.2, color=TEXT_SECONDARY)
    ax.set_ylim(-0.62, len(TIERS) - 0.38)
    ax.set_xlabel("Spend per 1,000 Tasks (USD)", fontsize=11.0, labelpad=8)
    ax.xaxis.set_major_formatter(lambda v, _pos: f"${int(v)}")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.30, 0.835),
        ncol=3,
        fontsize=9.8,
        frameon=True,
        facecolor=BG_CALLOUT,
        edgecolor=BORDER,
        labelcolor=TEXT_SECONDARY,
        columnspacing=1.2,
    )

    footnote = (
        "* Claude Opus 5.5 measured; other tiers projected from the same token counts. "
        f"Decision-1 adds {dec_range} per 1,000 tasks ($0 self-hosted)."
    )
    if cached:
        footnote += (
            "\nCached input is billed at 10% of list price, Anthropic's rate. "
            "OpenAI and Google bill 5%, lowering their cached spend by ~8%."
        )
    fig.text(
        0.04,
        0.025,
        footnote,
        fontsize=8.8,
        color=TEXT_MUTED,
        ha="left",
        va="bottom",
    )

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_auroc_single(
    pooled: dict[str, Any],
    model_label: str,
    out_path: Path,
) -> None:
    """Plot a full-width single-panel routing-signal AUROC chart."""
    diag = pooled["summary"]["diagnostics"]
    n_tasks = pooled["summary"]["tasks"]
    n_submitted = pooled["summary"]["system1_only"]["submitted"]
    bars = [
        (f"Post-Attempt p_fails\n(All Tasks, n = {n_tasks})", diag["post_eval_p_fails_auroc_all_s2_helps"], GOLD),
        (f"Local Output Tokens\n(tokens_out, n = {n_tasks})", diag["s1_tokens_out_auroc_s2_helps"], EMERALD),
        (
            f"Post-Attempt p_fails\n(Submitted, n = {n_submitted})",
            diag["post_eval_p_fails_auroc_submitted_s2_helps"],
            CYAN,
        ),
        (f"Pre-Route p_system2\n(Issue Only, n = {n_tasks})", diag["pre_route_p_system2_auroc_s2_helps"], ROSE),
        (
            f"Pre-Route Difficulty\n(Issue Only, n = {n_tasks})",
            diag["pre_route_difficulty_auroc_s2_helps"],
            ROSE_DEEP,
        ),
    ]
    y_pos = np.array([4.35, 3.35, 2.35, 0.95, 0.0])
    labels = [b[0] for b in bars]
    values = [b[1] for b in bars]
    colors = [b[2] for b in bars]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    _style_axes(ax, grid_axis="x", tick_size=10.2)
    fig.subplots_adjust(left=0.255, right=0.97, top=0.79, bottom=0.145)
    _add_header(
        fig,
        f"Routing Signal Predictive Power (AUROC) \u2014 {model_label}",
        f"{n_tasks} SWE-bench Verified tasks ({n_submitted}/{n_tasks} submitted)  \u00b7  "
        "Predicting when Claude Opus 5.5 rescues a failed local attempt",
        left=0.04,
        title_size=15.5,
        subtitle_size=10.2,
        title_y=0.95,
        subtitle_y=0.885,
    )

    ax.axvline(0.50, color=SLATE, linestyle="--", linewidth=1.45, zorder=2)
    ax.text(
        0.508,
        4.95,
        "0.50 (Coin Flip)",
        color=TEXT_MUTED,
        fontsize=9.4,
        fontweight="semibold",
        ha="left",
        va="top",
        zorder=3,
    )

    ax.barh(y_pos, values, height=0.60, color=colors, edgecolor=BG_CANVAS, linewidth=0.85, zorder=4)
    for y, val, col in zip(y_pos, values, colors, strict=True):
        ax.text(
            val + 0.012,
            y,
            f"{val:.3f}",
            color=col,
            fontsize=10.6,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=5,
        )

    ax.axhline(1.65, color=BORDER, linestyle="-", linewidth=1.05, zorder=2)
    ax.text(
        0.992,
        1.78,
        "AFTER LOCAL ATTEMPT",
        color=EMERALD,
        fontsize=8.8,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax.text(
        0.992,
        1.52,
        "BEFORE LOCAL ATTEMPT",
        color=ROSE,
        fontsize=8.8,
        fontweight="bold",
        ha="right",
        va="top",
    )

    ax.set_xlim(0.38, 1.01)
    ax.set_ylim(-0.55, 5.10)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.2, color=TEXT_SECONDARY)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUROC (Claude Opus 5.5 Rescues Failed Local Attempt)", fontsize=11.0, labelpad=8)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_splits_single(
    dev: dict[str, Any],
    holdout: dict[str, Any],
    model_label: str,
    out_path: Path,
) -> None:
    """Plot a full-width single-panel first-half vs. held-out-half solve-rate chart."""

    def _split_rates(split_summary: dict[str, Any]) -> list[float]:
        pol = split_summary["policies"]
        cas_06 = next(
            r for r in split_summary["pareto_sweep"]["cascade"] if r["escalate_threshold"] == 0.6
        )
        return [
            split_summary["system1_only"]["resolve_rate"] * 100.0,
            pol["pre_route_default"]["resolve_rate"] * 100.0,
            cas_06["resolve_rate"] * 100.0,
            pol["fluency_only"]["resolve_rate"] * 100.0,
            pol["fluency_plus_decision"]["resolve_rate"] * 100.0,
            split_summary["system2_only"]["resolve_rate"] * 100.0,
        ]

    dev_rates = _split_rates(dev["summary"])
    hold_rates = _split_rates(holdout["summary"])
    n_dev = dev["summary"]["tasks"]
    n_hold = holdout["summary"]["tasks"]
    policy_labels = [
        "Local\nOnly",
        "Pre-Route\n@ 0.65",
        "Cascade\n@ 0.60",
        "Token Cap\nOnly",
        "Cap +\nDecision",
        "Opus 5.5\nOnly",
    ]
    x = np.arange(len(policy_labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    _style_axes(ax, grid_axis="y", tick_size=10.2)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.145)
    _add_header(
        fig,
        f"First Half vs. Held-Out Half Solve Rate \u2014 {model_label}",
        f"SWE-bench Verified (n = {n_dev + n_hold})  \u00b7  "
        f"{n_dev} tasks from the first 30 (0..29) vs. {n_hold} from the 30 held-out (30..59)",
        left=0.04,
        title_size=15.5,
        subtitle_size=10.2,
        title_y=0.95,
        subtitle_y=0.885,
    )

    b1 = ax.bar(
        x - width / 2,
        dev_rates,
        width=width,
        color=SKY,
        edgecolor=BG_CANVAS,
        linewidth=0.85,
        label=f"First Half ({n_dev} Tasks)",
        zorder=4,
    )
    b2 = ax.bar(
        x + width / 2,
        hold_rates,
        width=width,
        color=EMERALD,
        edgecolor=BG_CANVAS,
        linewidth=0.85,
        label=f"Held-Out Half ({n_hold} Tasks)",
        zorder=4,
    )

    for rect, col in [(r, SKY) for r in b1] + [(r, EMERALD) for r in b2]:
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            h + 1.5,
            f"{h:.0f}%",
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color=col,
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(policy_labels, fontsize=10.0, color=TEXT_SECONDARY)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{y}%" for y in range(0, 101, 20)])
    ax.set_ylabel("Solve Rate (%)", fontsize=11.0, labelpad=8)
    leg = ax.legend(
        loc="upper left",
        fontsize=9.8,
        frameon=True,
        facecolor=BG_CALLOUT,
        edgecolor=BORDER,
        labelcolor=TEXT_SECONDARY,
    )
    leg.set_zorder(6)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Generate all 8 single-panel benchmark PNG charts into `assets/`."""
    _configure_theme()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    qwen_pooled = _load_json("orchestrator-qwen4-offline60-pooled.json")
    qwen_dev = _load_json("orchestrator-qwen4-offline30.json")
    qwen_holdout = _load_json("orchestrator-qwen4-offline30-holdout.json")
    inkling_pooled = _load_json("orchestrator-inkling-offline60-pooled.json")
    inkling_dev = _load_json("orchestrator-inkling-offline30.json")
    inkling_holdout = _load_json("orchestrator-inkling-offline30-holdout.json")

    qwen_pareto_cfg = ParetoCallouts(
        s1_xytext=(0.75, 48.6),
        cas06_xytext=(0.15, 92.2),
        flu_only_xytext=(5.15, 93.8),
        flu_dec_xytext=(9.00, 93.8),
        s2_xytext=(9.15, 74.0),
        pre_xytext=(6.25, 64.0),
        rand_label_pos=(2.35, 60.4, 18.3),
        thresh_offsets={
            0.8: (-8, 12, "right"),
            0.7: (-6, -15, "right"),
            0.5: (-8, 12, "right"),
            0.4: (12, 14, "center"),
            0.3: (8, 12, "left"),
        },
    )
    inkling_pareto_cfg = ParetoCallouts(
        s1_xytext=(0.75, 63.2),
        cas06_xytext=(0.15, 85.2),
        flu_only_xytext=(4.65, 93.8),
        flu_dec_xytext=(8.85, 93.8),
        s2_xytext=(9.15, 74.0),
        pre_xytext=(6.35, 64.0),
        rand_label_pos=(2.75, 70.6, 16.0),
        thresh_offsets={
            0.8: (-8, 12, "right"),
            0.7: (-10, 12, "right"),
            0.5: (-6, 13, "right"),
            0.4: (8, -16, "left"),
            0.3: (8, 12, "left"),
        },
    )

    plot_pareto_single(
        qwen_pooled,
        "Qwen4-35B-A3B-FP8",
        qwen_pareto_cfg,
        ASSETS_DIR / "benchmark-pareto-qwen4.png",
    )
    plot_pareto_single(
        inkling_pooled,
        "Inkling-2-Mini",
        inkling_pareto_cfg,
        ASSETS_DIR / "benchmark-pareto-inkling.png",
    )
    plot_savings_single(
        qwen_pooled,
        inkling_pooled,
        cached=False,
        out_path=ASSETS_DIR / "benchmark-savings-uncached.png",
    )
    plot_savings_single(
        qwen_pooled,
        inkling_pooled,
        cached=True,
        out_path=ASSETS_DIR / "benchmark-savings-cached.png",
    )
    plot_auroc_single(
        qwen_pooled,
        "Qwen4-35B-A3B-FP8",
        ASSETS_DIR / "benchmark-signals-qwen4-auroc.png",
    )
    plot_auroc_single(
        inkling_pooled,
        "Inkling-2-Mini",
        ASSETS_DIR / "benchmark-signals-inkling-auroc.png",
    )
    plot_splits_single(
        qwen_dev,
        qwen_holdout,
        "Qwen4-35B-A3B-FP8",
        ASSETS_DIR / "benchmark-signals-qwen4-splits.png",
    )
    plot_splits_single(
        inkling_dev,
        inkling_holdout,
        "Inkling-2-Mini",
        ASSETS_DIR / "benchmark-signals-inkling-splits.png",
    )
    print("Generated 8 single-panel benchmark charts in", ASSETS_DIR)


if __name__ == "__main__":
    main()
