# -*- coding: utf-8 -*-
"""
Process avg_all_mu.csv under sis_double_lattice_k4_mu_output and plot only:
1) first nonzero mu vs xi for 4 groups x 2 branches
3) avg_rho_AB at first nonzero mu vs xi for 4 groups x 2 branches

This version is modified to be consistent with the previous PRL-style plotting rules:
- color encodes correlation structure only;
- outbreak uses solid line + circle marker;
- extinction uses dashed line + square marker;
- exactly three major ticks on both axes;
- one minor tick between adjacent major ticks;
- 3% blank space at both ends of axes;
- inward ticks;
- no background grid.

Rule for first nonzero mu:
    sort avg_all_mu.csv by mu from small to large,
    then take the first row with avg_rho_total > 0.

Put this .py file in the same directory as sis_double_lattice_k4_mu_output, then run:
    python lattice-xi_PRL_fig13.py
"""

# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'two_disease/lattice/simulation'
_bundle_os.chdir(_SIMULATION_DIR)


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Basic settings
# =========================
BASE_DIR = Path("sis_double_lattice_k4_mu_output")
OUTPUT_DIR = Path("xi_first_nonzero_mu_figures_PRL_fig13")
OUTPUT_DIR.mkdir(exist_ok=True)

FIG_DPI = 300
AXIS_PADDING_FRACTION = 0.03

GROUPS = [
    "sigma0_shared",
    "uniform_shared",
    "uniform_independent",
    "uniform_negative",
]

BRANCHES = ["outbreak", "extinction"]

GROUP_LABELS = {
    "sigma0_shared": "homogeneous",
    "uniform_shared": r"$\rho = 1$",
    "uniform_independent": r"$\rho = 0$",
    "uniform_negative": r"$\rho = -1$",
}

BRANCH_LABELS = {
    "outbreak": "outbreak",
    "extinction": "extinction",
}

# Same color scheme as the previously modified two-R plotting code.
GROUP_COLORS = {
    "sigma0_shared": "#000000",        # homogeneous: black
    "uniform_shared": "#4E2786",       # rho = 1: purple
    "uniform_independent": "#33ACB9",  # rho = 0: cyan
    "uniform_negative": "#2166AC",     # rho = -1: dark blue
}

# Branch style is represented only by line style + marker.
BRANCH_LINESTYLES = {
    "outbreak": "-",
    "extinction": "--",
}

BRANCH_MARKERS = {
    "outbreak": "o",
    "extinction": "s",
}


# =========================
# Helper functions
# =========================
def setup_plot_style():
    """Basic global plotting setup."""
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]


def parse_xi_from_dirname(dirname: str) -> float:
    """Convert xi_1p2 to 1.2, xi_2 to 2.0."""
    name = dirname.strip()
    if not name.startswith("xi_"):
        raise ValueError(f"Invalid xi directory name: {dirname}")
    value_str = name.replace("xi_", "", 1).replace("p", ".")
    return float(value_str)


def safe_numeric(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to numeric, invalid values become NaN."""
    return pd.to_numeric(series, errors="coerce")


def parse_float_values(text, expected_count=None):
    """Parse a list of float values from user input."""
    if text is None:
        return None

    text = str(text).strip().replace(",", " ")
    parts = [p for p in text.split() if p]

    if expected_count is not None and len(parts) != expected_count:
        return None

    try:
        values = [float(p.replace("p", ".")) for p in parts]
    except ValueError:
        return None

    return values


def read_first_nonzero_row(csv_path: Path):
    """
    Return the first row with avg_rho_total > 0 after sorting by mu.
    If no valid row exists, return None.
    """
    if not csv_path.exists():
        return None

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[WARN] Failed to read {csv_path}: {e}")
        return None

    df.columns = [str(c).strip() for c in df.columns]

    required_cols = ["mu", "avg_rho_total", "avg_rho_AB"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[WARN] Missing columns {missing} in {csv_path}")
        return None

    df["mu"] = safe_numeric(df["mu"])
    df["avg_rho_total"] = safe_numeric(df["avg_rho_total"])
    df["avg_rho_AB"] = safe_numeric(df["avg_rho_AB"])

    df = df.dropna(subset=["mu", "avg_rho_total"]).sort_values("mu")
    valid = df[df["avg_rho_total"] > 0]

    if valid.empty:
        return None

    return valid.iloc[0]


def collect_summary() -> pd.DataFrame:
    """Collect first nonzero mu and rho_AB for each xi/group/branch."""
    rows = []

    if not BASE_DIR.exists():
        raise FileNotFoundError(
            f"Cannot find {BASE_DIR}. Put this script in the same directory as {BASE_DIR}."
        )

    xi_dirs = sorted(
        [p for p in BASE_DIR.iterdir() if p.is_dir() and p.name.startswith("xi_")],
        key=lambda p: parse_xi_from_dirname(p.name),
    )

    if not xi_dirs:
        raise FileNotFoundError(f"No xi_* folders found under {BASE_DIR}")

    for xi_dir in xi_dirs:
        xi_value = parse_xi_from_dirname(xi_dir.name)

        for group in GROUPS:
            for branch in BRANCHES:
                csv_path = xi_dir / group / branch / "avg_all_mu.csv"
                first_row = read_first_nonzero_row(csv_path)

                if first_row is None:
                    first_mu = np.nan
                    rho_ab = np.nan
                    status = "missing_or_no_nonzero"
                else:
                    first_mu = float(first_row["mu"])
                    rho_ab = float(first_row["avg_rho_AB"])
                    status = "ok"

                rows.append(
                    {
                        "xi": xi_value,
                        "xi_dir": xi_dir.name,
                        "group": group,
                        "branch": branch,
                        "first_nonzero_mu": first_mu,
                        "rho_AB_at_first_nonzero_mu": rho_ab,
                        "status": status,
                        "csv_path": str(csv_path),
                    }
                )

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["xi", "group", "branch"]).reset_index(drop=True)
    return summary


def report_available_xi(summary: pd.DataFrame):
    """Print the available xi values to help choose the display range."""
    xis = sorted(summary["xi"].dropna().unique().tolist())
    if not xis:
        print("No valid xi values detected.")
        return

    print("\nDetected xi values:")
    print("  " + ", ".join(f"{x:g}" for x in xis))


def ask_axis_settings_for_figure(summary: pd.DataFrame, figure_name: str, y_label_hint: str):
    """
    Ask the user for:
      - the x-axis range [xmin xmax]
      - exactly three y-axis major ticks [y1 y2 y3]
    """
    print(f"\n=== Axis settings for {figure_name} ===")
    report_available_xi(summary)

    while True:
        text = input(
            "Enter the X-axis xi range [xmin xmax], for example 0 10: "
        ).strip()
        values = parse_float_values(text, expected_count=2)
        if values is not None:
            x_min, x_max = values
            if x_min > x_max:
                x_min, x_max = x_max, x_min
            if x_max > x_min:
                break
        print("Invalid X range. Please enter two different numbers.")

    while True:
        text = input(
            f"Enter exactly three Y-axis major ticks for {y_label_hint} "
            "[y1 y2 y3], for example 0 0.5 1.0: "
        ).strip()
        values = parse_float_values(text, expected_count=3)
        if values is not None and values[0] < values[1] < values[2]:
            y_ticks = values
            break
        print("Invalid Y ticks. Please enter three strictly increasing numbers.")

    x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]

    return {
        "x_min": x_min,
        "x_max": x_max,
        "x_ticks": x_ticks,
        "y_ticks": y_ticks,
    }


def apply_three_tick_axis_style(ax, axis_settings):
    """
    Apply the requested axis style:
      - exactly three major ticks on both axes;
      - one minor tick between adjacent major ticks;
      - 3% blank space at both ends;
      - inward ticks;
      - no background grid.
    """
    x_ticks = list(axis_settings["x_ticks"])
    y_ticks = list(axis_settings["y_ticks"])

    x_span = x_ticks[-1] - x_ticks[0]
    y_span = y_ticks[-1] - y_ticks[0]

    x_pad = AXIS_PADDING_FRACTION * x_span
    y_pad = AXIS_PADDING_FRACTION * y_span

    ax.set_xlim(x_ticks[0] - x_pad, x_ticks[-1] + x_pad)
    ax.set_ylim(y_ticks[0] - y_pad, y_ticks[-1] + y_pad)

    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)

    ax.set_xticks(
        [0.5 * (x_ticks[0] + x_ticks[1]), 0.5 * (x_ticks[1] + x_ticks[2])],
        minor=True,
    )
    ax.set_yticks(
        [0.5 * (y_ticks[0] + y_ticks[1]), 0.5 * (y_ticks[1] + y_ticks[2])],
        minor=True,
    )

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6.0,
        width=1.1,
        labelsize=11,
        bottom=True,
        left=True,
        top=False,
        right=False,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3.2,
        width=0.9,
        bottom=True,
        left=True,
        top=False,
        right=False,
    )

    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.1)


def beautify_axis(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(frameon=False, fontsize=9)



def save_current_figure(filename: str):
    png_path = OUTPUT_DIR / f"{filename}.png"
    pdf_path = OUTPUT_DIR / f"{filename}.pdf"
    plt.tight_layout()
    plt.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {png_path}")
    print(f"[OK] Saved {pdf_path}")


# =========================
# Plot functions
# =========================
def plot_first_mu(summary: pd.DataFrame, axis_settings=None):
    if axis_settings is None:
        axis_settings = ask_axis_settings_for_figure(
            summary,
            figure_name="Figure 1",
            y_label_hint="First nonzero μ",
        )

    plt.figure(figsize=(8, 5.5))
    ax = plt.gca()

    for group in GROUPS:
        for branch in BRANCHES:
            sub = summary[(summary["group"] == group) & (summary["branch"] == branch)]
            sub = sub.dropna(subset=["xi", "first_nonzero_mu"]).sort_values("xi")
            if sub.empty:
                continue

            label = f"{GROUP_LABELS[group]} - {BRANCH_LABELS[branch]}"
            ax.plot(
                sub["xi"],
                sub["first_nonzero_mu"],
                marker=BRANCH_MARKERS[branch],
                linestyle=BRANCH_LINESTYLES[branch],
                linewidth=1.8,
                markersize=5,
                color=GROUP_COLORS[group],
                markerfacecolor=GROUP_COLORS[group],
                markeredgecolor=GROUP_COLORS[group],
                label=label,
            )

    apply_three_tick_axis_style(ax, axis_settings)
    beautify_axis(
        ax,
        xlabel=r"$\xi$",
        ylabel="First nonzero μ",
        title="First μ with avg_rho_total > 0",
    )
    save_current_figure("fig1_first_nonzero_mu_vs_xi_PRL")



def plot_rho_ab_at_first_mu(summary: pd.DataFrame, axis_settings=None):
    if axis_settings is None:
        axis_settings = ask_axis_settings_for_figure(
            summary,
            figure_name="Figure 3",
            y_label_hint="avg_rho_AB at first nonzero μ",
        )

    plt.figure(figsize=(8, 5.5))
    ax = plt.gca()

    for group in GROUPS:
        for branch in BRANCHES:
            sub = summary[(summary["group"] == group) & (summary["branch"] == branch)]
            sub = sub.dropna(subset=["xi", "rho_AB_at_first_nonzero_mu"]).sort_values("xi")
            if sub.empty:
                continue

            label = f"{GROUP_LABELS[group]} - {BRANCH_LABELS[branch]}"
            ax.plot(
                sub["xi"],
                sub["rho_AB_at_first_nonzero_mu"],
                marker=BRANCH_MARKERS[branch],
                linestyle=BRANCH_LINESTYLES[branch],
                linewidth=1.8,
                markersize=5,
                color=GROUP_COLORS[group],
                markerfacecolor=GROUP_COLORS[group],
                markeredgecolor=GROUP_COLORS[group],
                label=label,
            )

    apply_three_tick_axis_style(ax, axis_settings)
    beautify_axis(
        ax,
        xlabel=r"$\xi$",
        ylabel=r"avg_rho_AB at first nonzero $\mu$",
        title=r"AB density at first $\mu$ with avg_rho_total > 0",
    )
    save_current_figure("fig3_rho_AB_at_first_nonzero_mu_vs_xi_PRL")


# =========================
# Main
# =========================
def main():
    setup_plot_style()

    summary = collect_summary()

    summary_path = OUTPUT_DIR / "first_nonzero_mu_summary_PRL_fig13.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {summary_path}")

    fig1_axis_settings = ask_axis_settings_for_figure(
        summary,
        figure_name="Figure 1",
        y_label_hint="First nonzero μ",
    )
    plot_first_mu(summary, axis_settings=fig1_axis_settings)

    fig3_axis_settings = ask_axis_settings_for_figure(
        summary,
        figure_name="Figure 3",
        y_label_hint="avg_rho_AB at first nonzero μ",
    )
    plot_rho_ab_at_first_mu(summary, axis_settings=fig3_axis_settings)

    print("\nDone.")
    print(f"All outputs are in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
