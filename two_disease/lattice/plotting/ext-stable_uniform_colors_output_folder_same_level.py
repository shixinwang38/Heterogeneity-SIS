
# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'two_disease/lattice/simulation'
_bundle_os.chdir(_SIMULATION_DIR)

import os
import re
import glob
import math
import numpy as np
import pandas as pd

# Use a non-interactive backend so the script also works on servers.
# The script still uses input() to ask tick start/end/interval.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import AutoMinorLocator, MultipleLocator


# ============================================================
# 1. Path settings
# Put this Python script in the same directory as:
#   sis_double_lattice_xi4_core_scatter_output/
# ============================================================
try:
    SCRIPT_DIR = str(_SIMULATION_DIR)
except NameError:
    SCRIPT_DIR = os.getcwd()

ROOT_DIR = os.path.join(
    SCRIPT_DIR,
    "sis_double_lattice_xi4_core_scatter_output",
    "xi_4"
)

# 输出文件保存在“与脚本同级的一个文件夹”中
FIG_ROOT = os.path.join(SCRIPT_DIR, "fig_core_scatter_selected_pdf_uniform_colors")
FIG_DIRS = {
    "W_AB_R_u": os.path.join(FIG_ROOT, "W_figures"),
    "B_AB_u": os.path.join(FIG_ROOT, "B_figures"),
}
for _d in FIG_DIRS.values():
    os.makedirs(_d, exist_ok=True)

print(f"[INFO] ROOT_DIR = {ROOT_DIR}")
print(f"[INFO] FIG_ROOT = {FIG_ROOT}")
print(f"[INFO] W_DIR    = {FIG_DIRS['W_AB_R_u']}")
print(f"[INFO] B_DIR    = {FIG_DIRS['B_AB_u']}")


# ============================================================
# 2. Group labels, order, colors, and markers
# New cool palette, consistent with the previous purple-cyan-blue scheme.
# ============================================================
GROUP_LABELS = {
    "uniform_shared": r"corr = 1",
    "uniform_independent": r"corr = 0",
    "uniform_negative": r"corr = -1",
    "sigma0_shared": r"homogeneous",
}

# Scatter colors.
GROUP_COLORS = {
    "uniform_shared": "#4E2786",       # corr = 1, purple
    "uniform_independent": "#33ACB9",  # corr = 0, cyan
    "uniform_negative": "#2166AC",     # corr = -1, blue
    "sigma0_shared": "#000000",        # homogeneous, black
}

# Trend-line colors: slightly deeper than scatter colors.
LINE_COLORS = {
    "uniform_shared": "#4E2786",       # corr = 1, purple
    "uniform_independent": "#33ACB9",  # corr = 0, cyan
    "uniform_negative": "#2166AC",     # corr = -1, blue
    "sigma0_shared": "#000000",        # homogeneous, black
}

GROUP_MARKERS = {
    "uniform_shared": "o",
    "uniform_independent": "o",
    "uniform_negative": "o",
    "sigma0_shared": "o",
}

GROUP_ORDER = [
    "uniform_shared",
    "uniform_independent",
    "uniform_negative",
    "sigma0_shared",
]

# Only draw these two mu-type figures.
TARGET_MU_TYPES = [
    "mu_ext",
    "mu_common_stable",
]


# ============================================================
# 3. Mu types
# ============================================================
MU_TYPE_LABELS = {
    "mu_ext": r"$\mu_{\mathrm{ext}}$",
    "mu_mid": r"$\mu_{\mathrm{mid}}$",
    "mu_out": r"$\mu_{\mathrm{out}}$",
    "mu_stable": r"$\mu_{\mathrm{stable}}$",
    "mu_common_stable": r"$\mu_{\mathrm{common\ stable}}$",
}


# ============================================================
# 4. Plot parameters
# ============================================================
ETA_AB = 0.03

# Points: darker than the old version.
POINT_SIZE_SINGLE = 45
POINT_ALPHA_SINGLE = 0.75

# Stable/common-stable trend lines: keep lines but make them partly transparent
# so they do not block each other.
TREND_LINEWIDTH = 6
TREND_ALPHA = 0.75

# Extinction figure: no trend lines; use dashed ellipses for dense areas.
ELLIPSE_LINEWIDTH = 2.2
ELLIPSE_ALPHA = 0.95
ELLIPSE_LINESTYLE = (0, (5, 3))

THRESHOLD_LINEWIDTH = 1.7

# Quantile-binned trend line settings.
PLOT_BIN_MEAN = True
N_BINS = 80
MIN_POINTS_PER_BIN = 5
SMOOTH_WINDOW = 3

# Extend common-stable trend lines into the sparse right tail.
TREND_EXTEND_TAIL = True
TREND_TAIL_QUANTILES = [0.96, 0.98, 0.995]

# W plot: remove W = 0 points.
FILTER_ZERO_W = True
W_EPS = 0.0

# Figure settings.
DPI = 350
FIGSIZE = (10.2, 7.6)

# Background grid: removed according to requirement.
SHOW_GRID = False

# Reference lines.
# SHOW_ETA_AB_LINE=True keeps the horizontal eta_AB=0.03 line.
# B_AB_u plots always keep a vertical dashed reference line at x=0.
SHOW_ETA_AB_LINE = True
SHOW_B_ZERO_LINE = True

# Ask axis limit and tick interval before saving each plot.
ASK_AXIS_SETTINGS = True


# ============================================================
# 5. Parsing and reading helpers
# ============================================================
def parse_group_from_filename(filename: str):
    base = os.path.basename(filename)
    for group in GROUP_ORDER:
        if group in base:
            return group
    return None


def parse_mu_from_filename(filename: str):
    base = os.path.basename(filename)
    match = re.search(r"mu([0-9]+p[0-9]+|[0-9]+)", base)
    if match is None:
        return np.nan
    return float(match.group(1).replace("p", "."))


def parse_branch_from_filename(filename: str):
    base = os.path.basename(filename)
    if "extinction" in base:
        return "extinction"
    if "outbreak" in base:
        return "outbreak"
    return "unknown"


def get_y_column(df: pd.DataFrame) -> str:
    """Prefer repeat-mean output; keep fallback for older data."""
    if "rho_AB_Cu_mean" in df.columns:
        return "rho_AB_Cu_mean"
    if "rho_AB_Cu" in df.columns:
        return "rho_AB_Cu"
    raise ValueError("Missing y column: expected rho_AB_Cu_mean or rho_AB_Cu")


def read_mu_type_data(mu_type: str) -> pd.DataFrame:
    """
    Read only repeat-mean files generated by the repeat=10 C++ code:
        *_repeat_mean.csv
    """
    mu_dir = os.path.join(ROOT_DIR, mu_type)
    files = sorted(glob.glob(os.path.join(mu_dir, "*_repeat_mean.csv")))

    if len(files) == 0:
        print(f"[WARNING] No *_repeat_mean.csv files found in: {mu_dir}")
        return pd.DataFrame()

    dfs = []
    for file in files:
        group = parse_group_from_filename(file)
        branch = parse_branch_from_filename(file)
        mu = parse_mu_from_filename(file)

        if group is None:
            print(f"[WARNING] Cannot parse group from file: {file}")
            continue

        try:
            df = pd.read_csv(file)
        except Exception as exc:
            print(f"[WARNING] Cannot read file: {file}\n  {exc}")
            continue

        required = {"node", "W_AB_R_u", "B_AB_u", "rho_AB_Cu_mean"}
        if not required.issubset(df.columns):
            print(f"[WARNING] Missing required repeat-mean columns in file: {file}")
            print(f"[WARNING] Required columns = {sorted(required)}")
            print(f"[WARNING] Found columns    = {df.columns.tolist()}")
            continue

        numeric_cols = [
            "RA_Cu_mean", "RB_Cu_mean", "dA", "dB",
            "W_AB_R_u", "B_AB_u", "rho_AB_Cu_mean", "rho_AB_Cu_std",
            "I_AB_u_mean", "valid_repeat_count", "failed_repeat_count",
            "total_repeat_count",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Only keep rows whose mean is based on at least one successful repeat.
        if "valid_repeat_count" in df.columns:
            before = len(df)
            df = df[df["valid_repeat_count"].fillna(0) > 0]
            after = len(df)
            if after < before:
                print(f"[INFO] Removed invalid repeat-mean rows in {os.path.basename(file)}: {before-after}/{before}")

        df["group"] = group
        df["branch"] = branch
        df["mu"] = mu
        df["file"] = os.path.basename(file)
        df["mu_type"] = mu_type
        dfs.append(df)

    if len(dfs) == 0:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)


# ============================================================
# 6. Axis and plotting helpers
# ============================================================
def x_axis_config(x_col: str):
    if x_col == "W_AB_R_u":
        return {
            "xlabel": r"Local potential AB-core strength $W^{AB}_{R,u}$",
            "short_xlabel": r"$W^{AB}_{R,u}$",
            "title_name": r"$W^{AB}_{R,u}$",
            "suffix": "Wab_Wgt0" if FILTER_ZERO_W else "Wab",
            "out_dir": FIG_DIRS["W_AB_R_u"],
        }

    if x_col == "B_AB_u":
        return {
            "xlabel": r"Local bottleneck margin $B^{AB}_{u}=\min(d_A,d_B)$",
            "short_xlabel": r"$B^{AB}_{u}$",
            "title_name": r"$B^{AB}_{u}$",
            "suffix": "Bab",
            "out_dir": FIG_DIRS["B_AB_u"],
        }

    return {
        "xlabel": x_col,
        "short_xlabel": x_col,
        "title_name": x_col,
        "suffix": x_col,
        "out_dir": FIG_ROOT,
    }


def filter_for_x(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    out = out[np.isfinite(out[x_col]) & np.isfinite(out[y_col])]

    if x_col == "W_AB_R_u" and FILTER_ZERO_W:
        before = len(out)
        out = out[out["W_AB_R_u"] > W_EPS]
        after = len(out)
        if before > 0:
            print(f"[INFO] W filter: removed W=0 points: {before-after}/{before}")

    return out


def rolling_smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    s = pd.Series(values)
    return s.rolling(window=window, center=True, min_periods=1).mean().to_numpy()


def plot_quantile_bin_mean(ax, x, y, color, n_bins=N_BINS):
    """
    Quantile-binned mean trend line.

    The line is intentionally extended into the sparse right tail by adding
    several high-x tail-mean points. This makes the common-stable trend line
    longer while keeping it based on local averages rather than single outliers.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < max(10, MIN_POINTS_PER_BIN):
        return

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    n_bins_eff = min(n_bins, max(4, len(x) // MIN_POINTS_PER_BIN))
    if n_bins_eff < 2:
        return

    chunks = np.array_split(np.arange(len(x)), n_bins_eff)

    xs = []
    ys = []
    for idx in chunks:
        if len(idx) < MIN_POINTS_PER_BIN:
            continue
        xi = x[idx]
        yi = y[idx]
        xs.append(np.mean(xi))
        ys.append(np.mean(yi))

    if TREND_EXTEND_TAIL:
        for q in TREND_TAIL_QUANTILES:
            qx = np.quantile(x, q)
            tail_mask = x >= qx
            if np.sum(tail_mask) < MIN_POINTS_PER_BIN:
                continue
            tx = float(np.mean(x[tail_mask]))
            ty = float(np.mean(y[tail_mask]))
            if len(xs) == 0 or tx > xs[-1] + 1e-14:
                xs.append(tx)
                ys.append(ty)

    if len(xs) <= 1:
        return

    xs = np.asarray(xs)
    ys = np.asarray(ys)

    # Sort and remove duplicated x positions before smoothing.
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    keep = np.r_[True, np.diff(xs) > 1e-14]
    xs = xs[keep]
    ys = ys[keep]

    if len(xs) <= 1:
        return

    ys_smooth = rolling_smooth(ys, SMOOTH_WINDOW)

    ax.plot(
        xs,
        ys_smooth,
        color=color,
        linewidth=TREND_LINEWIDTH,
        alpha=TREND_ALPHA,
        zorder=6,
        solid_capstyle="round",
    )


def add_reference_lines(ax, x_col: str):
    # Optional horizontal threshold line. It is turned off by default here
    # because the current figure request removes the horizontal eta_AB line.
    if SHOW_ETA_AB_LINE:
        ax.axhline(
            ETA_AB,
            linestyle="--",
            linewidth=THRESHOLD_LINEWIDTH,
            color="black",
            alpha=0.82,
            zorder=4,
        )

    # B-type plots: always draw a vertical dashed reference at x=0,
    # regardless of whether 0 is a labeled major tick.
    if x_col == "B_AB_u" and SHOW_B_ZERO_LINE:
        ax.axvline(
            0,
            linestyle="--",
            linewidth=THRESHOLD_LINEWIDTH,
            color="black",
            alpha=0.75,
            zorder=4,
        )


def safe_input(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        print("\n[WARNING] No interactive input detected. Use default setting.")
        return ""


def parse_triplet(raw: str):
    """
    Parse tick input:
        start end interval
    Example:
        0 0.006 0.001
    """
    parts = [p for p in re.split(r"[,，\s]+", raw.strip()) if p]
    if len(parts) != 3:
        raise ValueError("Please input three numbers: start end interval, for example: 0 0.006 0.001")

    start, end, step = float(parts[0]), float(parts[1]), float(parts[2])
    if end <= start:
        raise ValueError("end must be larger than start")
    if step <= 0:
        raise ValueError("interval must be > 0")
    return start, end, step


def nice_number(x: float, round_: bool = True) -> float:
    """
    Return a human-friendly number close to x.
    Used only to build automatic default tick intervals.
    """
    if x <= 0 or not np.isfinite(x):
        return 1.0

    expv = math.floor(math.log10(x))
    f = x / (10 ** expv)

    if round_:
        if f < 1.5:
            nf = 1.0
        elif f < 3.0:
            nf = 2.0
        elif f < 7.0:
            nf = 5.0
        else:
            nf = 10.0
    else:
        if f <= 1.0:
            nf = 1.0
        elif f <= 2.0:
            nf = 2.0
        elif f <= 5.0:
            nf = 5.0
        else:
            nf = 10.0

    return nf * (10 ** expv)


def default_tick_spec(data_min: float, data_max: float, prefer_zero_start: bool = False, n_major: int = 6):
    """
    Build default tick start/end/interval from the data range.

    The tick start and tick end are the first/last labeled major ticks.
    The real axis limit will be extended slightly outside this range later,
    so the first and last ticks are not glued to the plot border.
    """
    if not np.isfinite(data_min) or not np.isfinite(data_max):
        return 0.0, 1.0, 0.2

    if data_max <= data_min:
        center = data_min
        span = max(abs(center) * 0.2, 1.0)
        data_min = center - span / 2
        data_max = center + span / 2

    raw_range = data_max - data_min
    step = nice_number(raw_range / max(1, n_major - 1), round_=True)

    if prefer_zero_start and data_min >= 0:
        tick_start = 0.0
    else:
        tick_start = math.floor(data_min / step) * step

    tick_end = math.ceil(data_max / step) * step

    if tick_end <= tick_start:
        tick_end = tick_start + step

    # Avoid tiny floating-point artifacts like -2.168e-19.
    if abs(tick_start) < 1e-14:
        tick_start = 0.0
    if abs(tick_end) < 1e-14:
        tick_end = 0.0

    return float(tick_start), float(tick_end), float(step)


def ask_tick_triplet(prompt: str, default_triplet):
    ds, de, di = default_triplet
    raw = safe_input(f"{prompt} [默认: {ds:.6g} {de:.6g} {di:.6g}]：").strip()
    if raw == "":
        return default_triplet
    try:
        return parse_triplet(raw)
    except Exception as exc:
        print(f"[WARNING] 输入无效：{exc}，使用默认值。")
        return default_triplet


def pretty_range(a, b):
    return f"[{a:.8g}, {b:.8g}]"


def summarize_axis_ranges(df: pd.DataFrame, x_col: str, y_col: str, mu_type: str):
    print("\n" + "=" * 72)
    print(f"[AXIS REFERENCE] mu_type = {mu_type}, x = {x_col}")
    print("用于参考的原始数据范围如下。")
    print("现在只需要输入“刻度起点 刻度终点 刻度间隔”，不再单独输入坐标轴两侧边界。")
    print("程序会自动在第一个/最后一个大刻度外侧留出少量空白。")

    if df.empty:
        print("[WARNING] Empty data.")
        return

    x_min, x_max = float(np.nanmin(df[x_col])), float(np.nanmax(df[x_col]))
    y_min, y_max = float(np.nanmin(df[y_col])), float(np.nanmax(df[y_col]))
    print(f"  overall x data range = {pretty_range(x_min, x_max)}")
    print(f"  overall y data range = {pretty_range(y_min, y_max)}")

    for group in GROUP_ORDER:
        sub = df[df["group"] == group]
        if sub.empty:
            continue
        gx_min, gx_max = float(np.nanmin(sub[x_col])), float(np.nanmax(sub[x_col]))
        gy_min, gy_max = float(np.nanmin(sub[y_col])), float(np.nanmax(sub[y_col]))
        print(
            f"  {GROUP_LABELS[group]:>14s}: "
            f"x={pretty_range(gx_min, gx_max)}, y={pretty_range(gy_min, gy_max)}"
        )


def get_data_range_for_ticks(df: pd.DataFrame, x_col: str, y_col: str):
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return (0.0, 1.0), (0.0, 1.0)

    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))

    # Make sure the physical threshold line can be seen only when it is drawn.
    if SHOW_ETA_AB_LINE:
        y_min = min(y_min, ETA_AB)
        y_max = max(y_max, ETA_AB)

    return (x_min, x_max), (y_min, y_max)


def axis_limits_from_tick_spec(tick_spec, margin_fraction=0.04):
    """
    Axis limits are derived from tick start/end, with margins outside them.
    This creates visible empty space before the first major tick and after the last major tick.
    """
    tick_start, tick_end, tick_step = tick_spec
    span = tick_end - tick_start
    if span <= 0:
        span = tick_step if tick_step > 0 else 1.0
    margin = margin_fraction * span
    return tick_start - margin, tick_end + margin


def ask_axis_settings(df: pd.DataFrame, x_col: str, y_col: str, mu_type: str):
    (x_data_min, x_data_max), (y_data_min, y_data_max) = get_data_range_for_ticks(df, x_col, y_col)

    # Defaults are tick start/end/interval, not axis boundaries.
    # W and B usually start near zero, so the default x tick start is 0 when x is nonnegative.
    x_default = default_tick_spec(
        x_data_min,
        x_data_max,
        prefer_zero_start=(x_data_min >= 0),
        n_major=6,
    )
    y_default = default_tick_spec(
        y_data_min,
        y_data_max,
        prefer_zero_start=(y_data_min >= 0),
        n_major=6,
    )

    if ASK_AXIS_SETTINGS:
        summarize_axis_ranges(df, x_col, y_col, mu_type)
        print("输入格式示例：0 0.006 0.001")
        print("含义：刻度起点 = 0，刻度终点 = 0.006，主刻度间隔 = 0.001。")
        print("直接回车使用默认刻度。")

        x_tick_spec = ask_tick_triplet("请输入 x 轴刻度起点、终点、间隔", x_default)
        y_tick_spec = ask_tick_triplet("请输入 y 轴刻度起点、终点、间隔", y_default)
    else:
        x_tick_spec = x_default
        y_tick_spec = y_default

    xlim = axis_limits_from_tick_spec(x_tick_spec, margin_fraction=0.04)
    ylim = axis_limits_from_tick_spec(y_tick_spec, margin_fraction=0.06)

    print(
        f"[AXIS USED] x ticks = ({x_tick_spec[0]:.8g}, {x_tick_spec[1]:.8g}, {x_tick_spec[2]:.8g}), "
        f"xlim = {pretty_range(*xlim)}"
    )
    print(
        f"[AXIS USED] y ticks = ({y_tick_spec[0]:.8g}, {y_tick_spec[1]:.8g}, {y_tick_spec[2]:.8g}), "
        f"ylim = {pretty_range(*ylim)}"
    )

    return {
        "x_tick_spec": x_tick_spec,
        "y_tick_spec": y_tick_spec,
        "xlim": xlim,
        "ylim": ylim,
    }


def make_ticks_from_spec(tick_spec):
    start, end, step = tick_spec
    n = int(np.floor((end - start) / step + 0.5)) + 1
    ticks = start + step * np.arange(n, dtype=float)

    # Include the exact end if floating-point rounding misses it.
    if len(ticks) == 0 or ticks[-1] < end - step * 1e-6:
        ticks = np.append(ticks, end)

    # Remove tiny floating point artifacts near zero.
    ticks[np.abs(ticks) < 1e-14] = 0.0
    return ticks


def apply_axis_settings(ax, settings):
    ax.set_xlim(settings["xlim"])
    ax.set_ylim(settings["ylim"])

    x_ticks = make_ticks_from_spec(settings["x_tick_spec"])
    y_ticks = make_ticks_from_spec(settings["y_tick_spec"])

    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)

    # One unlabeled minor tick between two major ticks.
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def set_axis_style(ax):
    # Remove background gridlines.
    if SHOW_GRID:
        ax.grid(alpha=0.16)
    else:
        ax.grid(False)

    ax.set_axisbelow(True)

    # Ticks inside; only left and bottom ticks.
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6,
        width=1.0,
        labelsize=12,
        top=False,
        right=False,
        bottom=True,
        left=True,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
        top=False,
        right=False,
        bottom=True,
        left=True,
    )

    # Keep the full frame, but keep ticks only on the left and bottom.
    # Top/right borders are visible, but top/right tick marks are disabled above.
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.0)


def make_legend_handles(include_eta=True, include_homogeneous=True):
    handles = []
    labels = []
    for group in GROUP_ORDER:
        if (not include_homogeneous) and group == "sigma0_shared":
            continue
        handles.append(
            Line2D(
                [0], [0],
                marker=GROUP_MARKERS[group],
                linestyle="",
                markersize=9,
                markerfacecolor=GROUP_COLORS[group],
                markeredgecolor="none",
                alpha=0.9,
            )
        )
        labels.append(GROUP_LABELS[group])

    if include_eta:
        handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=1.8))
        labels.append(r"$\eta_{AB}=0.03$")

    return handles, labels


# ============================================================
# 7. Dashed ellipse helpers for the extinction plot
# ============================================================
def robust_cov_ellipse_params(x, y, trim=0.08, n_std=2.1):
    """
    Estimate a robust covariance ellipse after trimming outer quantiles.
    Returns center, width, height, angle.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 8:
        return None

    qx0, qx1 = np.quantile(x, [trim, 1 - trim])
    qy0, qy1 = np.quantile(y, [trim, 1 - trim])
    central = (x >= qx0) & (x <= qx1) & (y >= qy0) & (y <= qy1)
    if np.sum(central) >= 8:
        x = x[central]
        y = y[central]

    cx = float(np.mean(x))
    cy = float(np.mean(y))

    if len(x) < 3:
        width = max(float(np.ptp(x)), 1e-8)
        height = max(float(np.ptp(y)), 1e-8)
        return cx, cy, width, height, 0.0

    cov = np.cov(np.vstack([x, y]))
    if not np.all(np.isfinite(cov)):
        return None

    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-16)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * n_std * np.sqrt(vals)

    # Avoid invisible ellipses if one direction is extremely narrow.
    width = max(float(width), float(np.ptp(x)) * 1.10, 1e-7)
    height = max(float(height), float(np.ptp(y)) * 1.10, 1e-4)

    return cx, cy, float(width), float(height), float(angle)


def add_dashed_ellipse(ax, x, y, color, label=None, trim=0.08, n_std=2.1):
    params = robust_cov_ellipse_params(x, y, trim=trim, n_std=n_std)
    if params is None:
        return

    cx, cy, width, height, angle = params
    ell = Ellipse(
        (cx, cy),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linestyle=ELLIPSE_LINESTYLE,
        linewidth=ELLIPSE_LINEWIDTH,
        alpha=ELLIPSE_ALPHA,
        zorder=8,
        label=label,
    )
    ax.add_patch(ell)


def split_by_y_kmeans_two(y, max_iter=50):
    """Simple 1-D k-means split for separating low-y and high-y clouds."""
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    yy = y[finite]
    if len(yy) < 20:
        labels = np.zeros_like(y, dtype=int)
        return labels, False

    c0, c1 = np.quantile(yy, [0.25, 0.75])
    if abs(c1 - c0) < 1e-12:
        labels = np.zeros_like(y, dtype=int)
        return labels, False

    labels = np.zeros_like(y, dtype=int)
    for _ in range(max_iter):
        d0 = np.abs(y - c0)
        d1 = np.abs(y - c1)
        new_labels = (d1 < d0).astype(int)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.any(labels == 0):
            c0 = float(np.nanmean(y[labels == 0]))
        if np.any(labels == 1):
            c1 = float(np.nanmean(y[labels == 1]))

    # Make label 0 the low-y group and label 1 the high-y group.
    m0 = np.nanmean(y[labels == 0]) if np.any(labels == 0) else np.inf
    m1 = np.nanmean(y[labels == 1]) if np.any(labels == 1) else np.inf
    if m0 > m1:
        labels = 1 - labels

    return labels, True


def add_extinction_density_ellipses(ax, sub: pd.DataFrame, group: str, x_col: str, y_col: str):
    """
    In the extinction plot:
      - corr = 0: one dashed ellipse around its dense cloud.
      - corr = 1: two dashed ellipses around low-y and high-y dense clouds.
      - corr = -1 and homogeneous: no ellipse.
    """
    if group not in ["uniform_independent", "uniform_shared"]:
        return

    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    color = GROUP_COLORS[group]

    if group == "uniform_independent":
        add_dashed_ellipse(ax, x, y, color=color, trim=0.10, n_std=2.0)
        return

    if group == "uniform_shared":
        labels, ok = split_by_y_kmeans_two(y)
        if not ok:
            add_dashed_ellipse(ax, x, y, color=color, trim=0.10, n_std=2.0)
            return

        for k in [0, 1]:
            m = labels == k
            if np.sum(m) < 15:
                continue
            add_dashed_ellipse(ax, x[m], y[m], color=color, trim=0.10, n_std=2.0)


# ============================================================
# 8. Single figure: selected mu_type and one x-axis metric
# ============================================================
def plot_one_selected_mu_type(mu_type: str, x_col: str):
    df = read_mu_type_data(mu_type)

    if df.empty:
        print(f"[WARNING] Empty data for {mu_type}")
        return

    if x_col not in df.columns:
        print(f"[WARNING] Column {x_col} not found for {mu_type}; skip.")
        return

    y_col = get_y_column(df)
    cfg = x_axis_config(x_col)
    df = filter_for_x(df, x_col, y_col)

    if df.empty:
        print(f"[WARNING] Empty data after filtering for {mu_type}, {x_col}")
        return

    # Ask axis limits and tick intervals before plotting/saving.
    axis_settings = ask_axis_settings(df, x_col, y_col, mu_type)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    plotted_any = False
    for group in GROUP_ORDER:
        sub = df[df["group"] == group]
        if sub.empty:
            continue

        mu_values = sorted(sub["mu"].dropna().unique())
        mu_text = f", mu={mu_values[0]:.3f}" if len(mu_values) > 0 else ""
        label = f"{GROUP_LABELS[group]}{mu_text}"

        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=POINT_SIZE_SINGLE,
            alpha=POINT_ALPHA_SINGLE,
            color=GROUP_COLORS[group],
            marker=GROUP_MARKERS[group],
            label=label,
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )

        # Only common-stable keeps trend lines.
        # Extinction has no trend lines; it uses dashed ellipses instead.
        if mu_type == "mu_common_stable" and PLOT_BIN_MEAN:
            plot_quantile_bin_mean(
                ax,
                sub[x_col].values,
                sub[y_col].values,
                color=LINE_COLORS[group],
                n_bins=N_BINS,
            )

        # Extinction figures do not draw trend lines or dashed density ellipses.

        plotted_any = True

    add_reference_lines(ax, x_col)
    apply_axis_settings(ax, axis_settings)

    ax.set_xlabel(cfg["xlabel"], fontsize=15)
    ax.set_ylabel(r"Mean local AB density $\langle\rho^{AB}_{C_u}\rangle$", fontsize=15)

    title = MU_TYPE_LABELS.get(mu_type, mu_type)
    ax.set_title(f"AB-core scatter repeat-mean: {title}, x={cfg['title_name']}", fontsize=18)
    set_axis_style(ax)

    ax.legend(fontsize=11, frameon=True, markerscale=1.6, loc="best")

    plt.tight_layout()

    out_base = os.path.join(cfg["out_dir"], f"core_scatter_repeat_mean_{mu_type}_{cfg['suffix']}")
    out_pdf = out_base + ".pdf"
    out_png = out_base + ".png"

    # Save both vector PDF and high-resolution PNG.
    plt.savefig(out_pdf, dpi=DPI, bbox_inches="tight")
    plt.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_pdf}")
    print(f"[Saved] {out_png}")

    if not plotted_any:
        print(f"[WARNING] No data plotted for {mu_type}, {x_col}")


# ============================================================
# 9. Main
# ============================================================
def run_plot_set(x_col: str):
    print(f"\n[INFO] Start plotting selected {x_col} figures.")
    for mu_type in TARGET_MU_TYPES:
        plot_one_selected_mu_type(mu_type, x_col=x_col)


if __name__ == "__main__":
    if not os.path.exists(ROOT_DIR):
        raise FileNotFoundError(
            f"Cannot find ROOT_DIR:\n{ROOT_DIR}\n\n"
            "请确认本 Python 脚本与 sis_double_lattice_xi4_core_scatter_output 文件夹在同一级目录下。"
        )

    # Generate only selected PDF and PNG figures:
    #   1) mu_ext
    #   2) mu_common_stable
    # for both W_AB_R_u and B_AB_u.
    run_plot_set("W_AB_R_u")
    run_plot_set("B_AB_u")

    print("All selected W and B PDF/PNG figures finished.")
