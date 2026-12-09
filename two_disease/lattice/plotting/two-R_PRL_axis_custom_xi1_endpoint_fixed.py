# -*- coding: utf-8 -*-
"""
Plot SIS_2R curves with correlation-structure colors and user-controlled publication-style axes.

This version matches the simplified avg_all_mu.csv table written by SIS_2R.cpp:
    R_distribution,xi,mu,
    avg_rho_total,avg_rho_A,avg_rho_B,avg_rho_AB,
    P_coexist,zero_count,nonzero_count

Put this script in the same directory as:
    sis_double_er_k4_mu_output/

SIS_2R.cpp compact output structure:
    current_folder/
        two-R_SIS_2R_structure.py
        sis_double_er_k4_mu_output/
            xi_1/
                sigma0_shared/
                    outbreak/
                        avg_all_mu.csv
                    extinction/
                        avg_all_mu.csv
                uniform_shared/
                    outbreak/
                        avg_all_mu.csv
                    extinction/
                        avg_all_mu.csv
                uniform_independent/
                    outbreak/
                        avg_all_mu.csv
                    extinction/
                        avg_all_mu.csv
                uniform_negative/
                    outbreak/
                        avg_all_mu.csv
                    extinction/
                        avg_all_mu.csv

Usage:
    python two-R_SIS_2R_structure.py

Only plot xi=1 and xi=4:
    python two-R_SIS_2R_structure.py --xis 1 4

Use another output folder:
    python two-R_SIS_2R_structure.py --root your_mu_output_folder

Plot only a selected mu sequence, for example 1.40, 1.41, ..., 1.48:
    python two-R_SIS_2R_structure.py --mu-start 1.40 --mu-end 1.48 --mu-step 0.01

Legacy: plot all table rows within a continuous mu range:
    python two-R_SIS_2R_structure.py --mu-min 1.40 --mu-max 1.48

Plot only selected row numbers after sorting by mu:
    python two-R_SIS_2R_structure.py --row-start 20 --row-end 80

Non-interactive axis example:
    python two-R_SIS_2R_structure.py --x-min 1.2 --x-max 1.8 --y-ticks 0 0.5 1

X-range plotting rule:
    Every curve is clipped to the user-entered X-axis interval before plotting.
    The axes still retain 3% visual padding, but no data point beyond the final
    labeled X tick is shown.

Special ξ=4 plotting rule:
    After the X-axis range is entered, each infection-density curve is sampled
    on a 0.01 coarse μ grid. Around that curve's first nonzero μ, the script
    additionally retains the configured number of μ points on each side at
    0.001 spacing.
"""

# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'two_disease/lattice/simulation'
_bundle_os.chdir(_SIMULATION_DIR)


from pathlib import Path
import re
import argparse
import warnings
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# User settings
# =========================

DEFAULT_OUTPUT_ROOT = "sis_double_lattice_k4_mu_output"
FIG_DPI = 300
AXIS_PADDING_FRACTION = 0.03
NONZERO_EPS = 1e-12

# Only plot data points inside the user-selected X-axis interval.
# The axis itself still keeps the existing 3% visual padding.
AXIS_DATA_CLIP_TOLERANCE = 5e-10

# ξ=4 adaptive μ-point selection:
# - use a 0.01 coarse grid over the selected X-axis range;
# - around each curve's first nonzero infection-density μ, additionally keep
#   five points on each side at 0.001 spacing;
# - other ξ values retain the original behavior.
XI4_ADAPTIVE_SAMPLING = True
XI4_COARSE_STEP = Decimal("0.01")
XI4_FINE_STEP = Decimal("0.001")
XI4_FINE_POINTS_EACH_SIDE = 3
XI4_MATCH_TOLERANCE = 5e-7

INFECTION_DENSITY_COLUMNS = {
    "avg_rho_total",
    "avg_rho_A",
    "avg_rho_B",
    "avg_rho_AB",
}


# =========================
# Display names
# =========================

# SIS_2R.cpp simplified avg_all_mu.csv header:
#   R_distribution,xi,mu,
#   avg_rho_total,avg_rho_A,avg_rho_B,avg_rho_AB,
#   P_coexist,zero_count,nonzero_count
EXPECTED_AVG_ALL_COLUMNS = [
    "R_distribution",
    "xi",
    "mu",
    "avg_rho_total",
    "avg_rho_A",
    "avg_rho_B",
    "avg_rho_AB",
    "P_coexist",
    "zero_count",
    "nonzero_count",
]

PLOT_COLUMN_CHOICES = [
    (
        "avg_rho_total",
        "Total infection density",
        "总感染密度 rho_total，即感染至少一种疾病的节点比例，A + B + AB",
    ),
    (
        "avg_rho_A",
        "Disease A infection density",
        "疾病 A 感染密度 rho_A，包含 A 和 AB",
    ),
    (
        "avg_rho_B",
        "Disease B infection density",
        "疾病 B 感染密度 rho_B，包含 B 和 AB",
    ),
    (
        "avg_rho_AB",
        "Co-infection density AB",
        "共同感染密度 rho_AB，只统计 AB 节点",
    ),
    (
        "P_coexist",
        "Coexistence probability",
        "成功共存概率 P_coexist = nonzero_count / total_realizations",
    ),
    (
        "zero_count",
        "Extinction count",
        "灭绝次数 zero_count，表示该 μ 下被记为零密度的 realization 数",
    ),
    (
        "nonzero_count",
        "Nonzero coexistence count",
        "非零共存次数 nonzero_count，表示该 μ 下保留非零密度的 realization 数",
    ),
]

Y_COL_LABELS = {name: label for name, label, _ in PLOT_COLUMN_CHOICES}

GROUP_LABELS = {
    "sigma0": "homogeneous",
    "uniform_shared": r"$\rho=1$",
    "uniform_independent": r"$\rho=0$",
    "uniform_negative": r"$\rho=-1$",
}

BRANCH_LABELS = {
    "outbreak": "outbreak",
    "extinction": "extinction",
}

# Colors sampled from the supplied correlation-structure schematic.
GROUP_COLORS = {
    "sigma0": "#000000",              # homogeneous: black
    "uniform_shared": "#4E2786",      # rho = 1: purple
    "uniform_independent": "#33ACB9", # rho = 0: cyan
    "uniform_negative": "#2166AC",    # rho = -1: dark blue
}

BRANCH_STYLES = {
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

def setup_chinese_font():
    """Try to make Chinese labels display correctly."""
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]


def parse_number_token(s):
    """
    Convert:
        1
        1.0
        0p167
        1p400
    to float.
    """
    if s is None:
        return None

    s = str(s).strip()
    s = s.replace("p", ".")

    try:
        return float(s)
    except ValueError:
        return None


def fmt_num_for_name(x):
    """Format number for output file name."""
    s = f"{float(x):g}"
    return s.replace(".", "p")


def ask_y_column():
    """
    Ask which SIS_2R avg_all_mu.csv column should be plotted on the y-axis.

    This list is aligned with the current SIS_2R.cpp aggregate table:
        R_distribution, xi, mu,
        avg_rho_total, avg_rho_A, avg_rho_B, avg_rho_AB,
        P_coexist, zero_count, nonzero_count
    """
    choices = {
        str(i): (name, desc)
        for i, (name, _label, desc) in enumerate(PLOT_COLUMN_CHOICES, start=1)
    }

    print("\nSelect the quantity to plot from SIS_2R avg_all_mu.csv:")
    for i, (name, _label, desc) in enumerate(PLOT_COLUMN_CHOICES, start=1):
        print(f"  {i}. {name:<18} {desc}")

    while True:
        s = input(f"Enter your choice [1-{len(choices)}], default = 1: ").strip()

        if s == "":
            s = "1"

        if s in choices:
            y_col, desc = choices[s]
            print(f"Selected: {y_col}  ({desc})\n")
            return y_col

        print(f"Invalid input. Please enter a number from 1 to {len(choices)}.")


def ask_xi_values(all_xis):
    """
    Ask which xi values to plot.
    """
    print("\nDetected xi values:")
    if all_xis:
        print("  " + ", ".join(f"{x:g}" for x in all_xis))
    else:
        print("  None")

    print("\nSelect xi values to plot:")
    print("  all           plot all detected xi values")
    print("  1             plot xi = 1")
    print("  1,4           plot xi = 1 and xi = 4")
    print("  1,2,4,10      plot multiple xi values")

    while True:
        s = input("Enter xi selection, default = all: ").strip()

        if s == "" or s.lower() == "all":
            return all_xis

        parts = [p.strip() for p in s.split(",") if p.strip()]
        selected = []

        ok = True
        for p in parts:
            value = parse_number_token(p)
            if value is None:
                ok = False
                break
            selected.append(value)

        if ok and selected:
            return selected

        print("Invalid input. Please enter all, or values like 1,4,10.")


def parse_two_numbers(s):
    """
    Parse two numbers from strings such as:
        1.40 1.48
        1.40,1.48
        1p40 1p48
    """
    if s is None:
        return None

    text = str(s).strip().replace(",", " ")
    parts = [p for p in text.split() if p]

    if len(parts) != 2:
        return None

    a = parse_number_token(parts[0])
    b = parse_number_token(parts[1])

    if a is None or b is None:
        return None

    if a > b:
        a, b = b, a

    return a, b


def parse_decimal_token(s):
    """
    Convert input text to Decimal while keeping the typed precision.

    Supported examples:
        1.40
        1p40
        0.001
    """
    if s is None:
        return None

    text = str(s).strip().replace("p", ".")
    if text == "":
        return None

    try:
        return Decimal(text)
    except (InvalidOperation, ValueError):
        return None


def parse_three_decimal_numbers(s):
    """
    Parse three numbers from strings such as:
        1.40 1.48 0.01
        1.40,1.48,0.01
        1p40 1p48 0p01
    """
    if s is None:
        return None

    text = str(s).strip().replace(",", " ")
    parts = [p for p in text.split() if p]

    if len(parts) != 3:
        return None

    start = parse_decimal_token(parts[0])
    end = parse_decimal_token(parts[1])
    step = parse_decimal_token(parts[2])

    if start is None or end is None or step is None:
        return None

    if step == 0:
        return None

    step = abs(step)

    if start > end:
        start, end = end, start

    return start, end, step


def decimal_places(x):
    """Return the number of digits after the decimal point in a Decimal."""
    x = Decimal(x)
    return max(0, -x.as_tuple().exponent)


def generate_mu_targets(mu_start, mu_end, mu_step):
    """Generate μ targets from start to end using Decimal arithmetic."""
    values = []
    x = mu_start
    eps = mu_step / Decimal("1000000000")

    # Safety guard in case the step is accidentally too small.
    max_points = 1000000

    while x <= mu_end + eps:
        values.append(x)
        x += mu_step
        if len(values) > max_points:
            raise ValueError(
                "Too many μ points generated. Please use a larger μ step "
                "or a smaller μ range."
            )

    return values


def build_mu_step_range(mu_start, mu_end, mu_step):
    """Build the data_range dictionary for μ start/end/step selection."""
    if not isinstance(mu_start, Decimal):
        mu_start = parse_decimal_token(mu_start)
    if not isinstance(mu_end, Decimal):
        mu_end = parse_decimal_token(mu_end)
    if not isinstance(mu_step, Decimal):
        mu_step = parse_decimal_token(mu_step)

    if mu_start is None or mu_end is None or mu_step is None or mu_step == 0:
        raise ValueError("Invalid μ start/end/step values.")

    mu_step = abs(mu_step)
    if mu_start > mu_end:
        mu_start, mu_end = mu_end, mu_start

    targets = generate_mu_targets(mu_start, mu_end, mu_step)

    # Use enough decimal places to match table μ values safely.
    match_decimals = max(
        decimal_places(mu_start),
        decimal_places(mu_end),
        decimal_places(mu_step),
    )

    # Use a small absolute tolerance instead of rounding to match_decimals.
    # Rounding can wrongly keep values such as 0.81 when selecting 0.5:0.1:1.2,
    # because 0.81 rounded to one decimal becomes 0.8.
    match_tolerance = 1e-8

    return {
        "mode": "mu_step",
        "mu_start": float(mu_start),
        "mu_end": float(mu_end),
        "mu_step": float(mu_step),
        "mu_targets": [float(x) for x in targets],
        "match_decimals": match_decimals,
        "match_tolerance": match_tolerance,
    }


def ask_data_range():
    """
    Ask which part of each avg_all_mu table should be plotted.

    Supported modes:
        all      -> use all rows
        mu       -> select μ by start/end/step
        row      -> filter by row index after sorting by μ
    """
    print("\nSelect data range to plot:")
    print("  all              plot all data, default")
    print("  mu               select by μ start/end/step, for example: 1.40 1.48 0.01")
    print("  row              select by row number after sorting by μ, for example: 20 80")

    while True:
        mode = input("Enter range mode [all/mu/row], default = all: ").strip().lower()

        if mode == "" or mode == "all":
            return {"mode": "all"}

        if mode in ["mu", "m"]:
            while True:
                s = input("Enter μ start, μ end, and μ step [start end step], for example 1.40 1.48 0.01: ").strip()
                values = parse_three_decimal_numbers(s)
                if values is not None:
                    return build_mu_step_range(values[0], values[1], values[2])
                print("Invalid μ range. Please enter three numbers, for example: 1.40 1.48 0.01")

        if mode in ["row", "r"]:
            while True:
                s = input("Enter row range [row_start row_end], for example 20 80: ").strip().replace(",", " ")
                parts = [p for p in s.split() if p]
                if len(parts) == 2:
                    try:
                        a = int(parts[0])
                        b = int(parts[1])
                        if a > b:
                            a, b = b, a
                        if a >= 1 and b >= 1:
                            return {"mode": "row", "row_start": a, "row_end": b}
                    except ValueError:
                        pass
                print("Invalid row range. Please enter two positive integers, for example: 20 80")

        print("Invalid input. Please enter all, mu, or row.")


def make_range_label(data_range):
    """Create a short label used in output file names."""
    if not data_range or data_range.get("mode") == "all":
        return "all"

    if data_range.get("mode") == "mu":
        a = fmt_num_for_name(data_range["mu_min"])
        b = fmt_num_for_name(data_range["mu_max"])
        return f"mu_{a}_to_{b}"

    if data_range.get("mode") == "mu_step":
        a = fmt_num_for_name(data_range["mu_start"])
        b = fmt_num_for_name(data_range["mu_end"])
        c = fmt_num_for_name(data_range["mu_step"])
        return f"mu_{a}_to_{b}_step_{c}"

    if data_range.get("mode") == "row":
        return f"row_{data_range['row_start']}_to_{data_range['row_end']}"

    return "range"


def describe_data_range(data_range):
    """Human-readable description for console output and figure titles."""
    if not data_range or data_range.get("mode") == "all":
        return "all data"

    if data_range.get("mode") == "mu":
        return f"μ in [{data_range['mu_min']:g}, {data_range['mu_max']:g}]"

    if data_range.get("mode") == "mu_step":
        n = len(data_range.get("mu_targets", []))
        return (
            f"μ from {data_range['mu_start']:g} to {data_range['mu_end']:g} "
            f"with step {data_range['mu_step']:g} ({n} points)"
        )

    if data_range.get("mode") == "row":
        return f"rows {data_range['row_start']} to {data_range['row_end']} after sorting by μ"

    return "selected range"


def apply_data_range_to_df(df, data_range):
    """
    Filter one cleaned dataframe according to the selected range.

    Notes:
        - mu mode keeps rows with mu_min <= mu <= mu_max.
        - mu_step mode keeps only μ values generated by start/end/step, using a tiny tolerance.
        - row mode uses 1-based row numbers after sorting by mu.
    """
    if df is None or df.empty:
        return df

    if not data_range or data_range.get("mode") == "all":
        return df

    df = df.sort_values("mu").reset_index(drop=True)

    if data_range.get("mode") == "mu":
        mu_min = data_range["mu_min"]
        mu_max = data_range["mu_max"]
        return df[(df["mu"] >= mu_min) & (df["mu"] <= mu_max)].copy()

    if data_range.get("mode") == "mu_step":
        targets = data_range.get("mu_targets", [])
        tolerance = float(data_range.get("match_tolerance", 1e-8))

        if not targets:
            return df.iloc[0:0].copy()

        target_values = [float(x) for x in targets]

        def is_selected_mu(value):
            value = float(value)
            return any(abs(value - target) <= tolerance for target in target_values)

        return df[df["mu"].map(is_selected_mu)].copy()

    if data_range.get("mode") == "row":
        start = max(1, int(data_range["row_start"]))
        end = max(start, int(data_range["row_end"]))
        return df.iloc[start - 1:end].copy()

    return df


def format_mu_value(x):
    """Format μ values for concise console messages."""
    try:
        return f"{float(x):g}"
    except Exception:
        return str(x)


def curve_key_label(key):
    """Human-readable label for a data curve key: (xi, group, branch)."""
    try:
        xi, group, branch = key
        group_label = GROUP_LABELS.get(group, str(group))
        branch_label = BRANCH_LABELS.get(branch, str(branch))
        return f"xi={xi:g}, {group_label}, {branch_label}"
    except Exception:
        return str(key)


def count_present_mu_targets(df, targets, tolerance):
    """
    Count target μ values that are actually present in one table.

    This is only for reporting. Plotting still uses the rows that exist.
    Missing μ points are skipped and never cause the program to stop.
    """
    if df is None or df.empty or not targets:
        return [], list(targets)

    present = []
    missing = []
    mu_values = [float(x) for x in df["mu"].dropna().tolist()]

    for target in targets:
        target = float(target)
        if any(abs(value - target) <= tolerance for value in mu_values):
            present.append(target)
        else:
            missing.append(target)

    return present, missing


def apply_data_range_to_data(data, data_range):
    """
    Apply the selected data range to all curves.

    Important behavior:
        Different avg_all_mu tables are allowed to have different μ points.
        If one table lacks part of the selected μ sequence, only the existing
        matching rows are plotted for that curve. The program continues.
    """
    if not data_range or data_range.get("mode") == "all":
        return data

    filtered = {}
    skipped = []

    is_mu_step = data_range.get("mode") == "mu_step"
    targets = data_range.get("mu_targets", []) if is_mu_step else []
    tolerance = float(data_range.get("match_tolerance", 1e-8)) if is_mu_step else 1e-8

    for key, df in data.items():
        filtered_df = apply_data_range_to_df(df, data_range)

        if filtered_df is not None and not filtered_df.empty:
            filtered[key] = filtered_df

            if is_mu_step:
                present, missing = count_present_mu_targets(df, targets, tolerance)
                if missing:
                    preview = ", ".join(format_mu_value(x) for x in missing[:8])
                    extra = "" if len(missing) <= 8 else f", ... (+{len(missing) - 8} more)"
                    print(
                        f"[Range] {curve_key_label(key)}: kept {len(present)}/{len(targets)} selected μ points; "
                        f"missing {len(missing)}: {preview}{extra}"
                    )
            continue

        skipped.append(key)

    if skipped:
        print("\n[Range] Some curves have no data in the selected range and will be skipped:")
        for key in skipped:
            print(f"  - {curve_key_label(key)}")

    return filtered


def extract_xi_from_path(path):
    """
    Support:
        xi1/
        xi_1/
        xi10/
        xi_10/
        avg_all_mu_uniform_xi_1_...
        avg_all_mu_uniform_xi1_...
    """
    text = str(path).replace("\\", "/")

    patterns = [
        r"(?:/|_)xi_?([0-9]+(?:p[0-9]+)?(?:\.[0-9]+)?)(?=/|_|\.|$)",
        r"xi_?([0-9]+(?:p[0-9]+)?(?:\.[0-9]+)?)",
    ]

    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return parse_number_token(m.group(1))

    return None


def detect_branch(path):
    """
    Detect SIS_2R branch from the compact output folder names.

    Current SIS_2R.cpp output:
        .../outbreak/avg_all_mu.csv
        .../extinction/avg_all_mu.csv

    Also keep compatibility with the older folder names:
        init_ab_0p2percent -> outbreak
        init_all_ab        -> extinction
    """
    text = str(path).replace("\\", "/").lower()
    parts = [p.lower() for p in path.parts]

    # New SIS_2R.cpp compact structure.
    if "extinction" in parts:
        return "extinction"

    if "outbreak" in parts:
        return "outbreak"

    # Older two-R.py structure compatibility.
    if "init_all_ab" in text or "all_ab" in text:
        return "extinction"

    if "init_ab_0p2percent" in text or "0p2percent" in text:
        return "outbreak"

    if re.search(r"init_ab_[0-9p]+percent", text):
        return "outbreak"

    return None


def detect_group(path):
    """
    Detect the comparison groups used by SIS_2R.cpp.

    Current SIS_2R.cpp compact output group folders:
        sigma0_shared        -> plotted as sigma0
        uniform_shared       -> plotted as uniform_shared
        uniform_independent  -> plotted as uniform_independent
        uniform_negative     -> plotted as uniform_negative

    Older structure compatibility is also kept:
        uniform/.../shared_R      -> uniform_shared
        uniform/.../independent_R -> uniform_independent
        sigma_0/...               -> sigma0
    """
    text = str(path).replace("\\", "/").lower()
    parts = [p.lower() for p in path.parts]

    # New SIS_2R.cpp compact structure: root/xi_*/group/branch/avg_all_mu.csv
    if "uniform_negative" in parts:
        return "uniform_negative"

    if "uniform_independent" in parts:
        return "uniform_independent"

    if "uniform_shared" in parts:
        return "uniform_shared"

    if "sigma0_shared" in parts or "sigma0" in parts:
        return "sigma0"

    # Allow small naming variants, e.g. sigma_0_shared.
    if any(re.fullmatch(r"sigma_?0(?:_shared|_independent)?", p) for p in parts):
        return "sigma0"

    # Older two-R.py structure compatibility.
    if "uniform" in parts or "/uniform/" in text:
        if "independent_r" in parts or "independent_r" in text:
            return "uniform_independent"

        if "shared_r" in parts or "shared_r" in text:
            return "uniform_shared"

        return None

    # sigma = 0 group in older structure.
    # Exclude sigma_0p167, sigma_0p333, etc.
    if "sigma_0" in parts:
        return "sigma0"

    if re.search(r"(?:/|_)sigma_0(?:/|_|\.|$)", text):
        if "sigma_0p" not in text:
            return "sigma0"

    return None


def read_avg_all_file(path):
    """
    Read csv/xls/xlsx robustly.

    Some files may be displayed as Excel files on Windows,
    even though they are actually csv files.
    """
    suffix = path.suffix.lower()

    encodings = ["utf-8-sig", "utf-8", "gbk"]

    def try_read_csv():
        last_err = None
        for enc in encodings:
            try:
                return pd.read_csv(path, sep=None, engine="python", encoding=enc)
            except Exception as e:
                last_err = e
        raise last_err

    if suffix in [".csv", ".txt", ""]:
        try:
            return try_read_csv()
        except Exception:
            pass

    if suffix in [".xls", ".xlsx"]:
        try:
            return pd.read_excel(path)
        except Exception:
            try:
                return try_read_csv()
            except Exception as e:
                raise RuntimeError(f"Cannot read file: {path}\n{e}")

    try:
        return try_read_csv()
    except Exception:
        try:
            return pd.read_excel(path)
        except Exception as e:
            raise RuntimeError(f"Cannot read file: {path}\n{e}")


def clean_dataframe(df, y_col):
    """
    Keep only:
        mu
        selected y column

    The current SIS_2R.cpp avg_all_mu.csv does not contain Binder cumulant columns.
    Valid y columns are the density columns plus P_coexist, zero_count, and nonzero_count.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # In case Greek μ appears.
    if "mu" not in df.columns and "μ" in df.columns:
        df = df.rename(columns={"μ": "mu"})

    if "mu" not in df.columns:
        available = ", ".join(df.columns)
        raise ValueError(
            "Column 'mu' not found.\n"
            f"Available columns: {available}"
        )

    if y_col not in df.columns:
        available = ", ".join(df.columns)
        expected_plot_cols = ", ".join(Y_COL_LABELS.keys())
        raise ValueError(
            f"Column '{y_col}' not found in this avg_all_mu table.\n"
            f"Available columns: {available}\n"
            f"Supported SIS_2R plot columns: {expected_plot_cols}"
        )

    df["mu"] = pd.to_numeric(df["mu"], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")

    df = df.dropna(subset=["mu", y_col])
    df = df[["mu", y_col]]

    # If duplicate mu rows exist, use their mean.
    df = df.groupby("mu", as_index=False)[y_col].mean()
    df = df.sort_values("mu")

    return df


def find_avg_all_files(root):
    """
    Recursively find avg_all_mu files.
    """
    files = []

    for p in root.rglob("avg_all_mu*"):
        if not p.is_file():
            continue

        name = p.name.lower()

        if name.endswith(".bak"):
            continue

        if name.startswith("~$"):
            continue

        files.append(p)

    return sorted(files)


def collect_data(root, y_col):
    """
    Return:
        data[(xi, group, branch)] = dataframe

    group:
        sigma0
        uniform_shared
        uniform_independent

    branch:
        outbreak
        extinction
    """
    files = find_avg_all_files(root)
    print(f"\nFound avg_all_mu files: {len(files)}")

    data_parts = {}

    for path in files:
        xi = extract_xi_from_path(path)
        group = detect_group(path)
        branch = detect_branch(path)

        if xi is None or group is None or branch is None:
            continue

        try:
            df_raw = read_avg_all_file(path)
            df = clean_dataframe(df_raw, y_col)
        except Exception as e:
            print(f"[Skip] {path}")
            print(f"       Reason: {e}")
            continue

        key = (xi, group, branch)
        data_parts.setdefault(key, []).append(df)

        print(f"[OK] xi={xi:g}, group={group}, branch={branch}")
        print(f"     {path}")

    data = {}

    for key, dfs in data_parts.items():
        merged = pd.concat(dfs, ignore_index=True)
        merged = merged.groupby("mu", as_index=False)[y_col].mean()
        merged = merged.sort_values("mu")
        data[key] = merged

    return data


def get_data_for_key(data, xi_value, group, branch):
    """
    Floating point safe lookup.
    """
    for (xi, g, b), df in data.items():
        if abs(xi - xi_value) < 1e-9 and g == group and b == branch:
            return df

    return None



def parse_float_values(text, expected_count=None):
    """Parse whitespace/comma separated floating-point values."""
    if text is None:
        return None

    parts = str(text).strip().replace(",", " ").split()
    if expected_count is not None and len(parts) != expected_count:
        return None

    try:
        values = [float(x.replace("p", ".")) for x in parts]
    except ValueError:
        return None

    return values


def first_nonzero_mu(df, y_col, eps=NONZERO_EPS):
    """Return the first mu whose selected y value is nonzero."""
    if df is None or df.empty:
        return None

    work = df.sort_values("mu")
    nonzero = work[work[y_col].abs() > eps]
    if nonzero.empty:
        return None

    return float(nonzero.iloc[0]["mu"])


def report_first_nonzero_mu_values(data, xi_value, y_col):
    """
    Print the first nonzero-mu value for every curve that actually exists.

    If the current dataset contains six curves, six values are shown; if it
    contains eight curves, all eight are shown. Missing curves are not listed.
    """
    target_groups = [
        "sigma0",
        "uniform_shared",
        "uniform_independent",
        "uniform_negative",
    ]
    target_branches = ["outbreak", "extinction"]

    print(f"\nxi = {xi_value:g}: each existing curve's first nonzero mu")
    found = 0

    for group in target_groups:
        for branch in target_branches:
            df = get_data_for_key(data, xi_value, group, branch)
            if df is None or df.empty:
                continue

            found += 1
            value = first_nonzero_mu(df, y_col)
            label = f"{GROUP_LABELS[group]}, {BRANCH_LABELS[branch]}"

            if value is None:
                print(f"  {label:<32} all selected y values are zero")
            else:
                print(f"  {label:<32} mu = {value:g}")

    if found == 0:
        print("  No matched curves.")


def ask_axis_settings_for_xi(data, xi_value, y_col):
    """
    Ask for the x display range and the three y-axis major ticks.

    X-axis major ticks are generated automatically at xmin, midpoint, xmax.
    The y-axis uses exactly the three values entered by the user.
    """
    report_first_nonzero_mu_values(data, xi_value, y_col)

    while True:
        text = input(
            "Enter the X-axis mu range [xmin xmax], for example 1.20 1.80: "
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
            "Enter exactly three Y-axis major ticks [y1 y2 y3], "
            "for example 0 0.5 1.0: "
        ).strip()
        values = parse_float_values(text, expected_count=3)
        if values is not None:
            y_ticks = values
            if y_ticks[0] < y_ticks[1] < y_ticks[2]:
                break
        print("Invalid Y ticks. Please enter three strictly increasing numbers.")

    x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]

    return {
        "x_min": x_min,
        "x_max": x_max,
        "x_ticks": x_ticks,
        "y_ticks": y_ticks,
    }


def build_axis_settings(x_min, x_max, y_ticks):
    """Build validated non-interactive axis settings from command-line values."""
    x_min = float(x_min)
    x_max = float(x_max)
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if x_max <= x_min:
        raise ValueError("X-axis maximum must be greater than minimum.")

    y_ticks = [float(v) for v in y_ticks]
    if len(y_ticks) != 3 or not (y_ticks[0] < y_ticks[1] < y_ticks[2]):
        raise ValueError("--y-ticks must contain three strictly increasing values.")

    return {
        "x_min": x_min,
        "x_max": x_max,
        "x_ticks": [x_min, 0.5 * (x_min + x_max), x_max],
        "y_ticks": y_ticks,
    }


def apply_three_tick_axis_style(ax, axis_settings):
    """
    Apply the requested journal-style axes:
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

    # Exactly one minor tick between each pair of major ticks.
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



def generate_decimal_grid_between(x_min, x_max, step):
    """Generate an absolute decimal grid within [x_min, x_max]."""
    lower, upper = sorted((Decimal(str(x_min)), Decimal(str(x_max))))
    step = Decimal(step)

    first_index = (lower / step).to_integral_value(rounding=ROUND_CEILING)
    last_index = (upper / step).to_integral_value(rounding=ROUND_FLOOR)

    values = []
    index = first_index
    while index <= last_index:
        values.append(float(index * step))
        index += 1
    return values


def select_rows_near_mu_targets(df, targets, tolerance=XI4_MATCH_TOLERANCE):
    """Keep rows whose μ matches one requested target within tolerance."""
    if df is None or df.empty or not targets:
        return df.iloc[0:0].copy() if df is not None else df

    target_values = [float(value) for value in targets]

    def matches_target(mu_value):
        mu_value = float(mu_value)
        return any(abs(mu_value - target) <= tolerance for target in target_values)

    return (
        df[df["mu"].map(matches_target)]
        .copy()
        .sort_values("mu")
        .reset_index(drop=True)
    )


def apply_xi4_adaptive_mu_sampling(df, y_col, x_min, x_max):
    """
    ξ=4 adaptive selection for one curve:
      1) retain the regular 0.01 μ grid in the chosen X range;
      2) locate this curve's first μ with infection density > NONZERO_EPS;
      3) additionally retain μ0 ± 0.001, ..., μ0 ± 0.005, including μ0.

    Only target μ values already present in avg_all_mu.csv can be plotted.
    """
    if df is None or df.empty:
        return df, None

    lower, upper = sorted((float(x_min), float(x_max)))
    work = df[
        (df["mu"] >= lower - XI4_MATCH_TOLERANCE)
        & (df["mu"] <= upper + XI4_MATCH_TOLERANCE)
    ].copy()
    work = work.sort_values("mu").reset_index(drop=True)

    if work.empty:
        return work, None

    coarse_targets = generate_decimal_grid_between(
        lower, upper, XI4_COARSE_STEP
    )

    nonzero_rows = work[work[y_col] > NONZERO_EPS]
    first_nonzero = None
    fine_targets = []

    if not nonzero_rows.empty:
        first_nonzero = float(nonzero_rows.iloc[0]["mu"])
        center = Decimal(str(first_nonzero))
        lower_d = Decimal(str(lower))
        upper_d = Decimal(str(upper))

        for offset in range(
            -XI4_FINE_POINTS_EACH_SIDE,
            XI4_FINE_POINTS_EACH_SIDE + 1,
        ):
            value = center + Decimal(offset) * XI4_FINE_STEP
            if lower_d <= value <= upper_d:
                fine_targets.append(float(value))

    targets = sorted(
        set(round(value, 12) for value in coarse_targets + fine_targets)
    )
    selected = select_rows_near_mu_targets(work, targets)

    available_mu = [float(value) for value in work["mu"].tolist()]
    missing_targets = [
        target for target in targets
        if not any(
            abs(value - target) <= XI4_MATCH_TOLERANCE
            for value in available_mu
        )
    ]

    info = {
        "first_nonzero_mu": first_nonzero,
        "requested_target_count": len(targets),
        "present_target_count": len(targets) - len(missing_targets),
        "missing_targets": missing_targets,
    }
    return selected, info


def report_xi4_adaptive_sampling(group, branch, info):
    """Print the ξ=4 adaptive-selection result for one curve."""
    label = f"{GROUP_LABELS[group]}, {BRANCH_LABELS[branch]}"

    if info is None:
        print(f"[ξ=4 adaptive] {label}: no data in the selected X range")
        return

    first_nonzero = info["first_nonzero_mu"]
    if first_nonzero is None:
        transition_text = "no nonzero infection density in the selected range"
    else:
        transition_text = (
            f"first nonzero μ={first_nonzero:g}; "
            f"fine window μ0±{XI4_FINE_POINTS_EACH_SIDE}×0.001"
        )

    print(
        f"[ξ=4 adaptive] {label}: {transition_text}; "
        f"kept {info['present_target_count']}/"
        f"{info['requested_target_count']} requested μ targets"
    )

    missing = info["missing_targets"]
    if missing:
        preview = ", ".join(f"{value:g}" for value in missing[:10])
        extra = "" if len(missing) <= 10 else f", ... (+{len(missing) - 10} more)"
        print(f"                 missing in CSV: {preview}{extra}")


def plot_one_xi(
    data,
    xi_value,
    y_col,
    save_dir,
    data_range=None,
    axis_settings=None,
):
    """One xi value -> one figure with all matched distribution/path curves."""
    save_dir.mkdir(parents=True, exist_ok=True)

    if axis_settings is None:
        axis_settings = ask_axis_settings_for_xi(data, xi_value, y_col)
    else:
        report_first_nonzero_mu_values(data, xi_value, y_col)

    fig, ax = plt.subplots(figsize=(8.4, 5.8))

    target_groups = [
        "sigma0",
        "uniform_shared",
        "uniform_independent",
        "uniform_negative",
    ]

    target_branches = [
        "outbreak",
        "extinction",
    ]

    found_count = 0

    for group in target_groups:
        for branch in target_branches:
            df = get_data_for_key(data, xi_value, group, branch)

            if df is None or df.empty:
                print(f"[Missing] xi={xi_value:g}, {group}, {branch}")
                continue

            label = f"{GROUP_LABELS[group]} - {BRANCH_LABELS[branch]}"

            # First clip every curve to the user-selected X-axis range.
            # This prevents ξ=1 data points beyond the final major tick from
            # remaining visible inside the 3% axis padding area.
            x_lower, x_upper = sorted(
                (
                    float(axis_settings["x_min"]),
                    float(axis_settings["x_max"]),
                )
            )
            plot_df = (
                df[
                    (df["mu"] >= x_lower - AXIS_DATA_CLIP_TOLERANCE)
                    & (df["mu"] <= x_upper + AXIS_DATA_CLIP_TOLERANCE)
                ]
                .copy()
                .sort_values("mu")
                .reset_index(drop=True)
            )

            if plot_df.empty:
                print(
                    f"[No data in selected X range] "
                    f"xi={xi_value:g}, {group}, {branch}"
                )
                continue

            # ξ=4: use 0.01 coarse μ points plus μ0±5 fine points
            # at 0.001 spacing around this curve's first nonzero density.
            if (
                XI4_ADAPTIVE_SAMPLING
                and abs(float(xi_value) - 4.0) < 1e-9
                and y_col in INFECTION_DENSITY_COLUMNS
            ):
                plot_df, adaptive_info = apply_xi4_adaptive_mu_sampling(
                    plot_df,
                    y_col,
                    axis_settings["x_min"],
                    axis_settings["x_max"],
                )
                report_xi4_adaptive_sampling(group, branch, adaptive_info)

                if plot_df is None or plot_df.empty:
                    print(
                        f"[Missing after ξ=4 adaptive selection] "
                        f"xi={xi_value:g}, {group}, {branch}"
                    )
                    continue

            ax.plot(
                plot_df["mu"],
                plot_df[y_col],
                linestyle=BRANCH_STYLES[branch],
                marker=BRANCH_MARKERS[branch],
                markersize=4.0,
                linewidth=1.9,
                color=GROUP_COLORS[group],
                markerfacecolor=GROUP_COLORS[group],
                markeredgecolor=GROUP_COLORS[group],
                markeredgewidth=0.7,
                label=label,
            )

            found_count += 1

    if found_count == 0:
        plt.close(fig)
        print(f"[Skip plot] xi={xi_value:g}: no matched data.")
        return

    y_label = Y_COL_LABELS.get(y_col, y_col)

    ax.set_xlabel(r"$\mu$", fontsize=13)
    ax.set_ylabel(y_label, fontsize=13)

    range_desc = describe_data_range(data_range)
    if range_desc == "all data":
        ax.set_title(rf"SIS$_{{2R}}$ comparison, $\xi={xi_value:g}$", fontsize=14)
    else:
        ax.set_title(
            rf"SIS$_{{2R}}$ comparison, $\xi={xi_value:g}$, {range_desc}",
            fontsize=14,
        )

    apply_three_tick_axis_style(ax, axis_settings)

    ax.legend(
        fontsize=8.8,
        frameon=True,
        edgecolor="0.75",
        framealpha=1.0,
        handlelength=2.8,
        ncol=2,
    )

    fig.tight_layout()

    xi_name = fmt_num_for_name(xi_value)
    y_name = y_col.replace("/", "_").replace("\\", "_")
    range_name = make_range_label(data_range)

    if range_name == "all":
        out_png = save_dir / f"sis2r_xi_{xi_name}_{y_name}.png"
        out_pdf = save_dir / f"sis2r_xi_{xi_name}_{y_name}.pdf"
    else:
        out_png = save_dir / f"sis2r_xi_{xi_name}_{y_name}_{range_name}.png"
        out_pdf = save_dir / f"sis2r_xi_{xi_name}_{y_name}_{range_name}.pdf"

    fig.savefig(out_png, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")

    plt.close(fig)

    print(f"[Saved] {out_png}")
    print(f"[Saved] {out_pdf}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root directory. Default: sis_double_er_k4_mu_output",
    )

    parser.add_argument(
        "--y",
        type=str,
        default=None,
        help=(
            "Y column to plot. "
            "If not given, the script will ask interactively. "
            "Examples: avg_rho_total, avg_rho_A, avg_rho_B, avg_rho_AB, P_coexist, zero_count, nonzero_count"
        ),
    )

    parser.add_argument(
        "--xis",
        type=float,
        nargs="*",
        default=None,
        help="Only plot selected xi values, e.g. --xis 1 4",
    )

    parser.add_argument(
        "--mu-start",
        type=str,
        default=None,
        help="First mu value to plot, for example: --mu-start 1.40",
    )

    parser.add_argument(
        "--mu-end",
        type=str,
        default=None,
        help="Last mu value to plot, for example: --mu-end 1.48",
    )

    parser.add_argument(
        "--mu-step",
        type=str,
        default=None,
        help="Mu step to plot, for example: --mu-step 0.01",
    )

    parser.add_argument(
        "--mu-min",
        type=float,
        default=None,
        help="Legacy continuous filter: minimum mu value to plot, for example: --mu-min 1.40",
    )

    parser.add_argument(
        "--mu-max",
        type=float,
        default=None,
        help="Legacy continuous filter: maximum mu value to plot, for example: --mu-max 1.48",
    )

    parser.add_argument(
        "--row-start",
        type=int,
        default=None,
        help="First row number to plot after sorting by mu. 1-based index.",
    )

    parser.add_argument(
        "--row-end",
        type=int,
        default=None,
        help="Last row number to plot after sorting by mu. 1-based index.",
    )

    parser.add_argument(
        "--x-min",
        type=float,
        default=None,
        help="Optional non-interactive X-axis minimum. Use together with --x-max and --y-ticks.",
    )

    parser.add_argument(
        "--x-max",
        type=float,
        default=None,
        help="Optional non-interactive X-axis maximum. Use together with --x-min and --y-ticks.",
    )

    parser.add_argument(
        "--y-ticks",
        type=float,
        nargs=3,
        default=None,
        metavar=("Y1", "Y2", "Y3"),
        help="Optional three Y-axis major ticks, for example: --y-ticks 0 0.5 1",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="sis2r_plots-1",
        help="Directory to save figures. Default: sis2r_plots",
    )

    args = parser.parse_args()

    setup_chinese_font()

    script_dir = _SIMULATION_DIR

    root = Path(args.root)
    if not root.is_absolute():
        root = script_dir / root

    if not root.exists():
        raise FileNotFoundError(f"Cannot find output root directory: {root}")

    save_dir = script_dir / args.save_dir

    if args.y is None:
        y_col = ask_y_column()
    else:
        y_col = args.y.strip()
        if y_col not in Y_COL_LABELS:
            print("\nWarning: the selected --y column is not one of the standard SIS_2R avg_all_mu plot columns.")
            print("Standard choices:")
            for name in Y_COL_LABELS:
                print(f"  {name}")
            print("The script will still try to read the column if it exists in your table.\n")

    data = collect_data(root, y_col)

    if not data:
        print("\nNo matched data found.")
        print("Please check whether your SIS_2R output contains structures like:")
        print("  xi_1/sigma0_shared/outbreak/avg_all_mu.csv")
        print("  xi_1/sigma0_shared/extinction/avg_all_mu.csv")
        print("  xi_1/uniform_shared/outbreak/avg_all_mu.csv")
        print("  xi_1/uniform_shared/extinction/avg_all_mu.csv")
        print("  xi_1/uniform_independent/outbreak/avg_all_mu.csv")
        print("  xi_1/uniform_independent/extinction/avg_all_mu.csv")
        print("  xi_1/uniform_negative/outbreak/avg_all_mu.csv")
        print("  xi_1/uniform_negative/extinction/avg_all_mu.csv")
        print("\nCurrent SIS_2R avg_all_mu.csv should contain columns like:")
        print("  " + ",".join(EXPECTED_AVG_ALL_COLUMNS))
        return

    all_xis = sorted({key[0] for key in data.keys()})

    if args.xis is not None and len(args.xis) > 0:
        selected_xis = args.xis
    else:
        selected_xis = ask_xi_values(all_xis)

    # Select which part of each table should be used for plotting.
    if args.mu_start is not None or args.mu_end is not None or args.mu_step is not None:
        if args.mu_start is None or args.mu_end is None or args.mu_step is None:
            raise ValueError(
                "Please provide --mu-start, --mu-end, and --mu-step together "
                "when using μ start/end/step filtering."
            )
        data_range = build_mu_step_range(args.mu_start, args.mu_end, args.mu_step)
    elif args.mu_min is not None or args.mu_max is not None:
        if args.mu_min is None or args.mu_max is None:
            raise ValueError("Please provide both --mu-min and --mu-max when using mu range filtering.")
        mu_min, mu_max = args.mu_min, args.mu_max
        if mu_min > mu_max:
            mu_min, mu_max = mu_max, mu_min
        data_range = {"mode": "mu", "mu_min": mu_min, "mu_max": mu_max}
    elif args.row_start is not None or args.row_end is not None:
        if args.row_start is None or args.row_end is None:
            raise ValueError("Please provide both --row-start and --row-end when using row range filtering.")
        row_start, row_end = args.row_start, args.row_end
        if row_start > row_end:
            row_start, row_end = row_end, row_start
        if row_start < 1 or row_end < 1:
            raise ValueError("Row range must use positive 1-based row numbers.")
        data_range = {"mode": "row", "row_start": row_start, "row_end": row_end}
    else:
        # Use all rows by default. The visible X-axis range is entered later
        # for each xi figure, so no extra range-selection menu is shown.
        data_range = {"mode": "all"}

    data = apply_data_range_to_data(data, data_range)

    if not data:
        print("\nNo data remains after applying the selected range.")
        print(f"Selected range: {describe_data_range(data_range)}")
        return

    print("\nFinal plot xi values:")
    print("  " + ", ".join(f"{x:g}" for x in selected_xis))
    print(f"Selected data range: {describe_data_range(data_range)}")

    axis_cli_used = (
        args.x_min is not None
        or args.x_max is not None
        or args.y_ticks is not None
    )

    if axis_cli_used:
        if args.x_min is None or args.x_max is None or args.y_ticks is None:
            raise ValueError(
                "Please provide --x-min, --x-max, and --y-ticks together."
            )
        shared_axis_settings = build_axis_settings(
            args.x_min,
            args.x_max,
            args.y_ticks,
        )
    else:
        shared_axis_settings = None

    for xi in selected_xis:
        # In interactive mode, each xi figure asks for its own X range and
        # three Y ticks. Command-line values, when supplied, are shared.
        axis_settings = shared_axis_settings
        plot_one_xi(
            data,
            xi,
            y_col,
            save_dir,
            data_range=data_range,
            axis_settings=axis_settings,
        )

    print("\nDone.")
    print(f"Figures saved in: {save_dir}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
