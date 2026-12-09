# -*- coding: utf-8 -*-
"""
ER 网络 ξ=4、radius=3 局部活跃核心团簇六图绘制版。

读取目录：
    sis_double_er_xi4_local_core_radius3_cluster_metrics_output/xi_4/

图1：outbreak 最大团簇规模
图2：outbreak 团簇数量
图3：extinction 最大团簇规模
图4：extinction 团簇数量
图5：outbreak + extinction 最大团簇规模
图6：outbreak + extinction 团簇数量

保留原 lattice 绘图版的全部规则：
1. NaN 按 0 绘制；
2. 直接读取 ER 团簇 CSV 中的 threshold_mu；
   μ < threshold_mu 的最大团簇、团簇数量及对应标准差全部设为 0；
3. homogeneous 和 rho=-1：
   以 threshold_mu 为中心前后各保留 3 个细点，其余只保留 0.01 网格；
4. 图2 rho=0：
   首次达到 cluster_count=1 后，只保留首个 1 和后两个连续的 1，
   后续只保留 0.01 网格；
5. outbreak：实线 + 圆点；
6. extinction：实线 + 方块；
6. 黑—紫—青—蓝配色；
7. 三个主刻度、主刻度间一个无标签小刻度、3% 留白、完整四边框；
8. 同时输出 PNG 和 PDF。

为兼容 ER C++ 文件名中可能包含 radius3，本脚本会自动搜索
xi4_{group}_{branch}*.csv，并检查所需指标列。
"""

# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'two_disease/er/simulation'
_bundle_os.chdir(_SIMULATION_DIR)

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = _SIMULATION_DIR
DATA_ROOT = SCRIPT_DIR / "sis_double_er_xi4_local_core_radius3_cluster_metrics_output" / "xi_4"
OUTDIR = SCRIPT_DIR / "er_xi4_local_core_radius3_six_figures_pair_shared_xaxis_bold_for_2x4"
OUTDIR.mkdir(parents=True, exist_ok=True)

DPI = 600
AXIS_PADDING_FRACTION = 0.03
SHOW_ERROR_BARS = False

# 为后续 2×4 组合图增强可见性
SINGLE_LINE_WIDTH = 3.2
SINGLE_MARKER_SIZE = 7.4

BOTH_LINE_WIDTH = 3.0
BOTH_MARKER_SIZE = 7.2

ERRORBAR_CAPSIZE = 3.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.labelsize": 17,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 11,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

GROUPS = [
    "sigma0_shared",
    "uniform_shared",
    "uniform_independent",
    "uniform_negative",
]

GROUP_LABELS = {
    "sigma0_shared": "homogeneous",
    "uniform_shared": r"$\rho=1$",
    "uniform_independent": r"$\rho=0$",
    "uniform_negative": r"$\rho=-1$",
}

GROUP_COLORS = {
    "sigma0_shared": "#000000",
    "uniform_shared": "#4E2786",
    "uniform_independent": "#33ACB9",
    "uniform_negative": "#2166AC",
}

BRANCH_MARKERS = {"outbreak": "o", "extinction": "s"}
BRANCH_LINESTYLES = {"outbreak": "-", "extinction": "-"}

METRICS = {
    "largest_cluster": {
        "mean_col": "S_max_core_mean_success",
        "std_col": "S_max_core_std_success",
        "ylabel": r"Largest cluster size $S_{\max}^{\mathrm{core}}$",
    },
    "cluster_count": {
        "mean_col": "core_cluster_count_mean_success",
        "std_col": "core_cluster_count_std_success",
        "ylabel": "Number of core clusters",
    },
}

def csv_path(group, branch):
    """
    自动寻找 ER 网络对应的结果 CSV。

    优先匹配常见命名：
        xi4_{group}_{branch}_local_core_radius3_two_cluster_metrics.csv
        xi4_{group}_{branch}_local_core_two_cluster_metrics.csv

    如果仍未找到，则在对应 branch 文件夹中搜索：
        xi4_{group}_{branch}*.csv

    这样即使 ER C++ 输出文件名中多了 radius3 等字段，也可以自动读取。
    """
    branch_dir = DATA_ROOT / branch

    candidates = [
        branch_dir / f"xi4_{group}_{branch}_local_core_radius3_two_cluster_metrics.csv",
        branch_dir / f"xi4_{group}_{branch}_local_core_two_cluster_metrics.csv",
        branch_dir / f"xi4_{group}_{branch}_local_core_radius3_cluster_two_metrics.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    if branch_dir.exists():
        matches = sorted(
            branch_dir.glob(f"xi4_{group}_{branch}*.csv")
        )

        # 排除明显的日志或 summary 文件
        matches = [
            p for p in matches
            if "log" not in p.name.lower()
            and "summary" not in p.name.lower()
        ]

        if matches:
            return matches[0]

    # 返回首选路径，方便后面的警告直接显示预期位置
    return candidates[0]

def read_threshold_from_cluster_table(df, group, branch, path):
    """
    直接读取 ER 团簇结果表中的 threshold_mu。

    C++ 在生成团簇结果 CSV 时，已经把旧 avg_all_mu.csv 中识别出的：
        threshold_found
        threshold_mu
    写入每一行，因此绘图时无需再次寻找旧 avg_all_mu.csv。
    """
    if "threshold_mu" not in df.columns:
        raise ValueError(
            f"团簇表缺少 threshold_mu 列：{path}\n"
            "无法按照旧表第一个非零 μ 进行截断。"
        )

    threshold_series = pd.to_numeric(
        df["threshold_mu"], errors="coerce"
    )

    if "threshold_found" in df.columns:
        found_series = pd.to_numeric(
            df["threshold_found"], errors="coerce"
        ).fillna(0)

        valid = threshold_series[
            (found_series > 0) & threshold_series.notna()
        ]
    else:
        valid = threshold_series[threshold_series.notna()]

    if valid.empty:
        raise ValueError(
            f"{group}/{branch} 的 ER 团簇表中没有有效 threshold_mu：{path}"
        )

    threshold_mu = float(valid.iloc[0])

    unique_thresholds = np.unique(
        np.round(valid.to_numpy(dtype=float), 12)
    )
    if len(unique_thresholds) > 1:
        print(
            f"[WARN] {group}/{branch} 存在多个 threshold_mu："
            f"{unique_thresholds.tolist()}；使用第一个 {threshold_mu:g}"
        )

    print(
        f"[Threshold from ER cluster CSV] {group}/{branch}: "
        f"mu_c={threshold_mu:g}"
    )

    return threshold_mu


def read_table(group, branch):
    path = csv_path(group, branch)

    if not path.exists():
        print(f"[WARN] 文件不存在: {path}")
        return None

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    required = [
        "mu",
        "S_max_core_mean_success",
        "S_max_core_std_success",
        "core_cluster_count_mean_success",
        "core_cluster_count_std_success",
        "threshold_mu",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[WARN] 缺少列 {missing}: {path}")
        return None

    numeric_cols = [
        "mu",
        "S_max_core_mean_success",
        "S_max_core_std_success",
        "core_cluster_count_mean_success",
        "core_cluster_count_std_success",
        "threshold_mu",
    ]
    if "threshold_found" in df.columns:
        numeric_cols.append("threshold_found")

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 直接从当前 ER 团簇表读取旧表阈值
    threshold_mu = read_threshold_from_cluster_table(
        df, group, branch, path
    )

    # mu 缺失无法定位，删除
    df = df.dropna(subset=["mu"]).copy()

    value_cols = [
        "S_max_core_mean_success",
        "S_max_core_std_success",
        "core_cluster_count_mean_success",
        "core_cluster_count_std_success",
    ]

    # 团簇表自身 NaN 仍按 0 处理
    df[value_cols] = df[value_cols].fillna(0.0)

    # --------------------------------------------------------
    # 核心规则：
    # μ < threshold_mu：
    #   最大团簇规模、团簇数量及对应标准差全部强制设为 0
    #
    # μ >= threshold_mu：
    #   使用 ER 团簇表中的真实计算结果
    # --------------------------------------------------------
    before_threshold = df["mu"] < (threshold_mu - 1e-10)
    df.loc[before_threshold, value_cols] = 0.0

    # 供后续自适应 μ 采样使用
    df["_old_first_positive_mu"] = threshold_mu

    print(
        f"[Threshold applied] {group}/{branch}: "
        f"mu < {threshold_mu:g} -> 0; "
        f"mu >= {threshold_mu:g} -> use ER cluster values"
    )

    return df.sort_values("mu").reset_index(drop=True)

def load_all():
    data = {}
    for branch in ["outbreak", "extinction"]:
        for group in GROUPS:
            df = read_table(group, branch)
            if df is not None and not df.empty:
                data[(group, branch)] = df
                print(f"[OK] {group}/{branch}: {len(df)} rows")
    if not data:
        raise RuntimeError(f"没有读取到数据，请检查目录: {DATA_ROOT}")
    return data

def parse_three_numbers(text):
    parts = str(text).strip().replace(",", " ").split()
    if len(parts) != 3:
        return None
    try:
        vals = [float(v) for v in parts]
    except ValueError:
        return None
    return vals if vals[0] < vals[1] < vals[2] else None

def suggest_three_ticks(vmin, vmax):
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return [0.0, 0.5, 1.0]
    if abs(vmax - vmin) < 1e-12:
        d = max(abs(vmin) * 0.05, 0.05)
        vmin, vmax = vmin - d, vmax + d
    return [float(v) for v in np.linspace(vmin, vmax, 3)]

def ask_three_ticks(name, vmin, vmax, suggested):
    print(f"\\n{name} 数据范围: {vmin:.6g} ~ {vmax:.6g}")
    print("建议主刻度:", " ".join(f"{v:.6g}" for v in suggested))
    while True:
        s = input(f"请输入{name}三个主刻度 [小 中 大]，回车采用建议值: ").strip()
        if s == "":
            return suggested
        vals = parse_three_numbers(s)
        if vals is not None:
            return vals
        print("输入无效，例如: 0.94 1.02 1.10")

def add_padding(a, b):
    span = b - a
    pad = abs(span) * AXIS_PADDING_FRACTION if abs(span) > 1e-12 else max(abs(a)*0.03, 0.03)
    return a - pad, b + pad

def style_axis(ax, x_ticks, y_ticks):
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticks([(x_ticks[0]+x_ticks[1])/2, (x_ticks[1]+x_ticks[2])/2], minor=True)
    ax.set_yticks([(y_ticks[0]+y_ticks[1])/2, (y_ticks[1]+y_ticks[2])/2], minor=True)
    ax.set_xlim(*add_padding(x_ticks[0], x_ticks[-1]))
    ax.set_ylim(*add_padding(y_ticks[0], y_ticks[-1]))
    ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.1,
                   bottom=True, top=False, left=True, right=False)
    ax.tick_params(axis="both", which="minor", direction="in", length=3.2, width=0.9,
                   bottom=True, top=False, left=True, right=False,
                   labelbottom=False, labelleft=False)
    for side in ["left", "right", "bottom", "top"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.1)
        ax.spines[side].set_color("black")
    ax.grid(False)

def all_mu_range(data):
    vals = []
    for df in data.values():
        vals.extend(df["mu"].dropna().tolist())
    vals = [float(v) for v in vals if np.isfinite(v)]
    return (min(vals), max(vals)) if vals else (0.94, 1.10)


def mu_range_by_branches(data, branches):
    """
    根据指定 branch 计算 X 轴 μ 范围。

    用途：
    - Fig1 + Fig2 共用 outbreak X轴
    - Fig3 + Fig4 共用 extinction X轴
    - Fig5 + Fig6 共用 outbreak+extinction X轴
    """
    vals = []

    for branch in branches:
        for group in GROUPS:
            df = data.get((group, branch))
            if df is not None and not df.empty:
                vals.extend(
                    pd.to_numeric(
                        df["mu"], errors="coerce"
                    ).dropna().tolist()
                )

    vals = [
        float(v)
        for v in vals
        if np.isfinite(v)
    ]

    if vals:
        return min(vals), max(vals)

    return all_mu_range(data)

def y_range(data, metric_key, branches):
    col = METRICS[metric_key]["mean_col"]
    vals = []
    for branch in branches:
        for group in GROUPS:
            df = data.get((group, branch))
            if df is not None:
                vals.extend(df[col].dropna().tolist())
    vals = [float(v) for v in vals if np.isfinite(v)]
    return (min(vals), max(vals)) if vals else (0.0, 1.0)

def save_fig(fig, name):
    # 保存前再次确保输出目录存在
    OUTDIR.mkdir(parents=True, exist_ok=True)

    png_path = OUTDIR / f"{name}.png"
    pdf_path = OUTDIR / f"{name}.pdf"

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"[Saved] {png_path}")
    print(f"[Saved] {pdf_path}")


SPECIAL_ADAPTIVE_GROUPS = {
    "sigma0_shared",      # 黑线 homogeneous
    "uniform_negative",   # rho=-1 蓝线
}

FIRST_NONZERO_EPS = 1e-12

# 黑线和 rho=-1：
# 第一个非零 μ 前后各保留 3 个已有的 0.001 精度点
FINE_POINTS_BEFORE = 3
FINE_POINTS_AFTER = 3

# 其余区域只保留 0.01 粗网格点
COARSE_MU_STEP = 0.01
COARSE_MU_TOL = 5e-7

# 图2 rho=0 的特殊规则：
# 首次达到 cluster_count=1 后，只保留该点和其后两个连续等于1的点
FIG2_RHO0_KEEP_ONE_COUNT = 3
VALUE_ONE_TOL = 1e-10


def is_on_coarse_mu_grid(mu, step=COARSE_MU_STEP, tol=COARSE_MU_TOL):
    """
    判断 μ 是否位于 0.01 粗网格上，例如：
        0.94, 0.95, ..., 1.00, 1.01, 1.02, ...
    """
    mu = float(mu)
    nearest = round(mu / step) * step
    return abs(mu - nearest) <= tol


def select_black_and_negative_rows(df, group, metric_key):
    """
    ER 网络中 homogeneous（黑线）和 rho=-1（蓝线）的 μ 采样规则。

    转变中心严格使用团簇结果表中的 threshold_mu，
    即旧 avg_all_mu.csv 中识别出的第一个非零 μ。

    规则：
    1. threshold_mu 之前的团簇指标已经强制为 0；
    2. 以 threshold_mu 为中心：
         - 前面保留 3 个已有细点；
         - threshold_mu 本身；
         - 后面保留 3 个已有细点；
    3. 其他区域只保留 0.01 粗网格点。
    """
    if df is None or df.empty:
        return df

    work = df.sort_values("mu").reset_index(drop=True).copy()

    if group not in SPECIAL_ADAPTIVE_GROUPS:
        return work

    if "_old_first_positive_mu" not in work.columns:
        raise ValueError(
            f"{group}/{metric_key} 缺少 _old_first_positive_mu，"
            "无法按 threshold_mu 采样。"
        )

    threshold_mu = float(work["_old_first_positive_mu"].iloc[0])
    mu_values = work["mu"].to_numpy(float)

    threshold_pos = int(
        np.argmin(np.abs(mu_values - threshold_mu))
    )

    if abs(mu_values[threshold_pos] - threshold_mu) > 5e-7:
        print(
            f"[WARN] {GROUP_LABELS[group]} / {metric_key}: "
            f"threshold mu={threshold_mu:g} "
            f"在 ER 团簇表中没有精确对应点；"
            f"使用最近的 mu={mu_values[threshold_pos]:g}"
        )

    fine_start = max(
        0, threshold_pos - FINE_POINTS_BEFORE
    )
    fine_end = min(
        len(work) - 1,
        threshold_pos + FINE_POINTS_AFTER
    )

    keep = np.zeros(len(work), dtype=bool)

    # 全局先保留 0.01 粗网格
    for i, mu in enumerate(mu_values):
        if is_on_coarse_mu_grid(mu):
            keep[i] = True

    # 再加入阈值附近前3 + 中心 + 后3
    keep[fine_start:fine_end + 1] = True

    selected = work.loc[keep].copy().reset_index(drop=True)

    print(
        f"[Adaptive-threshold] "
        f"{GROUP_LABELS[group]} / {metric_key}: "
        f"threshold mu={threshold_mu:g}; "
        f"fine window="
        f"{work.loc[fine_start, 'mu']:g}~"
        f"{work.loc[fine_end, 'mu']:g}; "
        f"else 0.01-grid; "
        f"kept {len(selected)}/{len(work)} rows"
    )

    return selected

def select_fig2_rho0_rows(df):
    """
    图2（outbreak 的 core_cluster_count）中 rho=0 线的特殊处理。

    规则：
    1. 找 core_cluster_count_mean_success 首次达到 1 的 μ；
    2. 首次达到 1 之前的数据保持原样；
    3. 从首次达到 1 开始，只保留：
         - 首个 y=1 点；
         - 紧随其后的两个连续 y=1 点；
       即最多保留 3 个连续的 0.001 精度 plateau 点；
    4. 这 3 个点之后，只保留 0.01 粗网格点。

    如果没有找到 y=1，则保持原数据不变。
    """
    if df is None or df.empty:
        return df

    work = df.sort_values("mu").reset_index(drop=True).copy()
    col = METRICS["cluster_count"]["mean_col"]
    y = pd.to_numeric(work[col], errors="coerce").fillna(0.0).to_numpy(float)

    one_pos = np.flatnonzero(np.abs(y - 1.0) <= VALUE_ONE_TOL)
    if len(one_pos) == 0:
        print("[Fig2 rho=0] no y=1 point found; keep all rows")
        return work

    first_one = int(one_pos[0])

    # 从首次 y=1 开始，寻找最多3个“连续等于1”的点
    plateau_positions = [first_one]
    j = first_one + 1
    while (
        j < len(work)
        and len(plateau_positions) < FIG2_RHO0_KEEP_ONE_COUNT
        and abs(y[j] - 1.0) <= VALUE_ONE_TOL
    ):
        plateau_positions.append(j)
        j += 1

    # plateau 之后从哪个位置开始转为 0.01 粗网格
    coarse_start = plateau_positions[-1] + 1

    keep = np.zeros(len(work), dtype=bool)

    # 首次达到1之前：全部保留
    keep[:first_one] = True

    # 首个1 + 后两个连续1
    keep[plateau_positions] = True

    # 后续：仅保留0.01网格
    for i in range(coarse_start, len(work)):
        if is_on_coarse_mu_grid(work.loc[i, "mu"]):
            keep[i] = True

    selected = work.loc[keep].copy().reset_index(drop=True)

    plateau_mus = [float(work.loc[i, "mu"]) for i in plateau_positions]
    print(
        "[Fig2 rho=0] first y=1 at "
        f"mu={work.loc[first_one, 'mu']:g}; "
        f"kept plateau mu={plateau_mus}; "
        f"after that use 0.01-grid; "
        f"kept {len(selected)}/{len(work)} rows"
    )

    return selected


def select_curve_rows_original(df, group, branch, metric_key):
    """
    总采样入口。

    A. homogeneous 和 rho=-1：
       第一个非零 μ 前后各3个细点，其他0.01。

    B. 图2专用：
       outbreak + cluster_count + rho=0 时，
       首次达到1后只保留首个1和后两个连续1，之后0.01。

    C. 其他曲线：
       保留原表全部 μ 点。
    """
    if df is None or df.empty:
        return df

    # 图2 rho=0 特殊规则优先
    if (
        group == "uniform_independent"
        and branch == "outbreak"
        and metric_key == "cluster_count"
    ):
        return select_fig2_rho0_rows(df)

    # 黑线与 rho=-1 特殊规则
    if group in SPECIAL_ADAPTIVE_GROUPS:
        return select_black_and_negative_rows(df, group, metric_key)

    return df.sort_values("mu").reset_index(drop=True).copy()



# ============================================================
# 最终 μ 采样规则
#
# 所有图：
#   第一个 Y>0 的 μ 之前：
#       - 保留 0.01 粗网格；
#       - 额外只保留紧邻前面的 3 个 0.001 点。
#
# 图1、图2：
#   第一个 Y>0 的 μ 之后：
#       - 额外只保留紧邻后面的 3 个 0.001 点；
#       - 其他点只保留 0.01 粗网格。
#
# 图3、图4、图5、图6：
#   第一个 Y>0 的 μ 本身及之后：
#       - 完全沿用原代码的绘制规则，不改变。
# ============================================================

PRE_FINE_COUNT = 3
POST_FINE_COUNT_FIG12 = 3
FINE_MU_STEP = 0.001
MU_MATCH_TOL = 5e-7


def find_exact_mu_index(mu_values, target_mu, tol=MU_MATCH_TOL):
    """寻找与 target_mu 对应的实际数据行；找不到返回 None。"""
    if len(mu_values) == 0:
        return None

    diffs = np.abs(mu_values - float(target_mu))
    pos = int(np.argmin(diffs))

    if diffs[pos] <= tol:
        return pos
    return None


def select_curve_rows(
    df,
    group,
    branch,
    metric_key,
    fig12_post_trim=False,
):
    """
    fig12_post_trim=False:
        用于图3~图6。
        只修改第一个 Y>0 点之前：
            0.01 粗网格 + 前3个 0.001 点；
        第一个 Y>0 点及之后完全保持原代码不变。

    fig12_post_trim=True:
        仅用于图1、图2。
        第一个 Y>0 点前后都只额外保留3个 0.001 点；
        其他位置均只保留 0.01 粗网格。
    """
    if df is None or df.empty:
        return df

    work = df.sort_values("mu").reset_index(drop=True).copy()

    mean_col = METRICS[metric_key]["mean_col"]

    mu_values = pd.to_numeric(
        work["mu"], errors="coerce"
    ).to_numpy(float)

    y_values = pd.to_numeric(
        work[mean_col], errors="coerce"
    ).fillna(0.0).to_numpy(float)

    positive_positions = np.flatnonzero(
        np.isfinite(y_values)
        & (y_values > FIRST_NONZERO_EPS)
    )

    # 如果整条曲线没有 Y>0，则直接沿用原代码
    if len(positive_positions) == 0:
        return select_curve_rows_original(
            work, group, branch, metric_key
        )

    first_pos = int(positive_positions[0])
    first_mu = float(mu_values[first_pos])

    # ========================================================
    # 第一个 Y>0 点之前：
    # 只保留 0.01 粗网格 + 紧邻前面的3个0.001点
    # ========================================================
    before = work[
        work["mu"] < first_mu - MU_MATCH_TOL
    ].copy()

    coarse_before = before[
        before["mu"].apply(is_on_coarse_mu_grid)
    ].copy()

    pre_indices = []
    for k in range(PRE_FINE_COUNT, 0, -1):
        target_mu = round(first_mu - k * FINE_MU_STEP, 6)
        pos = find_exact_mu_index(mu_values, target_mu)

        if (
            pos is not None
            and mu_values[pos] < first_mu - MU_MATCH_TOL
        ):
            pre_indices.append(pos)

    if pre_indices:
        fine_before = work.iloc[pre_indices].copy()
    else:
        fine_before = work.iloc[0:0].copy()

    # ========================================================
    # 图1、图2：
    # 第一个 Y>0 点以后也只保留后3个0.001细点，其余0.01
    # ========================================================
    if fig12_post_trim:
        # 第一个非零点本身
        first_row = work.iloc[[first_pos]].copy()

        after = work[
            work["mu"] > first_mu + MU_MATCH_TOL
        ].copy()

        coarse_after = after[
            after["mu"].apply(is_on_coarse_mu_grid)
        ].copy()

        post_indices = []
        for k in range(1, POST_FINE_COUNT_FIG12 + 1):
            target_mu = round(first_mu + k * FINE_MU_STEP, 6)
            pos = find_exact_mu_index(mu_values, target_mu)

            if (
                pos is not None
                and mu_values[pos] > first_mu + MU_MATCH_TOL
            ):
                post_indices.append(pos)

        if post_indices:
            fine_after = work.iloc[post_indices].copy()
        else:
            fine_after = work.iloc[0:0].copy()

        selected = pd.concat(
            [
                coarse_before,
                fine_before,
                first_row,
                fine_after,
                coarse_after,
            ],
            ignore_index=True,
        )

        selected = (
            selected
            .drop_duplicates(subset=["mu"], keep="first")
            .sort_values("mu")
            .reset_index(drop=True)
        )

        print(
            f"[Fig1/2 sampling] "
            f"{GROUP_LABELS[group]} / {branch} / {metric_key}: "
            f"first Y>0 mu={first_mu:g}; "
            f"pre fine="
            f"{[float(work.iloc[i]['mu']) for i in pre_indices]}; "
            f"post fine="
            f"{[float(work.iloc[i]['mu']) for i in post_indices]}; "
            f"all other points use 0.01 grid."
        )

        return selected

    # ========================================================
    # 图3~图6：
    # 第一个 Y>0 点及之后完全沿用原代码
    # ========================================================
    original_selected = select_curve_rows_original(
        work, group, branch, metric_key
    ).copy()

    unchanged_after = original_selected[
        original_selected["mu"] >= first_mu - MU_MATCH_TOL
    ].copy()

    selected = pd.concat(
        [
            coarse_before,
            fine_before,
            unchanged_after,
        ],
        ignore_index=True,
    )

    selected = (
        selected
        .drop_duplicates(subset=["mu"], keep="first")
        .sort_values("mu")
        .reset_index(drop=True)
    )

    print(
        f"[Fig3-6 sampling] "
        f"{GROUP_LABELS[group]} / {branch} / {metric_key}: "
        f"first Y>0 mu={first_mu:g}; "
        f"pre fine="
        f"{[float(work.iloc[i]['mu']) for i in pre_indices]}; "
        f"mu >= first Y unchanged."
    )

    return selected


def plot_single(data, branch, metric_key, x_ticks, y_ticks, name):
    metric = METRICS[metric_key]
    fig, ax = plt.subplots(figsize=(7.3, 5.3))
    for group in GROUPS:
        df = data.get((group, branch))
        if df is None:
            continue
        # 黑线 homogeneous 和 rho=-1 使用“首个非零点+后5点，
        # 之后0.01粗网格”的采样规则。
        plot_df = select_curve_rows(
            df,
            group,
            branch,
            metric_key,
            fig12_post_trim=(branch == "outbreak"),
        )

        x = plot_df["mu"].to_numpy(float)
        y = plot_df[metric["mean_col"]].to_numpy(float)
        e = plot_df[metric["std_col"]].to_numpy(float)

        valid = np.isfinite(x) & np.isfinite(y)
        x, y, e = x[valid], y[valid], e[valid]

        color = GROUP_COLORS[group]
        marker = BRANCH_MARKERS[branch]
        linestyle = BRANCH_LINESTYLES[branch]

        if SHOW_ERROR_BARS:
            ax.errorbar(
                x, y, yerr=e,
                color=color,
                ls=linestyle,
                marker=marker,
                lw=SINGLE_LINE_WIDTH,
                ms=SINGLE_MARKER_SIZE,
                capsize=ERRORBAR_CAPSIZE,
                label=GROUP_LABELS[group],
            )
        else:
            ax.plot(
                x, y,
                color=color,
                ls=linestyle,
                marker=marker,
                lw=SINGLE_LINE_WIDTH,
                ms=SINGLE_MARKER_SIZE,
                label=GROUP_LABELS[group],
            )
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(metric["ylabel"])
    style_axis(ax, x_ticks, y_ticks)
    leg = ax.legend(loc="best", frameon=True, borderpad=0.45,
                    labelspacing=0.45, handlelength=2.2)
    leg.get_frame().set_edgecolor("0.75")
    leg.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    save_fig(fig, name)

def plot_both(data, metric_key, x_ticks, y_ticks, name):
    metric = METRICS[metric_key]
    fig, ax = plt.subplots(figsize=(7.6, 5.5))
    for group in GROUPS:
        color = GROUP_COLORS[group]
        for branch in ["outbreak", "extinction"]:
            df = data.get((group, branch))
            if df is None:
                continue
            # 黑线 homogeneous 和 rho=-1 使用自适应 μ 采样。
            plot_df = select_curve_rows(
                df,
                group,
                branch,
                metric_key,
                fig12_post_trim=False,
            )

            x = plot_df["mu"].to_numpy(float)
            y = plot_df[metric["mean_col"]].to_numpy(float)
            e = plot_df[metric["std_col"]].to_numpy(float)

            valid = np.isfinite(x) & np.isfinite(y)
            x, y, e = x[valid], y[valid], e[valid]

            marker = BRANCH_MARKERS[branch]
            linestyle = BRANCH_LINESTYLES[branch]
            label = f"{GROUP_LABELS[group]}, {branch}"

            if SHOW_ERROR_BARS:
                ax.errorbar(
                    x, y, yerr=e,
                    color=color,
                    ls=linestyle,
                    marker=marker,
                    lw=BOTH_LINE_WIDTH,
                    ms=BOTH_MARKER_SIZE,
                    capsize=ERRORBAR_CAPSIZE,
                    label=label,
                )
            else:
                ax.plot(
                    x, y,
                    color=color,
                    ls=linestyle,
                    marker=marker,
                    lw=BOTH_LINE_WIDTH,
                    ms=BOTH_MARKER_SIZE,
                    label=label,
                )
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(metric["ylabel"])
    style_axis(ax, x_ticks, y_ticks)
    leg = ax.legend(loc="best", ncol=2, frameon=True, fontsize=9.5,
                    borderpad=0.45, labelspacing=0.40,
                    columnspacing=1.2, handlelength=2.0)
    leg.get_frame().set_edgecolor("0.75")
    leg.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    save_fig(fig, name)

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("="*64)
    print("ER ξ=4 radius-3: paired shared X axes, bold for 2x4 panel")
    print("Data:", DATA_ROOT)
    print("Output:", OUTDIR)
    print("="*64)

    data = load_all()

    # ========================================================
    # X轴分组：
    # Fig1 + Fig2：共用 outbreak X轴
    # Fig3 + Fig4：共用 extinction X轴
    # Fig5 + Fig6：共用 outbreak+extinction X轴
    # ========================================================

    outbreak_xmin, outbreak_xmax = mu_range_by_branches(
        data, ["outbreak"]
    )
    x_ticks_outbreak = ask_three_ticks(
        "Fig1+Fig2 共用 X轴 μ",
        outbreak_xmin,
        outbreak_xmax,
        suggest_three_ticks(outbreak_xmin, outbreak_xmax),
    )

    extinction_xmin, extinction_xmax = mu_range_by_branches(
        data, ["extinction"]
    )
    x_ticks_extinction = ask_three_ticks(
        "Fig3+Fig4 共用 X轴 μ",
        extinction_xmin,
        extinction_xmax,
        suggest_three_ticks(extinction_xmin, extinction_xmax),
    )

    combined_xmin, combined_xmax = mu_range_by_branches(
        data, ["outbreak", "extinction"]
    )
    x_ticks_combined = ask_three_ticks(
        "Fig5+Fig6 共用 X轴 μ",
        combined_xmin,
        combined_xmax,
        suggest_three_ticks(combined_xmin, combined_xmax),
    )

    specs = [
        ("Fig1 outbreak 最大团簇规模", "largest_cluster", ["outbreak"]),
        ("Fig2 outbreak 团簇数量", "cluster_count", ["outbreak"]),
        ("Fig3 extinction 最大团簇规模", "largest_cluster", ["extinction"]),
        ("Fig4 extinction 团簇数量", "cluster_count", ["extinction"]),
        ("Fig5 outbreak+extinction 最大团簇规模", "largest_cluster", ["outbreak", "extinction"]),
        ("Fig6 outbreak+extinction 团簇数量", "cluster_count", ["outbreak", "extinction"]),
    ]

    yticks = {}
    for title, metric, branches in specs:
        ymin, ymax = y_range(data, metric, branches)
        yticks[title] = ask_three_ticks(
            title + " Y轴", ymin, ymax, suggest_three_ticks(ymin, ymax)
        )

    plot_single(data, "outbreak", "largest_cluster", x_ticks_outbreak,
                yticks["Fig1 outbreak 最大团簇规模"],
                "fig1_outbreak_largest_cluster_size_PRE3_POST3_BOLD")
    plot_single(data, "outbreak", "cluster_count", x_ticks_outbreak,
                yticks["Fig2 outbreak 团簇数量"],
                "fig2_outbreak_cluster_count_PRE3_POST3_BOLD")
    plot_single(data, "extinction", "largest_cluster", x_ticks_extinction,
                yticks["Fig3 extinction 最大团簇规模"],
                "fig3_extinction_largest_cluster_size_PRE3_BOLD")
    plot_single(data, "extinction", "cluster_count", x_ticks_extinction,
                yticks["Fig4 extinction 团簇数量"],
                "fig4_extinction_cluster_count_PRE3_BOLD")
    plot_both(data, "largest_cluster", x_ticks_combined,
              yticks["Fig5 outbreak+extinction 最大团簇规模"],
              "fig5_outbreak_extinction_largest_cluster_size_PRE3_BOLD")
    plot_both(data, "cluster_count", x_ticks_combined,
              yticks["Fig6 outbreak+extinction 团簇数量"],
              "fig6_outbreak_extinction_cluster_count_PRE3_BOLD")

    print("\\nDone.")
    print("Figures saved in:", OUTDIR)

if __name__ == "__main__":
    main()
