# -*- coding: utf-8 -*-
"""
修改版：旧表阈值控制团簇绘图

核心规则：
1. 不再额外读取旧 avg_all_mu.csv。

2. 直接读取团簇 CSV 中的 threshold_mu / threshold_found。
   这两个字段已经由 C++ 根据旧 avg_all_mu.csv 写入团簇结果表。

3. threshold_mu 即旧表中识别得到的第一个感染密度非零 μ = mu_c。

4. 对团簇绘图数据：
       μ < mu_c  -> 最大团簇规模 = 0，团簇数量 = 0
                    对应标准差也 = 0
       μ >= mu_c -> 使用团簇计算表中的真实值

5. homogeneous 与 rho=-1 的细采样中心也改为旧表 mu_c：
   mu_c 前3个细点 + mu_c + 后3个细点；
   其他区域仅保留 0.01 网格点。

6. 图2 rho=0 首次达到 cluster_count=1 的特殊压缩规则保留。

7. outbreak：实线 + 圆点；
   extinction：实线 + 方块。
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

SCRIPT_DIR = _SIMULATION_DIR
DATA_ROOT = SCRIPT_DIR / "sis_double_lattice_xi4_local_core_cluster_metrics_output" / "xi_4"
OUTDIR = SCRIPT_DIR / "lattice_xi4_local_core_six_figures_bold_for_2x4"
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
    return DATA_ROOT / branch / f"xi4_{group}_{branch}_local_core_two_cluster_metrics.csv"


def read_threshold_from_cluster_table(df, group, branch, path):
    """
    直接读取团簇结果表中的 threshold_mu。

    C++ 在生成团簇结果 CSV 时，已经把旧 avg_all_mu.csv 中得到的：
        threshold_found
        threshold_mu
    写入了每一行。

    因此绘图时无需再次寻找旧 avg_all_mu.csv，
    也不会再受到旧表所在目录不同的影响。
    """
    if "threshold_mu" not in df.columns:
        raise ValueError(
            f"团簇表缺少 threshold_mu 列：{path}\n"
            "无法按照旧表第一个非零 μ 进行截断。"
        )

    threshold_series = pd.to_numeric(
        df["threshold_mu"], errors="coerce"
    )

    # 如果存在 threshold_found，则只接受 threshold_found == 1 的阈值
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
            f"{group}/{branch} 的团簇表中没有有效 threshold_mu：{path}"
        )

    # 理论上每行相同；若存在轻微重复/格式差异，取第一个有效值
    threshold_mu = float(valid.iloc[0])

    # 检查是否存在多个不同阈值
    unique_thresholds = np.unique(
        np.round(valid.to_numpy(dtype=float), 12)
    )
    if len(unique_thresholds) > 1:
        print(
            f"[WARN] {group}/{branch} 存在多个 threshold_mu："
            f"{unique_thresholds.tolist()}；使用第一个 {threshold_mu:g}"
        )

    print(
        f"[Threshold from cluster CSV] {group}/{branch}: "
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

    # 直接从当前团簇结果表读取 C++ 保存的旧表阈值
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

    # 原本 NaN 仍按 0 处理
    df[value_cols] = df[value_cols].fillna(0.0)

    # ========================================================
    # 核心规则
    #
    # threshold_mu 就是 C++ 从旧 avg_all_mu.csv 中识别出来的
    # 第一个感染密度非零 μ。
    #
    # μ < threshold_mu:
    #     最大团簇规模 = 0
    #     团簇数量 = 0
    #     两者标准差 = 0
    #
    # μ >= threshold_mu:
    #     保留团簇表实际计算值
    # ========================================================
    before_threshold = df["mu"] < (threshold_mu - 1e-10)
    df.loc[before_threshold, value_cols] = 0.0

    # 供后续细采样函数使用
    df["_old_first_positive_mu"] = threshold_mu

    print(
        f"[Threshold applied] {group}/{branch}: "
        f"mu < {threshold_mu:g} -> 0; "
        f"mu >= {threshold_mu:g} -> use measured cluster values"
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
    # 保存前再次确保输出目录存在。
    # Windows / PyCharm 环境下，即使脚本启动时创建过目录，
    # 也可能因为工作目录切换、同步软件或手动清理导致目录消失。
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
    homogeneous（黑线）和 rho=-1（蓝线）的 μ 采样规则。

    现在“转变中心”严格使用旧 avg_all_mu.csv 中第一个非零 μ，
    不再依据团簇指标自身何时首次非零。

    规则：
    1. 旧表第一个非零 μ 之前，团簇指标已经在 read_table() 中强制为 0；
    2. 以旧表第一个非零 μ 为中心：
         - 前面保留 3 个已有细点；
         - 阈值点本身；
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
            "无法按旧表阈值采样。"
        )

    threshold_mu = float(work["_old_first_positive_mu"].iloc[0])

    mu_values = work["mu"].to_numpy(float)

    # 找到与旧阈值最接近的实际 μ 行
    threshold_pos = int(
        np.argmin(np.abs(mu_values - threshold_mu))
    )

    # 要求这个实际点与旧阈值足够接近
    if abs(mu_values[threshold_pos] - threshold_mu) > 5e-7:
        print(
            f"[WARN] {GROUP_LABELS[group]} / {metric_key}: "
            f"旧表 threshold mu={threshold_mu:g} "
            f"在团簇表中没有精确对应点；"
            f"使用最近的 mu={mu_values[threshold_pos]:g}"
        )

    fine_start = max(0, threshold_pos - FINE_POINTS_BEFORE)
    fine_end = min(
        len(work) - 1,
        threshold_pos + FINE_POINTS_AFTER
    )

    keep = np.zeros(len(work), dtype=bool)

    # 先保留全局 0.01 粗网格
    for i, mu in enumerate(mu_values):
        if is_on_coarse_mu_grid(mu):
            keep[i] = True

    # 再加入旧阈值附近的前3 + 中心 + 后3
    keep[fine_start:fine_end + 1] = True

    selected = work.loc[keep].copy().reset_index(drop=True)

    print(
        f"[Adaptive-old-threshold] "
        f"{GROUP_LABELS[group]} / {metric_key}: "
        f"old threshold mu={threshold_mu:g}; "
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
# 新增规则：
# 只修改“第一个 Y>0 的 μ 之前”的采样。
#
# 1) 第一个 Y>0 的 μ 之前：
#    - 保留原有 0.01 粗网格点；
#    - 额外只保留紧邻第一个非零点之前的 3 个 0.001 细点。
#
# 2) 第一个 Y>0 的 μ 本身及其之后：
#    - 完全沿用原代码的绘制规则，一点也不改变。
#
# 因此：
# - homogeneous / rho=-1 在第一个非零点之后仍保持原来的
#   “局部细点 + 后续0.01”逻辑；
# - 图2 rho=0 在第一个非零点之后仍保持原来的
#   “首次达到1后的特殊压缩”逻辑；
# - 其他曲线在第一个非零点之后仍保留原表中的全部点。
# ============================================================

PRE_FIRST_Y_FINE_COUNT = 3
MU_FINE_STEP = 0.001
MU_MATCH_TOL = 5e-7


def find_mu_position(mu_values, target_mu, tol=MU_MATCH_TOL):
    """在数据中寻找与 target_mu 精确对应的 μ 行。"""
    if len(mu_values) == 0:
        return None

    diff = np.abs(mu_values - float(target_mu))
    pos = int(np.argmin(diff))

    if diff[pos] <= tol:
        return pos
    return None


def select_curve_rows(df, group, branch, metric_key):
    """
    最终采样规则。

    只修改第一个 Y>0 的 μ 之前的点；该点及其之后保持原代码不变。

    举例：
        第一个 Y>0 的点为 μ=1.005

    那么 μ<1.005 的部分：
        0.94, 0.95, 0.96, ...   -> 原有0.01粗网格继续保留
        1.002, 1.003, 1.004     -> 额外保留这3个0.001细点
        其他0.001细点           -> 删除

    μ>=1.005 的部分：
        完全按照原代码的 select_curve_rows_original() 结果绘制，
        不做任何新的删点。
    """
    if df is None or df.empty:
        return df

    work = df.sort_values("mu").reset_index(drop=True).copy()
    mean_col = METRICS[metric_key]["mean_col"]

    y_full = pd.to_numeric(
        work[mean_col], errors="coerce"
    ).fillna(0.0).to_numpy(float)

    mu_full = pd.to_numeric(
        work["mu"], errors="coerce"
    ).to_numpy(float)

    # 当前Y指标的第一个非零点
    positive_positions = np.flatnonzero(
        np.isfinite(y_full) & (y_full > FIRST_NONZERO_EPS)
    )

    # 如果整条线都没有非零Y，则保持原代码的绘制方式
    if len(positive_positions) == 0:
        return select_curve_rows_original(
            work, group, branch, metric_key
        )

    first_pos = int(positive_positions[0])
    first_mu = float(mu_full[first_pos])

    # --------------------------------------------------------
    # A. μ >= 第一个Y非零点：
    #    完全使用原代码结果，不作任何修改。
    # --------------------------------------------------------
    original_selected = select_curve_rows_original(
        work, group, branch, metric_key
    ).copy()

    after_part = original_selected[
        original_selected["mu"] >= first_mu - MU_MATCH_TOL
    ].copy()

    # --------------------------------------------------------
    # B. μ < 第一个Y非零点：
    #    只保留0.01粗网格 + 紧邻前面的3个0.001细点。
    # --------------------------------------------------------
    before = work[
        work["mu"] < first_mu - MU_MATCH_TOL
    ].copy()

    coarse_before = before[
        before["mu"].apply(is_on_coarse_mu_grid)
    ].copy()

    # 只精确保留：
    # first_mu-0.003, first_mu-0.002, first_mu-0.001
    fine_indices = []

    for k in range(PRE_FIRST_Y_FINE_COUNT, 0, -1):
        target_mu = round(first_mu - k * MU_FINE_STEP, 6)
        pos = find_mu_position(mu_full, target_mu)

        if pos is not None and mu_full[pos] < first_mu - MU_MATCH_TOL:
            fine_indices.append(pos)

    if fine_indices:
        fine_before = work.iloc[fine_indices].copy()
    else:
        fine_before = work.iloc[0:0].copy()

    # 合并前段粗网格 + 3个细点 + 原代码后段
    selected = pd.concat(
        [coarse_before, fine_before, after_part],
        ignore_index=True
    )

    # 防止某个细点刚好也是0.01点造成重复
    selected = (
        selected
        .drop_duplicates(subset=["mu"], keep="first")
        .sort_values("mu")
        .reset_index(drop=True)
    )

    print(
        f"[Pre-first-Y sampling] "
        f"{GROUP_LABELS[group]} / {branch} / {metric_key}: "
        f"first Y>0 at mu={first_mu:g}; "
        f"before it keep 0.01-grid + "
        f"{[float(work.iloc[i]['mu']) for i in fine_indices]}; "
        f"mu >= {first_mu:g} unchanged from original rule."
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
        plot_df = select_curve_rows(df, group, branch, metric_key)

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
            plot_df = select_curve_rows(df, group, branch, metric_key)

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
    # 再次确保输出目录存在
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("="*64)
    print("Lattice ξ=4 cluster figures: bold lines/markers for 2x4 panel")
    print("Data:", DATA_ROOT)
    print("Output:", OUTDIR)
    print("="*64)

    data = load_all()

    xmin, xmax = all_mu_range(data)
    x_ticks = ask_three_ticks("X轴 μ", xmin, xmax, suggest_three_ticks(xmin, xmax))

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

    plot_single(data, "outbreak", "largest_cluster", x_ticks,
                yticks["Fig1 outbreak 最大团簇规模"],
                "fig1_outbreak_largest_cluster_size_PRE3_BOLD")
    plot_single(data, "outbreak", "cluster_count", x_ticks,
                yticks["Fig2 outbreak 团簇数量"],
                "fig2_outbreak_cluster_count_PRE3_BOLD")
    plot_single(data, "extinction", "largest_cluster", x_ticks,
                yticks["Fig3 extinction 最大团簇规模"],
                "fig3_extinction_largest_cluster_size_PRE3_BOLD")
    plot_single(data, "extinction", "cluster_count", x_ticks,
                yticks["Fig4 extinction 团簇数量"],
                "fig4_extinction_cluster_count_PRE3_BOLD")
    plot_both(data, "largest_cluster", x_ticks,
              yticks["Fig5 outbreak+extinction 最大团簇规模"],
              "fig5_outbreak_extinction_largest_cluster_size_PRE3_BOLD")
    plot_both(data, "cluster_count", x_ticks,
              yticks["Fig6 outbreak+extinction 团簇数量"],
              "fig6_outbreak_extinction_cluster_count_PRE3_BOLD")

    print("\\nDone.")
    print("Figures saved in:", OUTDIR)

if __name__ == "__main__":
    main()
