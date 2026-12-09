
# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'single_disease/simulation/normal'
_bundle_os.chdir(_SIMULATION_DIR)

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator


# ============================================================
# 1. 路径与固定参数
# ============================================================

ROOT_DIR = Path("sis_lattice_R_output")

# sigma=0 作为统一基准
BASELINE_DIR = ROOT_DIR / "scan_mu_truncnorm_sigma_0"

# 二选一对比对象
TARGET_OPTIONS = {
    "1": {
        "name": "sigma_0p333",
        "label": r"$\sigma=0.333$",
        "folder": ROOT_DIR / "scan_mu_truncnorm_sigma_0p333",
        "out_dir": ROOT_DIR / "R_stats_4figures_with_sigma_0p333_outside_legend",
    },
    "2": {
        "name": "uniform",
        "label": "uniform",
        "folder": ROOT_DIR / "uniform",
        "out_dir": ROOT_DIR / "R_stats_4figures_with_uniform_outside_legend",
    },
}

# 参考线
CRITICAL_MU = 1.42
CROSS_MU = 1.46

# 颜色：按照“蓝 → 蓝青 → 蓝紫 → 深紫”的顺序排列
# 注意：这里的 LOW10/LOW/MID/HIGH/HIGH10 是 Ri 分组颜色；COLOR_CANCEL 只用于图4统计量。
COLOR_SIGMA0 = "#000000"   # σ=0 baseline：黑色
COLOR_LOW10 = "#08306B"    # Lowest 2% Ri：深蓝
COLOR_LOW = "#2171B5"      # Low Ri：蓝色
COLOR_MID = "#41B6C4"      # Mid Ri：蓝青色
COLOR_HIGH = "#756BB1"     # High Ri：蓝紫色
COLOR_HIGH10 = "#54278F"   # Highest 2% Ri：深紫色
COLOR_CANCEL = "#00AEEF"   # 图4 Required a：独立冷蓝色

# 极端 Ri 分组比例
# 2% / 5% / 10% 都可以在这里改
EXTREME_PERCENT = 2.0


# ============================================================
# 2. 图二前期指数拟合设置
# ============================================================

EXP_FIT_ENABLE = True
EXP_FIT_MU_MIN = 1.420
EXP_FIT_MU_MAX = 1.455
EXP_FIT_DRAW_MU_MAX = 1.475

# 图二指数拟合线向后延长到的目标高度。
# 设置为 0.095，表示拟合虚线大致延长到 y=0.09–0.10，略低于 0.10。
EXP_FIT_TARGET_Y = 0.095

# 拟合线最多画到的 mu，防止外推过长。
EXP_FIT_DRAW_MU_HARD_MAX = 1.50

EXP_FIT_MIN_Y = 1e-8
EXP_FIT_MIN_POINTS = 4

# 图二 y 轴默认范围；后续你也可以通过自定义 y 刻度控制显示
DELTA_PLOT_YLIM = (-0.11, 0.10)

# 图例放在图内；如果遮挡曲线，可改为 "upper left" / "upper right" / "lower left" / "lower right"
LEGEND_LOC = "best"
LEGEND_FONT_SIZE = 8

# x/y 轴上下左右留白比例。0.04 表示按当前坐标范围向两端各扩展 4%。
AXIS_PADDING_RATIO = 0.05


# ============================================================
# 2.1 保存图片工具函数：PNG + PDF
# ============================================================

def save_current_figure(fig_path: Path, fig=None, dpi: int = 300):
    """
    同一张图同时保存为 PNG 和 PDF。
    PNG 适合预览；PDF 适合论文排版和矢量输出。
    """
    fig_path = Path(fig_path)
    png_path = fig_path.with_suffix(".png")
    pdf_path = fig_path.with_suffix(".pdf")

    if fig is None:
        fig = plt.gcf()

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    return png_path, pdf_path


# ============================================================
# 2.2 刻度交互与统一美化
# ============================================================

def parse_tick_values(text: str):
    """
    解析用户输入的刻度值。
    支持：
        1.4,1.425,1.45
        1.4 1.425 1.45
        1.4，1.425，1.45
    直接回车返回 None，表示使用自动刻度。
    """
    text = text.strip()
    if text == "":
        return None

    text = text.replace("，", ",").replace(";", ",").replace("；", ",")
    parts = []
    for block in text.split(","):
        parts.extend(block.split())

    values = []
    for p in parts:
        if p.strip():
            values.append(float(p.strip()))

    if len(values) == 0:
        return None

    return values


def ask_tick_config(fig_name: str):
    """
    每个图分别询问 x/y 大刻度。
    小刻度自动放在相邻两个大刻度的中间，不显示数值。
    """
    print("\n" + "=" * 80)
    print(f"请设置图的刻度：{fig_name}")
    print("输入示例：1.400,1.425,1.450,1.475,1.500")
    print("直接回车 = 使用 matplotlib 自动刻度")
    print("=" * 80)

    x_ticks = parse_tick_values(input("请输入 x 轴大刻度值："))
    y_ticks = parse_tick_values(input("请输入 y 轴大刻度值："))

    return x_ticks, y_ticks


def midpoint_minor_ticks(major_ticks):
    """在每两个相邻大刻度之间放 1 个小刻度。"""
    if major_ticks is None or len(major_ticks) < 2:
        return None
    major_ticks = np.asarray(major_ticks, dtype=float)
    return ((major_ticks[:-1] + major_ticks[1:]) / 2.0).tolist()


def apply_axis_style(ax, x_major_ticks=None, y_major_ticks=None):
    """
    统一设置：
    1. 大刻度显示数值；
    2. 每两个大刻度之间 1 个小刻度，小刻度不显示数值；
    3. 刻度线朝图内侧；
    4. 只保留下边 x 轴和左边 y 轴刻度；
    5. 去除上边和右边刻度；
    6. 关闭背景网格线，只保留参考线。
    """
    if x_major_ticks is not None:
        ax.set_xticks(x_major_ticks)
        x_minor = midpoint_minor_ticks(x_major_ticks)
        if x_minor is not None:
            ax.set_xticks(x_minor, minor=True)
    else:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    if y_major_ticks is not None:
        ax.set_yticks(y_major_ticks)
        y_minor = midpoint_minor_ticks(y_major_ticks)
        if y_minor is not None:
            ax.set_yticks(y_minor, minor=True)
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    # 只保留下边和左边刻度；刻度线朝图内侧
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6,
        width=1.0,
        top=False,
        right=False,
        bottom=True,
        left=True,
        labeltop=False,
        labelright=False,
        labelbottom=True,
        labelleft=True,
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
        labeltop=False,
        labelright=False,
    )

    # 小刻度不显示数值
    ax.tick_params(axis="both", which="minor", labelbottom=False, labelleft=False)

    # 去除背景网格线，只保留 axvline/axhline 画出的参考线
    ax.grid(False)


def add_xy_axis_padding(ax, x_major_ticks=None, y_major_ticks=None, pad_ratio: float = AXIS_PADDING_RATIO):
    """
    给 x/y 轴都增加空余。

    - 如果用户手动输入了大刻度，就按大刻度范围向两端扩展；
    - 如果没有手动输入，就按当前坐标范围向两端扩展；
    - 这样可以避免曲线或刻度贴到图框边缘。
    """
    def _expand_limits(get_lim, set_lim, major_ticks):
        if major_ticks is not None and len(major_ticks) >= 2:
            v_min = float(min(major_ticks))
            v_max = float(max(major_ticks))
        else:
            v_min, v_max = get_lim()
            v_min = float(v_min)
            v_max = float(v_max)

        v_range = v_max - v_min
        if not np.isfinite(v_range) or v_range <= 0:
            v_range = max(abs(v_max), abs(v_min), 1.0)

        pad = v_range * pad_ratio
        set_lim(v_min - pad, v_max + pad)

    _expand_limits(ax.get_xlim, ax.set_xlim, x_major_ticks)
    _expand_limits(ax.get_ylim, ax.set_ylim, y_major_ticks)

def legend_outside(ax, ncol=1):
    """图例统一放到图外侧右边。保留备用。"""
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        fontsize=10,
        ncol=ncol,
    )


def legend_inside(ax, ncol=1):
    """图例放入图中。默认 loc='best'，会自动选择遮挡较少的位置。"""
    ax.legend(
        loc=LEGEND_LOC,
        frameon=True,
        framealpha=0.88,
        fontsize=LEGEND_FONT_SIZE,
        ncol=ncol,
    )


def add_reference_lines(ax):
    if CRITICAL_MU is not None:
        ax.axvline(
            CRITICAL_MU,
            color="0.4",
            linestyle=":",
            linewidth=1.2,
            label=f"critical mu={CRITICAL_MU:g}",
        )

    if CROSS_MU is not None:
        ax.axvline(
            CROSS_MU,
            color="0.6",
            linestyle=":",
            linewidth=1.2,
            label=f"cross mu={CROSS_MU:g}",
        )


# ============================================================
# 3. 工具函数：mu 解析与文件扫描
# ============================================================

def mu_key(mu: float) -> float:
    """统一 mu 的浮点精度，避免 1.4500000001 这类问题。"""
    return round(float(mu), 6)


def parse_mu_from_filename(path: Path):
    """
    支持：
    R_stats_mu_1p490.csv
    R_stats_mu_1.490.csv
    R_stats_mu-1p490.csv
    """
    name = path.stem
    m = re.search(r"mu[_-]?([0-9]+(?:[p\.][0-9]+)?)", name)
    if not m:
        return None
    return float(m.group(1).replace("p", "."))


def collect_stats_files(folder: Path):
    """递归扫描某个目录下的 R_stats_mu_*.csv。"""
    if not folder.exists():
        raise FileNotFoundError(f"目录不存在：{folder}")

    stats_files = sorted(folder.rglob("R_stats_mu_*.csv"))
    files_by_mu = {}

    for p in stats_files:
        mu = parse_mu_from_filename(p)
        if mu is None:
            continue
        files_by_mu[mu_key(mu)] = p

    return files_by_mu


def load_R_stats(path: Path):
    """读取单个 R_stats 文件，要求至少包含 R 和 R_density 两列。"""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    required = {"R", "R_density"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少必要列：{missing}")

    df = df.dropna(subset=["R", "R_density"]).copy()
    df = df.sort_values("R").reset_index(drop=True)

    if df.empty:
        raise ValueError(f"{path} 没有有效的 R / R_density 数据")

    return df


# ============================================================
# 4. 统计函数
# ============================================================

def summarize_sigma0(df: pd.DataFrame):
    """
    sigma=0 作为基准线。
    sigma=0 下可能只有一个 R，也可能有多行，这里统一取 R_density 平均值。
    """
    return {
        "n_sigma0": len(df),
        "R_sigma0": df["R"].mean(),
        "rho_sigma0": df["R_density"].mean(),
        "rho_std_sigma0": df["R_density"].std(ddof=1) if len(df) > 1 else 0.0,
    }


def summarize_extreme_percent(df: pd.DataFrame, percent: float = EXTREME_PERCENT):
    """
    计算最低 percent% Ri 和最高 percent% Ri 的平均感染密度。
    """
    df = df.sort_values("R").reset_index(drop=True)
    n = len(df)
    m = max(1, int(np.ceil(n * percent / 100.0)))

    low_tail = df.iloc[:m]
    high_tail = df.iloc[-m:]

    return {
        "extreme_percent": percent,
        "n_low_extreme": len(low_tail),
        "n_high_extreme": len(high_tail),
        "R_low_extreme": low_tail["R"].mean(),
        "R_high_extreme": high_tail["R"].mean(),
        "rho_low_extreme": low_tail["R_density"].mean(),
        "rho_high_extreme": high_tail["R_density"].mean(),
        "rho_std_low_extreme": low_tail["R_density"].std(ddof=1) if len(low_tail) > 1 else 0.0,
        "rho_std_high_extreme": high_tail["R_density"].std(ddof=1) if len(high_tail) > 1 else 0.0,
        "sum_rho_low_extreme": low_tail["R_density"].sum(),
        "sum_rho_high_extreme": high_tail["R_density"].sum(),
        "R_low10": low_tail["R"].mean(),
        "R_high10": high_tail["R"].mean(),
        "rho_low10": low_tail["R_density"].mean(),
        "rho_high10": high_tail["R_density"].mean(),
    }


def delta_cancellation_low_percent_for_high10(
    df: pd.DataFrame,
    rho_sigma0: float,
    percent: float = EXTREME_PERCENT,
):
    """
    比例图统计量：
    固定 Highest percent% Ri 的正 Δρ，
    从 Lowest Ri 开始累加负 Δρ，
    计算需要 lowest a% Ri 才能抵消。

    如果所有低 Ri 负偏离加起来也抵消不了最高 percent% 的正偏离，
    返回 NaN，而不是 100%。
    """
    df = df.sort_values("R").reset_index(drop=True)
    n = len(df)

    if n == 0:
        return {
            "cancel_low_percent_for_high10_delta": np.nan,
            "high10_positive_delta_sum": np.nan,
            "low_negative_delta_needed": np.nan,
            "low_negative_delta_available": np.nan,
        }

    m = max(1, int(np.ceil(n * percent / 100.0)))

    delta = df["R_density"].to_numpy(dtype=float) - float(rho_sigma0)

    high_delta = delta[-m:]
    high_positive_sum = float(np.nansum(np.maximum(high_delta, 0.0)))

    if not np.isfinite(high_positive_sum) or high_positive_sum <= 0:
        return {
            "cancel_low_percent_for_high10_delta": np.nan,
            "high10_positive_delta_sum": high_positive_sum,
            "low_negative_delta_needed": 0.0,
            "low_negative_delta_available": 0.0,
        }

    negative_abs_from_low = np.maximum(-delta, 0.0)
    cum_negative_abs = np.nancumsum(negative_abs_from_low)
    total_negative_available = float(cum_negative_abs[-1])

    if total_negative_available <= 0:
        cancel_percent = np.nan
    elif total_negative_available < high_positive_sum:
        cancel_percent = np.nan
    else:
        idx = int(np.searchsorted(cum_negative_abs, high_positive_sum, side="left"))

        prev_sum = 0.0 if idx == 0 else float(cum_negative_abs[idx - 1])
        curr_sum = float(cum_negative_abs[idx])

        if curr_sum > prev_sum:
            frac = (high_positive_sum - prev_sum) / (curr_sum - prev_sum)
            count_equiv = idx + frac
        else:
            count_equiv = idx + 1

        cancel_percent = 100.0 * count_equiv / n

    return {
        "cancel_low_percent_for_high10_delta": cancel_percent,
        "high10_positive_delta_sum": high_positive_sum,
        "low_negative_delta_needed": high_positive_sum,
        "low_negative_delta_available": total_negative_available,
    }


def summarize_low_mid_high(df: pd.DataFrame, rho_sigma0: float):
    """
    按 R 从小到大分成 Low / Mid / High 三组，
    并额外计算最低 / 最高 EXTREME_PERCENT% Ri。
    """
    df = df.sort_values("R").reset_index(drop=True)
    n = len(df)

    if n < 3:
        raise ValueError("有效 R 数量少于 3，不能分成 Low / Mid / High 三组")

    index_groups = np.array_split(np.arange(n), 3)
    labels = ["low", "mid", "high"]

    result = {
        "n_R_values": n,
        "R_mean_all": df["R"].mean(),
        "rho_all_mean": df["R_density"].mean(),
    }

    for label, idx in zip(labels, index_groups):
        sub = df.iloc[idx]
        result[f"n_{label}"] = len(sub)
        result[f"R_{label}"] = sub["R"].mean()
        result[f"rho_{label}"] = sub["R_density"].mean()
        result[f"rho_std_{label}"] = sub["R_density"].std(ddof=1) if len(sub) > 1 else 0.0

    result.update(summarize_extreme_percent(df, EXTREME_PERCENT))
    result.update(delta_cancellation_low_percent_for_high10(df, rho_sigma0, EXTREME_PERCENT))

    R_low = result["R_low"]
    R_mid = result["R_mid"]
    R_high = result["R_high"]

    rho_low = result["rho_low"]
    rho_mid = result["rho_mid"]
    rho_high = result["rho_high"]

    result["k_low_to_mid"] = (
        (rho_mid - rho_low) / (R_mid - R_low) if R_mid != R_low else np.nan
    )
    result["k_mid_to_high"] = (
        (rho_high - rho_mid) / (R_high - R_mid) if R_high != R_mid else np.nan
    )
    result["slope_gap"] = result["k_low_to_mid"] - result["k_mid_to_high"]
    result["concave_flag"] = bool(
        np.isfinite(result["k_low_to_mid"])
        and np.isfinite(result["k_mid_to_high"])
        and result["k_low_to_mid"] > result["k_mid_to_high"]
    )

    return result


# ============================================================
# 5. 交互输入
# ============================================================

def ask_target_option():
    print("\n请选择对比对象：")
    print("  1 = sigma=0.333")
    print("  2 = uniform")

    while True:
        choice = input("请输入 1 或 2：").strip()
        if choice in TARGET_OPTIONS:
            return TARGET_OPTIONS[choice]
        print("输入无效，请重新输入 1 或 2。")


def ask_float(prompt: str, default: float):
    text = input(f"{prompt}（直接回车默认 {default:g}）：").strip()
    if text == "":
        return default
    return float(text)


def ask_step():
    text = input("请输入 mu 步长，例如 0.01；直接回车=处理范围内全部已有 stats 文件：").strip()
    if text == "":
        return None

    step = float(text)
    if step <= 0:
        return None
    return step


def select_mu_keys(common_keys, start_mu, end_mu, step=None):
    """
    在共同存在的 mu 文件中选择要处理的 mu。
    """
    if start_mu > end_mu:
        start_mu, end_mu = end_mu, start_mu

    common_keys = sorted(mu_key(x) for x in common_keys)
    in_range = [k for k in common_keys if start_mu - 1e-9 <= k <= end_mu + 1e-9]

    if step is None:
        return in_range

    selected = []
    missing = []
    current = start_mu
    tol = max(1e-6, step * 1e-3)

    while current <= end_mu + step * 0.5:
        target = mu_key(current)
        nearest = min(common_keys, key=lambda x: abs(x - target))

        if abs(nearest - target) <= tol and start_mu - 1e-9 <= nearest <= end_mu + 1e-9:
            if nearest not in selected:
                selected.append(nearest)
        else:
            missing.append(target)

        current += step

    if missing:
        print("\n以下目标 mu 没有找到对应 stats 文件，已跳过：")
        print(", ".join(f"{x:.6g}" for x in missing[:30]))
        if len(missing) > 30:
            print(f"... 还有 {len(missing) - 30} 个未显示")

    return sorted(selected)


# ============================================================
# 6. 构建汇总表
# ============================================================

def build_summary(target_info):
    baseline_files = collect_stats_files(BASELINE_DIR)
    target_files = collect_stats_files(target_info["folder"])

    if not baseline_files:
        raise FileNotFoundError(f"基准目录中没有找到 R_stats_mu_*.csv：{BASELINE_DIR}")
    if not target_files:
        raise FileNotFoundError(f"对比目录中没有找到 R_stats_mu_*.csv：{target_info['folder']}")

    common_keys = sorted(set(baseline_files.keys()) & set(target_files.keys()))
    if not common_keys:
        raise FileNotFoundError(
            "sigma=0 基准目录与对比目录没有共同的 mu 文件，无法对比。\n"
            f"基准目录：{BASELINE_DIR}\n"
            f"对比目录：{target_info['folder']}"
        )

    print("\n共同可处理的 mu 信息：")
    print(f"  共同 mu 数量：{len(common_keys)}")
    print(f"  最小 mu：{min(common_keys):.6g}")
    print(f"  最大 mu：{max(common_keys):.6g}")

    start_mu = ask_float("请输入起始 mu", min(common_keys))
    end_mu = ask_float("请输入结束 mu", max(common_keys))
    step = ask_step()

    selected_keys = select_mu_keys(common_keys, start_mu, end_mu, step)
    if not selected_keys:
        raise ValueError("选择范围内没有可处理的共同 mu 文件。")

    print(f"\n实际将处理 {len(selected_keys)} 个 mu 文件。")
    print(f"第一个 mu = {selected_keys[0]:.6g}，最后一个 mu = {selected_keys[-1]:.6g}")

    rows = []
    bad = []

    for k in selected_keys:
        base_path = baseline_files[k]
        target_path = target_files[k]

        print(f"读取 mu={k:.6g}")
        print(f"  sigma=0: {base_path}")
        print(f"  target : {target_path}")

        try:
            base_df = load_R_stats(base_path)
            target_df = load_R_stats(target_path)

            sigma0_summary = summarize_sigma0(base_df)

            row = {
                "mu": k,
                "compare_target": target_info["name"],
                "sigma0_file": str(base_path),
                "target_file": str(target_path),
            }

            row.update(sigma0_summary)
            row.update(summarize_low_mid_high(target_df, sigma0_summary["rho_sigma0"]))
            rows.append(row)

        except Exception as e:
            bad.append((k, str(e)))
            print(f"  跳过 mu={k:.6g}，原因：{e}")

    if not rows:
        raise ValueError("所有文件都处理失败，没有生成汇总结果。")

    summary = pd.DataFrame(rows).sort_values("mu").reset_index(drop=True)

    if bad:
        print("\n以下 mu 处理失败：")
        for k, msg in bad:
            print(f"  mu={k:.6g}: {msg}")

    return summary, start_mu, end_mu, step


# ============================================================
# 7. 归一化响应与指数拟合
# ============================================================

def safe_delta_rho_over_delta_R(summary: pd.DataFrame, rho_col: str, R_col: str, eps: float = 1e-12):
    """
    计算相对于 sigma=0 基准的响应强度：
        (rho_group - rho_sigma0) / (R_group - R_sigma0)
    """
    numerator = summary[rho_col] - summary["rho_sigma0"]
    denominator = summary[R_col] - summary["R_sigma0"]

    out = numerator / denominator
    out = out.mask(denominator.abs() < eps, np.nan)
    return out


def add_delta_rho_over_delta_R_columns(summary: pd.DataFrame):
    """
    给汇总表新增 Ri 曲线相对于 sigma=0 的 Δρ/ΔRi 响应列。
    """
    summary = summary.copy()

    summary["drho_dR_low_vs_sigma0"] = safe_delta_rho_over_delta_R(summary, "rho_low", "R_low")
    summary["drho_dR_high_vs_sigma0"] = safe_delta_rho_over_delta_R(summary, "rho_high", "R_high")
    summary["drho_dR_low_extreme_vs_sigma0"] = safe_delta_rho_over_delta_R(summary, "rho_low_extreme", "R_low_extreme")
    summary["drho_dR_high_extreme_vs_sigma0"] = safe_delta_rho_over_delta_R(summary, "rho_high_extreme", "R_high_extreme")

    return summary


def add_early_exponential_fit(ax, summary: pd.DataFrame, y_col: str, color: str, label: str):
    """
    对图二中的前期正增长段做指数拟合。
    """
    fit_df = summary[
        (summary["mu"] >= EXP_FIT_MU_MIN - 1e-12)
        & (summary["mu"] <= EXP_FIT_MU_MAX + 1e-12)
        & np.isfinite(summary[y_col])
        & (summary[y_col] > EXP_FIT_MIN_Y)
    ].copy()

    if len(fit_df) < EXP_FIT_MIN_POINTS:
        print(f"  指数拟合跳过：{label}，有效点数不足 {EXP_FIT_MIN_POINTS}")
        return None

    x = fit_df["mu"].to_numpy(dtype=float)
    y = fit_df[y_col].to_numpy(dtype=float)

    mu0 = float(x.min())
    x_shift = x - mu0

    log_y = np.log(y)
    B, log_A = np.polyfit(x_shift, log_y, 1)
    A = float(np.exp(log_A))

    # 原来只画到固定的 EXP_FIT_DRAW_MU_MAX。
    # 现在改为：根据指数拟合公式自动计算使 y 接近 EXP_FIT_TARGET_Y 的 mu，
    # 让虚线大致延长到 y=0.09–0.10 附近；同时设置硬上限，避免外推过长。
    x_draw_max = max(float(x.max()), EXP_FIT_DRAW_MU_MAX)

    if B > 0 and A > 0 and EXP_FIT_TARGET_Y > A:
        x_target = mu0 + np.log(EXP_FIT_TARGET_Y / A) / B
        if np.isfinite(x_target):
            x_draw_max = max(x_draw_max, float(x_target))

    x_draw_max = min(x_draw_max, EXP_FIT_DRAW_MU_HARD_MAX)

    x_line = np.linspace(float(x.min()), x_draw_max, 240)
    y_line = A * np.exp(B * (x_line - mu0))

    # 避免拟合线超过 0.10 太多，只保留到目标高度附近。
    valid = y_line <= EXP_FIT_TARGET_Y * 1.02
    if np.any(valid):
        x_line = x_line[valid]
        y_line = y_line[valid]

    ax.plot(
        x_line,
        y_line,
        linestyle="--",
        linewidth=2.2,
        color=color,
        alpha=1.0,
        zorder=10,
        label=f"{label} early exponential fit",
    )

    print(f"  指数拟合完成：{label}")
    print(f"    fit data range: {x.min():.6g} <= mu <= {x.max():.6g}")
    print(f"    draw range: {x.min():.6g} <= mu <= {x_draw_max:.6g}")
    print(f"    y = {A:.6g} * exp[{B:.6g} * (mu - {mu0:.6g})]")

    return A, B, mu0


# ============================================================
# 8. 只输出这四个绘图函数
# ============================================================

def plot_four_lines(summary: pd.DataFrame, target_info, out_dir: Path):
    fig_name = "图1：sigma=0 baseline vs Low/Mid/High and extreme Ri"
    x_ticks, y_ticks = ask_tick_config(fig_name)

    fig, ax = plt.subplots(figsize=(9.2, 5.7))

    ax.plot(summary["mu"], summary["rho_sigma0"], marker="o", linewidth=2.4, linestyle="-", color=COLOR_SIGMA0, label=r"$\sigma=0$ baseline")
    ax.plot(summary["mu"], summary["rho_low_extreme"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_LOW10, label=f"Lowest {EXTREME_PERCENT:g}% Ri")
    ax.plot(summary["mu"], summary["rho_low"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_LOW, label="Low Ri")
    ax.plot(summary["mu"], summary["rho_mid"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_MID, label="Mid Ri")
    ax.plot(summary["mu"], summary["rho_high"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_HIGH, label="High Ri")
    ax.plot(summary["mu"], summary["rho_high_extreme"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_HIGH10, label=f"Highest {EXTREME_PERCENT:g}% Ri")

    add_reference_lines(ax)
    apply_axis_style(ax, x_ticks, y_ticks)

    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"Infection density $\rho$")
    ax.set_title(r"$\sigma=0$ baseline vs " + target_info["label"] + f" Low/Mid/High and {EXTREME_PERCENT:g}% Ri")
    add_xy_axis_padding(ax, x_ticks, y_ticks)
    ax.grid(False)
    legend_inside(ax)

    fig_path = out_dir / f"rho_sigma0_vs_{target_info['name']}_low_mid_high_with_{EXTREME_PERCENT:g}percent.png"
    png_path, pdf_path = save_current_figure(fig_path, fig=fig, dpi=300)
    plt.close(fig)
    print(f"主对比图 PNG 已保存：{png_path}")
    print(f"主对比图 PDF 已保存：{pdf_path}")


def plot_delta_to_sigma0(summary: pd.DataFrame, target_info, out_dir: Path):
    fig_name = "图2：Density difference relative to sigma=0 baseline"
    x_ticks, y_ticks = ask_tick_config(fig_name)

    summary = summary.copy()
    summary["delta_low"] = summary["rho_low"] - summary["rho_sigma0"]
    summary["delta_mid"] = summary["rho_mid"] - summary["rho_sigma0"]
    summary["delta_high"] = summary["rho_high"] - summary["rho_sigma0"]
    summary["delta_low_extreme"] = summary["rho_low_extreme"] - summary["rho_sigma0"]
    summary["delta_high_extreme"] = summary["rho_high_extreme"] - summary["rho_sigma0"]

    fig, ax = plt.subplots(figsize=(9.2, 5.7))

    if EXP_FIT_ENABLE:
        ax.axvspan(EXP_FIT_MU_MIN, EXP_FIT_MU_MAX, color="0.7", alpha=0.18, label="exponential fit range", zorder=0)

    ax.axhline(0, color=COLOR_SIGMA0, linestyle="--", linewidth=1.4, label=r"$\sigma=0$ baseline")

    ax.plot(summary["mu"], summary["delta_low_extreme"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_LOW10, label=f"Lowest {EXTREME_PERCENT:g}% Ri - baseline")
    ax.plot(summary["mu"], summary["delta_low"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_LOW, label="Low Ri - baseline")
    ax.plot(summary["mu"], summary["delta_mid"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_MID, label="Mid Ri - baseline")
    ax.plot(summary["mu"], summary["delta_high"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_HIGH, label="High Ri - baseline")
    ax.plot(summary["mu"], summary["delta_high_extreme"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_HIGH10, label=f"Highest {EXTREME_PERCENT:g}% Ri - baseline")

    if EXP_FIT_ENABLE:
        add_early_exponential_fit(ax, summary=summary, y_col="delta_high", color=COLOR_HIGH, label="High Ri")
        add_early_exponential_fit(ax, summary=summary, y_col="delta_high_extreme", color=COLOR_HIGH10, label=f"Highest {EXTREME_PERCENT:g}% Ri")

    add_reference_lines(ax)
    apply_axis_style(ax, x_ticks, y_ticks)

    # 如果用户指定 y 轴大刻度，就不再强制使用默认 ylim；否则使用默认范围
    if y_ticks is None:
        ax.set_ylim(*DELTA_PLOT_YLIM)

    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$\Delta \rho$ relative to $\sigma=0$")
    ax.set_title("Density difference relative to sigma=0 baseline with early exponential fits")
    add_xy_axis_padding(ax, x_ticks, y_ticks)
    ax.grid(False)
    legend_inside(ax)

    fig_path = out_dir / f"delta_rho_to_sigma0_{target_info['name']}_with_{EXTREME_PERCENT:g}percent_and_early_exp_fit.png"
    png_path, pdf_path = save_current_figure(fig_path, fig=fig, dpi=300)
    plt.close(fig)
    print(f"相对 sigma=0 差值图 PNG 已保存：{png_path}")
    print(f"相对 sigma=0 差值图 PDF 已保存：{pdf_path}")


def plot_delta_rho_over_delta_R(summary: pd.DataFrame, target_info, out_dir: Path):
    fig_name = "图3：Normalized density response relative to sigma=0 baseline"
    x_ticks, y_ticks = ask_tick_config(fig_name)

    summary = add_delta_rho_over_delta_R_columns(summary)

    fig, ax = plt.subplots(figsize=(9.2, 5.7))

    ax.axhline(0, color=COLOR_SIGMA0, linestyle="--", linewidth=1.2, label="zero line")

    ax.plot(summary["mu"], summary["drho_dR_low_extreme_vs_sigma0"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_LOW10, label=rf"Lowest {EXTREME_PERCENT:g}% Ri: $\Delta \rho / \Delta R_i$")
    ax.plot(summary["mu"], summary["drho_dR_low_vs_sigma0"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_LOW, label=r"Low Ri: $\Delta \rho / \Delta R_i$")
    ax.plot(summary["mu"], summary["drho_dR_high_vs_sigma0"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_HIGH, label=r"High Ri: $\Delta \rho / \Delta R_i$")
    ax.plot(summary["mu"], summary["drho_dR_high_extreme_vs_sigma0"], marker="o", linewidth=2.0, linestyle="-", color=COLOR_HIGH10, label=rf"Highest {EXTREME_PERCENT:g}% Ri: $\Delta \rho / \Delta R_i$")

    add_reference_lines(ax)
    apply_axis_style(ax, x_ticks, y_ticks)

    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"Normalized response $\Delta \rho / \Delta R_i$")
    ax.set_title(r"Normalized density response relative to $\sigma=0$ baseline")
    add_xy_axis_padding(ax, x_ticks, y_ticks)
    ax.grid(False)
    legend_inside(ax)

    fig_path = out_dir / f"normalized_response_delta_rho_over_delta_Ri_vs_sigma0_{target_info['name']}_without_mid.png"
    png_path, pdf_path = save_current_figure(fig_path, fig=fig, dpi=300)
    plt.close(fig)
    print(f"归一化响应图 PNG 已保存：{png_path}")
    print(f"归一化响应图 PDF 已保存：{pdf_path}")


def plot_delta_cancellation_ratio(summary: pd.DataFrame, target_info, out_dir: Path):
    fig_name = "图4：Low-Ri negative Δρ needed to cancel highest positive Δρ"
    x_ticks, y_ticks = ask_tick_config(fig_name)

    fig, ax = plt.subplots(figsize=(9.2, 5.7))

    ax.plot(
        summary["mu"],
        summary["cancel_low_percent_for_high10_delta"],
        marker="o",
        linewidth=2.2,
        linestyle="-",
        color=COLOR_CANCEL,
        label=f"Lowest a% negative Δρ cancels Highest {EXTREME_PERCENT:g}% positive Δρ",
    )

    ax.axhline(
        EXTREME_PERCENT,
        color=COLOR_SIGMA0,
        linestyle="--",
        linewidth=1.2,
        label=f"{EXTREME_PERCENT:g}% reference",
    )

    add_reference_lines(ax)
    apply_axis_style(ax, x_ticks, y_ticks)

    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"Required low-Ri proportion $a$ (%)")
    ax.set_title(f"Low-Ri negative $\\Delta\\rho$ needed to cancel highest {EXTREME_PERCENT:g}% positive $\\Delta\\rho$")
    add_xy_axis_padding(ax, x_ticks, y_ticks)
    ax.grid(False)
    legend_inside(ax)

    fig_path = out_dir / f"delta_cancellation_low_percent_for_high{EXTREME_PERCENT:g}_{target_info['name']}.png"
    png_path, pdf_path = save_current_figure(fig_path, fig=fig, dpi=300)
    plt.close(fig)
    print(f"基于 Δρ 正负抵消的比例图 PNG 已保存：{png_path}")
    print(f"基于 Δρ 正负抵消的比例图 PDF 已保存：{pdf_path}")


# ============================================================
# 9. 主程序：只输出四个图
# ============================================================

def main():
    target_info = ask_target_option()
    out_dir = target_info["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n==============================")
    print("当前设置")
    print("==============================")
    print(f"基准目录 sigma=0：{BASELINE_DIR}")
    print(f"对比目录：{target_info['folder']}")
    print(f"输出目录：{out_dir}")
    print(f"极端 Ri 分组比例：{EXTREME_PERCENT:g}%")
    print(f"前期指数拟合数据范围：{EXP_FIT_MU_MIN:g} <= mu <= {EXP_FIT_MU_MAX:g}")
    print(f"前期指数拟合绘制范围：{EXP_FIT_MU_MIN:g} <= mu <= {EXP_FIT_DRAW_MU_MAX:g}")
    print(f"参考线：critical mu={CRITICAL_MU:g}, cross mu={CROSS_MU:g}")
    print("只输出四个图：")
    print("  1. 主对比图")
    print("  2. 相对 sigma=0 差值图")
    print("  3. 归一化响应图")
    print("  4. 基于 Δρ 正负抵消的比例图")
    print("==============================")

    summary, start_mu, end_mu, step = build_summary(target_info)

    # 新增 Δρ / ΔRi 响应列
    summary = add_delta_rho_over_delta_R_columns(summary)

    # 保存统计表
    step_label = "all" if step is None else str(step).replace(".", "p")
    csv_out = out_dir / f"summary_sigma0_vs_{target_info['name']}_mu_{start_mu:g}_{end_mu:g}_step_{step_label}_with_{EXTREME_PERCENT:g}percent_delta_cancel.csv"
    summary.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"\n统计表已保存：{csv_out}")

    # 只输出这四个图
    plot_four_lines(summary, target_info, out_dir)
    plot_delta_to_sigma0(summary, target_info, out_dir)
    plot_delta_rho_over_delta_R(summary, target_info, out_dir)
    plot_delta_cancellation_ratio(summary, target_info, out_dir)

    valid = int(summary["concave_flag"].sum())
    total = len(summary)

    print("\n==============================")
    print("处理完成")
    print("==============================")
    print(f"对比对象：{target_info['name']}")
    print(f"处理 mu 数量：{total}")
    print(f"满足 k_low_to_mid > k_mid_to_high 的 mu 数量：{valid}/{total}")
    print(f"统计表：{csv_out}")
    print(f"输出目录：{out_dir}")
    print("每张图均已同时保存 PNG 和 PDF。")
    print("数据曲线均使用实心圆 marker + 实线 linestyle。")
    print("刻度只保留下边和左边，背景网格线已去除，并保留 x/y 轴留白。")
    print("==============================")


if __name__ == "__main__":
    main()
