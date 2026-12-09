# -*- coding: utf-8 -*-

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
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FuncFormatter, NullFormatter

# =====================================================
# 1. 根目录（按“脚本文件所在目录”定位）
# =====================================================
BASE_DIR = _SIMULATION_DIR
ROOT_DIR = BASE_DIR / "sis_lattice_R_output"
SAVE_DPI = 300
MU_MATCH_TOL = 5e-7

# =====================================================
# 2. 配色
# =====================================================
# 按绘图顺序分配颜色：
# 前四条曲线依次为：浅蓝、青蓝、蓝、紫；
# 如果曲线数量超过 4 条，则自动使用备用颜色。
PLOT_COLOR_SEQUENCE = [
    "#9ECAE1",  # 第 1 个 sigma：浅蓝
    "#41B6C4",  # 第 2 个 sigma：青蓝
    "#2C7FB8",  # 第 3 个 sigma：蓝
    "#7A0177",  # 第 4 个 sigma：紫
]

EXTRA_COLOR_LIST = [
    "#222222",
    "#CC79A7",
    "#0072B2",
    "#F0E442",
    "#999999",
    "#4C72B0",
    "#55A868",
    "#C44E52",
    "#8172B2",
    "#937860",
]


def get_plot_color(index: int) -> str:
    """
    根据曲线绘图顺序返回颜色。
    index = 0 表示第 1 条曲线。
    """
    if index < len(PLOT_COLOR_SEQUENCE):
        return PLOT_COLOR_SEQUENCE[index]

    extra_idx = (index - len(PLOT_COLOR_SEQUENCE)) % len(EXTRA_COLOR_LIST)
    return EXTRA_COLOR_LIST[extra_idx]


plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.linewidth"] = 1.2

# 统一纯白背景
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"


# =====================================================
# 3. 工具函数
# =====================================================
def extract_sigma_from_dirname(dirname: str) -> float:
    m = re.search(r"sigma_([0-9]+(?:p[0-9]+)?)", dirname)
    if not m:
        return float("inf")
    return float(m.group(1).replace("p", "."))


def choose_indices_or_all(prompt: str, max_count: int):
    while True:
        choice = input(prompt).strip().lower()

        if choice == "all":
            return list(range(max_count))

        try:
            idxs = [int(x.strip()) for x in choice.split(",") if x.strip()]
        except ValueError:
            print("输入格式错误，请重新输入，例如 0,2,3 或 all")
            continue

        if not idxs:
            print("未输入任何有效序号，请重新输入。")
            continue

        bad = [i for i in idxs if i < 0 or i >= max_count]
        if bad:
            print(f"序号超范围: {bad}，有效范围为 0 到 {max_count - 1}")
            continue

        # 去重并保持原顺序
        seen = set()
        result = []
        for i in idxs:
            if i not in seen:
                result.append(i)
                seen.add(i)

        return result


def build_mu_targets(mu_start: float, mu_end: float, mu_step: float) -> np.ndarray:
    if mu_step <= 0:
        raise ValueError("μ 间隔步长必须为正数")

    if mu_end < mu_start:
        raise ValueError("μ 终止值不能小于起始值")

    n_steps = int(round((mu_end - mu_start) / mu_step))
    mu_vals = mu_start + np.arange(n_steps + 1, dtype=float) * mu_step

    if mu_vals.size == 0 or mu_vals[-1] < mu_end - MU_MATCH_TOL:
        mu_vals = np.append(mu_vals, mu_end)

    return np.round(mu_vals, 10)


def read_mu_values_from_csv(csv_path: Path):
    """
    从斜率文件中读取第一列 μ。
    """
    df = pd.read_csv(csv_path)

    if df.shape[1] < 1:
        return np.array([], dtype=float)

    mu = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=float)

    if mu.size == 0:
        return np.array([], dtype=float)

    mu = np.unique(np.round(mu, 10))
    mu.sort()

    return mu


def collect_common_mu_values(selected_sigma_dirs):
    """
    统计第一步选中的 sigma 中共同存在的 μ 值。

    对每个 sigma：
    - 如果 K-ρ 和 K-σ 两个斜率文件都存在，则先取该 sigma 内两个文件共同的 μ；
    - 如果只存在其中一个文件，则使用该文件中的 μ；
    - 然后再对所有选中的 sigma 取交集。
    """
    mu_sets_by_sigma = []

    for sigma_dir in selected_sigma_dirs:
        sigma_str = sigma_dir.name.split("sigma_")[-1].replace("p", ".")

        rho_file = sigma_dir / "mu_fit_slope.csv"
        sigma_file = sigma_dir / "mu_fit_slope_from_mean_std.csv"

        file_mu_sets = []

        if rho_file.exists():
            rho_mu = read_mu_values_from_csv(rho_file)
            if rho_mu.size > 0:
                file_mu_sets.append(set(rho_mu))

        if sigma_file.exists():
            sigma_mu = read_mu_values_from_csv(sigma_file)
            if sigma_mu.size > 0:
                file_mu_sets.append(set(sigma_mu))

        if not file_mu_sets:
            print(f"\n警告：σ={sigma_str} 下没有可用的斜率文件，无法参与共同 μ 统计。")
            continue

        sigma_mu_set = set.intersection(*file_mu_sets)

        if not sigma_mu_set:
            print(f"\n警告：σ={sigma_str} 下 K-ρ 和 K-σ 没有共同 μ，已跳过该 σ。")
            continue

        mu_sets_by_sigma.append(sigma_mu_set)

    if not mu_sets_by_sigma:
        return np.array([], dtype=float)

    common_mu = sorted(set.intersection(*mu_sets_by_sigma))

    return np.array(common_mu, dtype=float)


def choose_common_mu_values_once(common_mu_values):
    """
    只询问一次：从所选 sigma 的共同 μ 中选择要处理的 μ。
    支持：
    1) all
    2) range：起点、终点、步长
    3) 直接输入序号：例如 0,2,5
    """
    if common_mu_values.size == 0:
        raise RuntimeError("没有找到所选 σ 之间共同存在的 μ 值。")

    print("\n第一步选择的 σ 中，共同存在的 μ 值如下：")
    for i, mu_val in enumerate(common_mu_values):
        print(f"{i}: mu = {mu_val:.10g}")

    while True:
        mode = input(
            "\n请选择要处理的共同 μ：\n"
            "  输入 all 表示全部共同 μ；\n"
            "  输入 range 表示按起点/终点/步长选择；\n"
            "  或直接输入序号，例如 0,2,5。\n> "
        ).strip().lower()

        if mode == "all":
            selected = common_mu_values
            break

        if mode == "range":
            try:
                mu_start = float(input("请输入 μ 起始值:\n> ").strip())
                mu_end = float(input("请输入 μ 终止值:\n> ").strip())
                mu_step = float(input("请输入 μ 间隔步长(正数):\n> ").strip())
                targets = build_mu_targets(mu_start, mu_end, mu_step)
            except ValueError as e:
                print(f"输入有误：{e}")
                continue

            selected = []
            missing_targets = []

            for target in targets:
                match_idx = np.where(
                    np.isclose(common_mu_values, target, atol=MU_MATCH_TOL, rtol=0.0)
                )[0]

                if match_idx.size > 0:
                    selected.append(common_mu_values[int(match_idx[0])])
                else:
                    missing_targets.append(target)

            if not selected:
                print("按该范围没有匹配到任何共同 μ，请重新输入。")
                if missing_targets:
                    print("未匹配到的 μ 为：", ", ".join(f"{v:.10g}" for v in missing_targets))
                continue

            selected = np.array(sorted(set(np.round(selected, 10))), dtype=float)

            if missing_targets:
                print("\n以下目标 μ 不在共同 μ 中，已自动跳过：")
                print(", ".join(f"{v:.10g}" for v in missing_targets))

            break

        try:
            idxs = [int(x.strip()) for x in mode.split(",") if x.strip()]
        except ValueError:
            print("输入无效，请输入 all、range，或序号，例如 0,2,5。")
            continue

        if not idxs:
            print("未输入任何有效序号，请重新输入。")
            continue

        bad = [i for i in idxs if i < 0 or i >= len(common_mu_values)]
        if bad:
            print(f"序号超范围: {bad}，有效范围为 0 到 {len(common_mu_values) - 1}")
            continue

        seen = set()
        selected_list = []

        for idx in idxs:
            if idx not in seen:
                selected_list.append(common_mu_values[idx])
                seen.add(idx)

        selected = np.array(selected_list, dtype=float)
        break

    print("\n本次最终选择处理的共同 μ 为：")
    print(", ".join(f"{v:.10g}" for v in selected))

    return selected


def load_two_column_csv(csv_path: Path, selected_mu_values=None):
    df = pd.read_csv(csv_path)

    if df.shape[1] < 2:
        raise ValueError(f"文件 {csv_path} 至少需要两列数据")

    x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    y = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    valid = x.notna() & y.notna()
    x = x[valid].to_numpy(dtype=float)
    y = y[valid].to_numpy(dtype=float)

    if x.size == 0:
        raise ValueError(f"文件 {csv_path} 没有有效的数值数据")

    if selected_mu_values is not None:
        selected_mu_values = np.asarray(selected_mu_values, dtype=float)
        keep = np.zeros_like(x, dtype=bool)

        for mu_val in selected_mu_values:
            keep |= np.isclose(x, mu_val, atol=MU_MATCH_TOL, rtol=0.0)

        x = x[keep]
        y = y[keep]

    if x.size == 0:
        raise ValueError(f"文件 {csv_path} 中没有匹配到本次选择的共同 μ")

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    return x, y


# =====================================================
# 4. 坐标轴刻度样式：真实“顺眼刻度” + 安全标签显示
# =====================================================
def _finite_array(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _safe_range(v0, v1):
    """避免上下限完全相同。"""
    v0 = float(v0)
    v1 = float(v1)

    if v1 < v0:
        v0, v1 = v1, v0

    if np.isclose(v0, v1, atol=1e-14, rtol=0.0):
        base = abs(v0) if abs(v0) > 1e-12 else 1.0
        pad = base * 0.05
        return v0 - pad, v1 + pad

    return v0, v1


def _nice_number(x, round_up=True):
    """
    将数值调整为 1、2、2.5、5、10 × 10^n 这一类顺眼数。
    round_up=True 时向上取，适合生成刻度间隔。
    """
    x = float(abs(x))
    if x <= 0 or not np.isfinite(x):
        return 1.0

    exponent = np.floor(np.log10(x))
    fraction = x / (10 ** exponent)

    nice_fractions = np.array([1.0, 2.0, 2.5, 5.0, 10.0])

    if round_up:
        candidates = nice_fractions[nice_fractions >= fraction - 1e-12]
        nice_fraction = candidates[0] if candidates.size else 10.0
    else:
        nice_fraction = nice_fractions[np.argmin(np.abs(nice_fractions - fraction))]

    return nice_fraction * (10 ** exponent)


def _decimals_for_step(step):
    """根据刻度间隔决定显示几位小数，保证标签等于真实刻度位置。"""
    step = abs(float(step))
    if step <= 0 or not np.isfinite(step):
        return 2

    # 先把浮点数转成普通小数字符串，再统计有效小数位
    text = f"{step:.10f}".rstrip("0").rstrip(".")
    if "." not in text:
        return 0

    decimals = len(text.split(".", 1)[1])
    return min(max(decimals, 0), 6)


def _make_tick_formatter(ticks):
    """
    根据刻度数组生成 formatter。
    注意：只格式化真实刻度值，不把 10 显示成 1，
    也不把真实的 0.0542 伪显示成 0.05。
    """
    ticks = _finite_array(ticks)
    if ticks.size >= 2:
        diffs = np.diff(np.sort(ticks))
        diffs = diffs[diffs > 1e-14]
        step = float(np.min(diffs)) if diffs.size else 1.0
    else:
        step = 1.0

    decimals = _decimals_for_step(step)

    def _formatter(value, pos=None):
        if not np.isfinite(value):
            return ""
        if abs(value) < 1e-12:
            return "0"

        if decimals == 0:
            return f"{value:.0f}"

        text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
        if text in {"-0", "-0.0", ""}:
            return "0"
        return text

    return FuncFormatter(_formatter)


def _build_x_ticks_with_endpoints(values):
    """
    X 轴刻度：
    - 尽量包含真实数据起点和终点；
    - 自动在 4 或 5 个大刻度中选择更顺眼的一组；
    - 不改变真实刻度位置的含义。
    """
    arr = _finite_array(values)
    if arr.size == 0:
        return np.array([], dtype=float), None

    x_min, x_max = _safe_range(np.min(arr), np.max(arr))

    best_ticks = None
    best_score = np.inf

    for n_ticks in (4, 5):
        raw_ticks = np.linspace(x_min, x_max, n_ticks)
        step = raw_ticks[1] - raw_ticks[0]

        # 根据步长决定四舍五入位数，避免 1.4200000001 这种标签
        decimals = _decimals_for_step(step)
        decimals = min(max(decimals, 2), 6)
        ticks = np.round(raw_ticks, decimals)

        if np.unique(ticks).size < n_ticks:
            continue

        diffs = np.diff(ticks)
        if np.any(diffs <= 0):
            continue

        mean_step = float(np.mean(diffs))
        interval_cv = float(np.std(diffs) / mean_step) if mean_step > 0 else np.inf

        # 越接近顺眼间隔越好，小数位越少越好
        nice_step = _nice_number(mean_step, round_up=False)
        nice_score = abs(mean_step - nice_step) / nice_step
        score = interval_cv * 10.0 + nice_score + decimals * 0.05

        if score < best_score:
            best_score = score
            best_ticks = ticks

    if best_ticks is None:
        best_ticks = np.linspace(x_min, x_max, 4)

    span = x_max - x_min
    margin = span * 0.05 if span > 0 else 0.05
    x_lim = (x_min - margin, x_max + margin)

    return best_ticks, x_lim


def _build_y_nice_ticks(values, prefer_zero_start=True, min_ticks=4, max_ticks=5):
    """
    Y 轴刻度：
    - 生成真实的顺眼刻度位置，而不是把标签截短；
    - 大刻度数量控制在 4～5 个之间；
    - 若数据整体非负，默认从 0 开始；
    - 例如数据最大值为 53 时，可能生成 0, 15, 30, 45, 60。
    """
    arr = _finite_array(values)
    if arr.size == 0:
        return np.array([], dtype=float), None

    data_min, data_max = _safe_range(np.min(arr), np.max(arr))

    if prefer_zero_start and data_min >= 0:
        tick_min = 0.0
    else:
        rough_step = (data_max - data_min) / (max_ticks - 1)
        nice_step = _nice_number(rough_step, round_up=True)
        tick_min = np.floor(data_min / nice_step) * nice_step

    best_ticks = None
    best_score = np.inf

    # 同时尝试 4 和 5 个大刻度，选覆盖数据且空白较少的一组
    for n_ticks in range(min_ticks, max_ticks + 1):
        raw_step = (data_max - tick_min) / (n_ticks - 1)
        step = _nice_number(raw_step, round_up=True)
        tick_max = tick_min + step * (n_ticks - 1)

        # 如果上界没覆盖数据，则继续向上扩大一步
        while tick_max < data_max - 1e-12:
            tick_max += step
            n_ticks += 1
            if n_ticks > max_ticks + 2:
                break

        ticks = tick_min + step * np.arange(n_ticks)

        # 最终仍只接受 4～5 个大刻度；否则跳过
        if ticks.size < min_ticks or ticks.size > max_ticks:
            continue

        if ticks[0] > data_min + 1e-12 or ticks[-1] < data_max - 1e-12:
            continue

        tick_span = ticks[-1] - ticks[0]
        data_span = data_max - data_min
        empty_ratio = (tick_span - data_span) / tick_span if tick_span > 0 else np.inf

        # 优先空白少，其次更偏向 5 个刻度
        score = empty_ratio + (0.02 if ticks.size == 4 else 0.0)

        if score < best_score:
            best_score = score
            best_ticks = ticks

    # 如果 4～5 个刻度无法覆盖，就退回到更稳妥方案
    if best_ticks is None:
        n_ticks = max_ticks
        raw_step = (data_max - tick_min) / (n_ticks - 1)
        step = _nice_number(raw_step, round_up=True)
        tick_max = tick_min + step * (n_ticks - 1)
        while tick_max < data_max - 1e-12:
            step = _nice_number(step * 1.01, round_up=True)
            tick_max = tick_min + step * (n_ticks - 1)
        best_ticks = tick_min + step * np.arange(n_ticks)

    y_span = best_ticks[-1] - best_ticks[0]
    margin = y_span * 0.05 if y_span > 0 else 0.05
    y_lim = (best_ticks[0] - margin, best_ticks[-1] + margin)

    return best_ticks, y_lim


def apply_axis_tick_style(ax, x_values, y_values):
    """
    统一论文图刻度样式：
    - X 轴尽量包含初始点和终点，自动选择 4 或 5 个大刻度；
    - Y 轴生成真实顺眼刻度，保持 4～5 个大刻度；
    - 大刻度显示数字，小刻度不显示数字；
    - 每两个大刻度之间 1 个小刻度；
    - 上边框和右边框保留为直线，但不显示刻度。
    """
    x_ticks, x_lim = _build_x_ticks_with_endpoints(x_values)
    y_ticks, y_lim = _build_y_nice_ticks(y_values, prefer_zero_start=True)

    if x_lim is not None and x_ticks.size > 0:
        ax.set_xlim(*x_lim)
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.xaxis.set_major_formatter(_make_tick_formatter(x_ticks))

    if y_lim is not None and y_ticks.size > 0:
        ax.set_ylim(*y_lim)
        ax.yaxis.set_major_locator(FixedLocator(y_ticks))
        ax.yaxis.set_major_formatter(_make_tick_formatter(y_ticks))

    # 每两个大刻度之间 1 个小刻度
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    # 小刻度不显示数字
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    # 只在下轴和左轴显示刻度；上轴和右轴只保留边框线
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6,
        width=1.2,
        labelsize=13,
        bottom=True,
        left=True,
        top=False,
        right=False,
        labelbottom=True,
        labelleft=True,
        labeltop=False,
        labelright=False,
    )

    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=1.0,
        bottom=True,
        left=True,
        top=False,
        right=False,
    )

    for side in ["left", "bottom", "top", "right"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)


def plot_one_figure(plot_data, ylabel_text, save_png, save_pdf):
    fig, ax = plt.subplots(figsize=(8, 6), dpi=SAVE_DPI, facecolor="white")
    ax.set_facecolor("white")

    all_x = []
    all_y = []

    for i, (sigma_str, x, y) in enumerate(plot_data):
        color = get_plot_color(i)
        label = rf"$\sigma={sigma_str}$"

        all_x.extend(x)
        all_y.extend(y)

        ax.plot(
            x,
            y,
            linewidth=1.4,
            color=color,
            label=label
        )

        ax.scatter(
            x,
            y,
            s=18,
            color=color,
            label="_nolegend_"
        )

    ax.set_xlabel(r"$\mu$", fontsize=15)
    ax.set_ylabel(ylabel_text, fontsize=15)

    # 去除网格线，保持纯白背景
    ax.grid(False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # 统一坐标轴刻度样式
    apply_axis_tick_style(ax, all_x, all_y)

    ax.legend(loc="best", frameon=False, fontsize=11)

    plt.tight_layout()

    plt.savefig(save_png, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    plt.savefig(save_pdf, bbox_inches="tight", facecolor="white")
    plt.show()

    print("\n已保存图像：")
    print(save_png)
    print(save_pdf)


# =====================================================
# 5. 检查目录
# =====================================================
print("脚本所在目录:", BASE_DIR)
print("ROOT_DIR =", ROOT_DIR)

if not ROOT_DIR.exists():
    raise FileNotFoundError(
        f"未找到目录: {ROOT_DIR}\n"
        f"请确认脚本与 sis_lattice_R_output 在同一级目录下。"
    )


# =====================================================
# 6. 扫描 sigma 文件夹
# =====================================================
sigma_dirs = sorted(
    ROOT_DIR.glob("scan_mu_truncnorm_sigma_*"),
    key=lambda p: extract_sigma_from_dirname(p.name)
)

if not sigma_dirs:
    raise FileNotFoundError(f"在 {ROOT_DIR} 下没有找到 sigma 文件夹")

print("\n可用 sigma 文件夹：")
for i, d in enumerate(sigma_dirs):
    sigma_str = d.name.split("sigma_")[-1].replace("p", ".")
    print(f"{i}: sigma = {sigma_str}")

sigma_indices = choose_indices_or_all(
    "\n请选择要绘制的 sigma（如 0,2,3 或 all）:\n> ",
    len(sigma_dirs)
)

selected_sigma_dirs = [sigma_dirs[i] for i in sigma_indices]


# =====================================================
# 7. 只询问一次：选择这些 sigma 共同的 μ
# =====================================================
common_mu_values = collect_common_mu_values(selected_sigma_dirs)

if common_mu_values.size == 0:
    raise RuntimeError("第一步选中的 σ 之间没有共同的 μ 值，无法继续绘图。")

selected_mu_values = choose_common_mu_values_once(common_mu_values)


# =====================================================
# 8. 读取两个斜率文件，并只保留本次选择的共同 μ
# =====================================================
plot_data_rho = []
plot_data_sigma = []

for sigma_dir in selected_sigma_dirs:
    sigma_str = sigma_dir.name.split("sigma_")[-1].replace("p", ".")

    rho_file = sigma_dir / "mu_fit_slope.csv"
    sigma_file = sigma_dir / "mu_fit_slope_from_mean_std.csv"

    if not rho_file.exists():
        print(f"\n警告：缺少文件 {rho_file}，跳过该 σ 的 K-ρ 图数据。")
    else:
        try:
            x_rho, y_rho = load_two_column_csv(
                rho_file,
                selected_mu_values=selected_mu_values
            )
            plot_data_rho.append((sigma_str, x_rho, y_rho))
        except ValueError as e:
            print(f"\n警告：{e}，跳过该 σ 的 K-ρ 图数据。")

    if not sigma_file.exists():
        print(f"\n警告：缺少文件 {sigma_file}，跳过该 σ 的 K-σ 图数据。")
    else:
        try:
            x_sigma, y_sigma = load_two_column_csv(
                sigma_file,
                selected_mu_values=selected_mu_values
            )
            plot_data_sigma.append((sigma_str, x_sigma, y_sigma))
        except ValueError as e:
            print(f"\n警告：{e}，跳过该 σ 的 K-σ 图数据。")


if not plot_data_rho and not plot_data_sigma:
    raise RuntimeError("没有找到可用于绘图的 mu_fit_slope.csv 或 mu_fit_slope_from_mean_std.csv 数据。")


# =====================================================
# 9. 绘制 K-ρ 图
# =====================================================
if plot_data_rho:
    save_png = ROOT_DIR / "K_rho_vs_mu_selected_sigma_selected_common_mu.png"
    save_pdf = ROOT_DIR / "K_rho_vs_mu_selected_sigma_selected_common_mu.pdf"

    plot_one_figure(
        plot_data=plot_data_rho,
        ylabel_text="K(ρ)",
        save_png=save_png,
        save_pdf=save_pdf
    )
else:
    print("\n没有可用于绘制 K-ρ 的数据。")


# =====================================================
# 10. 绘制 K-σ 图
# =====================================================
if plot_data_sigma:
    save_png = ROOT_DIR / "K_sigma_vs_mu_selected_sigma_selected_common_mu.png"
    save_pdf = ROOT_DIR / "K_sigma_vs_mu_selected_sigma_selected_common_mu.pdf"

    plot_one_figure(
        plot_data=plot_data_sigma,
        ylabel_text="K(Standard Deviation)",
        save_png=save_png,
        save_pdf=save_pdf
    )
else:
    print("\n没有可用于绘制 K-σ 的数据。")