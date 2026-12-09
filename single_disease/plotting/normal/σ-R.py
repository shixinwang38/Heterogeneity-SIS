# -*- coding: utf-8 -*-

# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'single_disease/simulation/normal'
_bundle_os.chdir(_SIMULATION_DIR)

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

# =====================================================
# 1. 根目录（按“脚本文件所在目录”定位）
# =====================================================
BASE_DIR = _SIMULATION_DIR
ROOT_DIR = BASE_DIR / "sis_lattice_R_output"
MU_ROOT_DIR = BASE_DIR / "sis_lattice_mu_output"
SAVE_DPI = 300
FIT_DEGREE = 1
MU_MATCH_TOL = 5e-7
POINT_SIZE = 10
AXIS_PAD_RATIO = 0.04
MAX_MU_COUNT_FOR_PLOT = 10
Y_LABEL = r"$\Delta \sigma_{\rho}\ (\times 10^2)$"

X_REFERENCE_LIM = (0.4, 2.5)
Y_REFERENCE_LIM = (0, 40)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"


# =====================================================
# 2. 工具函数
# =====================================================
def extract_sigma_from_dirname(dirname: str) -> float:
    m = re.search(r"sigma_([0-9]+(?:p[0-9]+)?)", dirname)
    if not m:
        return float("inf")
    return float(m.group(1).replace("p", "."))


def extract_mu_from_filename(filename: str) -> float:
    m = re.search(r"mu_([0-9]+p[0-9]+|[0-9]+(?:\.[0-9]+)?)", filename)
    if not m:
        return float("inf")
    return float(m.group(1).replace("p", "."))


def load_avg_all_mu_table(sigma_dir_name: str) -> pd.DataFrame:
    avg_file = MU_ROOT_DIR / sigma_dir_name / "avg_all_mu.csv"
    if not avg_file.exists():
        raise FileNotFoundError(f"未找到均值文件: {avg_file}")

    df = pd.read_csv(avg_file)
    required_cols = {"mu", "mean_std_rho_over_realizations"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"文件 {avg_file} 至少需要包含列 {required_cols}，当前列为: {list(df.columns)}"
        )

    df = df.copy()
    df["mu"] = pd.to_numeric(df["mu"], errors="coerce")
    df["mean_std_rho_over_realizations"] = pd.to_numeric(
        df["mean_std_rho_over_realizations"], errors="coerce"
    )
    df = df.dropna(subset=["mu", "mean_std_rho_over_realizations"])
    df = df.sort_values("mu").reset_index(drop=True)
    return df


def get_mean_std_for_mu(avg_df: pd.DataFrame, mu_val: float, tol: float = MU_MATCH_TOL) -> float:
    mu_array = avg_df["mu"].to_numpy(dtype=float)
    mask = np.isclose(mu_array, mu_val, atol=tol, rtol=0.0)
    matched = avg_df.loc[mask, "mean_std_rho_over_realizations"]

    if matched.empty:
        raise KeyError(
            f"在 avg_all_mu.csv 中找不到 μ={mu_val:.6f} 对应的 mean_std_rho_over_realizations"
        )

    return float(matched.iloc[0])


def linear_fit(x: np.ndarray, y: np.ndarray):
    if x.size < 2:
        return np.nan, np.nan, np.full_like(y, np.nan, dtype=float)
    slope, intercept = np.polyfit(x, y, FIT_DEGREE)
    y_fit = slope * x + intercept
    return float(slope), float(intercept), y_fit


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
        seen = set()
        result = []
        for i in idxs:
            if i not in seen:
                result.append(i)
                seen.add(i)
        return result


def input_mu_selection_mode():
    while True:
        choice = input(
            "\n请选择 μ 的选择方式：\n"
            "  输入 all 表示全部；\n"
            "  输入 range 表示按起点/终点/步长选择；\n"
            "  输入 manual 表示自己输入 μ 点。\n> "
        ).strip().lower()
        if choice in {"all", "range", "manual", "point", "points", "自定义", "手动", "输入"}:
            if choice in {"point", "points", "自定义", "手动", "输入"}:
                return "manual"
            return choice
        print("输入无效，请输入 all、range 或 manual。")


def input_mu_range():
    while True:
        try:
            mu_start = float(input("\n请输入 μ 起始值:\n> ").strip())
            mu_end = float(input("请输入 μ 终止值:\n> ").strip())
            mu_step = float(input("请输入 μ 间隔步长(正数):\n> ").strip())
        except ValueError:
            print("输入必须是数字，请重新输入。")
            continue
        if mu_step <= 0:
            print("步长必须为正数，请重新输入。")
            continue
        if mu_end < mu_start:
            print("终止值必须大于或等于起始值，请重新输入。")
            continue
        return mu_start, mu_end, mu_step


def input_manual_mu_values():
    while True:
        s = input("\n请输入要处理的 μ 值，用英文逗号分隔，例如 1.0,1.05,1.2:\n> ").strip()
        parts = [x.strip() for x in s.split(",") if x.strip()]
        if not parts:
            print("未输入任何 μ 值，请重新输入。")
            continue
        try:
            values = np.array([float(x) for x in parts], dtype=float)
        except ValueError:
            print("输入中包含无法识别的数字，请重新输入。")
            continue
        values = values[np.isfinite(values)]
        if values.size == 0:
            print("没有有效的 μ 值，请重新输入。")
            continue
        values = np.array(sorted(set(np.round(values, 10))), dtype=float)
        print("\n你手动输入的目标 μ 值为：")
        print(", ".join(f"{v:.10g}" for v in values))
        confirm = input("确认使用这些 μ 值吗？输入 y 确认，其他键重新输入：\n> ").strip().lower()
        if confirm in {"y", "yes", "是"}:
            return values


def build_mu_targets(mu_start: float, mu_end: float, mu_step: float):
    values = []
    current = mu_start
    guard = 0
    max_iter = 100000
    while current <= mu_end + MU_MATCH_TOL:
        values.append(round(current, 10))
        current += mu_step
        guard += 1
        if guard > max_iter:
            raise RuntimeError("μ 范围生成次数过多，请检查起点、终点和步长设置。")
    return np.array(values, dtype=float)


def _finite_array(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _format_range_value(value):
    return f"{value:.10g}"


def ask_manual_ticks(axis_name, data_values, reference_lim=None):
    arr = _finite_array(data_values)
    if arr.size == 0:
        raise ValueError(f"{axis_name} 轴没有有效数据，无法设置刻度")

    data_min = float(np.min(arr))
    data_max = float(np.max(arr))

    print(f"\n{axis_name} 轴当前绘图数据范围：")
    print(f"  min = {_format_range_value(data_min)}")
    print(f"  max = {_format_range_value(data_max)}")
    if reference_lim is not None:
        print(
            f"  参考范围 = {_format_range_value(reference_lim[0])} 到 {_format_range_value(reference_lim[1])}"
        )
    print(f"请输入 {axis_name} 轴要显示的大刻度值，用英文逗号分隔。")
    print("例如：0.4,1.1,1.8,2.5")

    while True:
        user_input = input("> ").strip()
        parts = [x.strip() for x in user_input.split(",") if x.strip()]
        if len(parts) < 2:
            print("至少需要输入 2 个大刻度值，请重新输入。")
            continue
        try:
            ticks = np.array([float(x) for x in parts], dtype=float)
        except ValueError:
            print("输入中包含无法识别的数字，请重新输入。")
            continue
        ticks = ticks[np.isfinite(ticks)]
        ticks = np.unique(ticks)
        ticks.sort()
        if ticks.size < 2:
            print("有效刻度少于 2 个，请重新输入。")
            continue
        print(f"{axis_name} 轴最终使用的大刻度：")
        print(", ".join(_format_range_value(v) for v in ticks))
        return ticks


def _build_minor_ticks_from_major(major_ticks):
    major_ticks = np.asarray(major_ticks, dtype=float)
    if major_ticks.size < 2:
        return np.array([], dtype=float)
    return (major_ticks[:-1] + major_ticks[1:]) / 2.0


def _axis_limits_from_data_and_ticks(data_values, ticks, pad_ratio=AXIS_PAD_RATIO):
    data_arr = _finite_array(data_values)
    tick_arr = _finite_array(ticks)
    if data_arr.size == 0 and tick_arr.size == 0:
        return None
    vals = np.concatenate([a for a in [data_arr, tick_arr] if a.size > 0])
    v0 = float(np.min(vals))
    v1 = float(np.max(vals))
    if np.isclose(v0, v1, atol=1e-14, rtol=0.0):
        pad = 0.5 if np.isclose(v0, 0.0, atol=1e-14, rtol=0.0) else abs(v0) * 0.05
        return v0 - pad, v1 + pad
    span = v1 - v0
    pad = span * pad_ratio
    return v0 - pad, v1 + pad


def apply_axis_tick_style(ax, x_ticks, y_ticks, x_data, y_data):
    x_ticks = np.asarray(x_ticks, dtype=float)
    y_ticks = np.asarray(y_ticks, dtype=float)
    x_minor = _build_minor_ticks_from_major(x_ticks)
    y_minor = _build_minor_ticks_from_major(y_ticks)

    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.xaxis.set_minor_locator(FixedLocator(x_minor))
    ax.yaxis.set_minor_locator(FixedLocator(y_minor))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    x_lim = _axis_limits_from_data_and_ticks(x_data, x_ticks)
    y_lim = _axis_limits_from_data_and_ticks(y_data, y_ticks)
    if x_lim is not None:
        ax.set_xlim(*x_lim)
    if y_lim is not None:
        ax.set_ylim(*y_lim)

    ax.tick_params(
        axis="both", which="major",
        direction="in", length=6, width=1.2,
        labelsize=13,
        bottom=True, left=True,
        top=False, right=False,
        labelbottom=True, labelleft=True,
        labeltop=False, labelright=False
    )
    ax.tick_params(
        axis="both", which="minor",
        direction="in", length=3, width=1.0,
        bottom=True, left=True,
        top=False, right=False
    )

    for side in ["left", "bottom", "top", "right"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)


def make_purple_gradient_colors(n):
    if n <= 1:
        return [plt.cm.Purples(0.75)]
    values = np.linspace(0.45, 0.95, n)
    return [plt.cm.Purples(v) for v in values]


# =====================================================
# 3. 检查目录
# =====================================================
print("脚本所在目录:", BASE_DIR)
print("ROOT_DIR =", ROOT_DIR)
print("MU_ROOT_DIR =", MU_ROOT_DIR)

if not ROOT_DIR.exists():
    raise FileNotFoundError(
        f"未找到目录: {ROOT_DIR}\n"
        f"请确认脚本与 sis_lattice_R_output 在同一级目录下。"
    )

if not MU_ROOT_DIR.exists():
    raise FileNotFoundError(
        f"未找到目录: {MU_ROOT_DIR}\n"
        f"请确认脚本与 sis_lattice_mu_output 在同一级目录下。"
    )


# =====================================================
# 4. 扫描 sigma 文件夹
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
# 5. 先显示每个选中 σ 下所有可用 μ
# =====================================================
sigma_files_map = {}

for sigma_dir in selected_sigma_dirs:
    sigma_str = sigma_dir.name.split("sigma_")[-1].replace("p", ".")
    files = sorted(
        sigma_dir.glob("R_stats_mu_*.csv"),
        key=lambda p: extract_mu_from_filename(p.name)
    )
    sigma_files_map[sigma_dir] = files

    print(f"\nσ = {sigma_str} 下所有可用 μ 值：")
    if not files:
        print("  （没有找到 R_stats_mu_*.csv 文件）")
        continue

    for i, f in enumerate(files):
        mu_val = extract_mu_from_filename(f.name)
        print(f"{i}: mu = {mu_val:.6f}   ->   {f.name}")


# =====================================================
# 6. 选择 μ：all / range / manual 三选一
# =====================================================
mu_mode = input_mu_selection_mode()
selected_items = []

if mu_mode == "all":
    print("\n已选择：绘制所有可用 μ。")

    for sigma_dir in selected_sigma_dirs:
        sigma_str = sigma_dir.name.split("sigma_")[-1].replace("p", ".")
        files = sigma_files_map[sigma_dir]

        if not files:
            print(f"\nσ={sigma_str} 下没有找到 R_stats 文件，跳过。")
            continue

        print(f"\nσ = {sigma_str} 实际选中的文件：")
        for f in files:
            mu_val = extract_mu_from_filename(f.name)
            print(f"mu = {mu_val:.6f}   ->   {f.name}")
            selected_items.append((sigma_dir, sigma_str, mu_val, f))

else:
    if mu_mode == "range":
        mu_start, mu_end, mu_step = input_mu_range()
        mu_targets = build_mu_targets(mu_start, mu_end, mu_step)
        print("\n本次目标 μ 值为：")
        print(", ".join(f"{v:.6f}" for v in mu_targets))
    else:
        mu_targets = input_manual_mu_values()
        print("\n本次手动输入的目标 μ 值为：")
        print(", ".join(f"{v:.10g}" for v in mu_targets))

    for sigma_dir in selected_sigma_dirs:
        sigma_str = sigma_dir.name.split("sigma_")[-1].replace("p", ".")
        files = sigma_files_map[sigma_dir]

        if not files:
            print(f"\nσ={sigma_str} 下没有找到 R_stats 文件，跳过。")
            continue

        chosen_files = []
        missing_mu = []

        for target_mu in mu_targets:
            matched_file = None
            for f in files:
                mu_val = extract_mu_from_filename(f.name)
                if np.isclose(mu_val, target_mu, atol=MU_MATCH_TOL, rtol=0.0):
                    matched_file = f
                    break
            if matched_file is None:
                missing_mu.append(target_mu)
            else:
                chosen_files.append(matched_file)

        if not chosen_files:
            print(f"\nσ={sigma_str} 下没有匹配到任何目标 μ 文件，跳过。")
            if missing_mu:
                print("缺失的 μ：", ", ".join(f"{v:.10g}" for v in missing_mu))
            continue

        print(f"\nσ = {sigma_str} 实际选中的文件：")
        for f in chosen_files:
            mu_val = extract_mu_from_filename(f.name)
            print(f"mu = {mu_val:.6f}   ->   {f.name}")
            selected_items.append((sigma_dir, sigma_str, mu_val, f))

        if missing_mu:
            print("未找到以下 μ 对应文件：")
            print(", ".join(f"{v:.10g}" for v in missing_mu))

if not selected_items:
    raise RuntimeError("没有选中任何可绘制文件。")


# =====================================================
# 7. 判断是否只输出斜率
# =====================================================
selected_mu_count = len(selected_items)
only_output_slope = selected_mu_count > MAX_MU_COUNT_FOR_PLOT

print(f"\n本次共选中 {selected_mu_count} 个 μ 文件。")
if only_output_slope:
    print(f"由于选中的 μ 文件数量 > {MAX_MU_COUNT_FOR_PLOT}，本次只输出斜率文件，不绘图。")
else:
    print(f"由于选中的 μ 文件数量 <= {MAX_MU_COUNT_FOR_PLOT}，本次将输出斜率文件并绘图。")


# =====================================================
# 8. 读取数据、减去对应 mean_std、线性拟合、准备导出斜率
# =====================================================
plot_data = []
slopes_by_sigma = defaultdict(list)
avg_table_cache = {}

for sigma_dir, sigma_str, mu_val, file_path in selected_items:
    sigma_dir_name = sigma_dir.name

    if sigma_dir_name not in avg_table_cache:
        avg_table_cache[sigma_dir_name] = load_avg_all_mu_table(sigma_dir_name)

    avg_df = avg_table_cache[sigma_dir_name]
    baseline_mean_std = get_mean_std_for_mu(avg_df, mu_val)

    df = pd.read_csv(file_path)
    if df.shape[1] < 3:
        raise ValueError(f"文件 {file_path} 至少需要三列数据")

    x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    y_raw = pd.to_numeric(df.iloc[:, 2], errors="coerce")

    valid = x.notna() & y_raw.notna()
    x = x[valid].to_numpy(dtype=float)
    y_raw = y_raw[valid].to_numpy(dtype=float)

    if x.size == 0:
        print(f"警告：文件 {file_path} 没有有效数据，跳过。")
        continue

    y = (y_raw - baseline_mean_std) * 100.0

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    slope, intercept, y_fit = linear_fit(x, y)
    legend_label = rf"$\mu={mu_val:.3f},\ k={slope:.4f}$"

    if not only_output_slope:
        plot_data.append(
            (sigma_dir, sigma_str, mu_val, x, y, y_fit, slope, intercept, legend_label, file_path)
        )

    slopes_by_sigma[sigma_dir_name].append({
        "mu": mu_val,
        "fit_slope": slope,
    })

if not slopes_by_sigma:
    raise RuntimeError("没有可用于输出斜率的数据。")


# =====================================================
# 9. 输出每个 σ 的拟合斜率文件
# =====================================================
for sigma_dir_name, rows in slopes_by_sigma.items():
    out_dir = ROOT_DIR / sigma_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    slope_df = pd.DataFrame(rows).sort_values("mu")
    slope_file = out_dir / "mu_fit_slope_from_mean_std.csv"
    slope_df.to_csv(slope_file, index=False, float_format="%.10f")

    print(f"\n[{sigma_dir_name}] 已输出拟合斜率文件:")
    print(slope_file)


# =====================================================
# 10. 如果 μ 数量过多，则到此结束
# =====================================================
if only_output_slope:
    print("\n由于本次选中的 μ 文件过多，已跳过绘图与图片保存。")
    print("程序结束。")
    raise SystemExit(0)


# =====================================================
# 11. 先确定刻度
# =====================================================
all_x_values = []
all_y_values = []
for _, _, _, x, y, _, _, _, _, _ in plot_data:
    all_x_values.extend(x)
    all_y_values.extend(y)

X_TICKS = ask_manual_ticks("X", all_x_values, reference_lim=X_REFERENCE_LIM)
Y_TICKS = ask_manual_ticks("Y", all_y_values, reference_lim=Y_REFERENCE_LIM)


# =====================================================
# 12. 绘图：点 + 拟合线
# =====================================================
if not plot_data:
    raise RuntimeError("没有可用于绘图的数据。")

fig, ax = plt.subplots(figsize=(8, 6), dpi=SAVE_DPI, facecolor="white")
ax.set_facecolor("white")

plot_data = sorted(plot_data, key=lambda item: (item[2], item[1]))
colors = make_purple_gradient_colors(len(plot_data))

for color, (_, sigma_str, mu_val, x, y, y_fit, slope, intercept, legend_label, file_path) in zip(colors, plot_data):
    ax.scatter(x, y, s=POINT_SIZE, color=color, label=legend_label)
    if np.isfinite(slope):
        ax.plot(x, y_fit, linewidth=1.2, color=color, alpha=0.95, label="_nolegend_")

ax.set_xlabel("R", fontsize=15)
ax.set_ylabel(Y_LABEL, fontsize=15)
ax.grid(False)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

apply_axis_tick_style(ax, X_TICKS, Y_TICKS, all_x_values, all_y_values)

ax.legend(loc="upper left", frameon=False, fontsize=11)
plt.tight_layout()


# =====================================================
# 13. 保存
# =====================================================
save_png = ROOT_DIR / "R_density_std_minus_mean_std_with_fit_selected_sigma_mu.png"
save_pdf = ROOT_DIR / "R_density_std_minus_mean_std_with_fit_selected_sigma_mu.pdf"

plt.savefig(save_png, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
plt.savefig(save_pdf, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
plt.show()

print("\n绘图完成：")
print(save_png)
print(save_pdf)
