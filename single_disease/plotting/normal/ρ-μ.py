
# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'single_disease/simulation/normal'
_bundle_os.chdir(_SIMULATION_DIR)

import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

# ===============================
# 1. 根目录
# ===============================
root_dir = r"sis_lattice_mu_output"

# ===============================
# 2. 搜索所有 sigma 文件夹中的 avg_all_mu.csv
# ===============================
sigma_csv_files = glob.glob(
    os.path.join(root_dir, "scan_mu_truncnorm_sigma_*", "avg_all_mu.csv")
)

if not sigma_csv_files:
    raise FileNotFoundError(f"在 {root_dir} 下没有找到 sigma 文件夹中的 avg_all_mu.csv 文件")


# ===============================
# 3. 取点方式
# ===============================
def ask_sampling_config():
    print("\n请选择绘图取点方式：")
    print("1. 均匀选取 N 个点")
    print("2. 输入初始点、结束点、间隔大小")
    print("3. 使用全部点")

    while True:
        mode = input("> ").strip().lower()

        if mode in {"1", "n", "num", "number"}:
            while True:
                s = input("请输入均匀选取多少个点（正整数）：\n> ").strip()
                try:
                    n = int(s)
                    if n <= 0:
                        print("请输入正整数。")
                        continue
                    return {"mode": "uniform_n", "n_points": n}
                except ValueError:
                    print("无法识别输入，请输入正整数。")

        elif mode in {"2", "range", "r"}:
            while True:
                s = input("请输入 初始点,结束点,间隔大小 （例如 1.400,1.500,0.005）：\n> ").strip()
                parts = [x.strip() for x in s.split(",") if x.strip()]

                if len(parts) != 3:
                    print("请输入三个数：初始点,结束点,间隔大小")
                    continue

                try:
                    x_start = float(parts[0])
                    x_end = float(parts[1])
                    x_step = float(parts[2])

                    if x_step <= 0:
                        print("间隔大小必须大于 0。")
                        continue

                    if x_end < x_start:
                        print("结束点不能小于初始点。")
                        continue

                    return {
                        "mode": "range_step",
                        "x_start": x_start,
                        "x_end": x_end,
                        "x_step": x_step,
                    }

                except ValueError:
                    print("无法识别输入，请重新输入。")

        elif mode in {"3", "all"}:
            return {"mode": "all"}

        else:
            print("请输入 1、2 或 3。")


def prepare_xy(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")

    valid = x.notna() & y.notna()
    x = x[valid].reset_index(drop=True)
    y = y[valid].reset_index(drop=True)

    sort_idx = np.argsort(x.to_numpy())
    x = x.iloc[sort_idx].reset_index(drop=True)
    y = y.iloc[sort_idx].reset_index(drop=True)

    return x, y


def uniform_select_xy(x, y, n_points):
    x, y = prepare_xy(x, y)

    if n_points is None or n_points >= len(x):
        return x, y

    idx = np.linspace(0, len(x) - 1, n_points)
    idx = np.round(idx).astype(int)
    idx = np.unique(idx)

    return x.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def build_range_targets(x_start: float, x_end: float, x_step: float) -> np.ndarray:
    """根据起点、终点和步长生成目标 X 点。"""
    if x_step <= 0:
        raise ValueError("间隔大小必须大于 0")
    if x_end < x_start:
        raise ValueError("结束点不能小于初始点")

    n_target = int(np.floor((x_end - x_start) / x_step + 0.5)) + 1
    targets = x_start + np.arange(n_target, dtype=float) * x_step
    targets = targets[targets <= x_end + 1e-12]
    return np.round(targets, 12)


def _format_point_value(value):
    """用于打印候选点，保留足够精度并去掉多余 0。"""
    return f"{float(value):.10g}"


def _unique_sorted_finite(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=float)
    arr = np.unique(np.round(arr, 12))
    arr.sort()
    return arr


def _select_indices_for_targets_from_array(x_values, targets, tol):
    """
    在已排序的一维数组 x_values 中，为每个 target 找最近点。
    这个逻辑与 range_select_xy 原来的选点逻辑保持一致。
    """
    x_values = np.asarray(x_values, dtype=float)
    targets = np.asarray(targets, dtype=float)

    selected_idx = []

    for t in targets:
        pos = np.searchsorted(x_values, t)

        candidates = []
        if pos < len(x_values):
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)

        if not candidates:
            continue

        best = min(candidates, key=lambda i: abs(x_values[i] - t))

        if abs(x_values[best] - t) <= tol:
            selected_idx.append(best)

    if not selected_idx:
        return np.array([], dtype=int)

    return np.unique(selected_idx)


def _selected_values_for_targets(available_values, targets, tol):
    available_values = _unique_sorted_finite(available_values)
    if available_values.size == 0:
        return np.array([], dtype=float)

    idx = _select_indices_for_targets_from_array(available_values, targets, tol)
    if idx.size == 0:
        return np.array([], dtype=float)

    return available_values[idx]


def _print_indexed_points(points, title, columns=4):
    print(f"\n{title}")
    if len(points) == 0:
        print("  （无）")
        return

    for i, value in enumerate(points):
        print(f"{i}: {_format_point_value(value)}", end="")
        if (i + 1) % columns == 0 or i == len(points) - 1:
            print()
        else:
            print("    ", end="")


def ask_extra_points_after_range(config, available_x_values):
    """
    当取点方式为 range 时：
    1. 先根据起点、终点、步长得到基础目标点；
    2. 输出基础目标点和实际匹配到的数据点；
    3. 询问是否额外加入其他点；
    4. 输出可额外加入的点，让用户选择。
    """
    if config.get("mode") != "range_step":
        return config

    available = _unique_sorted_finite(available_x_values)
    if available.size == 0:
        print("\n没有扫描到可用 X 点，无法额外加入点。")
        config["extra_x_values"] = np.array([], dtype=float)
        return config

    x_start = float(config["x_start"])
    x_end = float(config["x_end"])
    x_step = float(config["x_step"])
    targets = build_range_targets(x_start, x_end, x_step)
    tol = x_step / 2.0 + 1e-12

    base_values = _selected_values_for_targets(available, targets, tol)

    print("\n按 起始点/结束点/间隔 生成的目标 X 点：")
    print(", ".join(_format_point_value(v) for v in targets))

    print("\n根据当前数据实际匹配到的基础绘图点：")
    if base_values.size > 0:
        print(", ".join(_format_point_value(v) for v in base_values))
    else:
        print("（没有匹配到基础绘图点）")

    while True:
        choice = input("\n是否在这些基础点之外额外加入其他点？输入 1/yes/y 表示加入，输入 2/no/n 表示不加入：\n> ").strip().lower()
        if choice in {"2", "no", "n", "否", "不加入"}:
            config["extra_x_values"] = np.array([], dtype=float)
            return config
        if choice in {"1", "yes", "y", "是", "加入"}:
            break
        print("请输入 1 或 2。")

    # 候选点：当前所有可用 X 点中，尚未被基础 range 逻辑选中的点。
    candidate_mask = np.ones(available.size, dtype=bool)
    for v in base_values:
        candidate_mask &= ~np.isclose(available, v, atol=1e-10, rtol=0.0)
    candidates = available[candidate_mask]

    if candidates.size == 0:
        print("\n没有可额外加入的点。")
        config["extra_x_values"] = np.array([], dtype=float)
        return config

    _print_indexed_points(candidates, "可额外加入的 X 点如下（输入序号选择，多个用英文逗号分隔；也可以输入 all）：")

    while True:
        user_input = input("\n请选择要额外加入的点，例如 0,2,5；输入 all 表示全部候选点：\n> ").strip().lower()

        if user_input == "all":
            extra_values = candidates.copy()
            break

        parts = [p.strip() for p in user_input.split(",") if p.strip()]
        if not parts:
            print("没有输入有效内容，请重新输入。")
            continue

        # 优先按序号解析；如果不是有效序号，则尝试按具体数值解析。
        try:
            idxs = [int(p) for p in parts]
            if all(0 <= i < len(candidates) for i in idxs):
                seen = set()
                chosen = []
                for idx in idxs:
                    if idx not in seen:
                        chosen.append(candidates[idx])
                        seen.add(idx)
                extra_values = np.array(chosen, dtype=float)
                break
            else:
                print("序号超范围，请重新输入。")
                continue
        except ValueError:
            pass

        try:
            requested_values = np.array([float(p) for p in parts], dtype=float)
        except ValueError:
            print("输入既不是有效序号，也不是有效数值，请重新输入。")
            continue

        chosen = []
        missing = []
        for rv in requested_values:
            match_idx = np.where(np.isclose(candidates, rv, atol=1e-10, rtol=0.0))[0]
            if match_idx.size > 0:
                chosen.append(candidates[int(match_idx[0])])
            else:
                missing.append(rv)

        if missing:
            print("以下输入值不在候选点中：")
            print(", ".join(_format_point_value(v) for v in missing))
            print("请重新输入。")
            continue

        extra_values = np.unique(np.asarray(chosen, dtype=float))
        extra_values.sort()
        break

    config["extra_x_values"] = extra_values

    final_values = np.unique(np.concatenate([base_values, extra_values]))
    final_values.sort()

    print("\n本次最终绘图使用的 X 点为：")
    print(", ".join(_format_point_value(v) for v in final_values))

    return config


def range_select_xy(x, y, x_start, x_end, x_step, extra_x_values=None):
    x, y = prepare_xy(x, y)

    if len(x) == 0:
        return x, y

    targets = build_range_targets(x_start, x_end, x_step)

    if extra_x_values is not None:
        extra_x_values = _unique_sorted_finite(extra_x_values)
        if extra_x_values.size > 0:
            targets = np.unique(np.concatenate([targets, extra_x_values]))
            targets.sort()

    x_np = x.to_numpy(dtype=float)
    tol = x_step / 2.0 + 1e-12
    selected_idx = _select_indices_for_targets_from_array(x_np, targets, tol)

    if selected_idx.size == 0:
        return x.iloc[[]], y.iloc[[]]

    return x.iloc[selected_idx].reset_index(drop=True), y.iloc[selected_idx].reset_index(drop=True)


def apply_sampling(x, y, config):
    mode = config["mode"]

    if mode == "all":
        return prepare_xy(x, y)

    if mode == "uniform_n":
        return uniform_select_xy(x, y, config["n_points"])

    if mode == "range_step":
        return range_select_xy(
            x,
            y,
            config["x_start"],
            config["x_end"],
            config["x_step"],
            extra_x_values=config.get("extra_x_values")
        )

    raise ValueError(f"未知取点模式: {mode}")


def extract_sigma_from_path(csv_path):
    folder_name = os.path.basename(os.path.dirname(csv_path))
    match = re.search(r"sigma_([0-9]+(?:p[0-9]+)?)", folder_name)

    if not match:
        return None

    sigma_str = match.group(1).replace("p", ".")

    try:
        return float(sigma_str)
    except ValueError:
        return None


def extract_sigma_sort_key(csv_path):
    sigma_val = extract_sigma_from_path(csv_path)
    return float("inf") if sigma_val is None else sigma_val


# ===============================
# 4. 颜色设置
# ===============================
colors = {
    0.000: "#222222",
    0.083: "#9ECAE1",
    0.167: "#41B6C4",
    0.250: "#2C7FB8",
    0.333: "#7A0177",
}

fallback_color_list = [
    "#E69F00",
    "#D55E00",
    "#F0E442",
    "#0072B2",
    "#009E73",
    "#CC79A7",
    "#999999",
]


# ===============================
# 5. 手动刻度辅助函数
# ===============================
def _finite_array(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _format_range_value(value):
    return f"{value:.10g}"


def ask_manual_ticks(axis_name, data_values):
    """
    根据已选择、已取样的数据范围，提示用户手动输入该轴大刻度值。
    注意：输入的数值就是刻度真实位置，不做伪约化显示。
    """
    arr = _finite_array(data_values)
    if arr.size == 0:
        raise ValueError(f"{axis_name} 轴没有有效数据，无法设置刻度")

    data_min = float(np.min(arr))
    data_max = float(np.max(arr))

    print(f"\n{axis_name} 轴当前绘图数据范围：")
    print(f"  min = {_format_range_value(data_min)}")
    print(f"  max = {_format_range_value(data_max)}")
    print(f"请输入 {axis_name} 轴大刻度值，用英文逗号分隔。")
    print("例如：0,0.2,0.4,0.6 或 1.4,1.45,1.5")

    while True:
        user_input = input("> ").strip()
        parts = [x.strip() for x in user_input.split(",") if x.strip()]

        if len(parts) < 2:
            print("至少需要输入 2 个刻度值，请重新输入。")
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

        if data_min < ticks[0] or data_max > ticks[-1]:
            print("\n提示：当前数据范围没有完全落在你输入的首尾刻度之间。")
            print(f"数据范围：{_format_range_value(data_min)} 到 {_format_range_value(data_max)}")
            print(f"刻度范围：{_format_range_value(ticks[0])} 到 {_format_range_value(ticks[-1])}")
            confirm = input("仍然使用这组刻度吗？输入 y 使用，其他键重新输入：\n> ").strip().lower()
            if confirm not in {"y", "yes", "是"}:
                continue

        print(f"{axis_name} 轴最终使用的大刻度：")
        print(", ".join(_format_range_value(v) for v in ticks))
        return ticks


def _build_minor_ticks_from_major(major_ticks):
    major_ticks = np.asarray(major_ticks, dtype=float)
    if major_ticks.size < 2:
        return np.array([], dtype=float)
    return (major_ticks[:-1] + major_ticks[1:]) / 2.0


def _axis_limits_from_data_and_ticks(data_values, ticks, pad_ratio=0.05):
    data_arr = _finite_array(data_values)
    tick_arr = _finite_array(ticks)

    if data_arr.size == 0 and tick_arr.size == 0:
        return None

    combined = []
    if data_arr.size:
        combined.append(data_arr)
    if tick_arr.size:
        combined.append(tick_arr)

    vals = np.concatenate(combined)
    v0 = float(np.min(vals))
    v1 = float(np.max(vals))

    if np.isclose(v0, v1, atol=1e-14, rtol=0.0):
        pad = 0.5 if np.isclose(v0, 0.0, atol=1e-14, rtol=0.0) else abs(v0) * 0.05
        return v0 - pad, v1 + pad

    span = v1 - v0
    pad = span * pad_ratio
    return v0 - pad, v1 + pad


def apply_axis_tick_style(ax, x_ticks, y_ticks, x_data, y_data):
    """
    手动刻度样式：
    - X/Y 大刻度由用户手动输入，刻度位置就是真实显示位置；
    - 每两个大刻度之间 1 个小刻度；
    - 小刻度无数字；
    - 上边框、右边框保留直线，但不显示刻度；
    - 坐标轴范围根据数据和刻度共同决定，并留 5% 空白。
    """
    x_ticks = np.asarray(x_ticks, dtype=float)
    y_ticks = np.asarray(y_ticks, dtype=float)

    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))

    ax.xaxis.set_minor_locator(FixedLocator(_build_minor_ticks_from_major(x_ticks)))
    ax.yaxis.set_minor_locator(FixedLocator(_build_minor_ticks_from_major(y_ticks)))

    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    x_lim = _axis_limits_from_data_and_ticks(x_data, x_ticks, pad_ratio=0.05)
    y_lim = _axis_limits_from_data_and_ticks(y_data, y_ticks, pad_ratio=0.05)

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


# ===============================
# 6. 读入交互设置
# ===============================
SAMPLING_CONFIG = ask_sampling_config()

if SAMPLING_CONFIG["mode"] == "all":
    print("本次绘图：使用全部点")
elif SAMPLING_CONFIG["mode"] == "uniform_n":
    print(f"本次绘图：每条曲线均匀选取 {SAMPLING_CONFIG['n_points']} 个点")
else:
    print(
        "本次绘图：按区间取点 -> "
        f"起始点={SAMPLING_CONFIG['x_start']}, "
        f"结束点={SAMPLING_CONFIG['x_end']}, "
        f"间隔={SAMPLING_CONFIG['x_step']}"
    )


# ===============================
# 7. 先读取所有曲线的原始数据，用于 range 后额外加点
# ===============================
raw_plot_items = []
all_available_x_values = []

for i, csv_path in enumerate(sorted(sigma_csv_files, key=extract_sigma_sort_key)):
    folder_name = os.path.basename(os.path.dirname(csv_path))
    sigma_val = extract_sigma_from_path(csv_path)

    if sigma_val is not None:
        sigma_key = round(sigma_val, 3)
        label = rf"$\sigma={sigma_key:.3f}$"
        if abs(sigma_key) < 1e-12:
            label = r"$\sigma=0$"
        line_color = colors.get(sigma_key, fallback_color_list[i % len(fallback_color_list)])
    else:
        label = folder_name
        line_color = fallback_color_list[i % len(fallback_color_list)]

    df = pd.read_csv(csv_path, header=0)
    x_raw = df.iloc[:, 0]
    y_raw = df.iloc[:, 1]

    x_prepared, y_prepared = prepare_xy(x_raw, y_raw)
    all_available_x_values.extend(x_prepared.to_numpy(dtype=float))
    raw_plot_items.append((x_prepared, y_prepared, line_color, label))

# 如果选择了 range，则在知道全部可用点后，询问是否额外加入其他点。
SAMPLING_CONFIG = ask_extra_points_after_range(SAMPLING_CONFIG, all_available_x_values)


# ===============================
# 8. 画图设置
# ===============================
plt.figure(figsize=(8, 6))

all_x_values = []
all_y_values = []


# ===============================
# 9. 根据最终取点结果绘图
# ===============================
for x_raw, y_raw, line_color, label in raw_plot_items:
    x, y = apply_sampling(x_raw, y_raw, SAMPLING_CONFIG)

    x_np = x.to_numpy(dtype=float)
    y_np = y.to_numpy(dtype=float)
    all_x_values.extend(x_np)
    all_y_values.extend(y_np)

    plt.plot(
        x,
        y,
        marker="o",
        linewidth=4,
        markersize=12,
        color=line_color,
        label=label
    )


# ===============================
# 10. 根据已绘制数据范围，手动输入 X/Y 刻度
# ===============================
X_TICKS = ask_manual_ticks("X", all_x_values)
Y_TICKS = ask_manual_ticks("Y", all_y_values)


# ===============================
# 11. 图形美化
# ===============================
plt.xlabel("μ")
plt.ylabel("ρ")
plt.legend(frameon=False)
plt.grid(False)

ax = plt.gca()
apply_axis_tick_style(ax, X_TICKS, Y_TICKS, all_x_values, all_y_values)

plt.tight_layout()


# ===============================
# 12. 保存和显示
# ===============================
out_png = os.path.join(root_dir, "avg_compare_sigma_only_sampled.png")
out_pdf = os.path.join(root_dir, "avg_compare_sigma_only_sampled.pdf")

plt.savefig(out_png, dpi=300)
plt.savefig(out_pdf)
plt.show()

print("绘图完成：")
print(out_png)
print(out_pdf)
