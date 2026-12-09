# -*- coding: utf-8 -*-
"""
Lattice 版本：绘制相关系数 corr 对双疾病 SIS 传播结果的影响。

修改版说明：
1. 只保留 xi = 4；
2. 图中只绘制 xi = 4 的三条曲线：
   - outbreak 的 first nonzero μ（左 Y 轴）
   - extinction 的 first nonzero μ（左 Y 轴）
   - Δμ = μ_outbreak - μ_extinction（右 Y 轴）
3. 去除所有虚线，三条曲线均为实线；
4. X 轴、左右 Y 轴均保留 3% 空白；
5. X 轴、左右 Y 轴都只保留 3 个主刻度；
6. 每两个主刻度之间保留 1 个不显示数值的小刻度线；
7. 输出目录：
   corr_lattice_figures_xi4_only_PRL_Nature/

主要输出：
    corr_lattice_summary_xi4.csv
    fig_dual_y_lattice_xi4_only.png
    corr_lattice_first_mu_wide_xi4.csv
    corr_lattice_delta_mu_xi4.csv
"""

# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'two_disease/lattice/simulation'
_bundle_os.chdir(_SIMULATION_DIR)


from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 基本设置
# =========================

BASE_DIR = _SIMULATION_DIR / "sis_double_lattice_k4_mu_output"

# 只保留 xi = 4
XI_LIST = [4]
BRANCHES = ["outbreak", "extinction"]

# 判断“有值”的标准
RHO_TOTAL_THRESHOLD = 0.0

# 是否只保留 -1 到 1 的相关系数
ONLY_CORR_MINUS1_TO_1 = True

# 轴空白比例
AXIS_PADDING_FRACTION = 0.03

# 颜色方案（推荐：高对比、色盲友好）
COLOR_OUTBREAK = "#D55E00"   # 橙红
COLOR_EXTINCTION = "#0072B2" # 蓝色
COLOR_DELTA = "#7A5195"      # 紫色


# =========================
# 工具函数
# =========================

def corr_to_tag(corr: float) -> str:
    """
    把相关系数转换成文件夹名中的字符串。
    例如：
        -1   -> m1
        -0.9 -> m0p9
         0   -> 0
         0.1 -> 0p1
         1   -> 1
    """
    corr = round(float(corr), 10)
    if abs(corr) < 1e-12:
        corr = 0.0

    s = f"{corr:.10f}".rstrip("0").rstrip(".")
    if s == "-0":
        s = "0"

    if s.startswith("-"):
        s = "m" + s[1:]

    s = s.replace(".", "p")
    return s


def tag_to_corr(tag: str):
    """
    把文件夹名中的 corr 标签转回数值。
    支持：
        m0p9 -> -0.9
        0p9  -> 0.9
        -0p9 -> -0.9
    """
    s = tag.strip()

    if s.startswith("m"):
        s = "-" + s[1:]

    s = s.replace("p", ".")

    try:
        return float(s)
    except ValueError:
        return None


def discover_corr_values(base_dir: Path):
    """
    自动扫描 xi_4 下的 uniform_independent_corr_* 文件夹，
    得到实际存在的 corr 值。
    """
    corr_values = set()

    pattern = re.compile(r"^uniform_independent_corr_(.+)$")

    for xi in XI_LIST:
        xi_dir = base_dir / f"xi_{xi}"
        if not xi_dir.exists():
            continue

        for p in xi_dir.iterdir():
            if not p.is_dir():
                continue

            m = pattern.match(p.name)
            if not m:
                continue

            corr = tag_to_corr(m.group(1))
            if corr is None:
                continue

            if ONLY_CORR_MINUS1_TO_1 and not (-1.0000001 <= corr <= 1.0000001):
                continue

            corr_values.add(round(corr, 10))

    return sorted(corr_values)


def find_corr_dir(base_dir: Path, xi: int, corr: float):
    """
    寻找某个 xi、corr 对应的文件夹。
    优先用标准命名；如果找不到，就扫描所有 corr 文件夹做数值匹配。
    """
    xi_dir = base_dir / f"xi_{xi}"
    if not xi_dir.exists():
        return None

    standard = xi_dir / f"uniform_independent_corr_{corr_to_tag(corr)}"
    if standard.exists():
        return standard

    for p in xi_dir.glob("uniform_independent_corr_*"):
        tag = p.name.replace("uniform_independent_corr_", "", 1)
        value = tag_to_corr(tag)
        if value is not None and abs(value - corr) < 1e-9:
            return p

    return None


def read_first_nonzero(csv_path: Path):
    """
    读取 avg_all_mu.csv，
    找 avg_rho_total > 0 的第一个 μ，
    返回：
        first_mu, first_rho_AB
    如果没有有值行，返回 nan, nan。
    """
    if not csv_path.exists():
        print(f"[WARN] 文件不存在: {csv_path}")
        return np.nan, np.nan

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    required = ["mu", "avg_rho_total", "avg_rho_AB"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[WARN] 文件缺少列 {missing}: {csv_path}")
        return np.nan, np.nan

    df["mu"] = pd.to_numeric(df["mu"], errors="coerce")
    df["avg_rho_total"] = pd.to_numeric(df["avg_rho_total"], errors="coerce")
    df["avg_rho_AB"] = pd.to_numeric(df["avg_rho_AB"], errors="coerce")

    df = df.dropna(subset=["mu"]).sort_values("mu")

    valid = df[df["avg_rho_total"] > RHO_TOTAL_THRESHOLD]

    if valid.empty:
        return np.nan, np.nan

    first_row = valid.iloc[0]
    return float(first_row["mu"]), float(first_row["avg_rho_AB"])


def collect_data():
    """
    汇总 xi=4 下所有 corr、branch 的：
        first_mu
        first_rho_AB
    """
    if not BASE_DIR.exists():
        raise FileNotFoundError(f"没有找到数据目录: {BASE_DIR}")

    corr_values = discover_corr_values(BASE_DIR)

    if not corr_values:
        corr_values = [round(x, 1) for x in np.arange(-1.0, 1.0001, 0.1)]
        print("[WARN] 没有自动识别到 corr 文件夹，改用默认 corr=-1 到 1，步长 0.1。")

    records = []

    for corr in corr_values:
        for xi in XI_LIST:
            corr_dir = find_corr_dir(BASE_DIR, xi, corr)

            for branch in BRANCHES:
                if corr_dir is None:
                    csv_path = None
                    first_mu, first_rho_ab = np.nan, np.nan
                    print(f"[WARN] 没有找到目录: xi={xi}, corr={corr}")
                else:
                    csv_path = corr_dir / branch / "avg_all_mu.csv"
                    first_mu, first_rho_ab = read_first_nonzero(csv_path)

                records.append({
                    "corr": corr,
                    "xi": xi,
                    "branch": branch,
                    "first_mu": first_mu,
                    "first_rho_AB": first_rho_ab,
                    "csv_path": "" if csv_path is None else str(csv_path),
                })

    return pd.DataFrame(records)


def pivot_metric(summary: pd.DataFrame, metric: str):
    """
    转成画图方便的宽表：
        index = corr
        columns = xi_branch
    """
    tmp = summary.copy()
    tmp["label"] = "xi=" + tmp["xi"].astype(str) + " " + tmp["branch"]
    wide = tmp.pivot_table(index="corr", columns="label", values=metric, aggfunc="first")
    wide = wide.sort_index()
    return wide


def compute_three_major_ticks(vmin: float, vmax: float):
    """
    给定数据最小最大值，生成 3 个主刻度。
    """
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return [0.0, 0.5, 1.0]

    if abs(vmax - vmin) < 1e-12:
        delta = max(abs(vmin) * 0.05, 0.05)
        vmin -= delta
        vmax += delta

    ticks = np.linspace(vmin, vmax, 3)
    span = abs(vmax - vmin)

    if span >= 1:
        decimals = 2
    elif span >= 0.1:
        decimals = 3
    else:
        decimals = 4

    ticks = [round(float(t), decimals) for t in ticks]
    return ticks


def apply_three_tick_style(ax, x_ticks=None, y_ticks=None):
    """
    设置 3 个主刻度，并在每两个主刻度之间加 1 个无标签小刻度。
    """
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        x_minor = [
            0.5 * (x_ticks[0] + x_ticks[1]),
            0.5 * (x_ticks[1] + x_ticks[2]),
        ]
        ax.set_xticks(x_minor, minor=True)

    if y_ticks is not None:
        ax.set_yticks(y_ticks)
        y_minor = [
            0.5 * (y_ticks[0] + y_ticks[1]),
            0.5 * (y_ticks[1] + y_ticks[2]),
        ]
        ax.set_yticks(y_minor, minor=True)

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6.0,
        width=1.1,
        labelsize=11,
        bottom=True,
        top=False,
        left=True,
        right=False,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3.2,
        width=0.9,
        bottom=True,
        top=False,
        left=True,
        right=False,
        labelbottom=False,
        labelleft=False,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.1)


def add_padding(vmin: float, vmax: float, frac: float = AXIS_PADDING_FRACTION):
    """
    给坐标范围增加两端空白。
    """
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return vmin, vmax

    if abs(vmax - vmin) < 1e-12:
        delta = max(abs(vmin) * frac, 0.03)
        return vmin - delta, vmax + delta

    span = vmax - vmin
    pad = span * frac
    return vmin - pad, vmax + pad


def parse_three_numbers(text):
    """解析用户输入的三个主刻度值，支持空格或逗号分隔。"""
    parts = str(text).strip().replace(",", " ").split()

    if len(parts) != 3:
        return None

    try:
        values = [float(v) for v in parts]
    except ValueError:
        return None

    if not (values[0] < values[1] < values[2]):
        return None

    return values


def suggest_three_ticks(vmin, vmax):
    """根据数据范围给出三个建议主刻度，仅用于提示用户。"""
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return [0.0, 0.5, 1.0]

    if abs(vmax - vmin) < 1e-12:
        delta = max(abs(vmin) * 0.05, 0.01)
        vmin -= delta
        vmax += delta

    return [float(v) for v in np.linspace(vmin, vmax, 3)]


def format_tick_suggestion(values):
    """把建议刻度格式化为简洁字符串。"""
    return " ".join(f"{value:.6g}" for value in values)


def ask_three_major_ticks(axis_name, data_min, data_max, suggested_ticks):
    """
    在终端中询问用户三个主刻度。

    直接按 Enter 时采用程序给出的建议值。
    """
    print(f"\n{axis_name} 数据范围：{data_min:.6g} 到 {data_max:.6g}")
    print(
        f"建议的三个主刻度："
        f"{format_tick_suggestion(suggested_ticks)}"
    )

    while True:
        user_text = input(
            f"请输入 {axis_name} 的三个主刻度，"
            f"从小到大排列，用空格分隔；"
            f"直接按 Enter 使用建议值："
        ).strip()

        if user_text == "":
            return list(suggested_ticks)

        values = parse_three_numbers(user_text)
        if values is not None:
            return values

        print("输入无效。必须输入三个严格递增的数字，例如：-1 0 1")



def plot_dual_y_figure(summary: pd.DataFrame, out_dir: Path):
    """
    绘制 xi=4 的双 Y 轴图（PRL / Nature 风格）。

    运行时依次询问：
        1. X 轴三个主刻度；
        2. 左 Y 轴三个主刻度；
        3. 右 Y 轴三个主刻度。

    每两个主刻度之间自动添加一个不显示数值的小刻度。
    坐标轴范围按用户输入的首尾主刻度向两端各增加 3% 空白。
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    mu_wide = pivot_metric(summary, "first_mu")

    # =========================
    # 计算 xi=4 的 Δμ
    # =========================
    delta_mu_df = pd.DataFrame(index=sorted(summary["corr"].unique()))

    xi = 4
    out_series = summary[
        (summary["xi"] == xi)
        & (summary["branch"] == "outbreak")
    ].set_index("corr")["first_mu"]

    ext_series = summary[
        (summary["xi"] == xi)
        & (summary["branch"] == "extinction")
    ].set_index("corr")["first_mu"]

    out_series = out_series.reindex(delta_mu_df.index)
    ext_series = ext_series.reindex(delta_mu_df.index)
    delta_mu_df[f"xi={xi} Δμ"] = out_series - ext_series

    # =========================
    # 汇总实际数据范围
    # =========================
    corr_values = np.asarray(delta_mu_df.index, dtype=float)
    finite_corr = corr_values[np.isfinite(corr_values)]

    if finite_corr.size:
        x_data_min = float(np.min(finite_corr))
        x_data_max = float(np.max(finite_corr))
    else:
        x_data_min, x_data_max = -1.0, 1.0

    left_values = []
    if "xi=4 outbreak" in mu_wide.columns:
        left_values.extend(mu_wide["xi=4 outbreak"].dropna().tolist())
    if "xi=4 extinction" in mu_wide.columns:
        left_values.extend(mu_wide["xi=4 extinction"].dropna().tolist())

    finite_left = np.asarray(left_values, dtype=float)
    finite_left = finite_left[np.isfinite(finite_left)]

    if finite_left.size:
        left_data_min = float(np.min(finite_left))
        left_data_max = float(np.max(finite_left))
    else:
        left_data_min, left_data_max = 0.0, 1.0

    right_values = np.asarray(
        delta_mu_df["xi=4 Δμ"].dropna().tolist(),
        dtype=float,
    )
    finite_right = right_values[np.isfinite(right_values)]

    if finite_right.size:
        right_data_min = float(np.min(finite_right))
        right_data_max = float(np.max(finite_right))
    else:
        right_data_min, right_data_max = 0.0, 1.0

    # =========================
    # 运行时询问三个坐标轴的主刻度
    # =========================
    x_suggested = [-1.0, 0.0, 1.0]
    left_suggested = suggest_three_ticks(left_data_min, left_data_max)
    right_suggested = suggest_three_ticks(right_data_min, right_data_max)

    print("\n================ 坐标轴主刻度设置 ================")
    print("每个坐标轴请输入三个主刻度。")
    print("程序会在相邻主刻度中间自动添加一个不显示数值的小刻度。")
    print("坐标范围会在首尾主刻度之外各增加 3% 空白。")

    x_ticks = ask_three_major_ticks(
        "X 轴",
        x_data_min,
        x_data_max,
        x_suggested,
    )
    left_ticks = ask_three_major_ticks(
        "左 Y 轴（First nonzero μ）",
        left_data_min,
        left_data_max,
        left_suggested,
    )
    right_ticks = ask_three_major_ticks(
        "右 Y 轴（Δμ）",
        right_data_min,
        right_data_max,
        right_suggested,
    )

    # =========================
    # 绘图
    # =========================
    fig, ax_left = plt.subplots(figsize=(7.2, 5.2))
    ax_right = ax_left.twinx()

    if "xi=4 outbreak" in mu_wide.columns:
        ax_left.plot(
            mu_wide.index,
            mu_wide["xi=4 outbreak"],
            color=COLOR_OUTBREAK,
            linestyle="-",
            marker="o",
            linewidth=2.5,
            markersize=6.2,
            markerfacecolor=COLOR_OUTBREAK,
            markeredgecolor=COLOR_OUTBREAK,
            markeredgewidth=0.8,
            label="outbreak",
        )

    if "xi=4 extinction" in mu_wide.columns:
        ax_left.plot(
            mu_wide.index,
            mu_wide["xi=4 extinction"],
            color=COLOR_EXTINCTION,
            linestyle="-",
            marker="s",
            linewidth=2.5,
            markersize=6.0,
            markerfacecolor=COLOR_EXTINCTION,
            markeredgecolor=COLOR_EXTINCTION,
            markeredgewidth=0.8,
            label="extinction",
        )

    ax_right.plot(
        delta_mu_df.index,
        delta_mu_df["xi=4 Δμ"],
        color=COLOR_DELTA,
        linestyle="-",
        marker="^",
        linewidth=2.6,
        markersize=6.5,
        markerfacecolor=COLOR_DELTA,
        markeredgecolor=COLOR_DELTA,
        markeredgewidth=0.8,
        alpha=0.4,
        label=r"$\Delta\mu$",
    )

    # =========================
    # 坐标标题
    # =========================
    ax_left.set_xlabel("Correlation coefficient")
    ax_left.set_ylabel(r"First nonzero $\mu$")
    ax_right.set_ylabel(r"$\Delta\mu$")

    # =========================
    # 以用户输入的首尾主刻度为基准，加入 3% 空白
    # =========================
    ax_left.set_xlim(*add_padding(x_ticks[0], x_ticks[-1]))
    ax_left.set_ylim(*add_padding(left_ticks[0], left_ticks[-1]))
    ax_right.set_ylim(*add_padding(right_ticks[0], right_ticks[-1]))

    # 三个主刻度 + 两个不显示数值的小刻度
    apply_three_tick_style(
        ax_left,
        x_ticks=x_ticks,
        y_ticks=left_ticks,
    )
    apply_three_tick_style(
        ax_right,
        y_ticks=right_ticks,
    )

    # 左轴主刻度朝内，只显示左侧刻度
    ax_left.tick_params(
        axis="y",
        which="major",
        direction="in",
        length=6.0,
        width=1.1,
        labelsize=11,
        left=True,
        right=False,
    )
    ax_left.tick_params(
        axis="y",
        which="minor",
        direction="in",
        length=3.2,
        width=0.9,
        left=True,
        right=False,
        labelleft=False,
    )

    # 右轴刻度朝内，只显示右侧刻度
    ax_right.tick_params(
        axis="y",
        which="major",
        direction="in",
        length=6.0,
        width=1.1,
        labelsize=11,
        left=False,
        right=True,
    )
    ax_right.tick_params(
        axis="y",
        which="minor",
        direction="in",
        length=3.2,
        width=0.9,
        left=False,
        right=True,
        labelright=False,
    )

    # X 轴刻度朝内，不在顶部重复显示刻度
    ax_left.tick_params(
        axis="x",
        which="major",
        direction="in",
        length=6.0,
        width=1.1,
        labelsize=11,
        bottom=True,
        top=False,
    )
    ax_left.tick_params(
        axis="x",
        which="minor",
        direction="in",
        length=3.2,
        width=0.9,
        bottom=True,
        top=False,
        labelbottom=False,
    )

    # 去除背景网格
    ax_left.grid(False)
    ax_right.grid(False)

    # =========================
    # 完整四边线框
    # =========================
    # 左坐标轴负责：左、下、上三条边
    for side in ["left", "bottom", "top"]:
        ax_left.spines[side].set_visible(True)
        ax_left.spines[side].set_linewidth(1.1)
        ax_left.spines[side].set_color("black")

    # 右坐标轴负责：右边
    ax_right.spines["right"].set_visible(True)
    ax_right.spines["right"].set_linewidth(1.1)
    ax_right.spines["right"].set_color("black")

    # 避免双 Y 轴重复叠画其余边框
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)
    ax_right.spines["top"].set_visible(False)

    # =========================
    # 图例
    # =========================
    left_handles, left_labels = ax_left.get_legend_handles_labels()
    right_handles, right_labels = ax_right.get_legend_handles_labels()

    legend = ax_left.legend(
        left_handles + right_handles,
        left_labels + right_labels,
        loc="upper left",
        frameon=True,
        fontsize=10.5,
        borderpad=0.45,
        handlelength=2.0,
        labelspacing=0.45,
    )
    legend.get_frame().set_edgecolor("0.75")
    legend.get_frame().set_linewidth(0.8)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_alpha(1.0)

    fig.tight_layout()

    fig.savefig(
        out_dir / "fig_dual_y_er_xi4_manual_ticks_full_frame.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        out_dir / "fig_dual_y_er_xi4_manual_ticks_full_frame.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # =========================
    # 输出数据表
    # =========================
    mu_wide.to_csv(
        out_dir / "corr_lattice_first_mu_wide_xi4.csv",
        encoding="utf-8-sig",
    )
    delta_mu_df.to_csv(
        out_dir / "corr_lattice_delta_mu_xi4.csv",
        encoding="utf-8-sig",
    )


def main():
    print(f"[INFO] 数据目录: {BASE_DIR}")

    summary = collect_data()

    out_dir = _SIMULATION_DIR / "corr_lattice_figures_xi4_manual_ticks_full_frame"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "corr_lattice_summary_xi4.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    plot_dual_y_figure(summary, out_dir)

    print("[DONE] xi=4 双 Y 轴图绘制完成。")
    print(f"[DONE] 汇总表: {summary_path}")
    print(f"[DONE] 图片目录: {out_dir}")


if __name__ == "__main__":
    main()
