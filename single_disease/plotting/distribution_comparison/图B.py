import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter


# ============================================================
# 使用方法：
# 将本代码放在 Ri_variance_outbreak_cross_slope_summary.csv 同目录下
#
# 运行：
# python plot_stdRi_dualY.py
# ============================================================


CSV_FILE = "Ri_variance_outbreak_cross_slope_summary.csv"

# σ=0 的分布文件夹名
SIGMA0_NAME = "scan_mu_truncnorm_sigma_0"

OUTPUT_PNG = "stdRi_dualY_outbreak_slope_manual_ticks.png"
OUTPUT_PDF = "stdRi_dualY_outbreak_slope_manual_ticks.pdf"


# ============================================================
# 坐标轴留白比例
# 数值越大，坐标轴边缘空白越多
# ============================================================

X_PAD_RATIO = 0.06
Y1_PAD_RATIO = 0.04
Y2_PAD_RATIO = 0.04


LABEL_MAP = {
    "scan_mu_truncnorm_sigma_0": r"$\sigma=0$",
    "scan_mu_truncnorm_sigma_0p333": r"Normal $(\sigma=1/3)$",
    "left_skew": "Left-peaked",
    "right_skew": "Right-peaked",
    "uniform": "Uniform",
}

COLOR_MAP = {
    "scan_mu_truncnorm_sigma_0": "#222222",
    "scan_mu_truncnorm_sigma_0p333": "#2C7FB8",
    "left_skew": "#9ECAE1",
    "right_skew": "#41B6C4",
    "uniform": "#7A0177",
}

MARKER_OUTBREAK = "o"   # 圆形：Δμc
MARKER_LEFT = "^"       # 三角形：left_abs_slope_near_cross
MARKER_RIGHT = "s"      # 方块：right_abs_slope_near_cross


def input_tick_list(prompt_text):
    """
    手动输入主刻度。
    支持：
    0.1,0.2,0.3
    或：
    0.1 0.2 0.3
    """
    while True:
        user_input = input(prompt_text).strip()

        if not user_input:
            print("输入不能为空，请重新输入。")
            continue

        parts = re.split(r"[,\s]+", user_input)

        try:
            ticks = [float(x) for x in parts if x != ""]
        except ValueError:
            print("输入格式错误，请输入数字，用逗号或空格分隔。")
            continue

        if len(ticks) < 2:
            print("至少需要输入两个刻度值。")
            continue

        ticks = sorted(ticks)
        return ticks


def input_minor_number():
    """
    输入每两个主刻度之间的小刻度数量。
    """
    while True:
        user_input = input(
            "请输入每两个主刻度之间的小刻度数量，例如 1 表示中间加一个小刻度，直接回车默认为 1："
        ).strip()

        if user_input == "":
            return 1

        try:
            n = int(user_input)
        except ValueError:
            print("请输入整数。")
            continue

        if n < 0:
            print("小刻度数量不能为负数。")
            continue

        return n


def find_column(df, candidates):
    """
    自动寻找列名，避免大小写不一致。
    """
    lower_cols = {str(c).lower(): c for c in df.columns}

    for name in candidates:
        if name.lower() in lower_cols:
            return lower_cols[name.lower()]

    raise ValueError(
        f"Cannot find column from {candidates}. "
        f"Available columns are: {list(df.columns)}"
    )


def get_minor_ticks_from_major(major_ticks, n_minor_between=1):
    """
    根据主刻度生成小刻度。
    小刻度不显示数值。
    """
    major_ticks = np.asarray(major_ticks, dtype=float)
    minor_ticks = []

    if n_minor_between <= 0:
        return minor_ticks

    for left, right in zip(major_ticks[:-1], major_ticks[1:]):
        inner_ticks = np.linspace(left, right, n_minor_between + 2)[1:-1]
        minor_ticks.extend(inner_ticks)

    return minor_ticks


def apply_manual_ticks_with_minor(ax, axis, major_ticks, n_minor_between=1):
    """
    设置手动主刻度，并在主刻度之间加入小刻度。
    """
    minor_ticks = get_minor_ticks_from_major(
        major_ticks,
        n_minor_between=n_minor_between,
    )

    if axis == "x":
        ax.xaxis.set_major_locator(FixedLocator(major_ticks))
        ax.xaxis.set_minor_locator(FixedLocator(minor_ticks))
        ax.xaxis.set_minor_formatter(NullFormatter())

    elif axis == "y":
        ax.yaxis.set_major_locator(FixedLocator(major_ticks))
        ax.yaxis.set_minor_locator(FixedLocator(minor_ticks))
        ax.yaxis.set_minor_formatter(NullFormatter())

    else:
        raise ValueError("axis must be 'x' or 'y'")


def padded_limits(ticks, pad_ratio):
    """
    根据用户输入的主刻度范围，自动扩展坐标轴范围。
    """
    ticks = np.asarray(ticks, dtype=float)
    v_min = np.min(ticks)
    v_max = np.max(ticks)
    span = v_max - v_min

    if span == 0:
        span = abs(v_min) if v_min != 0 else 1.0

    pad = span * pad_ratio

    return v_min - pad, v_max + pad


def main():
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"Cannot find file: {CSV_FILE}")

    print("\n========== 手动输入坐标轴主刻度 ==========")
    print("输入格式示例：0.30,0.35,0.40,0.45")
    print("也可以输入：0.30 0.35 0.40 0.45\n")

    X_MAJOR_TICKS = input_tick_list(
        "请输入 X 轴主刻度 Std(Ri)："
    )

    Y1_MAJOR_TICKS = input_tick_list(
        "请输入左 Y 轴主刻度 Δμc："
    )

    Y2_MAJOR_TICKS = input_tick_list(
        "请输入右 Y 轴主刻度 slope："
    )

    N_MINOR_BETWEEN = input_minor_number()

    print("\n========== 使用的刻度 ==========")
    print("X_MAJOR_TICKS =", X_MAJOR_TICKS)
    print("Y1_MAJOR_TICKS =", Y1_MAJOR_TICKS)
    print("Y2_MAJOR_TICKS =", Y2_MAJOR_TICKS)
    print("N_MINOR_BETWEEN =", N_MINOR_BETWEEN)
    print("================================\n")

    df = pd.read_csv(CSV_FILE)

    distribution_col = find_column(df, ["distribution"])
    std_col = find_column(df, ["Std_Ri", "std_Ri"])
    outbreak_col = find_column(df, ["outbreak_mu"])
    left_slope_col = find_column(df, ["left_abs_slope_near_cross"])
    right_slope_col = find_column(df, ["right_abs_slope_near_cross"])

    for col in [std_col, outbreak_col, left_slope_col, right_slope_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    sigma0_rows = df[df[distribution_col] == SIGMA0_NAME]

    if sigma0_rows.empty:
        raise ValueError(
            f"Cannot find sigma=0 row: {SIGMA0_NAME}. "
            f"Available distributions: {df[distribution_col].tolist()}"
        )

    sigma0_outbreak_mu = sigma0_rows.iloc[0][outbreak_col]

    if pd.isna(sigma0_outbreak_mu):
        raise ValueError("sigma=0 outbreak_mu is NaN. Please check your csv file.")

    valid_names = [
        "scan_mu_truncnorm_sigma_0p333",
        "left_skew",
        "right_skew",
        "uniform",
    ]

    plot_df = df[
        (df[distribution_col] != SIGMA0_NAME) &
        (df[distribution_col].isin(valid_names))
    ].copy()

    # 左Y轴：
    # Δμc = μc_sigma0 - μc_dist
    # 分布越早爆发，Δμc 越大
    plot_df["delta_mu_c"] = sigma0_outbreak_mu - plot_df[outbreak_col]

    plot_df = plot_df.sort_values(std_col).reset_index(drop=True)

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 16,
    })

    fig, ax1 = plt.subplots(figsize=(9.0, 6.5), dpi=300)
    ax2 = ax1.twinx()

    # ========================================================
    # 左Y轴：Δμc，圆形
    # ========================================================
    for _, row in plot_df.iterrows():
        name = row[distribution_col]
        x = row[std_col]
        y = row["delta_mu_c"]

        ax1.scatter(
            x,
            y,
            s=90,
            marker=MARKER_OUTBREAK,
            color=COLOR_MAP.get(name, "#666666"),
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )

    # ========================================================
    # 右Y轴：left_abs_slope_near_cross，三角形
    # ========================================================
    for _, row in plot_df.iterrows():
        name = row[distribution_col]
        x = row[std_col]
        y = row[left_slope_col]

        ax2.scatter(
            x,
            y,
            s=90,
            marker=MARKER_LEFT,
            color=COLOR_MAP.get(name, "#666666"),
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )

    # ========================================================
    # 右Y轴：right_abs_slope_near_cross，方块
    # ========================================================
    for _, row in plot_df.iterrows():
        name = row[distribution_col]
        x = row[std_col]
        y = row[right_slope_col]

        ax2.scatter(
            x,
            y,
            s=90,
            marker=MARKER_RIGHT,
            color=COLOR_MAP.get(name, "#666666"),
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )

    # 同一分布三个点的辅助竖线
    for _, row in plot_df.iterrows():
        x = row[std_col]
        ax1.axvline(
            x,
            color="gray",
            linestyle=":",
            linewidth=0.8,
            alpha=0.25,
            zorder=1,
        )

    # ========================================================
    # 坐标轴标签
    # ========================================================
    ax1.set_xlabel(r"$\mathrm{Std}(R_i)$", fontsize=22)

    ax1.set_ylabel(
        r"$\Delta \mu_c = \mu_c^{\sigma=0}-\mu_c^{\mathrm{dist}}$",
        fontsize=20,
        color="#222222",
    )

    ax2.set_ylabel(
        r"Near-crossing separation slope",
        fontsize=20,
        color="#222222",
    )

    # ========================================================
    # 手动主刻度 + 小刻度
    # ========================================================
    apply_manual_ticks_with_minor(
        ax1,
        axis="x",
        major_ticks=X_MAJOR_TICKS,
        n_minor_between=N_MINOR_BETWEEN,
    )

    apply_manual_ticks_with_minor(
        ax1,
        axis="y",
        major_ticks=Y1_MAJOR_TICKS,
        n_minor_between=N_MINOR_BETWEEN,
    )

    apply_manual_ticks_with_minor(
        ax2,
        axis="y",
        major_ticks=Y2_MAJOR_TICKS,
        n_minor_between=N_MINOR_BETWEEN,
    )

    # ========================================================
    # 坐标轴范围：在你输入的主刻度范围基础上额外留白
    # ========================================================
    x_min, x_max = padded_limits(X_MAJOR_TICKS, X_PAD_RATIO)
    y1_min, y1_max = padded_limits(Y1_MAJOR_TICKS, Y1_PAD_RATIO)
    y2_min, y2_max = padded_limits(Y2_MAJOR_TICKS, Y2_PAD_RATIO)

    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y1_min, y1_max)
    ax2.set_ylim(y2_min, y2_max)

    # 主刻度
    ax1.tick_params(
        axis="both",
        which="major",
        direction="in",
        labelsize=15,
        length=6,
        width=1.0,
        top=False,
        right=False,
    )

    ax2.tick_params(
        axis="y",
        which="major",
        direction="in",
        labelsize=15,
        length=6,
        width=1.0,
        right=True,
    )

    # 小刻度，只显示短线，不显示数值
    ax1.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
        top=False,
        right=False,
    )

    ax2.tick_params(
        axis="y",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
        right=True,
    )

    # y=0 参考线
    ax1.axhline(
        0,
        color="#222222",
        linestyle="--",
        linewidth=1.0,
        alpha=0.6,
        zorder=1,
    )

    # ========================================================
    # 图例
    # ========================================================
    color_handles = []
    for name in valid_names:
        if name in plot_df[distribution_col].values:
            color_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    markersize=8,
                    markerfacecolor=COLOR_MAP[name],
                    markeredgecolor="black",
                    label=LABEL_MAP.get(name, name),
                )
            )

    marker_handles = [
        Line2D(
            [0],
            [0],
            marker=MARKER_OUTBREAK,
            linestyle="None",
            color="black",
            markersize=8,
            label=r"$\Delta \mu_c$",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKER_LEFT,
            linestyle="None",
            color="black",
            markersize=8,
            label="Left slope",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKER_RIGHT,
            linestyle="None",
            color="black",
            markersize=8,
            label="Right slope",
        ),
    ]

    # ========================================================
    # 图例放在图外右侧，避免遮挡数据
    # ========================================================
    legend1 = ax1.legend(
        handles=color_handles,
        loc="upper left",
        bbox_to_anchor=(1.20, 1.00),
        frameon=True,
        fontsize=12,
        title="Distribution",
        title_fontsize=13,
        borderaxespad=0.0,
    )

    ax1.add_artist(legend1)

    legend2 = ax1.legend(
        handles=marker_handles,
        loc="upper left",
        bbox_to_anchor=(1.20, 0.55),
        frameon=True,
        fontsize=12,
        title="Quantity",
        title_fontsize=13,
        borderaxespad=0.0,
    )

    for spine in ax1.spines.values():
        spine.set_linewidth(1.0)

    for spine in ax2.spines.values():
        spine.set_linewidth(1.0)

    # 给右侧图例留空间
    fig.subplots_adjust(right=0.70)

    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", facecolor="white")

    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")

    plt.show()


if __name__ == "__main__":
    main()