import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.ticker import MultipleLocator


# ============================================================
# 使用方法：
# 分布图A.py 和 data 文件夹放在同一目录下
#
# 目录结构：
# R_plot_package/
# ├── 分布图A.py
# └── data/
#     ├── mu_1.000_range_0.000_2.000.csv
#     ├── mu_1.0_range_0.0_2.0_left_skew.csv
#     ├── mu_1.0_range_0.0_2.0_right_skew.csv
#     └── mu_1.0_range_0.0_2.0_uniform.csv
#
# 运行：
# python 分布图A.py
# ============================================================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

FILES = {
    r"Normal ($\sigma=1/3$)": os.path.join(DATA_DIR, "mu_1.000_range_0.000_2.000.csv"),
    "Left-peaked": os.path.join(DATA_DIR, "mu_1.0_range_0.0_2.0_left_skew.csv"),
    "Right-peaked": os.path.join(DATA_DIR, "mu_1.0_range_0.0_2.0_right_skew.csv"),
    "Uniform": os.path.join(DATA_DIR, "mu_1.0_range_0.0_2.0_uniform.csv"),
}

# 颜色设置
COLORS = {
    r"Normal ($\sigma=1/3$)": "#2C7FB8",
    "Left-peaked": "#9ECAE1",
    "Right-peaked": "#41B6C4",
    "Uniform": "#7A0177",
    "text_black": "#222222",
}

# KDE 平滑程度
BW_ADJUST = {
    r"Normal ($\sigma=1/3$)": 1.20,
    "Left-peaked": 1.55,
    "Right-peaked": 1.55,
}


def read_r_values(path):
    """
    读取单列 csv 数据，并保留 R ∈ [0,2]。
    """
    data = pd.read_csv(path, header=None).iloc[:, 0].astype(float).to_numpy()
    data = data[np.isfinite(data)]
    data = data[(data >= 0.0) & (data <= 2.0)]
    return data


def normalized_kde_on_0_2(values, x_grid, bw_adjust=1.0):
    """
    计算 KDE，并重新归一化，使其在 [0,2] 上积分为 1。
    """
    kde = gaussian_kde(values)
    kde.set_bandwidth(kde.factor * bw_adjust)

    y = kde(x_grid)
    area = np.trapezoid(y, x_grid)

    if area <= 0:
        raise ValueError("KDE area is non-positive. Please check input data.")

    return y / area


def draw_multicolor_mean_line(ax, x, y_min, y_max, colors, linewidth=1.6):
    """
    在同一个 x 位置绘制多颜色分段虚线。
    """
    n_segments = 90
    ys = np.linspace(y_min, y_max, n_segments + 1)

    for i in range(n_segments):
        if i % 2 == 0:  # 偶数段画线，奇数段留空
            color = colors[(i // 2) % len(colors)]
            ax.plot(
                [x, x],
                [ys[i], ys[i + 1]],
                color=color,
                linewidth=linewidth,
                solid_capstyle="butt",
                zorder=20,
            )


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 18,
    })

    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=300)

    x_grid = np.linspace(0.0, 2.0, 1000)
    bins = np.linspace(0.0, 2.0, 51)

    for label, file_path in FILES.items():
        r_values = read_r_values(file_path)
        color = COLORS[label]
        mean_r = np.mean(r_values)

        # 直方图
        ax.hist(
            r_values,
            bins=bins,
            density=True,
            alpha=0.16,
            color=color,
            edgecolor="white",
            linewidth=0.6,
        )

        # KDE / 理论密度
        if label == "Uniform":
            y_grid = np.ones_like(x_grid) * 0.5
        else:
            y_grid = normalized_kde_on_0_2(
                r_values,
                x_grid,
                bw_adjust=BW_ADJUST[label]
            )

        ax.plot(
            x_grid,
            y_grid,
            color=color,
            linewidth=2.5,
            label=label,
            zorder=10,
        )

        print(f"{label:25s} mean = {mean_r:.10f}, area = {np.trapezoid(y_grid, x_grid):.10f}")

    # 多颜色 μ = 1 虚线
    draw_multicolor_mean_line(
        ax,
        x=1.0,
        y_min=0.0,
        y_max=1.40,
        colors=[
            COLORS[r"Normal ($\sigma=1/3$)"],
            COLORS["Left-peaked"],
            COLORS["Right-peaked"],
            COLORS["Uniform"],
        ],
        linewidth=1.6,
    )

    # 顶部文字
    ax.text(
        1.0,
        1.42,
        r"$\mu = 1.0$",
        ha="center",
        va="bottom",
        fontsize=20,
        color=COLORS["text_black"],
    )

    # 坐标轴范围
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 1.5)

    # 坐标轴标签
    ax.set_xlabel("R", fontsize=24)
    ax.set_ylabel("Density", fontsize=24)

    # 主刻度
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])

    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_yticklabels(["0", "0.5", "1", "1.5"])

    # 主刻度定位
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    # 小刻度定位：在主刻度之间加入小刻度短线
    ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))

    # 主刻度样式
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        labelsize=18,
        length=6,
        width=1.0,
        top=False,
        right=False,
    )

    # 小刻度样式（只显示短线，不显示数值）
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
        top=False,
        right=False,
    )

    # 图例
    legend = ax.legend(loc="upper right", frameon=True, fontsize=16)
    legend.get_frame().set_alpha(0.95)

    # 边框
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    fig.tight_layout()

    # 保存
    png_path = os.path.join(BASE_DIR, "R_distribution_overlay_groupA_minorTicks.png")
    pdf_path = os.path.join(BASE_DIR, "R_distribution_overlay_groupA_minorTicks.pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()