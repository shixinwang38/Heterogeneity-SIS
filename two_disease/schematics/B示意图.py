# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import (
    Circle,
    Ellipse,
    Rectangle,
    FancyBboxPatch,
    FancyArrowPatch
)
from matplotlib.lines import Line2D


# ============================================================
# 1. 输出路径
# ============================================================
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "local_bottleneck_schematic_4parts"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# 2. 全局绘图参数
# ============================================================
DPI = 400

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "stix"

plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# 3. 颜色
# ============================================================
BLUE_DARK = "#2452A4"
BLUE_MID = "#4878C2"
BLUE_LIGHT = "#A8C8E8"

ORANGE_DARK = "#E64B19"
ORANGE_MID = "#F47A22"
ORANGE_LIGHT = "#FDB863"

GRAY_NODE = "#A6A6A6"
GRAY_EDGE = "#C7C7C7"
GRAY_DASH = "#7F7F7F"

BLACK = "#000000"
WHITE = "#FFFFFF"


# ============================================================
# 4. 通用保存函数
# ============================================================
def save_figure(fig, basename):

    png_path = os.path.join(
        OUTPUT_DIR,
        basename + ".png"
    )

    pdf_path = os.path.join(
        OUTPUT_DIR,
        basename + ".pdf"
    )

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
        transparent=False
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
        transparent=False
    )

    plt.close(fig)

    print("[Saved]", png_path)
    print("[Saved]", pdf_path)


# ============================================================
# 5. 通用节点函数
# ============================================================
def draw_node(
    ax,
    x,
    y,
    radius=0.13,
    facecolor=WHITE,
    edgecolor=BLACK,
    linewidth=0.8,
    zorder=5
):

    node = Circle(
        (x, y),
        radius=radius,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder
    )

    ax.add_patch(node)


# ============================================================
# 6. 通用箭头
# ============================================================
def draw_arrow(
    ax,
    start,
    end,
    color=BLACK,
    linewidth=2.0,
    mutation_scale=15,
    zorder=5
):

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=color,
        zorder=zorder
    )

    ax.add_patch(arrow)


# ============================================================
# 7. 图1：lattice local neighborhood
# ============================================================
def draw_lattice_local_neighborhood():

    fig, ax = plt.subplots(
        figsize=(5.8, 6.2)
    )

    ax.set_xlim(
        -0.5,
        5.5
    )

    ax.set_ylim(
        -0.7,
        6.8
    )

    ax.axis("off")


    # --------------------------------------------------------
    # 标题
    # --------------------------------------------------------
    ax.text(
        2.5,
        6.55,
        r"Local neighborhood $C_u$",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold"
    )


    # ========================================================
    # Disease A
    # ========================================================
    ax.text(
        1.9,
        5.65,
        "Disease A",
        color=BLUE_DARK,
        fontsize=17,
        fontweight="bold",
        ha="center"
    )


    # 3 × 3 格点坐标
    xs = [
        0.7,
        1.7,
        2.7
    ]

    ys_A = [
        5.15,
        4.55,
        3.95
    ]


    # --------------------------------------------------------
    # lattice 边
    # --------------------------------------------------------
    for y in ys_A:

        ax.plot(
            [xs[0], xs[-1]],
            [y, y],
            color="#BFBFBF",
            linewidth=1.15,
            zorder=1
        )


    for x in xs:

        ax.plot(
            [x, x],
            [ys_A[-1], ys_A[0]],
            color="#BFBFBF",
            linewidth=1.15,
            zorder=1
        )


    A_colors = [
        [BLUE_LIGHT, BLUE_LIGHT, BLUE_LIGHT],
        [BLUE_MID, WHITE, BLUE_MID],
        [BLUE_LIGHT, BLUE_LIGHT, BLUE_LIGHT],
    ]


    for i, y in enumerate(
        ys_A
    ):

        for j, x in enumerate(
            xs
        ):

            if (
                i == 1
                and
                j == 1
            ):

                draw_node(
                    ax,
                    x,
                    y,
                    radius=0.16,
                    facecolor=WHITE,
                    edgecolor=BLACK,
                    linewidth=1.6
                )

                ax.text(
                    x,
                    y,
                    r"$u$",
                    fontsize=17,
                    ha="center",
                    va="center",
                    fontstyle="italic",
                    zorder=8
                )

            else:

                draw_node(
                    ax,
                    x,
                    y,
                    radius=0.16,
                    facecolor=A_colors[i][j],
                    edgecolor=BLACK,
                    linewidth=0.7
                )


    # R_A 标签
    ax.text(
        3.2,
        4.55,
        r"$\bar{R}_{A,C_u}$",
        color=BLUE_DARK,
        fontsize=22,
        va="center"
    )


    # ========================================================
    # Disease B
    # ========================================================
    ax.text(
        1.9,
        3.20,
        "Disease B",
        color=ORANGE_DARK,
        fontsize=17,
        fontweight="bold",
        ha="center"
    )


    ys_B = [
        2.75,
        2.15,
        1.55
    ]


    for y in ys_B:

        ax.plot(
            [xs[0], xs[-1]],
            [y, y],
            color="#BFBFBF",
            linewidth=1.15,
            zorder=1
        )


    for x in xs:

        ax.plot(
            [x, x],
            [ys_B[-1], ys_B[0]],
            color="#BFBFBF",
            linewidth=1.15,
            zorder=1
        )


    B_colors = [
        [ORANGE_LIGHT, ORANGE_MID, ORANGE_DARK],
        [ORANGE_DARK, WHITE, ORANGE_DARK],
        [ORANGE_LIGHT, ORANGE_MID, ORANGE_LIGHT],
    ]


    for i, y in enumerate(
        ys_B
    ):

        for j, x in enumerate(
            xs
        ):

            if (
                i == 1
                and
                j == 1
            ):

                draw_node(
                    ax,
                    x,
                    y,
                    radius=0.16,
                    facecolor=WHITE,
                    edgecolor=BLACK,
                    linewidth=1.6
                )

                ax.text(
                    x,
                    y,
                    r"$u$",
                    fontsize=17,
                    ha="center",
                    va="center",
                    fontstyle="italic",
                    zorder=8
                )

            else:

                draw_node(
                    ax,
                    x,
                    y,
                    radius=0.16,
                    facecolor=B_colors[i][j],
                    edgecolor=BLACK,
                    linewidth=0.7
                )


    ax.text(
        3.2,
        2.15,
        r"$\bar{R}_{B,C_u}$",
        color=ORANGE_DARK,
        fontsize=22,
        va="center"
    )


    # ========================================================
    # C_u bracket
    # ========================================================
    bracket_y = 0.95

    ax.plot(
        [0.35, 3.05],
        [bracket_y, bracket_y],
        color=BLACK,
        linewidth=1.3
    )

    ax.plot(
        [0.35, 0.35],
        [bracket_y, bracket_y + 0.15],
        color=BLACK,
        linewidth=1.3
    )

    ax.plot(
        [3.05, 3.05],
        [bracket_y, bracket_y + 0.15],
        color=BLACK,
        linewidth=1.3
    )

    ax.text(
        1.7,
        0.60,
        r"$C_u$",
        fontsize=24,
        ha="center"
    )


    save_figure(
        fig,
        "01_lattice_local_neighborhood"
    )


# ============================================================
# 8. 图2：ER local neighborhood
# ============================================================
# ============================================================
# 图2：优化后的 ER local neighborhood
# <k> = 4
# N_local = 12
# M_local = 24
# 因此 2M/N = 4
# ============================================================
# ============================================================
# 优化后的 ER local neighborhood
#
# 邻域规则：
# C_u = {v : shortest-path distance d(u,v) <= 3}
#
# 0-hop : center u
# 1-hop : 4 nodes
# 2-hop : 8 nodes
# 3-hop : 12 nodes
#
# schematic:
# N = 25
# M = 50
# <k> = 2M/N = 4
# ============================================================
# ============================================================
# 图2：ER local neighborhood
#
# ER 网络平均度：
# <k> = 4
#
# 局部邻域定义：
# C_u = {v : d(u,v) <= 3}
#
# d(u,v) 为 ER 网络中的最短路径距离
#
# 0-hop : 中心节点 u
# 1-hop : 4 个节点
# 2-hop : 8 个节点
# 3-hop : 12 个节点
#
# 示意网络：
# N = 25
# M = 50
# <k> = 2M/N = 4
# ============================================================
# ============================================================
# 简化版 ER 局部邻域示意图
#
# 目的：
# 只用 1-hop + 2-hop 展示 ER 中
# “基于最短路径的局部邻域”概念
#
# 注意：
# 如果实际计算使用 radius-3，
# 此图只是 topology illustration，
# 不应写成实际计算的 C_u = d<=2
# ============================================================
def draw_er_local_neighborhood():

    fig, ax = plt.subplots(
        figsize=(6.6, 6.6)
    )

    ax.set_xlim(-3.0, 3.8)
    ax.set_ylim(-3.7, 4.1)
    ax.axis("off")

    # ========================================================
    # 1. 标题
    # ========================================================
    ax.text(
        0.0,
        3.82,
        r"Shortest-path neighborhood",
        fontsize=18,
        fontweight="bold",
        ha="center",
        va="center"
    )

    ax.text(
        0.0,
        3.45,
        r"ER network: $\langle k\rangle=4$",
        fontsize=12.5,
        color="#555555",
        ha="center",
        va="center"
    )

    # ========================================================
    # 2. 节点编号
    #
    # center : 0
    # 1-hop  : 1--4
    # 2-hop  : 5--12
    # ========================================================
    center = 0

    hop1 = [1, 2, 3, 4]

    hop2 = [
        5, 6,
        7, 8,
        9, 10,
        11, 12
    ]

    # ========================================================
    # 3. 网络边
    #
    # 重要：
    # center 只直接连接 hop1
    # 因此 hop2 的最短距离严格为 2
    # ========================================================
    edges = [

        # center -> 1-hop
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),

        # 1-hop -> 2-hop
        (1, 5),
        (1, 6),

        (2, 7),
        (2, 8),

        (3, 9),
        (3, 10),

        (4, 11),
        (4, 12),

        # 1-hop 内部少量连接
        (1, 2),
        (2, 3),
        (3, 4),

        # 2-hop 内部随机式连接
        (5, 7),
        (7, 9),
        (9, 11),
        (11, 12),
        (12, 10),
        (10, 8),
        (8, 6),
    ]

    # ========================================================
    # 4. 固定的简洁布局
    # ========================================================
    def make_positions(center_y):

        pos = {
            0: (0.0, center_y)
        }

        # ----------------------------------------------------
        # 1-hop：离中心较近
        # ----------------------------------------------------
        angle1 = np.deg2rad(
            [35, 145, 215, 325]
        )

        for node, theta in zip(
            hop1,
            angle1
        ):
            r = 0.72

            pos[node] = (
                r * np.cos(theta),
                center_y
                + 0.72 * r * np.sin(theta)
            )

        # ----------------------------------------------------
        # 2-hop：外层
        # ----------------------------------------------------
        angle2 = np.deg2rad(
            [
                8,
                50,
                95,
                140,
                188,
                230,
                275,
                320
            ]
        )

        for node, theta in zip(
            hop2,
            angle2
        ):
            r = 1.55

            pos[node] = (
                r * np.cos(theta),
                center_y
                + 0.70 * r * np.sin(theta)
            )

        return pos

    # ========================================================
    # 5. 单层绘制
    # ========================================================
    def draw_layer(
        center_y,
        disease_name,
        dark_color,
        mid_color,
        light_color,
        r_label
    ):

        pos = make_positions(
            center_y
        )

        # ----------------------------------------------------
        # Disease 标题
        # ----------------------------------------------------
        ax.text(
            0.0,
            center_y + 1.55,
            disease_name,
            fontsize=17,
            fontweight="bold",
            color=dark_color,
            ha="center",
            va="center",
            zorder=10
        )

        # ====================================================
        # 6. 1-hop 虚线
        # ====================================================
        inner = Ellipse(
            (0.0, center_y),

            width=1.75,
            height=1.28,

            facecolor="none",
            edgecolor="#B0B0B0",

            linewidth=0.9,

            linestyle=(0, (4, 3)),

            alpha=0.70,

            zorder=0
        )

        ax.add_patch(inner)

        # ====================================================
        # 7. 2-hop 外边界
        # ====================================================
        outer = Ellipse(
            (0.0, center_y),

            width=3.65,
            height=2.55,

            facecolor="none",
            edgecolor="#808080",

            linewidth=1.35,

            linestyle=(0, (5, 3)),

            alpha=0.95,

            zorder=0
        )

        ax.add_patch(outer)

        # ====================================================
        # 8. hop 标签
        # ====================================================
        ax.text(
            1.93,
            center_y + 0.48,
            "1-hop",
            fontsize=10.5,
            color="#888888",
            ha="left",
            va="center"
        )

        ax.text(
            1.93,
            center_y + 1.03,
            "2-hop",
            fontsize=10.5,
            color="#555555",
            fontweight="bold",
            ha="left",
            va="center"
        )

        # ====================================================
        # 9. 网络边
        # ====================================================
        for u, v in edges:

            x1, y1 = pos[u]
            x2, y2 = pos[v]

            ax.plot(
                [x1, x2],
                [y1, y2],

                color="#C8C8C8",

                linewidth=0.9,

                alpha=0.85,

                zorder=1
            )

        # ====================================================
        # 10. 节点颜色
        #
        # 深浅只表示 R_i 差异
        # 不表示 hop
        # ====================================================
        node_colors = {}

        # 1-hop
        node_colors[1] = dark_color
        node_colors[2] = mid_color
        node_colors[3] = dark_color
        node_colors[4] = mid_color

        # 2-hop
        node_colors[5] = light_color
        node_colors[6] = mid_color
        node_colors[7] = light_color
        node_colors[8] = light_color
        node_colors[9] = mid_color
        node_colors[10] = light_color
        node_colors[11] = mid_color
        node_colors[12] = light_color

        # ====================================================
        # 11. 普通节点
        # ====================================================
        for node in hop2 + hop1:

            x, y = pos[node]

            draw_node(
                ax,
                x,
                y,

                radius=0.115,

                facecolor=node_colors[node],

                edgecolor="#666666",

                linewidth=0.6,

                zorder=4
            )

        # ====================================================
        # 12. 中心节点 u
        # ====================================================
        x0, y0 = pos[0]

        draw_node(
            ax,
            x0,
            y0,

            radius=0.15,

            facecolor=WHITE,

            edgecolor=BLACK,

            linewidth=1.5,

            zorder=7
        )

        ax.text(
            x0,
            y0,

            r"$u$",

            fontsize=15,

            ha="center",
            va="center",

            zorder=8
        )

        # ====================================================
        # 13. C_u 和平均 R
        # ====================================================
        ax.text(
            2.02,
            center_y - 0.55,

            r"$C_u$",

            fontsize=20,

            color=BLACK,

            ha="left",
            va="center"
        )

        ax.text(
            1.98,
            center_y - 0.96,

            r_label,

            fontsize=19,

            color=dark_color,

            ha="left",
            va="center"
        )

    # ========================================================
    # 14. Disease A
    # ========================================================
    draw_layer(
        center_y=1.45,

        disease_name="Disease A",

        dark_color=BLUE_DARK,

        mid_color=BLUE_MID,

        light_color=BLUE_LIGHT,

        r_label=
            r"$\bar{R}_{A,C_u}$"
    )

    # ========================================================
    # 15. Disease B
    # ========================================================
    draw_layer(
        center_y=-1.55,

        disease_name="Disease B",

        dark_color=ORANGE_DARK,

        mid_color=ORANGE_MID,

        light_color=ORANGE_LIGHT,

        r_label=
            r"$\bar{R}_{B,C_u}$"
    )

    # ========================================================
    # 16. 保存
    # ========================================================
    save_figure(
        fig,
        "02_ER_local_neighborhood_simple_2hop"
    )


# ============================================================
# 9. 图3：Threshold comparison
# ============================================================
def draw_threshold_comparison():

    fig, ax = plt.subplots(
        figsize=(6.0, 6.0)
    )

    ax.set_xlim(
        0,
        6
    )

    ax.set_ylim(
        0,
        6
    )

    ax.axis("off")


    # --------------------------------------------------------
    # 标题
    # --------------------------------------------------------
    ax.text(
        3.0,
        5.72,
        "Threshold comparison",
        ha="center",
        fontsize=18,
        fontweight="bold"
    )


    # --------------------------------------------------------
    # threshold line
    # --------------------------------------------------------
    threshold_y = 3.0

    ax.plot(
        [
            1.3,
            4.6
        ],
        [
            threshold_y,
            threshold_y
        ],
        color=BLACK,
        linewidth=1.7,
        linestyle=(0, (5, 4))
    )


    ax.text(
        4.82,
        threshold_y,
        r"$R^{*}_{AB}$",
        fontsize=23,
        va="center"
    )


    # ========================================================
    # Disease A
    # ========================================================
    x_center = 3.0

    y_A = 4.35


    draw_node(
        ax,
        x_center,
        y_A,
        radius=0.13,
        facecolor=BLUE_DARK,
        edgecolor=BLUE_DARK,
        linewidth=1
    )


    ax.annotate(
        "",
        xy=(
            x_center,
            threshold_y + 0.05
        ),
        xytext=(
            x_center,
            y_A - 0.13
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color=BLUE_DARK,
            linewidth=2.0
        )
    )


    ax.text(
        3.18,
        3.60,
        r"$d_A$",
        color=BLUE_DARK,
        fontsize=22
    )


    ax.text(
        3.0,
        5.02,
        r"$d_A="
        r"\bar{R}_{A,C_u}"
        r"-R^{*}_{AB}$",
        color=BLUE_DARK,
        fontsize=22,
        ha="center"
    )


    # ========================================================
    # Disease B
    # ========================================================
    y_B = 1.55


    draw_node(
        ax,
        x_center,
        y_B,
        radius=0.13,
        facecolor=ORANGE_DARK,
        edgecolor=ORANGE_DARK,
        linewidth=1
    )


    ax.annotate(
        "",
        xy=(
            x_center,
            threshold_y - 0.05
        ),
        xytext=(
            x_center,
            y_B + 0.13
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color=ORANGE_DARK,
            linewidth=2.0
        )
    )


    ax.text(
        3.18,
        2.15,
        r"$d_B$",
        color=ORANGE_DARK,
        fontsize=22
    )


    ax.text(
        3.0,
        0.72,
        r"$d_B="
        r"\bar{R}_{B,C_u}"
        r"-R^{*}_{AB}$",
        color=ORANGE_DARK,
        fontsize=22,
        ha="center"
    )


    save_figure(
        fig,
        "03_threshold_comparison"
    )


# ============================================================
# 10. 图4：Bottleneck indicator
# ============================================================
def draw_bottleneck_indicator():

    fig, ax = plt.subplots(
        figsize=(6.0, 5.2)
    )

    ax.set_xlim(
        0,
        6
    )

    ax.set_ylim(
        0,
        5
    )

    ax.axis("off")


    # --------------------------------------------------------
    # 标题
    # --------------------------------------------------------
    ax.text(
        3.0,
        4.65,
        "Local bottleneck indicator",
        ha="center",
        fontsize=18,
        fontweight="bold"
    )


    # ========================================================
    # box
    # ========================================================
    box_x = 1.45
    box_y = 1.50

    box_w = 3.2
    box_h = 1.25


    box = FancyBboxPatch(
        (
            box_x,
            box_y
        ),
        box_w,
        box_h,
        boxstyle="round,pad=0.12",
        linewidth=1.4,
        edgecolor=BLACK,
        facecolor=WHITE,
        zorder=2
    )


    ax.add_patch(
        box
    )


    ax.text(
        box_x + box_w / 2,
        box_y + box_h / 2,
        r"$B^{AB}_u="
        r"\min(d_A,d_B)$",
        fontsize=25,
        ha="center",
        va="center",
        zorder=5
    )


    # ========================================================
    # d_A arrow
    # ========================================================
    ax.text(
        1.75,
        3.60,
        r"$d_A$",
        color=BLUE_DARK,
        fontsize=23,
        ha="center"
    )


    draw_arrow(
        ax,
        (
            1.75,
            3.38
        ),
        (
            2.45,
            2.82
        ),
        color=BLUE_DARK,
        linewidth=2.4,
        mutation_scale=17
    )


    # ========================================================
    # d_B arrow
    # ========================================================
    ax.text(
        4.25,
        3.60,
        r"$d_B$",
        color=ORANGE_DARK,
        fontsize=23,
        ha="center"
    )


    draw_arrow(
        ax,
        (
            4.25,
            3.38
        ),
        (
            3.55,
            2.82
        ),
        color=ORANGE_DARK,
        linewidth=2.4,
        mutation_scale=17
    )


    save_figure(
        fig,
        "04_bottleneck_indicator"
    )


# ============================================================
# 11. 主程序
# ============================================================
if __name__ == "__main__":

    draw_lattice_local_neighborhood()

    draw_er_local_neighborhood()

    draw_threshold_comparison()

    draw_bottleneck_indicator()

    print("\n全部绘制完成。")
    print("输出目录：")
    print(OUTPUT_DIR)