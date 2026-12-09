from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx

from matplotlib.patches import Polygon, Ellipse
from matplotlib.colors import LinearSegmentedColormap, Normalize


# ============================================================
# 1. 输出设置
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "duplex_network_figures_correspondence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 2. 可调参数
# ============================================================

# ---------- lattice ----------
LATTICE_ROWS = 7
LATTICE_COLS = 8

# 只选择少量代表性节点显示上下层对应关系
# 这些节点会添加连线、外圈和相同字母
LATTICE_ANCHOR_NODES = [
    (0, 0),
    (0, 3),
    (0, 7),
    (3, 1),
    (3, 6),
    (6, 4),
]

# ---------- ER ----------
ER_NODES = 20
ER_PROBABILITY = 0.13
ER_GRAPH_SEED = 12
ER_LAYOUT_SEED = 18

# ER 图中的代表性对应节点
ER_ANCHOR_NODES = [
    0,
    3,
    6,
    10,
    14,
    18,
]

# 对应节点标签
ANCHOR_LABELS = ["A", "B", "C", "D", "E", "F"]

# ---------- 节点和线 ----------
NODE_SIZE_LATTICE = 175
NODE_SIZE_ER = 205

INTRALAYER_LINEWIDTH = 1.00

# 层间连线比层内线稍明显
INTERLAYER_LINEWIDTH = 1.30
INTERLAYER_ALPHA = 0.90

# 对应节点外圈
ANCHOR_RING_SCALE = 1.48
ANCHOR_RING_LINEWIDTH = 1.45

# 是否显示对应节点字母
SHOW_ANCHOR_LABELS = True

# 是否显示平面和热点背景
SHOW_PLANES = True
SHOW_HEAT_GLOW = True


# ============================================================
# 3. 配色
# ============================================================
PLANE_FACE = "#fff8e9"
PLANE_EDGE = "#efb866"

EDGE_COLOR = "#38454f"
NODE_EDGE_COLOR = "#38454f"

INTERLAYER_COLOR = "#737373"
INTERLAYER_HALO_COLOR = "white"
ANCHOR_RING_COLOR = "#202830"

CMAP = LinearSegmentedColormap.from_list(
    "heterogeneity",
    [
        "#fff3cf",
        "#f5ce78",
        "#fb983f",
        "#f35a43",
        "#ca1f69",
    ],
)

NORM = Normalize(vmin=0.0, vmax=1.0)


# ============================================================
# 4. 通用函数
# ============================================================
def save_figure(fig, filename_base):
    """同时保存 PNG 和 PDF。"""

    png_path = OUTPUT_DIR / f"{filename_base}.png"
    pdf_path = OUTPUT_DIR / f"{filename_base}.pdf"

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

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def gaussian_field(x, y, xc, yc, sigma=0.22):
    """二维高斯热点。"""

    return np.exp(
        -(
            (x - xc) ** 2
            + (y - yc) ** 2
        )
        / (2.0 * sigma ** 2)
    )


def map_to_plane(xn, yn, origin, width, height, skew):
    """
    将 [0,1]×[0,1] 坐标映射到倾斜的平行四边形平面。
    """

    ox, oy = origin

    x = ox + width * xn + skew * yn
    y = oy + height * yn

    return x, y


def draw_plane(ax, origin, width, height, skew):
    """绘制网络所在的浅色平面。"""

    ox, oy = origin

    vertices = np.array([
        [ox, oy],
        [ox + width, oy],
        [ox + width + skew, oy + height],
        [ox + skew, oy + height],
    ])

    patch = Polygon(
        vertices,
        closed=True,
        facecolor=PLANE_FACE if SHOW_PLANES else "none",
        edgecolor=PLANE_EDGE if SHOW_PLANES else "none",
        linewidth=1.10,
        zorder=1.0,
    )

    ax.add_patch(patch)


def draw_heat_glow(
    ax,
    hotspot,
    origin,
    width,
    height,
    skew,
    width_scale=0.42,
    height_scale=0.44,
):
    """
    绘制非常淡的异质性热点背景。
    节点颜色仍然是异质性的主要表达。
    """

    if not SHOW_HEAT_GLOW:
        return

    cx, cy = map_to_plane(
        hotspot[0],
        hotspot[1],
        origin,
        width,
        height,
        skew,
    )

    outer_glow = Ellipse(
        (cx, cy),
        width=width * width_scale,
        height=height * height_scale,
        facecolor="#f68056",
        edgecolor="none",
        alpha=0.08,
        zorder=1.10,
    )

    inner_glow = Ellipse(
        (cx, cy),
        width=width * width_scale * 0.62,
        height=height * height_scale * 0.62,
        facecolor="#ef5850",
        edgecolor="none",
        alpha=0.07,
        zorder=1.11,
    )

    ax.add_patch(outer_glow)
    ax.add_patch(inner_glow)


def draw_correspondence_lines(
    ax,
    top_pos,
    bottom_pos,
    selected_nodes,
):
    """
    绘制少量明确的上下层对应连线。

    先画较粗的白色底线，再画灰色虚线。
    白色底线能避免层内网络边干扰层间对应线。
    """

    for node in selected_nodes:
        xt, yt = top_pos[node]
        xb, yb = bottom_pos[node]

        # 白色描边，增强连线与背景的分离
        ax.plot(
            [xt, xb],
            [yt, yb],
            color=INTERLAYER_HALO_COLOR,
            linewidth=INTERLAYER_LINEWIDTH + 2.8,
            alpha=0.95,
            solid_capstyle="round",
            zorder=2.80,
        )

        # 实际层间对应虚线
        ax.plot(
            [xt, xb],
            [yt, yb],
            color=INTERLAYER_COLOR,
            linewidth=INTERLAYER_LINEWIDTH,
            linestyle=(0, (5.0, 4.2)),
            alpha=INTERLAYER_ALPHA,
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=2.90,
        )


def draw_correspondence_markers(
    ax,
    top_pos,
    bottom_pos,
    selected_nodes,
    node_size,
):
    """
    给被选中的对应节点添加：
    1. 深色外圈；
    2. 上下层相同字母标记。

    即使不沿着虚线观察，也能直接识别 A 对 A、B 对 B。
    """

    selected_nodes = list(selected_nodes)

    top_xy = np.array([
        top_pos[node]
        for node in selected_nodes
    ])

    bottom_xy = np.array([
        bottom_pos[node]
        for node in selected_nodes
    ])

    ring_size = node_size * ANCHOR_RING_SCALE

    # 上层对应节点外圈
    ax.scatter(
        top_xy[:, 0],
        top_xy[:, 1],
        s=ring_size,
        facecolors="none",
        edgecolors=ANCHOR_RING_COLOR,
        linewidths=ANCHOR_RING_LINEWIDTH,
        zorder=5.0,
    )

    # 下层对应节点外圈
    ax.scatter(
        bottom_xy[:, 0],
        bottom_xy[:, 1],
        s=ring_size,
        facecolors="none",
        edgecolors=ANCHOR_RING_COLOR,
        linewidths=ANCHOR_RING_LINEWIDTH,
        zorder=5.0,
    )

    if not SHOW_ANCHOR_LABELS:
        return

    for index, node in enumerate(selected_nodes):
        label = ANCHOR_LABELS[index]

        xt, yt = top_pos[node]
        xb, yb = bottom_pos[node]

        # 标签放在节点右上方，不覆盖节点颜色
        label_offset_x = 0.13
        label_offset_y = 0.14

        text_style = {
            "fontsize": 10.5,
            "fontweight": "bold",
            "ha": "center",
            "va": "center",
            "color": "#202830",
            "bbox": {
                "boxstyle": "circle,pad=0.16",
                "facecolor": "white",
                "edgecolor": "#202830",
                "linewidth": 0.75,
                "alpha": 0.96,
            },
            "zorder": 6.0,
        }

        ax.text(
            xt + label_offset_x,
            yt + label_offset_y,
            label,
            **text_style,
        )

        ax.text(
            xb + label_offset_x,
            yb + label_offset_y,
            label,
            **text_style,
        )


def add_colorbar(fig):
    """在图的右侧添加异质性色标。"""

    cax = fig.add_axes([
        0.845,
        0.31,
        0.038,
        0.35,
    ])

    scalar_mappable = mpl.cm.ScalarMappable(
        cmap=CMAP,
        norm=NORM,
    )

    scalar_mappable.set_array([])

    colorbar = fig.colorbar(
        scalar_mappable,
        cax=cax,
        orientation="vertical",
    )

    colorbar.set_ticks([])
    colorbar.outline.set_linewidth(0.95)

    fig.text(
        0.805,
        0.685,
        "Heterogeneity",
        fontsize=18,
        ha="left",
        va="bottom",
    )

    fig.text(
        0.898,
        0.64,
        "High",
        fontsize=17,
        ha="left",
        va="center",
    )

    fig.text(
        0.898,
        0.32,
        "Low",
        fontsize=17,
        ha="left",
        va="center",
    )


def normalize_layout(pos):
    """将 NetworkX 布局归一化到 [0,1]。"""

    nodes = list(pos.keys())

    xs = np.array([
        pos[node][0]
        for node in nodes
    ])

    ys = np.array([
        pos[node][1]
        for node in nodes
    ])

    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()

    normalized = {}

    for node in nodes:
        xn = (
            pos[node][0] - xmin
        ) / (xmax - xmin + 1e-12)

        yn = (
            pos[node][1] - ymin
        ) / (ymax - ymin + 1e-12)

        # 给平面四周留出一定边距
        xn = 0.08 + 0.84 * xn
        yn = 0.10 + 0.80 * yn

        normalized[node] = (xn, yn)

    return normalized


def generate_connected_er_graph(
    n,
    probability,
    seed,
):
    """
    生成一个固定且连通的 ER 网络。
    如果当前种子生成的网络不连通，则继续尝试后续种子。
    """

    for seed_offset in range(1000):
        graph = nx.erdos_renyi_graph(
            n=n,
            p=probability,
            seed=seed + seed_offset,
        )

        if nx.is_connected(graph):
            return graph

    raise RuntimeError(
        "无法生成连通的 ER 网络，请适当提高 ER_PROBABILITY。"
    )


# ============================================================
# 5. 双层 lattice
# ============================================================
def make_duplex_lattice():
    fig = plt.figure(figsize=(8.0, 10.0))

    ax = fig.add_axes([
        0.02,
        0.02,
        0.78,
        0.96,
    ])

    width = 7.10
    height = 4.45
    skew = 1.55

    # 关键修改：
    # 上下层使用完全相同的 x 原点。
    # 因此同一节点的上下位置严格垂直对齐。
    plane_x = 1.20

    bottom_origin = (plane_x, 0.70)
    top_origin = (plane_x, 7.55)

    top_pos = {}
    bottom_pos = {}
    uv_pos = {}

    for row in range(LATTICE_ROWS):
        for col in range(LATTICE_COLS):
            node = (row, col)

            xn = col / (LATTICE_COLS - 1)
            yn = row / (LATTICE_ROWS - 1)

            top_pos[node] = map_to_plane(
                xn,
                yn,
                top_origin,
                width,
                height,
                skew,
            )

            bottom_pos[node] = map_to_plane(
                xn,
                yn,
                bottom_origin,
                width,
                height,
                skew,
            )

            uv_pos[node] = (xn, yn)

    # 绘制上下平面
    draw_plane(
        ax,
        top_origin,
        width,
        height,
        skew,
    )

    draw_plane(
        ax,
        bottom_origin,
        width,
        height,
        skew,
    )

    # 两层热点位置不同
    top_hotspot = (0.54, 0.68)
    bottom_hotspot = (0.23, 0.30)

    draw_heat_glow(
        ax,
        top_hotspot,
        top_origin,
        width,
        height,
        skew,
        width_scale=0.46,
        height_scale=0.48,
    )

    draw_heat_glow(
        ax,
        bottom_hotspot,
        bottom_origin,
        width,
        height,
        skew,
        width_scale=0.46,
        height_scale=0.48,
    )

    # 层内规则格点边
    for layer_pos in (top_pos, bottom_pos):
        for row in range(LATTICE_ROWS):
            for col in range(LATTICE_COLS):

                if col < LATTICE_COLS - 1:
                    x1, y1 = layer_pos[(row, col)]
                    x2, y2 = layer_pos[(row, col + 1)]

                    ax.plot(
                        [x1, x2],
                        [y1, y2],
                        color=EDGE_COLOR,
                        linewidth=INTRALAYER_LINEWIDTH,
                        zorder=2.20,
                    )

                if row < LATTICE_ROWS - 1:
                    x1, y1 = layer_pos[(row, col)]
                    x2, y2 = layer_pos[(row + 1, col)]

                    ax.plot(
                        [x1, x2],
                        [y1, y2],
                        color=EDGE_COLOR,
                        linewidth=INTRALAYER_LINEWIDTH,
                        zorder=2.20,
                    )

    # 少量层间对应线
    draw_correspondence_lines(
        ax,
        top_pos,
        bottom_pos,
        LATTICE_ANCHOR_NODES,
    )

    # 计算节点异质性
    top_values = []
    bottom_values = []

    nodes = list(top_pos.keys())

    for node in nodes:
        xn, yn = uv_pos[node]

        top_value = gaussian_field(
            xn,
            yn,
            xc=top_hotspot[0],
            yc=top_hotspot[1],
            sigma=0.215,
        )

        bottom_value = gaussian_field(
            xn,
            yn,
            xc=bottom_hotspot[0],
            yc=bottom_hotspot[1],
            sigma=0.215,
        )

        top_values.append(
            0.06 + 0.94 * top_value
        )

        bottom_values.append(
            0.06 + 0.94 * bottom_value
        )

    top_xy = np.array([
        top_pos[node]
        for node in nodes
    ])

    bottom_xy = np.array([
        bottom_pos[node]
        for node in nodes
    ])

    # 普通节点
    ax.scatter(
        top_xy[:, 0],
        top_xy[:, 1],
        c=np.asarray(top_values),
        cmap=CMAP,
        norm=NORM,
        s=NODE_SIZE_LATTICE,
        edgecolors=NODE_EDGE_COLOR,
        linewidths=0.85,
        zorder=4.0,
    )

    ax.scatter(
        bottom_xy[:, 0],
        bottom_xy[:, 1],
        c=np.asarray(bottom_values),
        cmap=CMAP,
        norm=NORM,
        s=NODE_SIZE_LATTICE,
        edgecolors=NODE_EDGE_COLOR,
        linewidths=0.85,
        zorder=4.0,
    )

    # 对应节点外圈和 A–F 标签
    draw_correspondence_markers(
        ax,
        top_pos,
        bottom_pos,
        LATTICE_ANCHOR_NODES,
        NODE_SIZE_LATTICE,
    )

    ax.text(
        -0.48,
        top_origin[1] + height * 0.57,
        "layer 1",
        fontsize=22,
        ha="left",
        va="center",
    )

    ax.text(
        -0.48,
        bottom_origin[1] + height * 0.57,
        "layer 2",
        fontsize=22,
        ha="left",
        va="center",
    )

    ax.set_xlim(-0.70, 10.35)
    ax.set_ylim(0.0, 12.85)
    ax.set_aspect("equal")
    ax.axis("off")

    add_colorbar(fig)

    save_figure(
        fig,
        "duplex_lattice_correspondence",
    )

    plt.close(fig)


# ============================================================
# 6. 双层 ER
# ============================================================
def make_duplex_er():
    fig = plt.figure(figsize=(8.0, 10.0))

    ax = fig.add_axes([
        0.02,
        0.02,
        0.78,
        0.96,
    ])

    width = 7.10
    height = 4.35
    skew = 1.55

    # 上下层严格垂直对齐
    plane_x = 1.20

    bottom_origin = (plane_x, 0.80)
    top_origin = (plane_x, 7.55)

    graph = generate_connected_er_graph(
        n=ER_NODES,
        probability=ER_PROBABILITY,
        seed=ER_GRAPH_SEED,
    )

    raw_pos = nx.spring_layout(
        graph,
        seed=ER_LAYOUT_SEED,
        k=0.82,
        iterations=500,
    )

    uv_pos = normalize_layout(raw_pos)

    top_pos = {}
    bottom_pos = {}

    for node, (xn, yn) in uv_pos.items():
        top_pos[node] = map_to_plane(
            xn,
            yn,
            top_origin,
            width,
            height,
            skew,
        )

        bottom_pos[node] = map_to_plane(
            xn,
            yn,
            bottom_origin,
            width,
            height,
            skew,
        )

    draw_plane(
        ax,
        top_origin,
        width,
        height,
        skew,
    )

    draw_plane(
        ax,
        bottom_origin,
        width,
        height,
        skew,
    )

    top_hotspot = (0.20, 0.78)
    bottom_hotspot = (0.77, 0.27)

    draw_heat_glow(
        ax,
        top_hotspot,
        top_origin,
        width,
        height,
        skew,
        width_scale=0.40,
        height_scale=0.46,
    )

    draw_heat_glow(
        ax,
        bottom_hotspot,
        bottom_origin,
        width,
        height,
        skew,
        width_scale=0.40,
        height_scale=0.46,
    )

    # 上下层使用完全相同的 ER 边
    for node_a, node_b in graph.edges():
        for layer_pos in (top_pos, bottom_pos):
            x1, y1 = layer_pos[node_a]
            x2, y2 = layer_pos[node_b]

            ax.plot(
                [x1, x2],
                [y1, y2],
                color=EDGE_COLOR,
                linewidth=INTRALAYER_LINEWIDTH,
                zorder=2.20,
            )

    # 少量明确的对应线
    valid_anchor_nodes = [
        node
        for node in ER_ANCHOR_NODES
        if node in graph.nodes
    ]

    draw_correspondence_lines(
        ax,
        top_pos,
        bottom_pos,
        valid_anchor_nodes,
    )

    top_values = []
    bottom_values = []

    nodes = list(graph.nodes())

    for node in nodes:
        xn, yn = uv_pos[node]

        top_value = gaussian_field(
            xn,
            yn,
            xc=top_hotspot[0],
            yc=top_hotspot[1],
            sigma=0.23,
        )

        bottom_value = gaussian_field(
            xn,
            yn,
            xc=bottom_hotspot[0],
            yc=bottom_hotspot[1],
            sigma=0.23,
        )

        top_values.append(
            0.06 + 0.94 * top_value
        )

        bottom_values.append(
            0.06 + 0.94 * bottom_value
        )

    top_xy = np.array([
        top_pos[node]
        for node in nodes
    ])

    bottom_xy = np.array([
        bottom_pos[node]
        for node in nodes
    ])

    ax.scatter(
        top_xy[:, 0],
        top_xy[:, 1],
        c=np.asarray(top_values),
        cmap=CMAP,
        norm=NORM,
        s=NODE_SIZE_ER,
        edgecolors=NODE_EDGE_COLOR,
        linewidths=0.90,
        zorder=4.0,
    )

    ax.scatter(
        bottom_xy[:, 0],
        bottom_xy[:, 1],
        c=np.asarray(bottom_values),
        cmap=CMAP,
        norm=NORM,
        s=NODE_SIZE_ER,
        edgecolors=NODE_EDGE_COLOR,
        linewidths=0.90,
        zorder=4.0,
    )

    draw_correspondence_markers(
        ax,
        top_pos,
        bottom_pos,
        valid_anchor_nodes,
        NODE_SIZE_ER,
    )

    ax.text(
        -0.48,
        top_origin[1] + height * 0.57,
        "layer 1",
        fontsize=22,
        ha="left",
        va="center",
    )

    ax.text(
        -0.48,
        bottom_origin[1] + height * 0.57,
        "layer 2",
        fontsize=22,
        ha="left",
        va="center",
    )

    ax.set_xlim(-0.70, 10.35)
    ax.set_ylim(0.0, 12.85)
    ax.set_aspect("equal")
    ax.axis("off")

    add_colorbar(fig)

    save_figure(
        fig,
        "duplex_er_correspondence",
    )

    plt.close(fig)


# ============================================================
# 7. 单独 colorbar
# ============================================================
def make_colorbar():
    fig = plt.figure(figsize=(2.5, 5.0))

    cax = fig.add_axes([
        0.24,
        0.10,
        0.24,
        0.77,
    ])

    scalar_mappable = mpl.cm.ScalarMappable(
        cmap=CMAP,
        norm=NORM,
    )

    scalar_mappable.set_array([])

    colorbar = fig.colorbar(
        scalar_mappable,
        cax=cax,
        orientation="vertical",
    )

    colorbar.set_ticks([])
    colorbar.outline.set_linewidth(0.90)

    cax.set_title(
        "Heterogeneity",
        fontsize=18,
        pad=15,
        loc="left",
    )

    cax.text(
        1.35,
        0.98,
        "High",
        transform=cax.transAxes,
        fontsize=17,
        ha="left",
        va="center",
    )

    cax.text(
        1.35,
        0.02,
        "Low",
        transform=cax.transAxes,
        fontsize=17,
        ha="left",
        va="center",
    )

    save_figure(
        fig,
        "heterogeneity_colorbar",
    )

    plt.close(fig)


# ============================================================
# 8. 主程序
# ============================================================
def main():
    make_duplex_lattice()
    make_duplex_er()
    make_colorbar()

    print()
    print("全部完成。输出目录：")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()