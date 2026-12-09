from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Circle, Patch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
# 0. 输出目录与全局设置
# ============================================================
OUTDIR = Path("ri_correlation_prl_style_figures")
OUTDIR.mkdir(exist_ok=True)

DPI = 800

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 16,
    "axes.labelsize": 20,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 1. 颜色设置
# ============================================================
# ---- 图1和图2使用的异质性色带：Low -> High
HET_CMAP = LinearSegmentedColormap.from_list(
    "heterogeneity_red",
    [
        "#f5efd6",
        "#e6d36a",
        "#f4aa3a",
        "#ff6a3d",
        "#d7261e",
    ]
)
HET_NORM = Normalize(vmin=0.0, vmax=1.0)

# ---- PRL风格配色：高对比、层次更清楚
STYLE = {
    "homogeneous": {
        "label": "homogeneous",
        "face": "#3A3A3A",
        "edge": "#111111",
        "alpha": 0.92,
    },
    "rho-1": {
        "label": r"$\rho=-1$",
        "face": "#D7E9FB",
        "edge": "#1769E6",
        "alpha": 0.48,
    },
    "rho0": {
        "label": r"$\rho=0$",
        "face": "#E1CEF8",
        "edge": "#7A39D8",
        "alpha": 0.42,
    },
    "rho1": {
        "label": r"$\rho=1$",
        "face": "#FBE0CC",
        "edge": "#FF3B20",
        "alpha": 0.30,
    },
}


# ============================================================
# 2. 通用保存函数
# ============================================================
def save_both(fig, filename_base):
    png_path = OUTDIR / f"{filename_base}.png"
    pdf_path = OUTDIR / f"{filename_base}.pdf"

    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


# ============================================================
# 3. 图1：拆分为四个独立小图（a-d），无 colorbar，层间距更紧密
# ============================================================
def make_panel_schematic():
    """将原图1拆分为四个独立小图：(a)--(d)。

    每个小图只保留两排节点，不附带 colorbar；两层节点的垂直间距
    比原版更小。使用 scatter 绘制节点，保证导出和缩放后仍为正圆。
    """
    n = 11
    layer1_vals = np.linspace(0.0, 1.0, n)
    homogeneous_vals = np.full(n, 0.5)
    rho1_vals = layer1_vals.copy()
    rho0_vals = layer1_vals[[6, 4, 10, 0, 7, 2, 8, 5, 3, 9, 1]]
    rho_minus1_vals = layer1_vals[::-1]

    panel_specs = [
        ("a", "homogeneous", homogeneous_vals, homogeneous_vals,
         "figure1a_homogeneous"),
        ("b", r"$\rho=1$", layer1_vals, rho1_vals,
         "figure1b_rho1"),
        ("c", r"$\rho=0$", layer1_vals, rho0_vals,
         "figure1c_rho0"),
        ("d", r"$\rho=-1$", layer1_vals, rho_minus1_vals,
         "figure1d_rho_minus1"),
    ]

    # 四张小图采用完全一致的尺寸和排版。
    x_positions = np.linspace(0.22, 0.94, n)
    y_center = 0.47
    dy = 0.050          # 两排圆点更紧密；原组合图为 0.055
    marker_area = 165   # scatter 的面积单位为 pt^2，缩放后仍保持正圆

    for panel_letter, title, vals_top, vals_bottom, filename in panel_specs:
        fig, ax = plt.subplots(figsize=(8.8, 2.35))
        fig.subplots_adjust(left=0.035, right=0.985, bottom=0.10, top=0.92)

        ax.set_xlim(0, 1)
        ax.set_ylim(0.30, 0.68)
        ax.axis("off")

        y_top = y_center + dy
        y_bottom = y_center - dy

        # 子图编号放左上角，条件名称居中。
        ax.text(0.015, 0.635, f"({panel_letter})",
                ha="left", va="top", fontsize=23)
        ax.text(0.58, 0.625, title,
                ha="center", va="top", fontsize=21)

        ax.text(0.085, y_top, "layer 1",
                ha="center", va="center", fontsize=17)
        ax.text(0.085, y_bottom, "layer 2",
                ha="center", va="center", fontsize=17)

        colors_top = [HET_CMAP(HET_NORM(v)) for v in vals_top]
        colors_bottom = [HET_CMAP(HET_NORM(v)) for v in vals_bottom]

        ax.scatter(
            x_positions, np.full(n, y_top),
            s=marker_area, c=colors_top,
            edgecolors="black", linewidths=1.05,
            zorder=3,
        )
        ax.scatter(
            x_positions, np.full(n, y_bottom),
            s=marker_area, c=colors_bottom,
            edgecolors="black", linewidths=1.05,
            zorder=3,
        )

        save_both(fig, filename)
        plt.close(fig)


# ============================================================
# 4. 图2：单独 colorbar（保持原样）
# ============================================================
def make_standalone_colorbar():
    fig = plt.figure(figsize=(3.1, 6.3))
    cax = fig.add_axes([0.32, 0.08, 0.26, 0.82])

    sm = mpl.cm.ScalarMappable(cmap=HET_CMAP, norm=HET_NORM)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_ticks([])
    cbar.outline.set_linewidth(1.0)

    fig.text(0.08, 0.95, "Heterogeneity", fontsize=20, ha="left", va="top")
    fig.text(0.68, 0.87, "High", fontsize=18, ha="left", va="center")
    fig.text(0.68, 0.10, "Low", fontsize=18, ha="left", va="center")

    save_both(fig, "figure2_standalone_colorbar")
    plt.close(fig)


# ============================================================
# 5. 图3：PRL风格三维曲面图
#    目标：与用户给定图形布局一致，但更强对比、更清楚层次、更偏物理图风格
# ============================================================
def make_3d_surface_prl():
    fig = plt.figure(figsize=(8.6, 7.0))
    ax = fig.add_subplot(111, projection="3d")

    # 高分辨率网格，保证曲面光滑；线框另用较稀疏网格绘制
    x = np.linspace(0.0, 1.0, 220)
    y = np.linspace(0.0, 1.0, 220)
    X, Y = np.meshgrid(x, y)

    # 稀疏网格只给线框用，让形状与原图非常接近
    xw = np.linspace(0.0, 1.0, 33)
    yw = np.linspace(0.0, 1.0, 33)
    XW, YW = np.meshgrid(xw, yw)

    def corr_field(xx, yy):
        # 与当前图形观感匹配的平滑基模场：两侧高、中间缓和，带少量非对称性
        z = (
            0.78 * np.sin(2 * np.pi * xx) * np.sin(2 * np.pi * yy)
            + 0.42 * np.cos(np.pi * xx) * np.sin(np.pi * yy)
            + 0.20 * np.cos(2 * np.pi * (xx - yy))
        )
        z = z / np.max(np.abs(z))
        return z

    base = corr_field(X, Y)
    base_w = corr_field(XW, YW)

    # 四个层次：black plane / blue small / purple medium / red large
    Z_hom = np.ones_like(X) * 1.00
    Z_neg = 1.00 + 0.08 * base
    Z_zero = 1.00 + 0.30 * base
    Z_pos = 1.00 + 0.78 * base

    ZW_hom = np.ones_like(XW) * 1.00
    ZW_neg = 1.00 + 0.08 * base_w
    ZW_zero = 1.00 + 0.30 * base_w
    ZW_pos = 1.00 + 0.78 * base_w

    # 背景和坐标框：更简洁、更像PRL插图
    ax.view_init(elev=24, azim=-57)
    ax.set_box_aspect((1, 1, 0.85))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 2)

    ax.set_xlabel(r"$X$", labelpad=12)
    ax.set_ylabel(r"$Y$", labelpad=12)
    ax.set_zlabel(r"$R_A + R_B$", labelpad=12)

    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_zticks([0, 1.0, 2.0])

    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis._axinfo["grid"].update({
            "linewidth": 0.8,
            "linestyle": (0, (4, 5)),
            "color": "#9A9A9A",
        })

    ax.xaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.yaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.zaxis.pane.set_facecolor((1, 1, 1, 1))

    # ---- 绘制顺序：先大振幅，再中等，再小振幅，最后黑平面
    # 这样在当前视角下，视觉关系更接近你给出的目标图

    # rho = 1  大振幅橙红：淡面 + 强线框
    ax.plot_surface(
        X, Y, Z_pos,
        color=STYLE["rho1"]["face"],
        alpha=STYLE["rho1"]["alpha"],
        linewidth=0,
        edgecolor="none",
        shade=False,
        antialiased=True,
        zorder=1,
    )
    ax.plot_wireframe(
        XW, YW, ZW_pos,
        rstride=1, cstride=1,
        color=STYLE["rho1"]["edge"],
        linewidth=0.70,
        alpha=0.98,
        zorder=2,
    )

    # rho = 0  中振幅紫色：淡面 + 中等线框
    ax.plot_surface(
        X, Y, Z_zero,
        color=STYLE["rho0"]["face"],
        alpha=STYLE["rho0"]["alpha"],
        linewidth=0,
        edgecolor="none",
        shade=False,
        antialiased=True,
        zorder=3,
    )
    ax.plot_wireframe(
        XW, YW, ZW_zero,
        rstride=1, cstride=1,
        color=STYLE["rho0"]["edge"],
        linewidth=0.68,
        alpha=0.97,
        zorder=4,
    )

    # rho = -1  小振幅蓝色：淡面 + 稍强线框，便于从黑平面上方看出小突起
    ax.plot_surface(
        X, Y, Z_neg,
        color=STYLE["rho-1"]["face"],
        alpha=STYLE["rho-1"]["alpha"],
        linewidth=0,
        edgecolor="none",
        shade=False,
        antialiased=True,
        zorder=5,
    )
    ax.plot_wireframe(
        XW, YW, ZW_neg,
        rstride=1, cstride=1,
        color=STYLE["rho-1"]["edge"],
        linewidth=0.75,
        alpha=1.0,
        zorder=6,
    )

    # homogeneous 黑色平面：平滑、无网格，放最后保证前景遮挡关系清晰
    ax.plot_surface(
        X, Y, Z_hom,
        color=STYLE["homogeneous"]["face"],
        alpha=STYLE["homogeneous"]["alpha"],
        linewidth=0,
        edgecolor="none",
        shade=False,
        antialiased=True,
        zorder=7,
    )

    # 给黑平面加边框线，增强“参考平面”感，更像物理示意图
    border_color = "#2A2A2A"
    ax.plot(x, np.zeros_like(x), np.ones_like(x), color=border_color, lw=1.1, zorder=8)
    ax.plot(x, np.ones_like(x),  np.ones_like(x), color=border_color, lw=1.1, zorder=8)
    ax.plot(np.zeros_like(y), y, np.ones_like(y), color=border_color, lw=1.1, zorder=8)
    ax.plot(np.ones_like(y),  y, np.ones_like(y), color=border_color, lw=1.1, zorder=8)

    handles = [
        Patch(facecolor=STYLE["homogeneous"]["face"], edgecolor=STYLE["edge"] if "edge" in STYLE else "black")
    ]
    handles = [
        Patch(facecolor=STYLE["homogeneous"]["face"], edgecolor="#111111", label="homogeneous"),
        Patch(facecolor=STYLE["rho1"]["face"], edgecolor=STYLE["rho1"]["edge"], label="rho = 1"),
        Patch(facecolor=STYLE["rho0"]["face"], edgecolor=STYLE["rho0"]["edge"], label="rho = 0"),
        Patch(facecolor=STYLE["rho-1"]["face"], edgecolor=STYLE["rho-1"]["edge"], label="rho = -1"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 0.93),
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
        borderpad=0.7,
        labelspacing=0.55,
    )

    plt.subplots_adjust(left=0.02, right=0.80, bottom=0.02, top=0.98)
    save_both(fig, "figure3_3d_surfaces_PRL")
    plt.close(fig)


# ============================================================
# 6. 图4：二维截面曲线图（保持你之前最终版）
# ============================================================
def make_2d_line():
    fig, ax = plt.subplots(figsize=(8.8, 5.6))

    x = np.linspace(0, 1, 1200)
    y_hom = np.ones_like(x) * 1.0
    y_rho1 = 1.0 + 0.78 * np.sin(2 * np.pi * x)
    y_rho0 = 1.0 + 0.28 * np.sin(2 * np.pi * x)
    y_rho_minus1 = 1.0 + 0.08 * np.sin(2 * np.pi * x)

    # 与新的 3D 曲面代码保持一致：黑—紫—青—蓝
    color_hom = "#000000"   # homogeneous
    color_rho1 = "#4E2786"  # rho = 1
    color_rho0 = "#33ACB9"  # rho = 0
    color_rhom1 = "#2166AC" # rho = -1

    ax.plot(
        x, y_hom,
        color=color_hom,
        lw=2.8,
        ls="-",
        label="1: homogeneous",
    )
    ax.plot(
        x, y_rho1,
        color=color_rho1,
        lw=2.8,
        ls="-",
        label=r"2: $\rho=1$",
    )
    ax.plot(
        x, y_rho0,
        color=color_rho0,
        lw=2.8,
        ls="-",
        label=r"3: $\rho=0$",
    )
    ax.plot(
        x, y_rho_minus1,
        color=color_rhom1,
        lw=2.8,
        ls="-",
        label=r"4: $\rho=-1$",
    )

    # 加入 3% 轴向留白：X 轴跨度 1，因此左右各留 0.03；
    # Y 轴跨度 2，因此上下各留 0.06。
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.06, 2.06)
    ax.set_xlabel("spatial coordinate")
    ax.set_ylabel(r"$R_A + R_B$")

    # 主刻度位置保持不变
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 1.0, 2.0])

    # 刻度线放在坐标轴内侧
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6.0,
        width=1.1,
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
    )

    ax.grid(
        True,
        linestyle=(0, (4, 4)),
        linewidth=0.8,
        color="#bdbdbd",
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        handlelength=4.0,
    )

    save_both(fig, "figure4_2d_cross_section_black_purple_cyan_blue")
    plt.close(fig)


# ============================================================
# 7. 主程序
# ============================================================
def main():
    make_panel_schematic()
    # make_standalone_colorbar()  # 当前版本不生成 colorbar
    make_3d_surface_prl()
    make_2d_line()

    print("\nAll figures saved in:")
    print(OUTDIR.resolve())


if __name__ == "__main__":
    main()
