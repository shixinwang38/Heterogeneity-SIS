# -*- coding: utf-8 -*-
"""
3D 多曲面示意图（光滑曲面版）
特点：
1. 曲面改为光滑连续，不显示线框网格；
2. 保持黑—紫—青—蓝配色；
3. 视角、坐标轴、图例保持论文风格；
4. 输出 PNG 和 PDF。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# =========================
# 全局字体与样式
# =========================
plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "dejavuserif"
plt.rcParams["axes.linewidth"] = 1.0

# =========================
# 输出文件名
# =========================
OUT_PNG = "figure_3d_surface_PRL_Nature_style.png"
OUT_PDF = "figure_3d_surface_PRL_Nature_style.pdf"

# =========================
# 颜色设置：黑—紫—青—蓝
# =========================
FACE_HOM = "#000000"   # homogeneous: 黑色
FACE_R1  = "#4E2786"   # rho = 1: 紫色
FACE_R0  = "#33ACB9"   # rho = 0: 青色
FACE_RM1 = "#2166AC"   # rho = -1: 蓝色

# =========================
# 构造网格
# 160 x 160 的采样已足以保证该解析曲面的视觉平滑度；继续加密只会
# 增加绘制时间。PDF 的体积主要通过下方 rasterized=True 控制。
# =========================
n = 160
x = np.linspace(0, 1, n)
y = np.linspace(0, 1, n)
X, Y = np.meshgrid(x, y)

# =========================
# 构造 4 个光滑曲面
# 目标：接近你给出的参考图风格
# =========================

# homogeneous：近似平面
Z_hom = np.ones_like(X) * 1.02

# rho = -1：起伏较小，接近平面，但有清晰的平滑变化
Z_rm1 = (
    1.00
    + 0.12 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y)
    + 0.06 * np.cos(2 * np.pi * (X - Y))
)

# rho = 0：中等起伏
Z_r0 = (
    1.03
    + 0.18 * np.sin(2 * np.pi * (X - 0.06)) * np.sin(2 * np.pi * (Y + 0.03))
    + 0.10 * np.cos(np.pi * X) * np.sin(np.pi * Y)
)

# rho = 1：起伏最大
Z_r1 = (
    1.02
    + 0.38 * np.sin(2 * np.pi * (X - 0.08)) * np.sin(2 * np.pi * (Y - 0.05))
    + 0.22 * np.cos(np.pi * (X + 0.03)) * np.sin(2 * np.pi * (Y - 0.02))
    + 0.10 * np.cos(2 * np.pi * (X - Y))
)

# 控制范围，避免越界太多
Z_rm1 = np.clip(Z_rm1, 0, 2)
Z_r0  = np.clip(Z_r0,  0, 2)
Z_r1  = np.clip(Z_r1,  0, 2)

# =========================
# 绘图
# =========================
fig = plt.figure(figsize=(8.8, 8.2))
fig.patch.set_facecolor("#F2F2F2")
ax = fig.add_subplot(111, projection="3d")
ax.set_facecolor("#F2F2F2")

# 光滑曲面参数：关闭线框，只保留平滑面。
# rasterized=True 只把高复杂度曲面栅格化；坐标轴、刻度、文字、
# 网格线和图例仍以矢量形式写入 PDF，因此既能明显减小文件，又能
# 保持论文排版中的文字和线条清晰。
surface_kw = dict(
    rcount=120,
    ccount=120,
    linewidth=0,
    edgecolor="none",
    antialiased=True,
    shade=False,
    rasterized=True
)

# 绘制顺序：先平面，再蓝/青/紫，利于层次显示
surf_hom = ax.plot_surface(
    X, Y, Z_hom,
    color=FACE_HOM,
    alpha=0.10,
    **surface_kw
)

surf_rm1 = ax.plot_surface(
    X, Y, Z_rm1,
    color=FACE_RM1,
    alpha=0.52,
    **surface_kw
)

surf_r0 = ax.plot_surface(
    X, Y, Z_r0,
    color=FACE_R0,
    alpha=0.36,
    **surface_kw
)

surf_r1 = ax.plot_surface(
    X, Y, Z_r1,
    color=FACE_R1,
    alpha=0.26,
    **surface_kw
)

# 3D 排序辅助
for s, zpos in zip(
    [surf_hom, surf_rm1, surf_r0, surf_r1],
    [-1000, 0, 80, 150]
):
    try:
        s.set_sort_zpos(zpos)
        s.set_zsort("average")
    except Exception:
        pass

# =========================
# 坐标轴
# =========================
ax.set_xlabel(r"$X$", fontsize=20, labelpad=12)
ax.set_ylabel(r"$Y$", fontsize=20, labelpad=12)
ax.set_zlabel(r"$R_A + R_B$", fontsize=22, labelpad=16)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_zlim(0, 2)

ax.set_xticks([0, 0.5, 1.0])
ax.set_yticks([0, 0.5, 1.0])
ax.set_zticks([0, 1.0, 2.0])

ax.tick_params(axis="both", which="major", labelsize=18, pad=4)
ax.tick_params(axis="z", which="major", labelsize=18, pad=4)

# 盒体比例与视角
ax.set_box_aspect((1, 1, 0.9))
ax.view_init(elev=27, azim=-58)

# =========================
# pane 与虚线网格
# =========================
pane_color = (0.95, 0.95, 0.95, 1.0)
ax.xaxis.pane.set_facecolor(pane_color)
ax.yaxis.pane.set_facecolor(pane_color)
ax.zaxis.pane.set_facecolor(pane_color)

for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
    axis._axinfo["grid"].update({
        "linewidth": 0.9,
        "linestyle": (0, (4, 5)),
        "color": "#9A9A9A"
    })

# =========================
# 图例
# =========================
handles = [
    Patch(facecolor=FACE_HOM, edgecolor=FACE_HOM, alpha=0.10, label="homogeneous"),
    Patch(facecolor=FACE_R1,  edgecolor=FACE_R1,  alpha=0.26, label="rho = 1"),
    Patch(facecolor=FACE_R0,  edgecolor=FACE_R0,  alpha=0.36, label="rho = 0"),
    Patch(facecolor=FACE_RM1, edgecolor=FACE_RM1, alpha=0.52, label="rho = -1"),
]

leg = ax.legend(
    handles=handles,
    loc="upper left",
    bbox_to_anchor=(1.02, 0.90),
    frameon=True,
    fontsize=13,
    borderpad=0.8,
    labelspacing=0.7,
    handlelength=2.2
)
leg.get_frame().set_edgecolor("#B0B0B0")
leg.get_frame().set_linewidth(1.0)
leg.get_frame().set_facecolor("#F7F7F7")

# =========================
# 布局与保存
# =========================
plt.tight_layout()
fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight", facecolor=fig.get_facecolor())
# dpi 决定已栅格化曲面在 PDF 中的分辨率；300 dpi 适合论文投稿。
fig.savefig(
    OUT_PDF,
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)
plt.show()
