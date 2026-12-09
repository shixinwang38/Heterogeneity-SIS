# -*- coding: utf-8 -*-


# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'two_disease/lattice/simulation'
_bundle_os.chdir(_SIMULATION_DIR)

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.ticker import AutoMinorLocator
from matplotlib.lines import Line2D


# ============================================================
# 1. 文件路径
# ============================================================
try:
    SCRIPT_DIR = str(_SIMULATION_DIR)
except NameError:
    SCRIPT_DIR = os.getcwd()


CSV_FILE = os.path.join(
    SCRIPT_DIR,
    "sis_double_lattice_xi4_core_scatter_output",
    "xi_4",
    "mu_ext",
    "xi4_uniform_shared_extinction_mu0p976_repeat_mean.csv",
)


# ============================================================
# 2. 输出目录
# ============================================================
OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "B_rho_corr1_three_branch_with_mapping"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


SCATTER_DIR = os.path.join(
    OUTPUT_DIR,
    "scatter"
)

MAP_DIR = os.path.join(
    OUTPUT_DIR,
    "spatial_mapping"
)

os.makedirs(
    SCATTER_DIR,
    exist_ok=True
)

os.makedirs(
    MAP_DIR,
    exist_ok=True
)


# ============================================================
# 3. lattice 参数
# ============================================================
L = 100

N = L * L


# ============================================================
# 4. 绘图参数
# ============================================================
DPI = 350

FIGSIZE_SCATTER = (
    8.4,
    6.4
)

FIGSIZE_MAP = (
    8.0,
    8.0
)


# ------------------------------------------------------------
# B 在散点图中乘 100
# ------------------------------------------------------------
B_SCALE = 100.0


# ============================================================
# 5. 颜色
# ============================================================

# 原始 corr=1
RAW_COLOR = "#4E2786"


# ------------------------------------------------------------
# 三响应分支颜色
# ------------------------------------------------------------
BRANCH_COLORS = {

    "low_branch":
        "#33ACB9",

    "middle_branch":
        "#2166AC",

    "high_branch":
        "#4E2786",
}


BRANCH_LABELS = {

    "low_branch":
        "Low-density branch",

    "middle_branch":
        "Intermediate-density branch",

    "high_branch":
        "High-density branch",
}


# ------------------------------------------------------------
# 空间图背景
# ------------------------------------------------------------
BACKGROUND_COLOR = "#EFEFEF"


# ============================================================
# 6. 空间映射点参数
# ============================================================
BACKGROUND_SIZE = 8

MAPPING_SIZE = 13

ALL_B_SIZE = 14


# ============================================================
# 7. B 正负对应 marker
# ============================================================
SIGN_MARKERS = {

    "negative":
        "s",

    "positive":
        "o",

    "zero":
        "D",
}


# ============================================================
# 8. 是否显示三条参考曲线
# ============================================================
SHOW_GUIDE_CURVES = False


# ============================================================
# 9. 三条响应分支参考曲线
#
# X = B × 100
# Y = rho
# ============================================================

# ------------------------------------------------------------
# Low-density branch
# ------------------------------------------------------------
LOW_GUIDE = np.array([

    [-14.0, 0.0005],

    [-11.0, 0.0007],

    [-8.0, 0.0008],

    [-5.0, 0.0009],

    [-2.0, 0.0015],

    [0.0, 0.0030],

    [2.0, 0.0045],

    [4.0, 0.0058],

    [6.0, 0.0068],

    [8.0, 0.0072],

], dtype=float)


# ------------------------------------------------------------
# Intermediate-density branch
# ------------------------------------------------------------
MIDDLE_GUIDE = np.array([

    [-14.0, 0.0010],

    [-11.0, 0.0040],

    [-8.0, 0.0120],

    [-6.0, 0.0160],

    [-4.0, 0.0210],

    [-2.0, 0.0255],

    [0.0, 0.0300],

    [2.0, 0.0340],

    [4.0, 0.0380],

    [6.0, 0.0420],

    [8.0, 0.0450],

], dtype=float)


# ------------------------------------------------------------
# High-density branch
# ------------------------------------------------------------
HIGH_GUIDE = np.array([

    [-14.0, 0.0015],

    [-11.0, 0.0050],

    [-8.0, 0.0150],

    [-6.0, 0.0270],

    [-4.0, 0.0400],

    [-2.0, 0.0520],

    [0.0, 0.0610],

    [2.0, 0.0830],

    [4.0, 0.1030],

    [5.0, 0.1180],

    [6.0, 0.1360],

], dtype=float)


# ============================================================
# 10. matplotlib 设置
# ============================================================
plt.rcParams["font.family"] = "DejaVu Sans"

plt.rcParams["mathtext.fontset"] = "stix"

plt.rcParams["pdf.fonttype"] = 42

plt.rcParams["ps.fonttype"] = 42


# ============================================================
# 11. 四个主刻度
# ============================================================
N_MAJOR_TICKS = 4


def make_four_major_ticks(
    data_min,
    data_max
):

    data_min = float(
        data_min
    )

    data_max = float(
        data_max
    )


    if (
        not np.isfinite(data_min)

        or

        not np.isfinite(data_max)
    ):

        return np.linspace(
            0,
            1,
            N_MAJOR_TICKS
        )


    if np.isclose(
        data_min,
        data_max
    ):

        delta = max(
            abs(data_min) * 0.05,
            1.0
        )

        data_min -= delta

        data_max += delta


    return np.linspace(
        data_min,
        data_max,
        N_MAJOR_TICKS
    )


# ============================================================
# 12. 坐标轴统一样式
# ============================================================
def apply_four_tick_style(
    ax,
    xlim=None,
    ylim=None
):

    if xlim is not None:

        ax.set_xlim(
            xlim
        )


    if ylim is not None:

        ax.set_ylim(
            ylim
        )


    current_xlim = ax.get_xlim()

    current_ylim = ax.get_ylim()


    ax.set_xticks(

        make_four_major_ticks(
            current_xlim[0],
            current_xlim[1]
        )
    )


    ax.set_yticks(

        make_four_major_ticks(
            current_ylim[0],
            current_ylim[1]
        )
    )


    # --------------------------------------------------------
    # 一个小刻度
    # --------------------------------------------------------
    ax.xaxis.set_minor_locator(
        AutoMinorLocator(2)
    )

    ax.yaxis.set_minor_locator(
        AutoMinorLocator(2)
    )


    ax.tick_params(

        axis="both",

        which="major",

        direction="in",

        length=6,

        width=1.0,

        labelsize=11,

        bottom=True,

        left=True,

        top=False,

        right=False,
    )


    ax.tick_params(

        axis="both",

        which="minor",

        direction="in",

        length=3,

        width=0.8,

        bottom=True,

        left=True,

        top=False,

        right=False,
    )


    for side in [

        "top",
        "right",
        "bottom",
        "left",

    ]:

        ax.spines[
            side
        ].set_visible(
            True
        )

        ax.spines[
            side
        ].set_linewidth(
            1.0
        )


    ax.grid(
        False
    )


# ============================================================
# 12A. 图1/图2共用：手动输入主刻度
#
# 只询问一次：
# X轴：第一个主刻度 / 最后一个主刻度 / 主刻度间隔
# Y轴：第一个主刻度 / 最后一个主刻度 / 主刻度间隔
#
# 坐标轴两端自动在首末主刻度之外各留 3% 空白。
# ============================================================
def _input_float(prompt):
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("输入无效，请输入数字。")


def _build_manual_ticks(first_tick, last_tick, tick_step, axis_name):
    if tick_step <= 0:
        raise ValueError(f"{axis_name}轴主刻度间隔必须 > 0。")

    if last_tick <= first_tick:
        raise ValueError(f"{axis_name}轴最后一个主刻度必须大于第一个主刻度。")

    # 允许少量浮点误差，包含最后一个主刻度
    ticks = np.arange(
        first_tick,
        last_tick + tick_step * 0.5,
        tick_step
    )

    # 如果最后生成的刻度因为浮点误差略超过用户设定终点，则删除
    ticks = ticks[ticks <= last_tick + abs(tick_step) * 1e-8]

    if len(ticks) < 2:
        raise ValueError(f"{axis_name}轴生成的主刻度少于2个，请检查输入。")

    return ticks


def ask_scatter_axis_settings(data_xmin, data_xmax, data_ymin, data_ymax):
    print("\n========================================")
    print("图1和图2共用坐标刻度设置（只询问一次）")
    print("========================================")
    print(f"当前 X 数据范围：{data_xmin:.6g} ~ {data_xmax:.6g}")
    print(f"当前 Y 数据范围：{data_ymin:.6g} ~ {data_ymax:.6g}")
    print("注意：输入的是主刻度位置；坐标轴会在首末主刻度外各自动留3%空白。\n")

    x_first = _input_float("X轴第一个主刻度：")
    x_last = _input_float("X轴最后一个主刻度：")
    x_step = _input_float("X轴主刻度间隔：")

    y_first = _input_float("Y轴第一个主刻度：")
    y_last = _input_float("Y轴最后一个主刻度：")
    y_step = _input_float("Y轴主刻度间隔：")

    x_ticks = _build_manual_ticks(x_first, x_last, x_step, "X")
    y_ticks = _build_manual_ticks(y_first, y_last, y_step, "Y")

    # 以用户指定的首末主刻度范围为基准，两端各留3%空白
    x_span = x_last - x_first
    y_span = y_last - y_first

    xlim = (
        x_first - 0.03 * x_span,
        x_last + 0.03 * x_span
    )

    ylim = (
        y_first - 0.03 * y_span,
        y_last + 0.03 * y_span
    )

    print("\n图1/图2将共用：")
    print("X主刻度：", x_ticks)
    print("Y主刻度：", y_ticks)
    print(f"X显示范围（含3%留白）：{xlim[0]:.6g} ~ {xlim[1]:.6g}")
    print(f"Y显示范围（含3%留白）：{ylim[0]:.6g} ~ {ylim[1]:.6g}")

    return x_ticks, y_ticks, xlim, ylim


def apply_scatter_manual_tick_style(
    ax,
    x_ticks,
    y_ticks,
    xlim,
    ylim
):
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)

    # 每两个主刻度之间一个小刻度
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6,
        width=1.0,
        labelsize=11,
        bottom=True,
        left=True,
        top=False,
        right=False,
    )

    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
        bottom=True,
        left=True,
        top=False,
        right=False,
    )

    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.0)

    ax.grid(False)


# ============================================================
# 13. 保存图
# ============================================================
def save_figure(
    fig,
    directory,
    basename
):

    png_path = os.path.join(
        directory,
        basename + ".png"
    )

    pdf_path = os.path.join(
        directory,
        basename + ".pdf"
    )


    fig.savefig(

        png_path,

        dpi=DPI,

        bbox_inches="tight",

        facecolor="white",

        transparent=False,
    )


    fig.savefig(

        pdf_path,

        bbox_inches="tight",

        facecolor="white",

        transparent=False,
    )


    plt.close(
        fig
    )


    print(
        "[Saved]",
        png_path
    )

    print(
        "[Saved]",
        pdf_path
    )


# ============================================================
# 14. 读取数据
# ============================================================
if not os.path.exists(
    CSV_FILE
):

    raise FileNotFoundError(

        f"找不到输入文件：\n"
        f"{CSV_FILE}"
    )


df = pd.read_csv(
    CSV_FILE
)


required = {

    "node",
    "B_AB_u",
    "rho_AB_Cu_mean",
}


missing = (

    required

    - set(
        df.columns
    )
)


if missing:

    raise ValueError(

        f"输入表缺少必要列："
        f"{sorted(missing)}"
    )


for col in required:

    df[col] = pd.to_numeric(

        df[col],

        errors="coerce"
    )


df = df.dropna(

    subset=list(
        required
    )

).copy()


df[
    "node"
] = df[
    "node"
].astype(
    int
)


# ============================================================
# 15. 检查 node
# ============================================================
if (

    df[
        "node"
    ].min()
    < 0

    or

    df[
        "node"
    ].max()
    >= N

):

    raise ValueError(

        f"node 应位于 "
        f"0–{N - 1}"
    )


# ============================================================
# 16. corr=1
# ============================================================
corr_col = None


for candidate in [

    "corr",
    "Corr",
    "correlation",
    "corr_value",

]:

    if candidate in df.columns:

        corr_col = candidate

        break


if corr_col is not None:

    df[
        corr_col
    ] = pd.to_numeric(

        df[
            corr_col
        ],

        errors="coerce"
    )


    df = df[

        np.isclose(

            df[
                corr_col
            ],

            1.0
        )

    ].copy()


    print(
        f"检测到 {corr_col}，已筛选 corr=1。"
    )


else:

    print(
        "当前 uniform_shared 文件默认 corr=1。"
    )


if df.empty:

    raise ValueError(
        "corr=1 数据为空。"
    )


# ============================================================
# 17. lattice 反向映射
#
# node = row * 100 + col
# ============================================================
df[
    "row"
] = (

    df[
        "node"
    ]

    // L
)


df[
    "col"
] = (

    df[
        "node"
    ]

    % L
)


# ============================================================
# 18. B 和 rho
# ============================================================
df[
    "B_plot"
] = (

    df[
        "B_AB_u"
    ]

    * B_SCALE
)


df[
    "rho"
] = df[
    "rho_AB_Cu_mean"
]


# ============================================================
# 19. B 正负
# ============================================================
B_ZERO_EPS = 1e-14


df[
    "B_sign"
] = np.where(

    df[
        "B_AB_u"
    ]
    < -B_ZERO_EPS,

    "negative",

    np.where(

        df[
            "B_AB_u"
        ]
        > B_ZERO_EPS,

        "positive",

        "zero"
    )
)


print(
    "\nB sign："
)

print(
    df[
        "B_sign"
    ].value_counts()
)


# ============================================================
# 20. 分支曲线插值
# ============================================================
def interpolate_guide(
    x,
    guide
):

    return np.interp(

        x,

        guide[:, 0],

        guide[:, 1],

        left=
            guide[
                0,
                1
            ],

        right=
            guide[
                -1,
                1
            ]
    )


# ============================================================
# 21. 三条响应分支
# ============================================================
x_values = df[
    "B_plot"
].to_numpy(
    dtype=float
)


y_values = df[
    "rho"
].to_numpy(
    dtype=float
)


low_ref = interpolate_guide(
    x_values,
    LOW_GUIDE
)


middle_ref = interpolate_guide(
    x_values,
    MIDDLE_GUIDE
)


high_ref = interpolate_guide(
    x_values,
    HIGH_GUIDE
)


df[
    "rho_low_reference"
] = low_ref


df[
    "rho_middle_reference"
] = middle_ref


df[
    "rho_high_reference"
] = high_ref


# ============================================================
# 22. 距离最近分支分类
# ============================================================
distance_matrix = np.column_stack(

    [

        np.abs(
            y_values
            - low_ref
        ),

        np.abs(
            y_values
            - middle_ref
        ),

        np.abs(
            y_values
            - high_ref
        ),
    ]
)


branch_id = np.argmin(

    distance_matrix,

    axis=1
)


branch_names = np.array(

    [

        "low_branch",

        "middle_branch",

        "high_branch",
    ]
)


df[
    "branch_group"
] = branch_names[
    branch_id
]


df[
    "distance_to_branch"
] = distance_matrix[

    np.arange(
        len(df)
    ),

    branch_id
]


# ============================================================
# 23. 两条分类边界
# ============================================================
df[
    "boundary_low_middle"
] = (

    low_ref
    + middle_ref

) / 2.0


df[
    "boundary_middle_high"
] = (

    middle_ref
    + high_ref

) / 2.0


# ============================================================
# 24. 分类数量
# ============================================================
print(
    "\n三响应分支数量："
)


for group in [

    "low_branch",

    "middle_branch",

    "high_branch",

]:

    sub = df[

        df[
            "branch_group"
        ]
        == group
    ]


    print(

        f"{BRANCH_LABELS[group]}: "
        f"{len(sub)}"
    )


# ============================================================
# 25. 保存完整分类节点表
# ============================================================
classification_csv = os.path.join(

    OUTPUT_DIR,

    "corr1_B_rho_three_branch_nodes_with_mapping.csv"
)


df.to_csv(

    classification_csv,

    index=False,

    encoding="utf-8-sig"
)


print(
    "[Saved]",
    classification_csv
)


# ============================================================
# 26. 图1/图2共用坐标刻度设置
#
# 只询问一次。
# X/Y首末主刻度之外各保留3%的空白。
# ============================================================
x_min = float(df["B_plot"].min())
x_max = float(df["B_plot"].max())
y_min = float(df["rho"].min())
y_max = float(df["rho"].max())

(
    scatter_x_ticks,
    scatter_y_ticks,
    xlim_scatter,
    ylim_scatter,
) = ask_scatter_axis_settings(
    x_min,
    x_max,
    y_min,
    y_max
)


# ============================================================
# 27. 图1
# 原始 corr=1 B-rho
# ============================================================
fig, ax = plt.subplots(

    figsize=
        FIGSIZE_SCATTER
)


ax.scatter(

    df[
        "B_plot"
    ],

    df[
        "rho"
    ],

    s=18,

    color=
        RAW_COLOR,

    alpha=0.85,

    edgecolors="none"
)


ax.axvline(

    0,

    color="black",

    linestyle="--",

    linewidth=1.4
)


ax.set_xlabel(

    r"Local bottleneck margin "
    r"$B^{AB}_u\;(\times10^2)$",

    fontsize=13
)


ax.set_ylabel(

    r"Mean local AB density "
    r"$\langle\rho^{AB}_{C_u}\rangle$",

    fontsize=13
)


ax.set_title(

    r"$corr=1$: "
    r"$B$ vs. local AB density",

    fontsize=14
)


apply_scatter_manual_tick_style(
    ax,
    scatter_x_ticks,
    scatter_y_ticks,
    xlim_scatter,
    ylim_scatter
)


plt.tight_layout()


save_figure(

    fig,

    SCATTER_DIR,

    "01_corr1_B_vs_local_density"
)


# ============================================================
# 28. 图2
# 三响应分支散点图
# ============================================================
fig, ax = plt.subplots(

    figsize=
        FIGSIZE_SCATTER
)


# 高 → 中 → 低
for group in [

    "high_branch",

    "middle_branch",

    "low_branch",

]:

    sub = df[

        df[
            "branch_group"
        ]
        == group
    ]


    ax.scatter(

        sub[
            "B_plot"
        ],

        sub[
            "rho"
        ],

        s=18,

        color=
            BRANCH_COLORS[
                group
            ],

        alpha=1.0,

        edgecolors="none",

        label=(

            f"{BRANCH_LABELS[group]} "
            f"(n={len(sub)})"
        )
    )


# ------------------------------------------------------------
# 可选参考曲线
# ------------------------------------------------------------
if SHOW_GUIDE_CURVES:

    xx = np.linspace(

        xlim_scatter[0],

        xlim_scatter[1],

        500
    )


    for guide, group in [

        (
            LOW_GUIDE,
            "low_branch"
        ),

        (
            MIDDLE_GUIDE,
            "middle_branch"
        ),

        (
            HIGH_GUIDE,
            "high_branch"
        ),

    ]:

        ax.plot(

            xx,

            interpolate_guide(
                xx,
                guide
            ),

            color=
                BRANCH_COLORS[
                    group
                ],

            linewidth=2.0,

            zorder=10
        )


ax.axvline(

    0,

    color="black",

    linestyle="--",

    linewidth=1.4,

    zorder=11
)


ax.set_xlabel(

    r"Local bottleneck margin "
    r"$B^{AB}_u\;(\times10^2)$",

    fontsize=13
)


ax.set_ylabel(

    r"Mean local AB density "
    r"$\langle\rho^{AB}_{C_u}\rangle$",

    fontsize=13
)


ax.set_title(

    r"$corr=1$: "
    r"three-branch classification in the "
    r"$B$--$\rho$ plane",

    fontsize=14
)


ax.legend(

    frameon=True,

    fontsize=10,

    loc="upper left"
)


apply_scatter_manual_tick_style(
    ax,
    scatter_x_ticks,
    scatter_y_ticks,
    xlim_scatter,
    ylim_scatter
)


plt.tight_layout()


save_figure(

    fig,

    SCATTER_DIR,

    "02_corr1_B_vs_local_density_three_branches"
)


# ============================================================
# 29. 通用空间图基础设置
# ============================================================
def prepare_mapping_axis(
    ax
):

    ax.set_aspect(
        "equal"
    )


    ax.set_xlabel(

        "Lattice column",

        fontsize=13
    )


    ax.set_ylabel(

        "Lattice row",

        fontsize=13
    )


    apply_four_tick_style(

        ax,

        xlim=(
            -0.5,
            L - 0.5
        ),

        ylim=(
            -0.5,
            L - 0.5
        )
    )


# ============================================================
# 30. 通用浅灰背景
# ============================================================
def plot_background(
    ax
):

    ax.scatter(

        df[
            "col"
        ],

        df[
            "row"
        ],

        s=
            BACKGROUND_SIZE,

        marker="s",

        color=
            BACKGROUND_COLOR,

        alpha=1.0,

        linewidths=0,

        zorder=1
    )


# ============================================================
# 31. 图3
# 全部 B 空间映射
#
# 颜色 = branch
# marker = B sign
#
# B<0 : square
# B>0 : circle
# ============================================================
fig, ax = plt.subplots(

    figsize=
        FIGSIZE_MAP
)


plot_background(
    ax
)


for sign_name in [

    "negative",

    "positive",

    "zero",

]:

    for branch in [

        "low_branch",

        "middle_branch",

        "high_branch",

    ]:

        sub = df[

            (
                df[
                    "B_sign"
                ]
                == sign_name
            )

            &

            (
                df[
                    "branch_group"
                ]
                == branch
            )
        ]


        if sub.empty:
            continue


        ax.scatter(

            sub[
                "col"
            ],

            sub[
                "row"
            ],

            s=
                ALL_B_SIZE,

            marker=
                SIGN_MARKERS[
                    sign_name
                ],

            color=
                BRANCH_COLORS[
                    branch
                ],

            alpha=1.0,

            linewidths=0,

            zorder=4
        )


# ------------------------------------------------------------
# 图例
# ------------------------------------------------------------
legend_handles = [

    Line2D(
        [0],
        [0],

        marker="s",

        linestyle="",

        markersize=8,

        markerfacecolor=
            BRANCH_COLORS[
                "low_branch"
            ],

        markeredgecolor="none",

        label=
            "Low-density branch"
    ),


    Line2D(
        [0],
        [0],

        marker="s",

        linestyle="",

        markersize=8,

        markerfacecolor=
            BRANCH_COLORS[
                "middle_branch"
            ],

        markeredgecolor="none",

        label=
            "Intermediate-density branch"
    ),


    Line2D(
        [0],
        [0],

        marker="s",

        linestyle="",

        markersize=8,

        markerfacecolor=
            BRANCH_COLORS[
                "high_branch"
            ],

        markeredgecolor="none",

        label=
            "High-density branch"
    ),


    Line2D(
        [0],
        [0],

        marker="s",

        linestyle="",

        markersize=8,

        markerfacecolor="#888888",

        markeredgecolor="none",

        label=
            r"$B^{AB}_u<0$"
    ),


    Line2D(
        [0],
        [0],

        marker="o",

        linestyle="",

        markersize=8,

        markerfacecolor="#888888",

        markeredgecolor="none",

        label=
            r"$B^{AB}_u>0$"
    ),
]


ax.legend(

    handles=
        legend_handles,

    frameon=True,

    fontsize=9.5,

    loc=
        "upper right"
)


ax.set_title(

    r"Reverse mapping for all "
    r"$B^{AB}_u$",

    fontsize=14
)


prepare_mapping_axis(
    ax
)


plt.tight_layout()


save_figure(

    fig,

    MAP_DIR,

    "03_all_B_three_branch_spatial_mapping"
)


# ============================================================
# 32. 通用：单独 B sign 空间图
# ============================================================
def plot_sign_mapping(
    sign_name,
    title,
    basename
):

    fig, ax = plt.subplots(

        figsize=
            FIGSIZE_MAP
    )


    # --------------------------------------------------------
    # 全 lattice 灰色背景
    # --------------------------------------------------------
    plot_background(
        ax
    )


    sign_df = df[

        df[
            "B_sign"
        ]
        == sign_name

    ].copy()


    # --------------------------------------------------------
    # 三分支
    # --------------------------------------------------------
    for branch in [

        "low_branch",

        "middle_branch",

        "high_branch",

    ]:

        sub = sign_df[

            sign_df[
                "branch_group"
            ]
            == branch
        ]


        ax.scatter(

            sub[
                "col"
            ],

            sub[
                "row"
            ],

            s=
                MAPPING_SIZE,

            marker=
                SIGN_MARKERS[
                    sign_name
                ],

            color=
                BRANCH_COLORS[
                    branch
                ],

            alpha=1.0,

            linewidths=0,

            zorder=4
        )


    # --------------------------------------------------------
    # 图例
    # --------------------------------------------------------
    handles = []


    for branch in [

        "low_branch",

        "middle_branch",

        "high_branch",

    ]:

        n = len(

            sign_df[

                sign_df[
                    "branch_group"
                ]
                == branch
            ]
        )


        handles.append(

            Line2D(

                [0],
                [0],

                marker=
                    SIGN_MARKERS[
                        sign_name
                    ],

                linestyle="",

                markersize=8,

                markerfacecolor=
                    BRANCH_COLORS[
                        branch
                    ],

                markeredgecolor="none",

                label=(

                    f"{BRANCH_LABELS[branch]} "
                    f"(n={n})"
                )
            )
        )


    ax.legend(

        handles=
            handles,

        frameon=True,

        fontsize=9.5,

        loc=
            "upper right"
    )


    ax.set_title(

        title,

        fontsize=14
    )


    prepare_mapping_axis(
        ax
    )


    plt.tight_layout()


    save_figure(

        fig,

        MAP_DIR,

        basename
    )


# ============================================================
# 33. 图4
# B<0 空间映射
# ============================================================
plot_sign_mapping(

    sign_name=
        "negative",

    title=
        r"Reverse mapping for "
        r"$B^{AB}_u<0$",

    basename=
        "04_B_negative_three_branch_spatial_mapping"
)


# ============================================================
# 34. 图5
# B>0 空间映射
# ============================================================
plot_sign_mapping(

    sign_name=
        "positive",

    title=
        r"Reverse mapping for "
        r"$B^{AB}_u>0$",

    basename=
        "05_B_positive_three_branch_spatial_mapping"
)


# ============================================================
# 35. 分类统计
# ============================================================
summary_rows = []


for sign_name in [

    "all",

    "negative",

    "positive",

]:

    if sign_name == "all":

        current_df = df

    else:

        current_df = df[

            df[
                "B_sign"
            ]
            == sign_name
        ]


    for branch in [

        "low_branch",

        "middle_branch",

        "high_branch",

    ]:

        sub = current_df[

            current_df[
                "branch_group"
            ]
            == branch
        ]


        summary_rows.append(

            {

                "B_sign":
                    sign_name,

                "branch":
                    branch,

                "label":
                    BRANCH_LABELS[
                        branch
                    ],

                "node_count":
                    len(sub),

                "B_mean":
                    sub[
                        "B_AB_u"
                    ].mean(),

                "B_min":
                    sub[
                        "B_AB_u"
                    ].min(),

                "B_max":
                    sub[
                        "B_AB_u"
                    ].max(),

                "rho_mean":
                    sub[
                        "rho"
                    ].mean(),

                "rho_min":
                    sub[
                        "rho"
                    ].min(),

                "rho_max":
                    sub[
                        "rho"
                    ].max(),

            }
        )


summary_df = pd.DataFrame(
    summary_rows
)


summary_csv = os.path.join(

    OUTPUT_DIR,

    "three_branch_spatial_summary.csv"
)


summary_df.to_csv(

    summary_csv,

    index=False,

    encoding="utf-8-sig"
)


print(
    "[Saved]",
    summary_csv
)


# ============================================================
# 36. 分别保存 B<0 / B>0 节点表
# ============================================================
negative_csv = os.path.join(

    OUTPUT_DIR,

    "B_negative_three_branch_nodes.csv"
)


positive_csv = os.path.join(

    OUTPUT_DIR,

    "B_positive_three_branch_nodes.csv"
)


df[

    df[
        "B_sign"
    ]
    == "negative"

].to_csv(

    negative_csv,

    index=False,

    encoding="utf-8-sig"
)


df[

    df[
        "B_sign"
    ]
    == "positive"

].to_csv(

    positive_csv,

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 37. README
# ============================================================
readme_file = os.path.join(

    OUTPUT_DIR,

    "README.txt"
)


with open(

    readme_file,

    "w",

    encoding="utf-8"

) as f:

    f.write(

        "corr=1 three-branch classification "
        "and spatial reverse mapping\n\n"
    )


    f.write(

        "Classification:\n"
        "Low-density branch\n"
        "Intermediate-density branch\n"
        "High-density branch\n\n"
    )


    f.write(

        "Figure 1:\n"
        "Raw B-rho scatter.\n\n"
    )


    f.write(

        "Figure 2:\n"
        "Three-branch B-rho classification.\n\n"
    )


    f.write(

        "Figure 3:\n"
        "Spatial mapping for all B.\n"
        "Square = B<0\n"
        "Circle = B>0\n\n"
    )


    f.write(

        "Figure 4:\n"
        "Spatial mapping for B<0.\n\n"
    )


    f.write(

        "Figure 5:\n"
        "Spatial mapping for B>0.\n"
    )


# ============================================================
# 38. 完成
# ============================================================
print(
    "\n======================================"
)

print(
    "全部完成。"
)

print(
    "======================================"
)


print(
    f"\n输出目录：\n"
    f"{OUTPUT_DIR}"
)


print(
    "\n生成 5 张图："
)


print(
    "1. corr=1 原始 B-rho 散点图"
)

print(
    "2. corr=1 三响应分支分类图"
)

print(
    "3. 全部 B 空间映射图"
)

print(
    "4. B<0 空间映射图"
)

print(
    "5. B>0 空间映射图"
)