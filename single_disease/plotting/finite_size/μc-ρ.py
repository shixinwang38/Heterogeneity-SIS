# -*- coding: utf-8 -*-

"""
有限尺度爆发阈值绘图

X:
    System size L

左Y:
    mu_c(sigma=0)
    mu_c(sigma=1/3)

右Y:
    |mu_c(sigma=1/3)-mu_c(sigma=0)|


rho:
    0.002
    0.003
    0.004
    0.005
    0.006
"""

# Read simulation files from the matching simulation directory.
from pathlib import Path as _BundlePath
import os as _bundle_os
_BUNDLE_ROOT = _BundlePath(__file__).resolve().parents[3]
_SIMULATION_DIR = _BUNDLE_ROOT / 'single_disease/simulation/finite_size'
_bundle_os.chdir(_SIMULATION_DIR)



import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# ==================================================
# 路径
# ==================================================

BASE_DIR = str(_SIMULATION_DIR)


OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "mu_c_rho_scale_results"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)



# ==================================================
# rho路径
# ==================================================

RHO_PATHS = {

    0.002:
    "sis_lattice_outbreak_recursive_verify",

    0.003:
    "sis_lattice_outbreak_rho_003_006/rho_0p003",

    0.004:
    "sis_lattice_outbreak_rho_003_006/rho_0p004",

    0.005:
    "sis_lattice_outbreak_rho_003_006/rho_0p005",

    0.006:
    "sis_lattice_outbreak_rho_003_006/rho_0p006"

}



# ==================================================
# 绘图参数
# ==================================================

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"

plt.rcParams["font.size"] = 12

plt.rcParams["axes.linewidth"] = 1.2

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ==================================================
# 固定刻度与坐标留白
# ==================================================

LEFT_Y_MAJOR_TICKS = [1.0, 1.2, 1.4, 1.6]
LEFT_Y_MINOR_TICKS = [1.1, 1.3, 1.5]

RIGHT_Y_MAJOR_TICKS = [0.0, 0.002, 0.004, 0.006]
RIGHT_Y_MINOR_TICKS = [0.001, 0.003, 0.005]

AXIS_PAD_RATIO = 0.03


def get_padded_limits(values, required_ticks=None, pad_ratio=AXIS_PAD_RATIO):
    """同时覆盖实际数据与指定刻度，并在两端各增加固定比例留白。"""
    arrays = [np.asarray(values, dtype=float)]

    if required_ticks is not None:
        arrays.append(np.asarray(required_ticks, dtype=float))

    combined = np.concatenate(arrays)
    vmin = float(np.nanmin(combined))
    vmax = float(np.nanmax(combined))

    if vmax <= vmin:
        return vmin - 1.0, vmax + 1.0

    pad = (vmax - vmin) * pad_ratio
    return vmin - pad, vmax + pad



# ==================================================
# 读取final阈值文件
# ==================================================

def read_threshold(path):


    root = os.path.join(
        BASE_DIR,
        path
    )


    # 只读取最终阈值
    files = glob.glob(
        os.path.join(
            root,
            "**",
            "outbreak_threshold_final.csv"
        ),
        recursive=True
    )


    if len(files)==0:

        raise FileNotFoundError(
            f"没有找到final阈值文件:\n{root}"
        )


    data=[]


    for f in files:


        print("\n读取文件:")
        print(f)


        df=pd.read_csv(f)


        print("列名:")
        print(
            list(df.columns)
        )


        # 你的C++输出固定结构
        tmp=df[
            [
                "L",
                "sigma",
                "mu_c"
            ]
        ].copy()


        data.append(tmp)



    data=pd.concat(
        data,
        ignore_index=True
    )


    # ==============================
    # 类型转换
    # ==============================

    data["L"]=pd.to_numeric(
        data["L"],
        errors="coerce"
    )


    data["sigma"]=pd.to_numeric(
        data["sigma"],
        errors="coerce"
    )


    data["mu_c"]=pd.to_numeric(
        data["mu_c"],
        errors="coerce"
    )


    # 删除无效
    data=data.dropna()


    data["L"]=data["L"].astype(int)



    # ==============================
    # 打印检查
    # ==============================

    print("\n==============================")

    print("最终读取:")

    print(
        data.head(10)
    )


    print("\n尺度:")

    print(
        sorted(
            data["L"].unique()
        )
    )


    print("\nsigma:")

    print(
        sorted(
            data["sigma"].unique()
        )
    )


    print("\n数据量:")

    print(
        len(data)
    )

    print("==============================\n")


    return data




# ==================================================
# 绘图
# ==================================================

def plot_rho(rho,data):


    print(
        "绘制 rho=",
        rho
    )


    # sigma=0

    sigma0=data[
        np.isclose(
            data["sigma"],
            0,
            atol=1e-6
        )
    ]


    # sigma=1/3

    sigma1=data[
        np.isclose(
            data["sigma"],
            1/3,
            atol=1e-6
        )
    ]



    if len(sigma0)==0:

        raise RuntimeError(
            "没有找到 sigma=0 数据"
        )


    if len(sigma1)==0:

        raise RuntimeError(
            "没有找到 sigma=1/3 数据"
        )



    mu0=sigma0.groupby(
        "L"
    )["mu_c"].mean()



    mu1=sigma1.groupby(
        "L"
    )["mu_c"].mean()



    common_L=sorted(
        list(
            set(mu0.index)
            &
            set(mu1.index)
        )
    )


    if len(common_L)==0:

        raise RuntimeError(
            "两个sigma没有共同尺度"
        )



    y0=np.array(
        [
            mu0[L]
            for L in common_L
        ]
    )


    y1=np.array(
        [
            mu1[L]
            for L in common_L
        ]
    )


    delta=np.abs(
        y1-y0
    )



    # ==============================
    # 绘图
    # ==============================

    fig,ax1=plt.subplots(
        figsize=(6,5)
    )



    ax1.plot(
        common_L,
        y0,
        "o-",
        color="black",
        linewidth=2,
        markersize=6,
        label=r"$\sigma=0$"
    )



    ax1.plot(
        common_L,
        y1,
        "s-",
        color="#7A0177",
        linewidth=2,
        markersize=6,
        label=r"$\sigma=1/3$"
    )



    ax1.set_xlabel(
        "System size L"
    )


    # 每个 rho 子图直接使用其实际拥有的共同 L 值作为 X 轴主刻度
    ax1.set_xticks(
        common_L
    )


    ax1.set_xticklabels(
        [str(L) for L in common_L]
    )


    # X轴覆盖全部实际 L，并在左右两端各保留3%留白
    x_min, x_max = get_padded_limits(common_L)
    ax1.set_xlim(x_min, x_max)


    ax1.set_ylabel(
        r"$\mu_c$"
    )


    # 左Y轴：固定主刻度、主刻度之间一个小刻度，并保留3%留白
    ax1.set_yticks(LEFT_Y_MAJOR_TICKS)
    ax1.set_yticks(LEFT_Y_MINOR_TICKS, minor=True)

    left_y_min, left_y_max = get_padded_limits(
        np.concatenate([y0, y1]),
        LEFT_Y_MAJOR_TICKS,
    )
    ax1.set_ylim(left_y_min, left_y_max)


    ax1.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=4,
    )


    ax1.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=2.5,
    )


    ax2=ax1.twinx()



    ax2.plot(
        common_L,
        delta,
        "^--",
        color="#2C7FB8",
        linewidth=2,
        markersize=6,
        label=r"$|\Delta\mu_c|$"
    )


    ax2.set_ylabel(
        r"$|\mu_c(\sigma=1/3)-\mu_c(\sigma=0)|$"
    )


    # 右Y轴：固定主刻度、主刻度之间一个小刻度，并保留3%留白
    ax2.set_yticks(RIGHT_Y_MAJOR_TICKS)
    ax2.set_yticks(RIGHT_Y_MINOR_TICKS, minor=True)

    right_y_min, right_y_max = get_padded_limits(
        delta,
        RIGHT_Y_MAJOR_TICKS,
    )
    ax2.set_ylim(right_y_min, right_y_max)


    ax2.tick_params(
        axis="y",
        which="major",
        direction="in",
        length=4,
    )


    ax2.tick_params(
        axis="y",
        which="minor",
        direction="in",
        length=2.5,
    )


    # 合并左右 Y 轴的图例，避免两个独立图例在右下角互相重叠
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        frameon=False,
        loc="lower right"
    )



    ax1.set_title(
        rf"Finite-size outbreak threshold ($\rho_c={rho:.3f}$)"
    )



    fig.tight_layout()



    name=f"mu_c_scale_rho_{rho:.3f}"



    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            name+".png"
        ),
        dpi=600,
        bbox_inches="tight"
    )


    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            name+".pdf"
        ),
        bbox_inches="tight"
    )


    plt.close()



# ==================================================
# 主程序
# ==================================================

if __name__=="__main__":


    for rho,path in RHO_PATHS.items():


        print(
            "\n=============================="
        )

        print(
            "processing rho =",
            rho
        )


        df=read_threshold(
            path
        )


        plot_rho(
            rho,
            df
        )


        print(
            "完成 rho =",
            rho
        )



    print("\n全部完成")

    print(
        "输出目录:"
    )

    print(
        OUTPUT_DIR
    )
