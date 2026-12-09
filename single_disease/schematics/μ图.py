import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib import font_manager
from matplotlib.ticker import AutoMinorLocator


# =====================================================
# 1. 配置区
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

CSV1_PATH = BASE_DIR / "mu_1.000_range_0.000_2.000.csv"
CSV2_PATH = BASE_DIR / "mu_2.000_range_1.000_3.000.csv"

OUTPUT_PDF = BASE_DIR / "distribution_judgement.pdf"

# 横轴范围，保持和你原图接近
X_MIN = 0
X_MAX = 3

# 直方图分箱数
BIN_COUNT = 60

# 是否弹出图窗
# False：只保存 PDF，不显示图片窗口
# True：保存 PDF，同时显示图片窗口
SHOW_FIGURE = False

# 判断阈值
ROW_SHIFT_STD_RATIO_TOL = 0.08   # data2-data1 的标准差阈值（相对 pooled std）
CORR_SHIFT_TOL = 0.98            # 判断“整体平移”时的相关系数阈值
HIST_TV_TOL = 0.20               # 平移后直方图差异阈值
INDEPENDENT_CORR_ABS_MAX = 0.30  # 判断“独立随机”时，相关系数绝对值不能太大


# =====================================================
# 2. 中文字体设置
# =====================================================

def set_chinese_font():
    candidates = [
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS"
    ]

    installed = {f.name for f in font_manager.fontManager.ttflist}

    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            break

    plt.rcParams["axes.unicode_minus"] = False


set_chinese_font()


# =====================================================
# 3. 读取 CSV（默认无表头，读取第一列）
# =====================================================

def read_csv_numeric_column(csv_path):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到文件：{csv_path}")

    # 你的 csv 看起来是无表头格式
    df = pd.read_csv(csv_path, header=None)

    # 默认读取第一列
    data = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=float)

    if len(data) == 0:
        raise ValueError(f"{csv_path.name} 中没有读到有效数值")

    print(f"{csv_path.name}：读取第 1 列，有效数据量 = {len(data)}")
    return data


# =====================================================
# 4. 正态密度函数
# =====================================================

def normal_pdf(x, mean, std):
    if std <= 0:
        return np.zeros_like(x)

    return 1 / (std * np.sqrt(2 * np.pi)) * np.exp(
        -0.5 * ((x - mean) / std) ** 2
    )


# =====================================================
# 5. 获取直方图中真正有数据的范围
#    用来避免曲线在无数据区域拖长尾
# =====================================================

def get_nonzero_hist_range(data, bins):
    counts, edges = np.histogram(data, bins=bins)
    nonzero_idx = np.where(counts > 0)[0]

    if len(nonzero_idx) == 0:
        return data.min(), data.max()

    left = edges[nonzero_idx[0]]
    right = edges[nonzero_idx[-1] + 1]
    return left, right


# =====================================================
# 6. 计算两个直方图差异
#    Total Variation Distance，越小越接近
# =====================================================

def histogram_tv_distance(data_a, data_b, bins):
    hist_a, edges = np.histogram(data_a, bins=bins, density=True)
    hist_b, _ = np.histogram(data_b, bins=bins, density=True)

    hist_a = np.nan_to_num(hist_a, nan=0.0, posinf=0.0, neginf=0.0)
    hist_b = np.nan_to_num(hist_b, nan=0.0, posinf=0.0, neginf=0.0)

    bin_widths = np.diff(edges)
    tv = 0.5 * np.sum(np.abs(hist_a - hist_b) * bin_widths)

    return tv


# =====================================================
# 7. 分析两组数据关系
# =====================================================

def analyze_relation(data1, data2, bins):
    data1 = np.asarray(data1, dtype=float)
    data2 = np.asarray(data2, dtype=float)

    mean1 = data1.mean()
    mean2 = data2.mean()

    std1 = data1.std(ddof=1)
    std2 = data2.std(ddof=1)

    mean_diff = mean2 - mean1
    pooled_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)

    can_row_compare = len(data1) == len(data2)

    if can_row_compare:
        row_diff = data2 - data1
        row_diff_mean = row_diff.mean()
        row_diff_std = row_diff.std(ddof=1)

        if std1 > 0 and std2 > 0:
            corr = np.corrcoef(data1, data2)[0, 1]
        else:
            corr = np.nan
    else:
        row_diff_mean = np.nan
        row_diff_std = np.nan
        corr = np.nan

    # 用 mean 差值把 data2 平移回来，仅用于分布比较
    data2_shift_back = data2 - mean_diff

    hist_tv_original = histogram_tv_distance(data1, data2, bins)
    hist_tv_after_shift = histogram_tv_distance(data1, data2_shift_back, bins)

    # 判断是否逐行整体平移
    if can_row_compare:
        shift_std_threshold = max(ROW_SHIFT_STD_RATIO_TOL * pooled_std, 1e-12)

        is_row_shift = (
            row_diff_std <= shift_std_threshold
            and corr >= CORR_SHIFT_TOL
        )
    else:
        is_row_shift = False

    # 判断平移回来后分布是否接近
    hist_aligned_after_shift = hist_tv_after_shift <= HIST_TV_TOL

    # 生成标题与右侧说明框
    if is_row_shift:
        judgement = "整体平移产生"
        main_title = "1. 平移分布对比图"
        sub_title = (
            f"均值检查结果：{mean1:.4g} 和 {mean2:.4g}，两个分布呈整体平移关系"
        )
        note_text = "整体平移关系"

    elif hist_aligned_after_shift and can_row_compare and abs(corr) <= INDEPENDENT_CORR_ABS_MAX:
        judgement = "独立随机产生"
        main_title = "2. 独立随机分布对比图"
        sub_title = (
            f"均值检查结果：{mean1:.4g} 和 {mean2:.4g}，两个分布更像独立随机生成"
        )
        note_text = "两个数据独立生成"

    elif hist_aligned_after_shift and not can_row_compare:
        judgement = "分布像平移，但无法判断逐行平移"
        main_title = "分布关系对比图"
        sub_title = (
            f"均值检查结果：{mean1:.4g} 和 {mean2:.4g}，两个分布形状较接近"
        )
        note_text = "分布接近"

    else:
        judgement = "关系不明显"
        main_title = "分布关系对比图"
        sub_title = (
            f"均值检查结果：{mean1:.4g} 和 {mean2:.4g}，关系不明显或无法确定"
        )
        note_text = "关系不明显"

    return {
        "mean1": mean1,
        "mean2": mean2,
        "std1": std1,
        "std2": std2,
        "mean_diff": mean_diff,
        "pooled_std": pooled_std,
        "can_row_compare": can_row_compare,
        "row_diff_mean": row_diff_mean,
        "row_diff_std": row_diff_std,
        "corr": corr,
        "hist_tv_original": hist_tv_original,
        "hist_tv_after_shift": hist_tv_after_shift,
        "judgement": judgement,
        "main_title": main_title,
        "sub_title": sub_title,
        "note_text": note_text
    }


# =====================================================
# 8. 绘制单张图，并输出 PDF
# =====================================================

def plot_single_distribution(data1, data2, results, bins, output_pdf):
    blue = "#2E86DE"
    orange = "#F39C34"

    fig, ax = plt.subplots(figsize=(6, 5.6), dpi=160)

    # 直方图
    ax.hist(
        data1,
        bins=bins,
        density=True,
        alpha=0.28,
        color=blue,
        edgecolor="white",
        linewidth=1.0
    )

    ax.hist(
        data2,
        bins=bins,
        density=True,
        alpha=0.28,
        color=orange,
        edgecolor="white",
        linewidth=1.0
    )

    # 拟合曲线：只在有数据的区间画
    left1, right1 = get_nonzero_hist_range(data1, bins)
    left2, right2 = get_nonzero_hist_range(data2, bins)

    x1 = np.linspace(left1, right1, 400)
    x2 = np.linspace(left2, right2, 400)

    y1 = normal_pdf(x1, results["mean1"], results["std1"])
    y2 = normal_pdf(x2, results["mean2"], results["std2"])

    ax.plot(x1, y1, color=blue, linewidth=2)
    ax.plot(x2, y2, color=orange, linewidth=2)

    # 均值虚线
    ax.axvline(results["mean1"], color=blue, linestyle="--", linewidth=1.4)
    ax.axvline(results["mean2"], color=orange, linestyle="--", linewidth=1.4)

    # 主标题
    fig.text(
        0.5, 0.965,
        results["main_title"],
        ha="center",
        va="top",
        fontsize=18,
        fontweight="bold"
    )

    # 副标题
    fig.text(
        0.5, 0.915,
        results["sub_title"],
        ha="center",
        va="top",
        fontsize=11
    )

    # 图例
    legend_handles = [
        Patch(facecolor=blue, alpha=0.65, label=f"数据1 (mean≈{results['mean1']:.2f})"),
        Patch(facecolor=orange, alpha=0.65, label=f"数据2 (mean≈{results['mean2']:.2f})"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=1.2, label="均值虚线")
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        fontsize=8
    )

    # 右侧说明框：不写“数据2 = ...”
    ax.text(
        2.45,
        0.85,
        results["note_text"],
        fontsize=8.5,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="gray",
            alpha=0.95
        )
    )

    # 坐标轴
    ax.set_xlabel("R 值", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)

    ax.set_xlim(X_MIN, X_MAX + 0.1)
    ax.set_ylim(0, 1.25)

    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 0.4, 0.8, 1.2])

    # 关键修改：
    # X、Y 轴刻度朝内；每两个大刻度之间加入 1 个小刻度，小刻度不显示数字
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=False,
        right=False
    )

    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        top=False,
        right=False,
        labelbottom=False,
        labelleft=False
    )

    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.spines["top"].set_linewidth(1.0)
    ax.spines["right"].set_linewidth(1.0)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.grid(False)

    plt.tight_layout(rect=[0.04, 0.04, 0.98, 0.88])

    # 保存为 PDF
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight")

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)

    print(f"\nPDF 已输出：{output_pdf}")


# =====================================================
# 9. 主程序
# =====================================================

def main():
    print("当前工作目录：", os.getcwd())
    print("脚本所在目录：", BASE_DIR)
    print("CSV1 路径：", CSV1_PATH)
    print("CSV2 路径：", CSV2_PATH)

    data1 = read_csv_numeric_column(CSV1_PATH)
    data2 = read_csv_numeric_column(CSV2_PATH)

    if len(data1) < 2 or len(data2) < 2:
        raise ValueError("每个 CSV 至少需要两个有效数值")

    bins = np.linspace(X_MIN, X_MAX, BIN_COUNT + 1)

    results = analyze_relation(data1, data2, bins)

    print("\n========== 数据统计 ==========")
    print(f"CSV1 样本数：{len(data1)}")
    print(f"CSV2 样本数：{len(data2)}")
    print(f"CSV1 mean：{results['mean1']}")
    print(f"CSV2 mean：{results['mean2']}")
    print(f"mean2 - mean1：{results['mean_diff']}")
    print(f"CSV1 std：{results['std1']}")
    print(f"CSV2 std：{results['std2']}")

    print("\n========== 逐行比较 ==========")
    if results["can_row_compare"]:
        print(f"data2 - data1 的均值：{results['row_diff_mean']}")
        print(f"data2 - data1 的标准差：{results['row_diff_std']}")
        print(f"逐行相关系数：{results['corr']}")
    else:
        print("两个 CSV 长度不同，无法逐行比较。")

    print("\n========== 直方图比较 ==========")
    print(f"原始直方图差异：{results['hist_tv_original']}")
    print(f"按 mean 差值平移后直方图差异：{results['hist_tv_after_shift']}")

    print("\n========== 判断结果 ==========")
    print(results["judgement"])

    plot_single_distribution(
        data1=data1,
        data2=data2,
        results=results,
        bins=bins,
        output_pdf=OUTPUT_PDF
    )


if __name__ == "__main__":
    main()