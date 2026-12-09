# -*- coding: utf-8 -*-
"""
SVI均值与标准差28图：
原24图保持不变
       + 新增4张“SVI均值/标准差 × 县级暴发至峰值时间均值/标准差”单图
州标签恢复 + 散点180 + 内部坐标轴框正方形 + 95%置信区间延伸至X轴边界
================================================================

使用方法
--------
1. 将本代码与原代码放在同一个文件夹；
2. 原代码文件名应包含：
   “12图Y轴参数可调_去标签_拟合线增强版”
3. 直接运行本代码；
4. 不修改原代码；
5. 图件输出到新的文件夹。

保留内容
--------
- 原有全部数据读取、筛选和指标计算方法；
- SVI_TOTAL；
- 原12张图的Y_AXIS_SETTINGS；
- 新增4张图沿用对应均值图的Y轴设置；
- 新增8张图沿用对应标准差图的Y轴设置；
- Y轴上下3%留白；
- 散点大小 s=180；
- 拟合线宽度 3.2；
- PNG和PDF输出。

新增内容
--------
- 每个州显示缩写；
- 单图标签字号可调；
- 组合图标签字号可调；
- 拟合线及95%置信区间延伸至完整X轴边界；
- 每张散点图的内部坐标轴线框固定为正方形；
- 新增4张单图：X轴为州内县级SVI标准差，Y轴依次为原SVI均值组的A—D四个指标；
- 新增4图单独输出到“03_SVI标准差_X轴_均值组四指标”文件夹；
- 新增8张单图：X轴为州内县级SVI均值，Y轴依次为原SVI标准差组的8个指标；
- 新增8图单独输出到“04_SVI均值_X轴_标准差组八指标”文件夹；
- 新增4张单图：X轴分别为SVI标准差、SVI均值，Y轴分别为县级暴发至峰值时间标准差、均值；
- 新增4图单独输出到“05_县级暴发至峰值_四图”文件夹。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


# ============================================================
# 0. 文件路径
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

SOURCE_PATTERNS = ["usa_scatter_base.py"]


# ============================================================
# 1. 绘图参数
# ============================================================

# 是否显示州缩写
SHOW_STATE_LABELS = True

# 单独图中的州缩写字号
STATE_LABEL_FONTSIZE_SINGLE = 15.0

# 组合图中的州缩写字号
# 后续缩小并拼成2×4时，标签会比单图更醒目
STATE_LABEL_FONTSIZE_GROUP = 10.0

# 标签相对散点的水平和垂直偏移
STATE_LABEL_OFFSET = (3, 3)

# 标签颜色
STATE_LABEL_COLOR = "black"

# 是否将拟合线和置信区间延伸到X轴左右边界
EXTEND_CI_TO_X_AXIS_LIMITS = True

# 拟合线宽度
REGRESSION_LINEWIDTH = 3.2

# 图例中的拟合线宽度
LEGEND_LINEWIDTH = 2.6

# 散点大小保持不变
POINT_SIZE = 180

# 散点边框宽度保持不变
POINT_EDGE_WIDTH = 1.0

# 每个散点图内部坐标轴线框是否固定为正方形
# 仅改变坐标框的外观长宽比，不改变X/Y数据范围和计算结果。
SQUARE_AXES_FRAME = True

# 县级“暴发日”采用与州级暴发日一致的持续性思想：
# 7日移动平均病例率连续14天达到暴发阈值。
COUNTY_OUTBREAK_CONSECUTIVE_DAYS = 14

# ============================================================
# 两张“县级暴发至峰值时间均值”图的Y轴手动参数
# ============================================================
# 这三项会同时控制：
# 1. X轴为SVI标准差、Y轴为县级暴发至峰值时间均值；
# 2. X轴为SVI均值、Y轴为县级暴发至峰值时间均值。
# 修改下面三个参数即可同步调整两张图。
OUTBREAK_TO_PEAK_MEAN_Y_MIN = 20
OUTBREAK_TO_PEAK_MEAN_Y_MAX = 140
OUTBREAK_TO_PEAK_MEAN_Y_TICKS = [20, 70.0, 140.0]


# ============================================================
# 2. 自动寻找原代码
# ============================================================
def find_source_script() -> Path:
    candidates: List[Path] = []

    for pattern in SOURCE_PATTERNS:
        for path in (_COUNTRY_DIR / "code/analysis").glob(pattern):
            if not path.is_file():
                continue

            if path.resolve() == Path(__file__).resolve():
                continue

            candidates.append(path.resolve())

    candidates = list(
        {
            str(path): path
            for path in candidates
        }.values()
    )

    if not candidates:
        raise FileNotFoundError(
            "没有找到原代码。\n\n"
            "请把本代码与下列原代码放在同一文件夹：\n"
            "SVI_均值与标准差12图_整合输出_方案A_"
            "12图Y轴参数可调_去标签_拟合线增强版.py"
        )

    candidates.sort(
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    selected = candidates[0]

    print(f"使用原代码：{selected}")

    return selected


# ============================================================
# 3. 加载原代码
# ============================================================
def load_source_module(path: Path):
    module_name = "svi_scatter_original_module"

    module_spec = importlib.util.spec_from_file_location(
        module_name,
        str(path),
    )

    if (
        module_spec is None
        or module_spec.loader is None
    ):
        raise ImportError(
            f"无法加载原代码：{path}"
        )

    module = importlib.util.module_from_spec(
        module_spec
    )

    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)

    return module


SOURCE_FILE = find_source_script()
original = load_source_module(SOURCE_FILE)


# ============================================================
# 4. 使用新的输出文件夹
# ============================================================
OUTPUT_DIR = (
    BASE_DIR
    / (
        "整合散点图_原24图加县级暴发至峰值四图_28图版_"
        "州标签恢复_散点180_内部坐标框正方形版"
    )
)

STD_DIR = OUTPUT_DIR / "01_SVI标准差_8图"
STD_SINGLE_DIR = STD_DIR / "03_单独图"

MEAN_DIR = OUTPUT_DIR / "02_SVI均值_4图"
MEAN_SINGLE_DIR = MEAN_DIR / "02_单独图"

# 新增4张图直接放在03文件夹中，不生成2×2组合图。
EXTRA_DIR = OUTPUT_DIR / "03_SVI标准差_X轴_均值组四指标"

# 新增8张图直接放在04文件夹中，不生成组合图。
EXTRA_MEAN_STD_DIR = OUTPUT_DIR / "04_SVI均值_X轴_标准差组八指标"

# 新增4张“县级暴发至峰值时间”图统一放入05文件夹。
OUTBREAK_TO_PEAK_DIR = OUTPUT_DIR / "05_县级暴发至峰值_四图"

CSV_DIR = OUTPUT_DIR / "00_运行检查与中间指标"

for directory in [
    OUTPUT_DIR,
    STD_DIR,
    STD_SINGLE_DIR,
    MEAN_DIR,
    MEAN_SINGLE_DIR,
    EXTRA_DIR,
    EXTRA_MEAN_STD_DIR,
    OUTBREAK_TO_PEAK_DIR,
    CSV_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# 覆盖原模块中的输出路径
original.OUTPUT_DIR = OUTPUT_DIR
original.STD_DIR = STD_DIR
original.STD_SINGLE_DIR = STD_SINGLE_DIR
original.MEAN_DIR = MEAN_DIR
original.MEAN_SINGLE_DIR = MEAN_SINGLE_DIR
original.CSV_DIR = CSV_DIR


# ============================================================
# 5. 线性回归和95%置信区间
# ============================================================
def regression_and_ci(
    x: np.ndarray,
    y: np.ndarray,
    x_display_min: Optional[float] = None,
    x_display_max: Optional[float] = None,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """
    计算一元线性回归及回归平均趋势的95%置信区间。

    当提供x_display_min和x_display_max时，拟合线和置信区间
    将延伸到整个X轴左右边界。

    注意：
    延伸部分仍按照原线性回归模型重新计算，不是简单拉伸图形。
    """
    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if (
        len(x) < 3
        or np.unique(x).size < 2
    ):
        return None, None, None, None

    # 一元线性回归
    slope, intercept = np.polyfit(
        x,
        y,
        1,
    )

    # 默认只使用真实数据范围
    xmin = float(x.min())
    xmax = float(x.max())

    # 按要求延伸到X轴边界
    if EXTEND_CI_TO_X_AXIS_LIMITS:
        if (
            x_display_min is not None
            and np.isfinite(x_display_min)
        ):
            xmin = float(x_display_min)

        if (
            x_display_max is not None
            and np.isfinite(x_display_max)
        ):
            xmax = float(x_display_max)

    if xmax <= xmin:
        xmin = float(x.min())
        xmax = float(x.max())

    xx = np.linspace(
        xmin,
        xmax,
        300,
    )

    yy = (
        intercept
        + slope * xx
    )

    observed_fitted = (
        intercept
        + slope * x
    )

    residual = (
        y
        - observed_fitted
    )

    if len(x) <= 2:
        return xx, yy, None, None

    sxx = np.sum(
        (x - x.mean()) ** 2
    )

    if sxx <= 0:
        return xx, yy, None, None

    # 回归残差标准差
    residual_std = np.sqrt(
        np.sum(residual ** 2)
        / (len(x) - 2)
    )

    # 回归平均趋势的标准误
    se = residual_std * np.sqrt(
        1.0 / len(x)
        + (
            (xx - x.mean()) ** 2
            / sxx
        )
    )

    # 使用t分布计算95%置信区间
    critical = (
        original.stats.t.ppf(
            0.975,
            len(x) - 2,
        )
        if original.stats is not None
        else 1.96
    )

    lower = (
        yy
        - critical * se
    )

    upper = (
        yy
        + critical * se
    )

    return (
        xx,
        yy,
        lower,
        upper,
    )


# ============================================================
# 6. 绘制单个散点面板
# ============================================================
def draw_scatter_panel(
    ax: plt.Axes,
    spec,
    x_mode: str,
    state_label_fontsize: float,
) -> None:
    pair = (
        spec.data[
            [
                "STATE",
                spec.x_col,
                spec.y_col,
            ]
        ]
        .dropna()
        .copy()
    )

    pair = (
        pair
        .sort_values(spec.x_col)
        .reset_index(drop=True)
    )

    x = pair[
        spec.x_col
    ].to_numpy(dtype=float)

    y = pair[
        spec.y_col
    ].to_numpy(dtype=float)

    # --------------------------------------------------------
    # 散点
    # --------------------------------------------------------
    ax.scatter(
        x,
        y,
        s=POINT_SIZE,
        c=spec.point_color,
        alpha=0.90,
        edgecolors=original.POINT_EDGE_COLOR,
        linewidths=POINT_EDGE_WIDTH,
        zorder=3,
    )

    # --------------------------------------------------------
    # 标题和坐标轴标题
    # --------------------------------------------------------
    ax.set_title(
        f"({spec.letter}) {spec.title}",
        fontsize=12,
    )

    ax.set_xlabel(
        spec.x_label,
        fontsize=10.5,
    )

    ax.set_ylabel(
        spec.y_label,
        fontsize=10.5,
    )

    # --------------------------------------------------------
    # 先设置X轴
    # --------------------------------------------------------
    original.style_x_axis(
        ax,
        x,
        mode=x_mode,
    )

    x_display_min, x_display_max = (
        ax.get_xlim()
    )

    # --------------------------------------------------------
    # 回归线及95%置信区间
    # --------------------------------------------------------
    (
        xx,
        yy,
        lower,
        upper,
    ) = regression_and_ci(
        x,
        y,
        x_display_min=x_display_min,
        x_display_max=x_display_max,
    )

    legend_handles: List[object] = []

    if (
        xx is not None
        and yy is not None
    ):
        ax.plot(
            xx,
            yy,
            "--",
            color=spec.line_color,
            linewidth=REGRESSION_LINEWIDTH,
            zorder=2,
        )

        legend_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="--",
                color=spec.line_color,
                linewidth=LEGEND_LINEWIDTH,
                label="线性拟合",
            )
        )

        if (
            lower is not None
            and upper is not None
        ):
            ax.fill_between(
                xx,
                lower,
                upper,
                color=spec.point_color,
                alpha=original.CI_ALPHA,
                zorder=1,
            )

            legend_handles.append(
                Patch(
                    facecolor=spec.point_color,
                    edgecolor="none",
                    alpha=original.CI_ALPHA,
                    label="95%置信区间",
                )
            )

    # --------------------------------------------------------
    # 州缩写
    # --------------------------------------------------------
    if SHOW_STATE_LABELS:
        for _, row in pair.iterrows():
            ax.annotate(
                str(row["STATE"]),
                (
                    float(
                        row[spec.x_col]
                    ),
                    float(
                        row[spec.y_col]
                    ),
                ),
                xytext=STATE_LABEL_OFFSET,
                textcoords="offset points",
                fontsize=state_label_fontsize,
                color=STATE_LABEL_COLOR,
                ha="left",
                va="bottom",
                clip_on=True,
                zorder=4,
            )

    # --------------------------------------------------------
    # Pearson和Spearman
    # --------------------------------------------------------
    (
        pearson_r,
        pearson_p,
    ) = original.safe_correlation(
        x,
        y,
        "pearson",
    )

    (
        spearman_r,
        spearman_p,
    ) = original.safe_correlation(
        x,
        y,
        "spearman",
    )

    ax.text(
        0.02,
        0.98,
        f"N = {len(pair)}\n"
        f"Pearson r = "
        f"{original.fmt_num(pearson_r)}, "
        f"p = {original.fmt_num(pearson_p)}\n"
        f"Spearman ρ = "
        f"{original.fmt_num(spearman_r)}, "
        f"p = {original.fmt_num(spearman_p)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.90,
        },
        zorder=6,
    )

    # --------------------------------------------------------
    # Y轴
    # 保留原代码中12张图的手动Y轴参数和3%留白
    # --------------------------------------------------------
    original.style_y_axis(
        ax,
        y,
        spec_name=spec.out_base.name,
    )

    # --------------------------------------------------------
    # 内部坐标轴线框固定为正方形
    # set_box_aspect(1)只控制坐标框高/宽=1，
    # 不要求X轴和Y轴的数据单位长度相等，因此不会改变数据含义。
    # --------------------------------------------------------
    if SQUARE_AXES_FRAME:
        ax.set_box_aspect(1)

    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc=spec.legend_loc,
            fontsize=8,
            frameon=True,
        )


# ============================================================
# 7. 保存单图
# ============================================================
def save_single_plot(
    spec,
    x_mode: str,
    figsize: Tuple[float, float] = (
        7.0,
        5.4,
    ),
) -> None:
    fig, ax = plt.subplots(
        figsize=figsize
    )

    draw_scatter_panel(
        ax,
        spec,
        x_mode=x_mode,
        state_label_fontsize=(
            STATE_LABEL_FONTSIZE_SINGLE
        ),
    )

    fig.tight_layout()

    png_path = (
        spec.out_base
        .with_suffix(".png")
    )

    pdf_path = (
        spec.out_base
        .with_suffix(".pdf")
    )

    fig.savefig(
        png_path,
        dpi=600,
    )

    fig.savefig(
        pdf_path,
    )

    plt.close(fig)


# ============================================================
# 8. 保存2×2组合图
# ============================================================
def save_group_figure(
    specs: Sequence,
    x_mode: str,
    suptitle: str,
    out_base: Path,
    figsize: Tuple[float, float] = (
        12.6,
        9.6,
    ),
) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=figsize,
    )

    for ax, spec in zip(
        axes.ravel(),
        specs,
    ):
        draw_scatter_panel(
            ax,
            spec,
            x_mode=x_mode,
            state_label_fontsize=(
                STATE_LABEL_FONTSIZE_GROUP
            ),
        )

    fig.suptitle(
        suptitle,
        fontsize=15,
        y=0.985,
    )

    fig.tight_layout(
        rect=[
            0.02,
            0.02,
            0.99,
            0.965,
        ]
    )

    fig.savefig(
        out_base.with_suffix(".png"),
        dpi=600,
    )

    fig.savefig(
        out_base.with_suffix(".pdf"),
    )

    plt.close(fig)



# ============================================================
# 9. 计算县级暴发日至峰值时间，并汇总州内均值和标准差
# ============================================================
# 原县级模块已输出县级峰值日，但没有单独输出县级暴发日。
# 本脚本在不修改原文件的情况下，临时包装县级指标提取函数：
# 暴发阈值 = max(10/7, 0.10 × 县级峰值病例率)，
# 县级7日移动平均病例率连续14天达到阈值的第1天定义为暴发日。
_original_compute_heterogeneity_metrics = original.compute_heterogeneity_metrics
CAPTURED_OUTBREAK_STATE_METRICS: Optional[pd.DataFrame] = None
CAPTURED_OUTBREAK_COUNTY_METRICS: Optional[pd.DataFrame] = None


def _find_county_outbreak_date(
    mod02,
    county_data: pd.DataFrame,
    wave_start: pd.Timestamp,
    wave_end: pd.Timestamp,
    peak_date: pd.Timestamp,
    peak_rate: float,
) -> Tuple[pd.Timestamp, float, str]:
    """在县级共同波期内识别严格的县级暴发日。"""
    data = (
        county_data.loc[
            county_data["DATE"].between(
                wave_start,
                wave_end,
                inclusive="both",
            )
        ]
        .sort_values("DATE")
        .reset_index(drop=True)
        .copy()
    )

    if data.empty or "COUNTY_RATE_MA7" not in data.columns:
        return pd.NaT, np.nan, "缺少县级病例率曲线"

    data["DATE"] = pd.to_datetime(
        data["DATE"],
        errors="coerce",
    )
    rates = pd.to_numeric(
        data["COUNTY_RATE_MA7"],
        errors="coerce",
    ).to_numpy(dtype=float)

    peak_date = pd.Timestamp(peak_date)
    peak_matches = np.flatnonzero(
        data["DATE"].eq(peak_date).to_numpy()
    )
    if len(peak_matches) == 0:
        return pd.NaT, np.nan, "县级峰值日不在共同波期曲线中"

    peak_index = int(peak_matches[0])

    absolute_threshold = float(
        getattr(mod02, "COUNTY_MIN_ONSET_RATE_DAILY", 10.0 / 7.0)
    )
    fraction_of_peak = float(
        getattr(mod02, "COUNTY_ONSET_FRACTION_OF_PEAK", 0.10)
    )
    threshold = max(
        absolute_threshold,
        fraction_of_peak * float(peak_rate),
    )

    finder = getattr(mod02, "first_consecutive_index", None)
    if callable(finder):
        outbreak_index = finder(
            rates,
            start_index=0,
            end_index=peak_index,
            threshold=threshold,
            consecutive_days=COUNTY_OUTBREAK_CONSECUTIVE_DAYS,
            relation="ge",
        )
    else:
        outbreak_index = None
        last_start = peak_index - COUNTY_OUTBREAK_CONSECUTIVE_DAYS + 1
        for index in range(0, max(-1, last_start) + 1):
            segment = rates[index:index + COUNTY_OUTBREAK_CONSECUTIVE_DAYS]
            if (
                len(segment) == COUNTY_OUTBREAK_CONSECUTIVE_DAYS
                and np.all(np.isfinite(segment))
                and np.all(segment >= threshold)
            ):
                outbreak_index = index
                break

    if outbreak_index is None:
        return pd.NaT, threshold, "未达到连续14天暴发阈值"

    outbreak_date = pd.Timestamp(
        data.loc[outbreak_index, "DATE"]
    )
    return outbreak_date, threshold, "连续14天达到暴发阈值"


def compute_heterogeneity_metrics_with_outbreak(
    mod02,
    shared,
) -> pd.DataFrame:
    """运行原县级异质性流程，同时追加暴发至峰值时间。"""
    global CAPTURED_OUTBREAK_STATE_METRICS
    global CAPTURED_OUTBREAK_COUNTY_METRICS

    original_extract = mod02.extract_one_county_metrics
    original_build_county = mod02.build_county_metrics
    captured: dict = {}

    def extract_one_county_metrics_with_outbreak(
        county_data,
        wave_start,
        wave_end,
    ):
        result = original_extract(
            county_data,
            wave_start,
            wave_end,
        )
        if result is None:
            return None

        peak_date = pd.to_datetime(
            result.get("COUNTY_PEAK_DATE"),
            errors="coerce",
        )
        peak_rate = pd.to_numeric(
            pd.Series([result.get("PEAK_RATE_PER_100K_DAY")]),
            errors="coerce",
        ).iloc[0]

        if pd.isna(peak_date) or not np.isfinite(peak_rate):
            outbreak_date = pd.NaT
            threshold = np.nan
            method = "缺少县级峰值日或峰值病例率"
        else:
            outbreak_date, threshold, method = _find_county_outbreak_date(
                mod02,
                county_data,
                pd.Timestamp(wave_start),
                pd.Timestamp(wave_end),
                pd.Timestamp(peak_date),
                float(peak_rate),
            )

        if pd.notna(outbreak_date) and pd.notna(peak_date):
            interval_days = int(
                (pd.Timestamp(peak_date) - pd.Timestamp(outbreak_date)).days
            )
            if interval_days < 0:
                interval_days = np.nan
        else:
            interval_days = np.nan

        result["COUNTY_OUTBREAK_DATE"] = outbreak_date
        result["COUNTY_OUTBREAK_THRESHOLD"] = threshold
        result["COUNTY_OUTBREAK_METHOD"] = method
        result["OUTBREAK_TO_PEAK_DAYS"] = interval_days
        return result

    def build_county_metrics_capture(*args, **kwargs):
        county_metrics = original_build_county(*args, **kwargs)

        # 兼容原模块内部直接引用旧函数对象的情况：
        # 若返回表尚未含有暴发至峰值字段，则利用传入的县级日面板现场补算。
        if "OUTBREAK_TO_PEAK_DAYS" not in county_metrics.columns:
            panel = args[0] if len(args) >= 1 else kwargs.get("panel")
            state_waves = (
                args[1] if len(args) >= 2 else kwargs.get("state_waves")
            )

            if panel is None or state_waves is None:
                raise RuntimeError(
                    "无法取得县级日面板或州级共同波期，"
                    "不能补算县级暴发日至峰值时间。"
                )

            wave_index = state_waves.set_index("STATE")
            added_records = []

            for _, row in county_metrics.iterrows():
                state = str(row["STATE"])
                fips = str(row["FIPS"])

                if state not in wave_index.index:
                    continue

                county_data = panel.loc[
                    panel["STATE"].astype(str).eq(state)
                    & panel["FIPS"].astype(str).eq(fips)
                ].copy()

                if county_data.empty:
                    continue

                wave = wave_index.loc[state]
                peak_date = pd.to_datetime(
                    row.get("COUNTY_PEAK_DATE"),
                    errors="coerce",
                )
                peak_rate = pd.to_numeric(
                    pd.Series([row.get("PEAK_RATE_PER_100K_DAY")]),
                    errors="coerce",
                ).iloc[0]

                if pd.isna(peak_date) or not np.isfinite(peak_rate):
                    outbreak_date = pd.NaT
                    threshold = np.nan
                    method = "缺少县级峰值日或峰值病例率"
                else:
                    outbreak_date, threshold, method = _find_county_outbreak_date(
                        mod02,
                        county_data,
                        pd.Timestamp(wave["WAVE_START_DATE"]),
                        pd.Timestamp(wave["WAVE_END_DATE"]),
                        pd.Timestamp(peak_date),
                        float(peak_rate),
                    )

                interval_days = (
                    int((pd.Timestamp(peak_date) - pd.Timestamp(outbreak_date)).days)
                    if pd.notna(peak_date) and pd.notna(outbreak_date)
                    else np.nan
                )
                if np.isfinite(interval_days) and interval_days < 0:
                    interval_days = np.nan

                added_records.append({
                    "STATE": state,
                    "FIPS": fips,
                    "COUNTY_OUTBREAK_DATE": outbreak_date,
                    "COUNTY_OUTBREAK_THRESHOLD": threshold,
                    "COUNTY_OUTBREAK_METHOD": method,
                    "OUTBREAK_TO_PEAK_DAYS": interval_days,
                })

            added = pd.DataFrame(added_records)
            if added.empty:
                raise RuntimeError(
                    "没有成功补算任何县的暴发日至峰值时间。"
                )

            county_metrics = county_metrics.copy()
            county_metrics["STATE"] = county_metrics["STATE"].astype(str)
            county_metrics["FIPS"] = county_metrics["FIPS"].astype(str)
            county_metrics = county_metrics.merge(
                added,
                on=["STATE", "FIPS"],
                how="left",
                validate="one_to_one",
            )

        captured["county_metrics"] = county_metrics.copy()
        return county_metrics

    mod02.extract_one_county_metrics = (
        extract_one_county_metrics_with_outbreak
    )
    mod02.build_county_metrics = build_county_metrics_capture

    try:
        state_metrics = _original_compute_heterogeneity_metrics(
            mod02,
            shared,
        )
    finally:
        mod02.extract_one_county_metrics = original_extract
        mod02.build_county_metrics = original_build_county

    county_metrics = captured.get("county_metrics")
    if county_metrics is None:
        raise RuntimeError(
            "没有捕获到县级疫情指标，无法计算暴发至峰值时间。"
        )

    required = {"STATE", "FIPS", "OUTBREAK_TO_PEAK_DAYS"}
    missing = required - set(county_metrics.columns)
    if missing:
        raise RuntimeError(
            "县级疫情指标缺少暴发至峰值汇总字段："
            f"{sorted(missing)}"
        )

    county_metrics = county_metrics.copy()
    county_metrics["OUTBREAK_TO_PEAK_DAYS"] = pd.to_numeric(
        county_metrics["OUTBREAK_TO_PEAK_DAYS"],
        errors="coerce",
    )

    records = []
    enough_metric_count = getattr(
        mod02,
        "enough_metric_count",
        None,
    )

    for state, group in county_metrics.groupby("STATE"):
        values = group["OUTBREAK_TO_PEAK_DAYS"].dropna()
        count = int(len(values))

        match = state_metrics.loc[
            state_metrics["STATE"].eq(state)
        ]
        if match.empty:
            continue

        if "N_VALID_COUNTIES" in match.columns:
            total_counties = int(match.iloc[0]["N_VALID_COUNTIES"])
        else:
            total_counties = int(group["FIPS"].nunique())

        if callable(enough_metric_count):
            valid_state = bool(
                enough_metric_count(count, total_counties)
            )
        else:
            valid_state = count >= max(2, int(np.ceil(0.60 * total_counties)))

        records.append({
            "STATE": state,
            "N_COUNTIES_OUTBREAK_TO_PEAK": count,
            "OUTBREAK_TO_PEAK_COVERAGE": (
                count / total_counties if total_counties > 0 else np.nan
            ),
            "COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS": (
                float(values.mean()) if valid_state else np.nan
            ),
            "COUNTY_OUTBREAK_TO_PEAK_STD_DAYS": (
                float(values.std(ddof=1))
                if valid_state and count >= 2
                else np.nan
            ),
        })

    summary = pd.DataFrame(records)
    if summary.empty:
        raise RuntimeError(
            "没有任何州可以汇总县级暴发至峰值时间。"
        )

    state_metrics = state_metrics.merge(
        summary,
        on="STATE",
        how="left",
        validate="one_to_one",
    )

    CAPTURED_OUTBREAK_COUNTY_METRICS = county_metrics.copy()
    CAPTURED_OUTBREAK_STATE_METRICS = state_metrics.copy()
    return state_metrics


# ============================================================
# 9. 新增交叉X轴单图
#    A. SVI标准差 × 原均值组四指标（4张）
#    B. SVI均值 × 原标准差组八指标（8张）
# ============================================================
# 原代码在 main() 内部调用 build_plot_specs() 生成三组规格。
# 这里包装该函数：原三组原样返回，同时生成两套交叉X轴单图：
# 1. 复制 mean_group 的4个规格，仅把X轴由 SVI_MEAN 改为 SVI_STD；
# 2. 复制 std_group1 + std_group2 的8个规格，仅把X轴由 SVI_STD 改为 SVI_MEAN。
_original_build_plot_specs = original.build_plot_specs
EXTRA_STD_MEAN_SPECS: List[object] = []
EXTRA_MEAN_STD_SPECS: List[object] = []


def build_plot_specs_with_extra(*args, **kwargs):
    std_group1, std_group2, mean_group = (
        _original_build_plot_specs(*args, **kwargs)
    )

    EXTRA_STD_MEAN_SPECS.clear()
    EXTRA_MEAN_STD_SPECS.clear()

    filename_map = {
        "A": "01_A_SVI标准差_州级暴发日减播种代理日_均值组指标",
        "B": "02_B_SVI标准差_播种至峰值早期对数增长率_均值组指标",
        "C": "03_C_SVI标准差_播种附近病例率波动_均值组指标",
        "D": "04_D_SVI标准差_峰值后21至42天相对病例水平_均值组指标",
    }

    for mean_spec in mean_group:
        new_name = filename_map.get(
            str(mean_spec.letter),
            f"{mean_spec.letter}_SVI标准差_均值组指标",
        )

        new_title = str(mean_spec.title).replace(
            "SVI均值",
            "SVI标准差",
        )

        new_spec = replace(
            mean_spec,
            x_col="SVI_STD",
            x_label="州内县级总体SVI标准差",
            title=new_title,
            out_base=EXTRA_DIR / new_name,
        )

        EXTRA_STD_MEAN_SPECS.append(new_spec)

        # 新文件名沿用对应“SVI均值图”的手动Y轴范围和三主刻度。
        old_setting = getattr(
            original,
            "Y_AXIS_SETTINGS",
            {},
        ).get(mean_spec.out_base.name)

        if old_setting is not None:
            original.Y_AXIS_SETTINGS[new_name] = dict(old_setting)

    # --------------------------------------------------------
    # 新增8张：X轴由SVI标准差改为SVI均值，Y轴完全沿用原标准差组
    # --------------------------------------------------------
    original_std_specs = list(std_group1) + list(std_group2)

    for index, std_spec in enumerate(original_std_specs, start=1):
        old_base_name = std_spec.out_base.name

        # 尽量保留原文件名，只把“SVI标准差”替换为“SVI均值”。
        replaced_name = str(old_base_name).replace(
            "SVI标准差",
            "SVI均值",
        )

        if replaced_name == str(old_base_name):
            replaced_name = f"{index:02d}_SVI均值X轴_{old_base_name}"

        new_title = str(std_spec.title).replace(
            "SVI标准差",
            "SVI均值",
        )

        new_spec = replace(
            std_spec,
            x_col="SVI_MEAN",
            x_label="州内县级总体SVI均值",
            title=new_title,
            out_base=EXTRA_MEAN_STD_DIR / replaced_name,
        )

        EXTRA_MEAN_STD_SPECS.append(new_spec)

        # 新文件名沿用其原“SVI标准差图”的手动Y轴范围和三主刻度。
        old_setting = getattr(
            original,
            "Y_AXIS_SETTINGS",
            {},
        ).get(old_base_name)

        if old_setting is not None:
            original.Y_AXIS_SETTINGS[replaced_name] = dict(old_setting)

    # 对两组新增规格分别进行字段、有效州数和重复州检查。
    original.validate_plot_specs(EXTRA_STD_MEAN_SPECS)
    original.validate_plot_specs(EXTRA_MEAN_STD_SPECS)

    return std_group1, std_group2, mean_group


def write_extra_std_mean_manifest() -> None:
    lines = [
        "新增4张图：SVI标准差作为X轴，原SVI均值组四指标作为Y轴",
        "=" * 88,
        "",
        "X轴字段：SVI_STD",
        "X轴名称：州内县级总体SVI标准差",
        "仅生成单图，不生成2×2组合图。",
        "",
    ]

    for spec in EXTRA_STD_MEAN_SPECS:
        lines.extend([
            f"图{spec.letter}",
            f"标题：{spec.title}",
            f"Y轴字段：{spec.y_col}",
            f"Y轴名称：{spec.y_label}",
            f"PNG：{spec.out_base.with_suffix('.png')}",
            f"PDF：{spec.out_base.with_suffix('.pdf')}",
            "",
        ])

    (EXTRA_DIR / "00_新增四图说明.txt").write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


def write_extra_mean_std_manifest() -> None:
    lines = [
        "新增8张图：SVI均值作为X轴，原SVI标准差组八指标作为Y轴",
        "=" * 88,
        "",
        "X轴字段：SVI_MEAN",
        "X轴名称：州内县级总体SVI均值",
        "Y轴指标、样本筛选、颜色、拟合方法和Y轴设置均沿用对应的原SVI标准差图。",
        "仅生成单图，不生成组合图。",
        "",
    ]

    for index, spec in enumerate(EXTRA_MEAN_STD_SPECS, start=1):
        lines.extend([
            f"第{index}张（原图字母：{spec.letter}）",
            f"标题：{spec.title}",
            f"Y轴字段：{spec.y_col}",
            f"Y轴名称：{spec.y_label}",
            f"PNG：{spec.out_base.with_suffix('.png')}",
            f"PDF：{spec.out_base.with_suffix('.pdf')}",
            "",
        ])

    (EXTRA_MEAN_STD_DIR / "00_新增八图说明.txt").write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )



# ============================================================
# 10. 新增4张“县级暴发至峰值时间”单图
# ============================================================
OUTBREAK_TO_PEAK_SPECS: List[Tuple[object, str]] = []


def build_outbreak_to_peak_specs() -> List[Tuple[object, str]]:
    if CAPTURED_OUTBREAK_STATE_METRICS is None:
        raise RuntimeError(
            "尚未获得县级暴发至峰值州级汇总。"
        )

    if len(EXTRA_STD_MEAN_SPECS) < 2:
        raise RuntimeError(
            "无法取得新增4图所需的A/B绘图样式。"
        )

    data = CAPTURED_OUTBREAK_STATE_METRICS.copy()
    required = {
        "STATE",
        "SVI_STD",
        "SVI_MEAN",
        "COUNTY_OUTBREAK_TO_PEAK_STD_DAYS",
        "COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS",
    }
    missing = required - set(data.columns)
    if missing:
        raise RuntimeError(
            "暴发至峰值州级汇总缺少字段："
            f"{sorted(missing)}"
        )

    data.to_csv(
        OUTBREAK_TO_PEAK_DIR / "00_县级暴发至峰值州级汇总.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    if CAPTURED_OUTBREAK_COUNTY_METRICS is not None:
        county_columns = [
            column for column in [
                "STATE",
                "FIPS",
                "COUNTY_NAME",
                "COUNTY_OUTBREAK_DATE",
                "COUNTY_PEAK_DATE",
                "OUTBREAK_TO_PEAK_DAYS",
                "COUNTY_OUTBREAK_THRESHOLD",
                "COUNTY_OUTBREAK_METHOD",
            ]
            if column in CAPTURED_OUTBREAK_COUNTY_METRICS.columns
        ]
        CAPTURED_OUTBREAK_COUNTY_METRICS[county_columns].to_csv(
            OUTBREAK_TO_PEAK_DIR / "00_县级暴发至峰值明细.csv",
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
            float_format="%.8f",
        )

    OUTBREAK_TO_PEAK_SPECS.clear()

    # 同一个Y指标在两种X轴下使用同一种颜色。
    style_std_y = EXTRA_STD_MEAN_SPECS[0]
    style_mean_y = EXTRA_STD_MEAN_SPECS[1]

    definitions = [
        (
            "A",
            "std",
            "SVI_STD",
            "州内县级总体SVI标准差",
            "COUNTY_OUTBREAK_TO_PEAK_STD_DAYS",
            "县级暴发至峰值时间标准差（天）",
            "SVI标准差与县级暴发至峰值时间标准差",
            "01_A_SVI标准差_县级暴发至峰值时间标准差",
            style_std_y,
        ),
        (
            "B",
            "std",
            "SVI_STD",
            "州内县级总体SVI标准差",
            "COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS",
            "县级暴发至峰值时间均值（天）",
            "SVI标准差与县级暴发至峰值时间均值",
            "02_B_SVI标准差_县级暴发至峰值时间均值",
            style_mean_y,
        ),
        (
            "C",
            "mean",
            "SVI_MEAN",
            "州内县级总体SVI均值",
            "COUNTY_OUTBREAK_TO_PEAK_STD_DAYS",
            "县级暴发至峰值时间标准差（天）",
            "SVI均值与县级暴发至峰值时间标准差",
            "03_C_SVI均值_县级暴发至峰值时间标准差",
            style_std_y,
        ),
        (
            "D",
            "mean",
            "SVI_MEAN",
            "州内县级总体SVI均值",
            "COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS",
            "县级暴发至峰值时间均值（天）",
            "SVI均值与县级暴发至峰值时间均值",
            "04_D_SVI均值_县级暴发至峰值时间均值",
            style_mean_y,
        ),
    ]

    for (
        letter,
        x_mode,
        x_col,
        x_label,
        y_col,
        y_label,
        title,
        filename,
        style_source,
    ) in definitions:
        spec = replace(
            style_source,
            letter=letter,
            data=data,
            x_col=x_col,
            y_col=y_col,
            title=title,
            x_label=x_label,
            y_label=y_label,
            out_base=OUTBREAK_TO_PEAK_DIR / filename,
        )

        valid_n = len(data[["STATE", x_col, y_col]].dropna())
        if valid_n < 3:
            raise RuntimeError(
                f"{filename}有效州数只有{valid_n}，无法进行相关和回归绘图。"
            )

        if hasattr(original, "Y_AXIS_SETTINGS"):
            # 仅对两张Y轴为“县级暴发至峰值时间均值”的图
            # 使用上方统一设置的手动Y轴范围和3个主刻度。
            if y_col == "COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS":
                original.Y_AXIS_SETTINGS[filename] = {
                    "ylim": (
                        OUTBREAK_TO_PEAK_MEAN_Y_MIN,
                        OUTBREAK_TO_PEAK_MEAN_Y_MAX,
                    ),
                    "major": list(OUTBREAK_TO_PEAK_MEAN_Y_TICKS),
                }
            else:
                # 两张Y轴为标准差的图继续采用自动范围。
                original.Y_AXIS_SETTINGS.setdefault(filename, None)

        OUTBREAK_TO_PEAK_SPECS.append((spec, x_mode))

    return OUTBREAK_TO_PEAK_SPECS


def write_outbreak_to_peak_manifest() -> None:
    lines = [
        "原24图保持不变；新增县级暴发至峰值时间4张单图",
        "=" * 88,
        "",
        "县级暴发日定义：县级7日移动平均病例率连续14天达到暴发阈值的第1天。",
        "暴发阈值：max(10/7, 0.10 × 该县峰值病例率)，单位为每10万人每天。",
        "县级暴发至峰值时间：COUNTY_PEAK_DATE - COUNTY_OUTBREAK_DATE。",
        "州级均值和标准差仅在满足原县级模块指标覆盖率要求时保留。",
        "",
        "新增4图：",
        "A. X=SVI_STD，Y=县级暴发至峰值时间标准差（天）",
        "B. X=SVI_STD，Y=县级暴发至峰值时间均值（天）",
        "C. X=SVI_MEAN，Y=县级暴发至峰值时间标准差（天）",
        "D. X=SVI_MEAN，Y=县级暴发至峰值时间均值（天）",
        "",
    ]

    for spec, x_mode in OUTBREAK_TO_PEAK_SPECS:
        valid_n = len(
            spec.data[["STATE", spec.x_col, spec.y_col]].dropna()
        )
        lines.extend([
            f"图{spec.letter}（X模式={x_mode}）",
            f"标题：{spec.title}",
            f"有效州数：{valid_n}",
            f"PNG：{spec.out_base.with_suffix('.png')}",
            f"PDF：{spec.out_base.with_suffix('.pdf')}",
            "",
        ])

    (OUTBREAK_TO_PEAK_DIR / "00_新增四图说明.txt").write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


# ============================================================
# 10. 覆盖原代码中的绘图函数与规格生成函数
# ============================================================
original.regression_and_ci = regression_and_ci
original.draw_scatter_panel = draw_scatter_panel
original.save_single_plot = save_single_plot
original.save_group_figure = save_group_figure
original.build_plot_specs = build_plot_specs_with_extra
original.compute_heterogeneity_metrics = (
    compute_heterogeneity_metrics_with_outbreak
)


# ============================================================
# 11. 运行
# ============================================================
def main() -> None:
    print("=" * 88)
    print(
        "州缩写恢复 + 散点180 + 内部坐标框正方形 + "
        "95%置信区间延伸至X轴边界"
    )
    print("=" * 88)
    print(f"原代码：{SOURCE_FILE}")
    print(f"新输出目录：{OUTPUT_DIR}")
    print(
        "单图州标签字号："
        f"{STATE_LABEL_FONTSIZE_SINGLE}"
    )
    print(
        "组合图州标签字号："
        f"{STATE_LABEL_FONTSIZE_GROUP}"
    )
    print(
        "内部坐标轴框正方形："
        f"{SQUARE_AXES_FRAME}"
    )

    # 先按原流程生成原有12张图。
    original.main()

    # 再单独生成新增4张“标准差X轴 × 均值组指标”图。
    if len(EXTRA_STD_MEAN_SPECS) != 4:
        raise RuntimeError(
            "新增标准差X轴图规格数量异常："
            f"预期4张，实际{len(EXTRA_STD_MEAN_SPECS)}张。"
        )

    print("\n开始保存新增4张‘SVI标准差X轴 × 均值组指标’图……")
    print(f"新增图目录：{EXTRA_DIR}")

    for spec in EXTRA_STD_MEAN_SPECS:
        save_single_plot(
            spec,
            x_mode="std",
        )
        print(f"  已保存：{spec.out_base.name}")

    write_extra_std_mean_manifest()

    # 单独生成新增8张“均值X轴 × 标准差组指标”图。
    if len(EXTRA_MEAN_STD_SPECS) != 8:
        raise RuntimeError(
            "新增均值X轴图规格数量异常："
            f"预期8张，实际{len(EXTRA_MEAN_STD_SPECS)}张。"
        )

    print("\n开始保存新增8张‘SVI均值X轴 × 标准差组指标’图……")
    print(f"新增图目录：{EXTRA_MEAN_STD_DIR}")

    for spec in EXTRA_MEAN_STD_SPECS:
        save_single_plot(
            spec,
            x_mode="mean",
        )
        print(f"  已保存：{spec.out_base.name}")

    write_extra_mean_std_manifest()

    # 生成新增4张“暴发至峰值时间”图。
    build_outbreak_to_peak_specs()

    if len(OUTBREAK_TO_PEAK_SPECS) != 4:
        raise RuntimeError(
            "县级暴发至峰值图规格数量异常："
            f"预期4张，实际{len(OUTBREAK_TO_PEAK_SPECS)}张。"
        )

    print("\n开始保存新增4张‘县级暴发至峰值时间’图……")
    print(f"新增图目录：{OUTBREAK_TO_PEAK_DIR}")

    for spec, x_mode in OUTBREAK_TO_PEAK_SPECS:
        save_single_plot(
            spec,
            x_mode=x_mode,
        )
        print(f"  已保存：{spec.out_base.name}")

    write_outbreak_to_peak_manifest()

    print("[DONE] 原24图保持不变，并新增4张暴发至峰值图，共28张图。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            "\n程序运行失败：",
            file=sys.stderr,
        )
        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise