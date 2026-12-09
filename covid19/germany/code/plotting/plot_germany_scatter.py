# -*- coding: utf-8 -*-
"""
德国 NUTS2 GISD 标准差 × COVID-19 ABCD四图（美国散点图细节统一版）
=======================================================

本版绘图细节
------------
在不改变德国数据读取、波次识别、筛选和A—D指标计算的前提下，
将散点图细节统一为美国最终版：
1. 散点大小110，黑色边框宽度1.0；
2. 拟合虚线宽度3.2；
3. 增加95%置信区间，并延伸至完整X轴边界；
4. 恢复NUTS2代码标签，单图字号15、组合图字号10；
5. 统计信息采用白色圆角框；
6. 增加“线性拟合”和“95%置信区间”图例；
7. Y轴统一为3个主刻度，主刻度间保留次刻度；
8. 在代码顶部Y_AXIS_SETTINGS中可分别手动调节A—D图的Y轴范围和主刻度；
9. 四周边框、向内刻度、无网格；
10. PNG输出分辨率提高至600 dpi；\n11. 四张独立单图的内部坐标轴线框设置为正方形。

研究层级
--------
上层单元：德国 38 个 NUTS2
下层单元：Kreis

本版保留的指标
--------------
来自第一版：
Y1  县级爆发日标准差
Y2  县级播种日标准差
Y3  县级峰值日标准差
Y4  NUTS2爆发日期
    - 表格保留真实日期
    - 相关图使用“NUTS2爆发日相对德国全国爆发日的滞后天数”

来自第二版：
Y5  县级峰值日IQR
Y6  县级峰值病例率CV

新增的指标
----------
Y7  县级爆发日IQR
Y8  县级播种日IQR
Y9  县级峰谷振幅CV
Y10 县级个体波窗AUC的CV
Y11 GISD—县级爆发日期州内回归斜率绝对值
Y12 NUTS2爆发后0—14天早期对数增长率
Y13 人口加权平均县级“峰值后0—27天”平均病例率
Y14 人口加权平均县级“播种后0—27天”平均病例率

额外辅助字段
------------
- GISD—爆发日期有方向的回归斜率
- Q5县减Q1县的爆发日中位数差
- 县级峰值后0—27天平均病例率CV
- 县级播种后0—27天平均病例率CV
- 各时间指标有效县数量和覆盖率

同波次、同规则、各地区实际日期原则
----------------
1. 所有县和NUTS2研究同一个疫情子波，但日期由各自曲线独立识别；
2. 先用德国全国病例率曲线确定全国参考波形，用于检查所选波次是否正确；
3. 每个县和NUTS2都依据自身病例曲线识别局部波谷，并从自身波谷开始搜索；
4. 所有县和NUTS2的峰值都只能在同一个目标峰搜索窗口中选择，以确保研究同一波次；
5. 县级、NUTS2级和全国级使用完全相同的识别公式，但基线、波谷、播种日、爆发日和峰值均按各自曲线计算；
6. 不使用谷值日或阈值日的回退值；
7. 只有真正满足阈值时才记录日期；
8. 严格保证：
       SEED_DATE <= OUTBREAK_DATE <= PEAK_DATE
   不满足时对应波形设为无效。

默认研究波次
------------
默认分析“2022年初第一奥密克戎子波”：

分析期：
    2021-10-01 至 2022-03-31

统一峰值搜索窗口：
    2021-12-20 至 2022-02-20

这比分析2022年春季高基线上的第二个子峰更适合计算播种日和爆发日。
需要切换波次时，只修改本代码顶部的时间参数。

输入文件
--------
德国/
├─ 预处理数据/
│  ├─ 01_GERMANY_KREIS_INFO_2019.csv
│  └─ 02_GERMANY_COVID_DAILY_KREIS.csv
└─ 日数据处理/
   └─ 05_德国NUTS2各地区实际时间十四指标.py

输出文件
--------
日数据处理/
└─ 德国NUTS2各地区实际时间十四指标_2022年初第一奥密戎子波/
   ├─ 00_德国全国参考波次曲线.csv
   ├─ 00_德国全国参考波次曲线.png
   ├─ 01_Kreis_实际播种爆发峰值与窗口指标.csv
   ├─ 02_NUTS2_各地区实际时间十四指标.csv
   ├─ 03_GISD标准差与十四指标相关性.csv
   ├─ 04_GISD标准差与十四指标.png
   └─ 05_参数与方法说明.txt

依赖
----
pip install pandas numpy matplotlib scipy

scipy为可选；缺少scipy时仍能计算相关系数，但p值为空。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import math
import re
from pathlib import Path
from typing import Iterable, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator
import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:
    stats = None


# ============================================================
# 1. 用户配置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR
PREPROCESSED_DIR = _COUNTRY_DIR / "data/preprocessed"

KREIS_INFO_FILE = (
    _COUNTRY_DIR / "data/preprocessed/01_GERMANY_KREIS_INFO_2019.csv"
)
COVID_DAILY_FILE = (
    PREPROCESSED_DIR / "02_GERMANY_COVID_DAILY_KREIS.csv"
)

WAVE_NAME = "2022年初第一奥密克戎子波"

# 宽分析期：用于寻找全国参考曲线局部波谷、播种、爆发和峰值
ANALYSIS_START = pd.Timestamp("2021-10-01")
ANALYSIS_END = pd.Timestamp("2022-03-31")

# 所有县和NUTS2的峰值都只能在这个统一窗口中选择
TARGET_PEAK_SEARCH_START = pd.Timestamp("2021-12-20")
TARGET_PEAK_SEARCH_END = pd.Timestamp("2022-02-20")

# 全国峰值前寻找最后一个共同波谷
LOCAL_TROUGH_LOOKBACK_DAYS = 100
LOCAL_TROUGH_MIN_GAP_BEFORE_PEAK = 14
LOCAL_TROUGH_WINDOW_DAYS = 15

# 全国峰值后保留多少天作为各地区自身波次终点
WAVE_END_DAYS_AFTER_NATIONAL_PEAK = 35

OUTPUT_DIR = (
    SCRIPT_DIR
    / f"德国NUTS2_GISD标准差_ABCD美国细节_Y轴刻度手动可调版_{WAVE_NAME}"
)

CASE_COLUMN = "DAILY_CASES"

# ------------------------------------------------------------
# 病例率和平滑
# ------------------------------------------------------------

RATE_MULTIPLIER = 100_000.0
MOVING_AVERAGE_DAYS = 7
ROLLING_CENTERED = True
ROLLING_MIN_PERIODS = 4

# ------------------------------------------------------------
# 每个地区的统一基线
# ------------------------------------------------------------

# 基线病例率定义：
# 在“全国参考曲线局部波谷日前后各3天”的7日移动平均病例率中取中位数
BASELINE_HALF_WINDOW_DAYS = 3

# ------------------------------------------------------------
# 统一播种日
# ------------------------------------------------------------

# 播种阈值：
# baseline + max(绝对增量, 峰谷振幅×比例)
SEED_ABSOLUTE_INCREASE = 0.25
SEED_FRACTION_OF_AMPLITUDE = 0.05
SEED_CONSECUTIVE_DAYS = 5
SEED_REQUIRE_POSITIVE_SLOPE = True

# ------------------------------------------------------------
# 统一爆发日
# ------------------------------------------------------------

# 爆发阈值：
# baseline + max(绝对增量, 峰谷振幅×比例)
OUTBREAK_ABSOLUTE_INCREASE = 1.0
OUTBREAK_FRACTION_OF_AMPLITUDE = 0.20
OUTBREAK_CONSECUTIVE_DAYS = 7

# ------------------------------------------------------------
# 波形质量控制
# ------------------------------------------------------------

MIN_PEAK_RATE = 2.0
MIN_PEAK_AMPLITUDE = 1.0
MIN_DAYS_FROM_WAVE_START_TO_PEAK = 10

# ------------------------------------------------------------
# NUTS2指标质量控制
# ------------------------------------------------------------

MIN_NUTS2_COUNTIES = 5
MIN_VALID_COUNTIES_FOR_DATE_METRIC = 3
MIN_VALID_COUNTIES_FOR_CV = 3
MIN_VALID_DATE_FRACTION = 0.50
MIN_VALID_CV_FRACTION = 0.50

# ------------------------------------------------------------
# 窗口指标
# ------------------------------------------------------------

# 第0—27天包含锚点当天，共28个日值
POST_SEED_START_DAY = 0
POST_SEED_END_DAY = 27

POST_PEAK_START_DAY = 0
POST_PEAK_END_DAY = 27

# 是否要求0—27天窗口完整
REQUIRE_COMPLETE_0_21_WINDOW = True

# ------------------------------------------------------------
# 新增指标
# ------------------------------------------------------------

# Y11：GISD每增加0.1，爆发日期改变多少天
GISD_SLOPE_SCALE = 0.10
MIN_COUNTIES_FOR_GISD_SLOPE = 5

# Y12：NUTS2爆发后0—14天早期增长率
EARLY_GROWTH_START_DAY = 0
EARLY_GROWTH_END_DAY = 14
EARLY_GROWTH_LOG_OFFSET = 0.10
MIN_GROWTH_VALID_DAYS = 10

# 辅助Q5-Q1指标
MIN_COUNTIES_FOR_Q1_Q5 = 5

# ------------------------------------------------------------
# 相关分析和绘图
# ------------------------------------------------------------

PRIMARY_X_COLUMN = "X_GISD_SD"
ANNOTATE_NUTS2 = True
SAVE_DPI = 600
PANEL_COLUMNS = 4

# ------------------------------------------------------------
# 与美国散点图最终版完全一致的细节参数
# ------------------------------------------------------------

# 单图和2×2组合图中的NUTS2标签字号
NUTS2_LABEL_FONTSIZE_SINGLE = 15.0
NUTS2_LABEL_FONTSIZE_GROUP = 10.0

# 标签相对散点的偏移、颜色
NUTS2_LABEL_OFFSET = (3, 3)
NUTS2_LABEL_COLOR = "#3E4A59"

# 散点、拟合线、图例线和置信区间
POINT_SIZE = 180
POINT_EDGE_WIDTH = 1.0
REGRESSION_LINEWIDTH = 3.2
LEGEND_LINEWIDTH = 2.6
CI_ALPHA = 0.18

# 四张独立单图的内部坐标轴线框是否设置为正方形。
# True：仅单图中的坐标框宽度与高度相同；
#       不改变X、Y轴的数据范围和刻度，也不会拉伸散点。
# False：恢复原来的长方形坐标框。
SQUARE_SINGLE_AXES_FRAME = True

# 拟合线和95%置信区间延伸至完整X轴边界
EXTEND_CI_TO_X_AXIS_LIMITS = True

# 美国四图样式配色
PANEL_POINT_COLORS = {
    "A": "#F2A900",
    "B": "#D73027",
    "C": "#2CA25F",
    "D": "#A50F15",
}

PANEL_LINE_COLORS = {
    "A": "#D98B00",
    "B": "#B2182B",
    "C": "#238B45",
    "D": "#7F0000",
}

# 德国GISD标准差仍保留适合自身数据的X轴刻度，
# 但刻度、留白、次刻度和边框样式均与美国图一致。
X_MAJOR_TICKS = [0.0, 0.1, 0.2]
X_MINOR_TICKS = [0.05, 0.15]

# Y轴固定为3个主刻度，相邻主刻度中间各设1个次刻度。
AXIS_OUTER_MARGIN_FRACTION = 0.03
Y_MAJOR_TICK_COUNT = 3

# ------------------------------------------------------------
# A—D四图的Y轴手动控制
# ------------------------------------------------------------
# 使用方法：
# 1. 某图保持自动刻度：对应值设为 None；
# 2. 某图手动设置：填写 ylim 和 major；
# 3. major必须从小到大，建议恰好填写3个主刻度；
# 4. 次刻度会自动放在相邻主刻度的中点；
# 5. 实际显示范围会在ylim上下额外增加
#    AXIS_OUTER_MARGIN_FRACTION所规定的空白。
#
# 示例：
# "A": {
#     "ylim": (0.0, 30.0),
#     "major": [0.0, 15.0, 30.0],
# },
#
# 如果希望坐标范围严格等于ylim，不增加3%空白，
# 将上面的 AXIS_OUTER_MARGIN_FRACTION 改成 0.0。
Y_AXIS_SETTINGS = {
    "A": {
        "ylim": (0.0, 20.0),
        "major": [0.0, 10.0, 20.0],
    },
    "B": {
        "ylim": (0.0, 0.4),
        "major": [0.0, 0.2, 0.4],
    },
    "C": {
        "ylim": (50, 170),
        "major": [50, 110, 170.0],
    },
    "D": {
        "ylim": (50, 450.0),
        "major": [50, 250.0, 450.0],
    },
}


# ============================================================
# 2. 输出文件
# ============================================================

NATIONAL_CURVE_FILE = (
    OUTPUT_DIR / "00_德国全国参考波次曲线.csv"
)
NATIONAL_CURVE_FIGURE = (
    OUTPUT_DIR / "00_德国全国参考波次曲线.png"
)
KREIS_METRICS_FILE = (
    OUTPUT_DIR / "01_Kreis_实际播种爆发峰值与窗口指标.csv"
)
NUTS2_METRICS_FILE = (
    OUTPUT_DIR / "02_NUTS2_十指标与两类X变量.csv"
)
CORRELATION_FILE = (
    OUTPUT_DIR / "03_两类X与十指标相关性.csv"
)
SCATTER_SD_FIGURE = (
    OUTPUT_DIR / "04_GISD标准差与十指标.png"
)
SCATTER_RANK_MEAN_FIGURE = (
    OUTPUT_DIR / "05_全国县GISD排名均值与十指标.png"
)

# ------------------------------------------------------------
# 美国样式A—D四图输出
# ------------------------------------------------------------
SELECTED_FIGURE_DIR = (
    OUTPUT_DIR / "04_ABCD美国样式四图"
)
SELECTED_SINGLE_DIR = (
    SELECTED_FIGURE_DIR / "02_四张单图"
)

SELECTED_COMBINED_PNG = (
    SELECTED_FIGURE_DIR
    / "01_德国NUTS2_GISD标准差_ABCD_2×2组合图.png"
)
SELECTED_COMBINED_PDF = (
    SELECTED_FIGURE_DIR
    / "01_德国NUTS2_GISD标准差_ABCD_2×2组合图.pdf"
)

README_FILE = (
    OUTPUT_DIR / "06_参数与方法说明.txt"
)


# ============================================================
# 3. 绘图样式
# ============================================================

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "Arial Unicode MS",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


# ============================================================
# 4. 通用函数
# ============================================================

def normalize_kreis_id(value: object) -> str:
    text = str(value).strip()

    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]

    digits = re.sub(r"\D", "", text)

    if not digits:
        return ""

    if len(digits) <= 5:
        return digits.zfill(5)

    return digits[:5]


def require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    table_name: str,
) -> None:
    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise KeyError(
            f"{table_name}缺少字段：{missing}\n"
            f"当前字段：{list(frame.columns)}"
        )


def weighted_mean(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    valid = (
        values.notna()
        & weights.notna()
        & weights.gt(0)
    )

    if not valid.any():
        return np.nan

    return float(
        np.average(
            values[valid].astype(float),
            weights=weights[valid].astype(float),
        )
    )


def weighted_std(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    valid = (
        values.notna()
        & weights.notna()
        & weights.gt(0)
    )

    if valid.sum() < 2:
        return np.nan

    x = values[valid].astype(float).to_numpy()
    w = weights[valid].astype(float).to_numpy()

    mean = np.average(x, weights=w)
    variance = np.average(
        (x - mean) ** 2,
        weights=w,
    )

    return float(np.sqrt(variance))


def coefficient_of_variation(
    values: pd.Series,
) -> float:
    valid = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    if len(valid) < MIN_VALID_COUNTIES_FOR_CV:
        return np.nan

    mean = float(valid.mean())
    sd = float(valid.std(ddof=1))

    if mean <= 0:
        return np.nan

    return sd / mean


def date_to_relative_days(
    dates: pd.Series,
    reference_date: pd.Timestamp,
) -> pd.Series:
    valid_dates = pd.to_datetime(
        dates,
        errors="coerce",
    )

    return (
        valid_dates - reference_date
    ).dt.days.astype(float)


def sample_date_sd(
    dates: pd.Series,
    reference_date: pd.Timestamp,
) -> float:
    relative = date_to_relative_days(
        dates,
        reference_date,
    ).dropna()

    if (
        len(relative)
        < MIN_VALID_COUNTIES_FOR_DATE_METRIC
    ):
        return np.nan

    return float(
        relative.std(ddof=1)
    )


def date_iqr(
    dates: pd.Series,
    reference_date: pd.Timestamp,
) -> float:
    relative = date_to_relative_days(
        dates,
        reference_date,
    ).dropna()

    if (
        len(relative)
        < MIN_VALID_COUNTIES_FOR_DATE_METRIC
    ):
        return np.nan

    q25 = float(
        np.quantile(
            relative.to_numpy(dtype=float),
            0.25,
            method="linear",
        )
    )
    q75 = float(
        np.quantile(
            relative.to_numpy(dtype=float),
            0.75,
            method="linear",
        )
    )

    return q75 - q25


def p90_minus_p10(
    dates: pd.Series,
    reference_date: pd.Timestamp,
) -> float:
    relative = date_to_relative_days(
        dates,
        reference_date,
    ).dropna()

    if (
        len(relative)
        < MIN_VALID_COUNTIES_FOR_DATE_METRIC
    ):
        return np.nan

    q10 = float(
        np.quantile(
            relative.to_numpy(dtype=float),
            0.10,
            method="linear",
        )
    )
    q90 = float(
        np.quantile(
            relative.to_numpy(dtype=float),
            0.90,
            method="linear",
        )
    )

    return q90 - q10


def safe_auc(
    values: np.ndarray,
) -> float:
    """梯形积分；优先使用新版NumPy的trapezoid，避免trapz弃用警告。"""
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) < 2:
        return np.nan

    if hasattr(np, "trapezoid"):
        return float(
            np.trapezoid(
                values,
                dx=1.0,
            )
        )

    # 兼容极旧NumPy版本
    return float(
        np.trapz(
            values,
            dx=1.0,
        )
    )



def format_date(value: object) -> object:
    if pd.isna(value):
        return pd.NA

    return pd.Timestamp(value).strftime(
        "%Y-%m-%d"
    )


def safe_correlation(
    x: pd.Series,
    y: pd.Series,
    method: str,
) -> Tuple[float, float, int]:
    work = pd.DataFrame(
        {
            "x": pd.to_numeric(
                x,
                errors="coerce",
            ),
            "y": pd.to_numeric(
                y,
                errors="coerce",
            ),
        }
    ).dropna()

    n = len(work)

    if (
        n < 3
        or work["x"].nunique() < 2
        or work["y"].nunique() < 2
    ):
        return np.nan, np.nan, n

    if stats is None:
        if method == "spearman":
            x_values = work["x"].rank().to_numpy()
            y_values = work["y"].rank().to_numpy()
        else:
            x_values = work["x"].to_numpy()
            y_values = work["y"].to_numpy()

        coefficient = float(
            np.corrcoef(
                x_values,
                y_values,
            )[0, 1]
        )
        return coefficient, np.nan, n

    if method == "pearson":
        result = stats.pearsonr(
            work["x"],
            work["y"],
        )
    else:
        result = stats.spearmanr(
            work["x"],
            work["y"],
        )

    return (
        float(result.statistic),
        float(result.pvalue),
        n,
    )


def balanced_quintiles(
    frame: pd.DataFrame,
    score_column: str,
) -> pd.Series:
    output = pd.Series(
        pd.NA,
        index=frame.index,
        dtype="Int64",
    )

    valid = frame[
        frame[score_column].notna()
    ].copy()

    n = len(valid)

    if n < 5:
        return output

    valid = valid.sort_values(
        [score_column, "KREIS_ID"],
        kind="mergesort",
    )

    positions = np.arange(n)
    groups = (
        np.floor(
            positions * 5 / n
        ).astype(int)
        + 1
    )
    groups = np.clip(
        groups,
        1,
        5,
    )

    output.loc[valid.index] = groups

    return output


# ============================================================
# 5. 读取数据并构造县级完整日面板
# ============================================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not KREIS_INFO_FILE.exists():
        raise FileNotFoundError(
            f"未找到：{KREIS_INFO_FILE}"
        )

    if not COVID_DAILY_FILE.exists():
        raise FileNotFoundError(
            f"未找到：{COVID_DAILY_FILE}"
        )

    print("正在读取县级静态信息……")
    info = pd.read_csv(
        KREIS_INFO_FILE,
        dtype={"KREIS_ID": str},
        low_memory=False,
    )

    print("正在读取县级日病例……")
    daily = pd.read_csv(
        COVID_DAILY_FILE,
        dtype={"KREIS_ID": str},
        low_memory=False,
    )

    require_columns(
        info,
        [
            "KREIS_ID",
            "KREIS_NAME",
            "NUTS2_CODE",
            "NUTS2_NAME",
            "POPULATION_2019",
            "GISD_BUND_SCORE_2019",
        ],
        KREIS_INFO_FILE.name,
    )

    require_columns(
        daily,
        [
            "KREIS_ID",
            "DATE",
            CASE_COLUMN,
        ],
        COVID_DAILY_FILE.name,
    )

    info = info.copy()
    daily = daily.copy()

    info["KREIS_ID"] = info[
        "KREIS_ID"
    ].map(normalize_kreis_id)

    daily["KREIS_ID"] = daily[
        "KREIS_ID"
    ].map(normalize_kreis_id)

    info["POPULATION_2019"] = pd.to_numeric(
        info["POPULATION_2019"],
        errors="coerce",
    )
    info["GISD_BUND_SCORE_2019"] = pd.to_numeric(
        info["GISD_BUND_SCORE_2019"],
        errors="coerce",
    )

    daily["DATE"] = pd.to_datetime(
        daily["DATE"],
        errors="coerce",
    )
    daily[CASE_COLUMN] = pd.to_numeric(
        daily[CASE_COLUMN],
        errors="coerce",
    )

    info = (
        info[
            info["KREIS_ID"].str.fullmatch(
                r"\d{5}",
                na=False,
            )
            & info["NUTS2_CODE"].notna()
            & info["POPULATION_2019"].gt(0)
            & info[
                "GISD_BUND_SCORE_2019"
            ].notna()
        ]
        .drop_duplicates("KREIS_ID")
        .sort_values("KREIS_ID")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # 全国县GISD排名
    # --------------------------------------------------------
    # 所有有效Kreis先在德国全国范围内按GISD由低到高排名。
    # 排名百分位取0—1：
    #   越接近0 = 全国低剥夺县；
    #   越接近1 = 全国高剥夺县。
    # 随后在每个NUTS2内部对这些全国排名求平均，
    # 得到第二套横轴 X_GISD_NATIONAL_RANK_MEAN。
    info["GISD_NATIONAL_RANK_2019"] = (
        info["GISD_BUND_SCORE_2019"]
        .rank(
            method="average",
            ascending=True,
        )
    )

    info["GISD_NATIONAL_PERCENTILE_2019"] = (
        info["GISD_BUND_SCORE_2019"]
        .rank(
            method="average",
            ascending=True,
            pct=True,
        )
    )

    daily = daily[
        daily["KREIS_ID"].isin(
            set(info["KREIS_ID"])
        )
        & daily["DATE"].between(
            ANALYSIS_START,
            ANALYSIS_END,
            inclusive="both",
        )
        & daily[CASE_COLUMN].notna()
    ].copy()

    if daily.empty:
        raise RuntimeError(
            "设定分析期内没有病例记录。"
        )

    daily = (
        daily.groupby(
            ["KREIS_ID", "DATE"],
            as_index=False,
        )[CASE_COLUMN]
        .sum()
    )

    full_dates = pd.date_range(
        ANALYSIS_START,
        ANALYSIS_END,
        freq="D",
    )

    full_index = pd.MultiIndex.from_product(
        [
            info["KREIS_ID"].tolist(),
            full_dates,
        ],
        names=[
            "KREIS_ID",
            "DATE",
        ],
    )

    panel = (
        daily.set_index(
            ["KREIS_ID", "DATE"]
        )
        .reindex(full_index)
        .fillna({CASE_COLUMN: 0.0})
        .reset_index()
    )

    panel = panel.merge(
        info[
            [
                "KREIS_ID",
                "KREIS_NAME",
                "NUTS2_CODE",
                "NUTS2_NAME",
                "POPULATION_2019",
                "GISD_BUND_SCORE_2019",
            ]
        ],
        on="KREIS_ID",
        how="left",
        validate="many_to_one",
    )

    panel["CASE_RATE_PER_100K_DAY"] = (
        panel[CASE_COLUMN]
        / panel["POPULATION_2019"]
        * RATE_MULTIPLIER
    )

    panel = panel.sort_values(
        ["KREIS_ID", "DATE"]
    )

    panel["CASE_RATE_MA7"] = (
        panel.groupby(
            "KREIS_ID",
            sort=False,
        )["CASE_RATE_PER_100K_DAY"]
        .transform(
            lambda series: series.rolling(
                MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    print(
        f"有效Kreis数量："
        f"{info['KREIS_ID'].nunique()}"
    )
    print(
        f"有效NUTS2数量："
        f"{info['NUTS2_CODE'].nunique()}"
    )

    return info, panel


# ============================================================
# 6. 构造全国与NUTS2病例率曲线
# ============================================================

def aggregate_region_daily(
    panel: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    daily = (
        panel.groupby(
            [*group_columns, "DATE"],
            as_index=False,
            dropna=False,
        )
        .agg(
            DAILY_CASES=(
                CASE_COLUMN,
                "sum",
            ),
            POPULATION_2019=(
                "POPULATION_2019",
                "sum",
            ),
            N_KREIS=(
                "KREIS_ID",
                "nunique",
            ),
        )
    )

    daily["CASE_RATE_PER_100K_DAY"] = (
        daily["DAILY_CASES"]
        / daily["POPULATION_2019"]
        * RATE_MULTIPLIER
    )

    daily = daily.sort_values(
        [*group_columns, "DATE"]
    )

    if group_columns:
        daily["CASE_RATE_MA7"] = (
            daily.groupby(
                group_columns,
                sort=False,
                dropna=False,
            )["CASE_RATE_PER_100K_DAY"]
            .transform(
                lambda series: series.rolling(
                    MOVING_AVERAGE_DAYS,
                    center=ROLLING_CENTERED,
                    min_periods=ROLLING_MIN_PERIODS,
                ).mean()
            )
        )
    else:
        daily["CASE_RATE_MA7"] = (
            daily[
                "CASE_RATE_PER_100K_DAY"
            ]
            .rolling(
                MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            )
            .mean()
        )

    return daily


def build_national_curve(
    panel: pd.DataFrame,
) -> pd.DataFrame:
    national = (
        panel.groupby(
            "DATE",
            as_index=False,
        )
        .agg(
            DAILY_CASES=(
                CASE_COLUMN,
                "sum",
            ),
            POPULATION_2019=(
                "POPULATION_2019",
                "sum",
            ),
        )
    )

    national["CASE_RATE_PER_100K_DAY"] = (
        national["DAILY_CASES"]
        / national["POPULATION_2019"]
        * RATE_MULTIPLIER
    )

    national = national.sort_values(
        "DATE"
    )

    national["CASE_RATE_MA7"] = (
        national[
            "CASE_RATE_PER_100K_DAY"
        ]
        .rolling(
            MOVING_AVERAGE_DAYS,
            center=ROLLING_CENTERED,
            min_periods=ROLLING_MIN_PERIODS,
        )
        .mean()
    )

    return national


def build_nuts2_daily(
    panel: pd.DataFrame,
) -> pd.DataFrame:
    return aggregate_region_daily(
        panel,
        group_columns=[
            "NUTS2_CODE",
            "NUTS2_NAME",
        ],
    )


# ============================================================
# 7. 全国参考波形与各地区独立识别规则
# ============================================================

def identify_national_peak(
    national: pd.DataFrame,
) -> Tuple[pd.Timestamp, float]:
    search = national[
        national["DATE"].between(
            TARGET_PEAK_SEARCH_START,
            TARGET_PEAK_SEARCH_END,
            inclusive="both",
        )
        & national["CASE_RATE_MA7"].notna()
    ].copy()

    if search.empty:
        raise RuntimeError(
            "全国峰值搜索窗口内没有有效病例率。"
        )

    row = search.loc[
        search["CASE_RATE_MA7"].idxmax()
    ]

    return (
        pd.Timestamp(row["DATE"]),
        float(row["CASE_RATE_MA7"]),
    )


def identify_last_local_trough(
    curve: pd.DataFrame,
    peak_date: pd.Timestamp,
) -> Tuple[pd.Timestamp, float]:
    """
    按当前地区自身病例率曲线，识别目标峰之前最后一个局地波谷。

    所有地区使用相同的回看长度、峰前最小间隔和局地窗口，
    但波谷日期和波谷值由各自曲线决定。
    """
    search_start = max(
        ANALYSIS_START,
        peak_date
        - pd.Timedelta(
            days=LOCAL_TROUGH_LOOKBACK_DAYS
        ),
    )

    search_end = (
        peak_date
        - pd.Timedelta(
            days=LOCAL_TROUGH_MIN_GAP_BEFORE_PEAK
        )
    )

    search = curve[
        curve["DATE"].between(
            search_start,
            search_end,
            inclusive="both",
        )
        & curve["CASE_RATE_MA7"].notna()
    ].copy()

    if search.empty:
        return pd.NaT, np.nan

    search = (
        search.sort_values("DATE")
        .reset_index(drop=True)
    )

    rolling_min = (
        search["CASE_RATE_MA7"]
        .rolling(
            LOCAL_TROUGH_WINDOW_DAYS,
            center=True,
            min_periods=3,
        )
        .min()
    )

    local_minimum = np.isclose(
        search["CASE_RATE_MA7"].to_numpy(
            dtype=float
        ),
        rolling_min.to_numpy(
            dtype=float
        ),
        rtol=1e-8,
        atol=1e-8,
        equal_nan=False,
    )

    candidates = search[
        local_minimum
    ].copy()

    if candidates.empty:
        row = search.loc[
            search["CASE_RATE_MA7"].idxmin()
        ]
    else:
        # 取目标峰前最后一个局地最低点，体现该地区自身波形。
        row = (
            candidates.sort_values("DATE")
            .iloc[-1]
        )

    return (
        pd.Timestamp(row["DATE"]),
        float(row["CASE_RATE_MA7"]),
    )


def calculate_baseline_rate(
    curve: pd.DataFrame,
    trough_date: pd.Timestamp,
) -> float:
    """在当前地区自身波谷日前后窗口内取病例率中位数作为基线。"""
    if pd.isna(trough_date):
        return np.nan

    start = (
        trough_date
        - pd.Timedelta(
            days=BASELINE_HALF_WINDOW_DAYS
        )
    )
    end = (
        trough_date
        + pd.Timedelta(
            days=BASELINE_HALF_WINDOW_DAYS
        )
    )

    values = pd.to_numeric(
        curve.loc[
            curve["DATE"].between(
                start,
                end,
                inclusive="both",
            ),
            "CASE_RATE_MA7",
        ],
        errors="coerce",
    ).dropna()

    if values.empty:
        return np.nan

    return float(
        values.median()
    )


def find_first_sustained_date(
    curve: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    threshold: float,
    consecutive_days: int,
    require_positive_slope: bool,
) -> Tuple[pd.Timestamp, str]:
    search = (
        curve[
            curve["DATE"].between(
                start_date,
                end_date,
                inclusive="both",
            )
        ][
            [
                "DATE",
                "CASE_RATE_MA7",
            ]
        ]
        .sort_values("DATE")
        .reset_index(drop=True)
    )

    rates = pd.to_numeric(
        search["CASE_RATE_MA7"],
        errors="coerce",
    ).to_numpy(dtype=float)

    for start_index in range(
        0,
        len(search)
        - consecutive_days
        + 1,
    ):
        segment = rates[
            start_index:
            start_index + consecutive_days
        ]

        if (
            len(segment) != consecutive_days
            or not np.all(
                np.isfinite(segment)
            )
            or not np.all(
                segment >= threshold
            )
        ):
            continue

        if require_positive_slope:
            slope = float(
                np.polyfit(
                    np.arange(
                        consecutive_days,
                        dtype=float,
                    ),
                    segment,
                    1,
                )[0]
            )

            if slope <= 0:
                continue

        return (
            pd.Timestamp(
                search.loc[
                    start_index,
                    "DATE",
                ]
            ),
            (
                f"连续{consecutive_days}天达到阈值"
                + (
                    "且趋势为正"
                    if require_positive_slope
                    else ""
                )
            ),
        )

    return (
        pd.NaT,
        f"未达到连续{consecutive_days}天阈值",
    )


def identify_individual_wave_dates(
    curve: pd.DataFrame,
) -> dict[str, object]:
    """
    对一条地区病例率曲线独立识别：
    局部波谷、播种日、爆发日和峰值日。

    统一的是目标波次窗口和算法，不是各地区的日期。
    """
    data = (
        curve.sort_values("DATE")
        .reset_index(drop=True)
        .copy()
    )

    peak_search = data[
        data["DATE"].between(
            TARGET_PEAK_SEARCH_START,
            TARGET_PEAK_SEARCH_END,
            inclusive="both",
        )
        & data["CASE_RATE_MA7"].notna()
    ].copy()

    empty_result = {
        "TROUGH_DATE": pd.NaT,
        "TROUGH_RATE": np.nan,
        "BASELINE_RATE": np.nan,
        "SEED_THRESHOLD": np.nan,
        "OUTBREAK_THRESHOLD": np.nan,
        "SEED_DATE": pd.NaT,
        "OUTBREAK_DATE": pd.NaT,
        "PEAK_DATE": pd.NaT,
        "PEAK_RATE": np.nan,
        "AMPLITUDE": np.nan,
        "WAVE_END_DATE": pd.NaT,
        "SEED_METHOD": "",
        "OUTBREAK_METHOD": "",
        "WAVE_VALID": 0,
        "FAILURE_REASON": "",
    }

    if peak_search.empty:
        result = empty_result.copy()
        result.update(
            {
                "SEED_METHOD": "无峰值",
                "OUTBREAK_METHOD": "无峰值",
                "FAILURE_REASON": "目标峰值窗口内无有效值",
            }
        )
        return result

    peak_row = peak_search.loc[
        peak_search["CASE_RATE_MA7"].idxmax()
    ]

    peak_date = pd.Timestamp(
        peak_row["DATE"]
    )
    peak_rate = float(
        peak_row["CASE_RATE_MA7"]
    )

    (
        trough_date,
        trough_rate,
    ) = identify_last_local_trough(
        curve=data,
        peak_date=peak_date,
    )

    wave_end_date = min(
        ANALYSIS_END,
        peak_date
        + pd.Timedelta(
            days=WAVE_END_DAYS_AFTER_NATIONAL_PEAK
        ),
    )

    if pd.isna(trough_date):
        result = empty_result.copy()
        result.update(
            {
                "PEAK_DATE": peak_date,
                "PEAK_RATE": peak_rate,
                "WAVE_END_DATE": wave_end_date,
                "SEED_METHOD": "无局部波谷",
                "OUTBREAK_METHOD": "无局部波谷",
                "FAILURE_REASON": "目标峰前无有效局部波谷",
            }
        )
        return result

    baseline_rate = calculate_baseline_rate(
        data,
        trough_date,
    )

    if not np.isfinite(baseline_rate):
        result = empty_result.copy()
        result.update(
            {
                "TROUGH_DATE": trough_date,
                "TROUGH_RATE": trough_rate,
                "PEAK_DATE": peak_date,
                "PEAK_RATE": peak_rate,
                "WAVE_END_DATE": wave_end_date,
                "SEED_METHOD": "基线无效",
                "OUTBREAK_METHOD": "基线无效",
                "FAILURE_REASON": "该地区局部波谷附近无有效基线",
            }
        )
        return result

    amplitude = (
        peak_rate - baseline_rate
    )

    failure_reasons: list[str] = []

    if peak_rate < MIN_PEAK_RATE:
        failure_reasons.append(
            "峰值病例率过低"
        )

    if amplitude < MIN_PEAK_AMPLITUDE:
        failure_reasons.append(
            "峰谷振幅过低"
        )

    if (
        peak_date - trough_date
    ).days < MIN_DAYS_FROM_WAVE_START_TO_PEAK:
        failure_reasons.append(
            "局部波谷至峰值时间过短"
        )

    seed_threshold = (
        baseline_rate
        + max(
            SEED_ABSOLUTE_INCREASE,
            SEED_FRACTION_OF_AMPLITUDE
            * max(amplitude, 0.0),
        )
    )

    outbreak_threshold = (
        baseline_rate
        + max(
            OUTBREAK_ABSOLUTE_INCREASE,
            OUTBREAK_FRACTION_OF_AMPLITUDE
            * max(amplitude, 0.0),
        )
    )

    seed_date, seed_method = (
        find_first_sustained_date(
            curve=data,
            start_date=trough_date,
            end_date=peak_date,
            threshold=seed_threshold,
            consecutive_days=SEED_CONSECUTIVE_DAYS,
            require_positive_slope=(
                SEED_REQUIRE_POSITIVE_SLOPE
            ),
        )
    )

    outbreak_date = pd.NaT
    outbreak_method = "无播种日，未搜索爆发日"

    if pd.notna(seed_date):
        (
            outbreak_date,
            outbreak_method,
        ) = find_first_sustained_date(
            curve=data,
            start_date=seed_date,
            end_date=peak_date,
            threshold=outbreak_threshold,
            consecutive_days=(
                OUTBREAK_CONSECUTIVE_DAYS
            ),
            require_positive_slope=False,
        )

    if pd.isna(seed_date):
        failure_reasons.append(
            "未识别播种日"
        )

    if pd.isna(outbreak_date):
        failure_reasons.append(
            "未识别爆发日"
        )

    if (
        pd.notna(seed_date)
        and pd.notna(outbreak_date)
        and not (
            trough_date
            <= seed_date
            <= outbreak_date
            <= peak_date
        )
    ):
        failure_reasons.append(
            "波谷—播种—爆发—峰值顺序错误"
        )
        seed_date = pd.NaT
        outbreak_date = pd.NaT

    wave_valid = int(
        len(failure_reasons) == 0
    )

    return {
        "TROUGH_DATE": trough_date,
        "TROUGH_RATE": trough_rate,
        "BASELINE_RATE": baseline_rate,
        "SEED_THRESHOLD": seed_threshold,
        "OUTBREAK_THRESHOLD": (
            outbreak_threshold
        ),
        "SEED_DATE": seed_date,
        "OUTBREAK_DATE": outbreak_date,
        "PEAK_DATE": peak_date,
        "PEAK_RATE": peak_rate,
        "AMPLITUDE": amplitude,
        "WAVE_END_DATE": wave_end_date,
        "SEED_METHOD": seed_method,
        "OUTBREAK_METHOD": outbreak_method,
        "WAVE_VALID": wave_valid,
        "FAILURE_REASON": (
            "; ".join(failure_reasons)
            if failure_reasons
            else ""
        ),
    }


def determine_national_wave(
    national: pd.DataFrame,
) -> dict[str, object]:
    """全国曲线也按同一算法独立识别，仅作为全国参考。"""
    national_metrics = (
        identify_individual_wave_dates(
            curve=national,
        )
    )

    return {
        "NATIONAL_TROUGH_DATE": (
            national_metrics["TROUGH_DATE"]
        ),
        "NATIONAL_TROUGH_RATE": (
            national_metrics["TROUGH_RATE"]
        ),
        "NATIONAL_WAVE_END": (
            national_metrics["WAVE_END_DATE"]
        ),
        "NATIONAL_PEAK_DATE": (
            national_metrics["PEAK_DATE"]
        ),
        "NATIONAL_PEAK_RATE": (
            national_metrics["PEAK_RATE"]
        ),
        "NATIONAL_SEED_DATE": (
            national_metrics["SEED_DATE"]
        ),
        "NATIONAL_OUTBREAK_DATE": (
            national_metrics["OUTBREAK_DATE"]
        ),
        "NATIONAL_BASELINE_RATE": (
            national_metrics[
                "BASELINE_RATE"
            ]
        ),
        "NATIONAL_SEED_THRESHOLD": (
            national_metrics[
                "SEED_THRESHOLD"
            ]
        ),
        "NATIONAL_OUTBREAK_THRESHOLD": (
            national_metrics[
                "OUTBREAK_THRESHOLD"
            ]
        ),
        "NATIONAL_WAVE_VALID": (
            national_metrics[
                "WAVE_VALID"
            ]
        ),
        "NATIONAL_FAILURE_REASON": (
            national_metrics[
                "FAILURE_REASON"
            ]
        ),
    }


# ============================================================
# 8. 单条曲线的窗口指标
# ============================================================


def extract_window_values(
    curve: pd.DataFrame,
    anchor_date: pd.Timestamp,
    start_day: int,
    end_day: int,
    value_column: str,
) -> Tuple[pd.DataFrame, bool]:
    """
    提取相对某个地区自身日期的窗口。

    即使anchor_date缺失，也返回带固定字段的空表，
    避免后续访问CASE_RATE_MA7时出现KeyError。
    """
    empty = pd.DataFrame(
        columns=[
            "DATE",
            value_column,
            "RELATIVE_DAY",
        ]
    )

    if pd.isna(anchor_date):
        return empty, False

    start_date = (
        anchor_date
        + pd.Timedelta(days=start_day)
    )
    end_date = (
        anchor_date
        + pd.Timedelta(days=end_day)
    )

    if value_column not in curve.columns:
        return empty, False

    window = curve[
        curve["DATE"].between(
            start_date,
            end_date,
            inclusive="both",
        )
    ][
        [
            "DATE",
            value_column,
        ]
    ].copy()

    if window.empty:
        return empty, False

    window["RELATIVE_DAY"] = (
        window["DATE"] - anchor_date
    ).dt.days

    window[value_column] = pd.to_numeric(
        window[value_column],
        errors="coerce",
    )

    expected_days = set(
        range(
            start_day,
            end_day + 1,
        )
    )

    actual_days = set(
        window.loc[
            window[value_column].notna(),
            "RELATIVE_DAY",
        ].astype(int)
    )

    complete = (
        actual_days == expected_days
    )

    return (
        window.sort_values(
            "RELATIVE_DAY"
        ),
        complete,
    )


def mean_rate_in_window(
    curve: pd.DataFrame,
    anchor_date: pd.Timestamp,
    start_day: int,
    end_day: int,
) -> Tuple[float, int, int]:
    window, complete = (
        extract_window_values(
            curve=curve,
            anchor_date=anchor_date,
            start_day=start_day,
            end_day=end_day,
            value_column="CASE_RATE_MA7",
        )
    )

    if (
        window.empty
        or "CASE_RATE_MA7"
        not in window.columns
    ):
        return (
            np.nan,
            0,
            0,
        )

    valid = window[
        "CASE_RATE_MA7"
    ].dropna()

    if (
        REQUIRE_COMPLETE_0_21_WINDOW
        and not complete
    ):
        return (
            np.nan,
            len(valid),
            0,
        )

    if valid.empty:
        return (
            np.nan,
            0,
            int(complete),
        )

    return (
        float(valid.mean()),
        len(valid),
        int(complete),
    )


def auc_in_wave_window(
    curve: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> Tuple[float, int, int]:
    window = (
        curve[
            curve["DATE"].between(
                start_date,
                end_date,
                inclusive="both",
            )
        ][
            [
                "DATE",
                "CASE_RATE_MA7",
            ]
        ]
        .sort_values("DATE")
        .copy()
    )

    values = pd.to_numeric(
        window["CASE_RATE_MA7"],
        errors="coerce",
    )

    expected_count = (
        (end_date - start_date).days
        + 1
    )
    valid_count = int(
        values.notna().sum()
    )
    complete = int(
        valid_count == expected_count
    )

    if valid_count < 2:
        return (
            np.nan,
            valid_count,
            complete,
        )

    if not complete:
        return (
            np.nan,
            valid_count,
            complete,
        )

    return (
        safe_auc(
            values.to_numpy(
                dtype=float
            )
        ),
        valid_count,
        complete,
    )


def calculate_early_growth(
    curve: pd.DataFrame,
    outbreak_date: pd.Timestamp,
) -> Tuple[float, float, int]:
    window, _ = (
        extract_window_values(
            curve=curve,
            anchor_date=outbreak_date,
            start_day=EARLY_GROWTH_START_DAY,
            end_day=EARLY_GROWTH_END_DAY,
            value_column="CASE_RATE_MA7",
        )
    )

    window = window.dropna(
        subset=[
            "RELATIVE_DAY",
            "CASE_RATE_MA7",
        ]
    )

    if len(window) < MIN_GROWTH_VALID_DAYS:
        return (
            np.nan,
            np.nan,
            len(window),
        )

    x = window[
        "RELATIVE_DAY"
    ].to_numpy(dtype=float)

    y = np.log(
        window[
            "CASE_RATE_MA7"
        ].clip(lower=0).to_numpy(
            dtype=float
        )
        + EARLY_GROWTH_LOG_OFFSET
    )

    slope_per_day = float(
        np.polyfit(
            x,
            y,
            1,
        )[0]
    )

    log_growth_per_week = (
        slope_per_day * 7.0
    )
    proportional_growth_per_week = (
        math.exp(log_growth_per_week)
        - 1.0
    )

    return (
        log_growth_per_week,
        proportional_growth_per_week,
        len(window),
    )


# ============================================================
# 9. 县级统一指标
# ============================================================

def build_kreis_metrics(
    panel: pd.DataFrame,
    national_wave: dict[str, object],
) -> pd.DataFrame:
    """
    每个Kreis依据自身病例率曲线独立识别波谷、播种、爆发和峰值。
    national_wave仅用于记录全国参考，不用于固定县级日期。
    """
    records: list[dict[str, object]] = []

    grouped = panel.groupby(
        [
            "KREIS_ID",
            "KREIS_NAME",
            "NUTS2_CODE",
            "NUTS2_NAME",
            "POPULATION_2019",
            "GISD_BUND_SCORE_2019",
        ],
        sort=True,
        dropna=False,
    )

    total = grouped.ngroups

    for number, (
        keys,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):
        (
            kreis_id,
            kreis_name,
            nuts2_code,
            nuts2_name,
            population,
            gisd_score,
        ) = keys

        group = (
            group.sort_values("DATE")
            .reset_index(drop=True)
        )

        metrics = identify_individual_wave_dates(
            curve=group,
        )

        trough_date = pd.to_datetime(
            metrics["TROUGH_DATE"],
            errors="coerce",
        )
        seed_date = pd.to_datetime(
            metrics["SEED_DATE"],
            errors="coerce",
        )
        outbreak_date = pd.to_datetime(
            metrics["OUTBREAK_DATE"],
            errors="coerce",
        )
        peak_date = pd.to_datetime(
            metrics["PEAK_DATE"],
            errors="coerce",
        )
        wave_end_date = pd.to_datetime(
            metrics["WAVE_END_DATE"],
            errors="coerce",
        )

        (
            post_seed_mean,
            post_seed_valid_days,
            post_seed_complete,
        ) = mean_rate_in_window(
            curve=group,
            anchor_date=seed_date,
            start_day=POST_SEED_START_DAY,
            end_day=POST_SEED_END_DAY,
        )

        (
            post_peak_mean,
            post_peak_valid_days,
            post_peak_complete,
        ) = mean_rate_in_window(
            curve=group,
            anchor_date=peak_date,
            start_day=POST_PEAK_START_DAY,
            end_day=POST_PEAK_END_DAY,
        )

        if (
            pd.notna(trough_date)
            and pd.notna(wave_end_date)
            and trough_date <= wave_end_date
        ):
            (
                wave_auc,
                wave_auc_valid_days,
                wave_auc_complete,
            ) = auc_in_wave_window(
                curve=group,
                start_date=trough_date,
                end_date=wave_end_date,
            )
        else:
            wave_auc = np.nan
            wave_auc_valid_days = 0
            wave_auc_complete = 0

        records.append(
            {
                "KREIS_ID": kreis_id,
                "KREIS_NAME": kreis_name,
                "NUTS2_CODE": nuts2_code,
                "NUTS2_NAME": nuts2_name,
                "POPULATION_2019": population,
                "GISD_BUND_SCORE_2019": (
                    gisd_score
                ),

                "TROUGH_DATE": trough_date,
                "BASELINE_RATE": (
                    metrics[
                        "BASELINE_RATE"
                    ]
                ),
                "SEED_THRESHOLD": (
                    metrics[
                        "SEED_THRESHOLD"
                    ]
                ),
                "OUTBREAK_THRESHOLD": (
                    metrics[
                        "OUTBREAK_THRESHOLD"
                    ]
                ),

                "SEED_DATE": seed_date,
                "OUTBREAK_DATE": outbreak_date,
                "PEAK_DATE": peak_date,
                "WAVE_END_DATE": wave_end_date,

                "PEAK_RATE": (
                    metrics["PEAK_RATE"]
                ),
                "PEAK_AMPLITUDE": (
                    metrics["AMPLITUDE"]
                ),

                "POST_SEED_0_21_MEAN_RATE": (
                    post_seed_mean
                ),
                "POST_PEAK_0_21_MEAN_RATE": (
                    post_peak_mean
                ),

                "INDIVIDUAL_WAVE_AUC": wave_auc,

                "POST_SEED_0_21_VALID_DAYS": (
                    post_seed_valid_days
                ),
                "POST_SEED_0_21_COMPLETE": (
                    post_seed_complete
                ),
                "POST_PEAK_0_21_VALID_DAYS": (
                    post_peak_valid_days
                ),
                "POST_PEAK_0_21_COMPLETE": (
                    post_peak_complete
                ),
                "WAVE_AUC_VALID_DAYS": (
                    wave_auc_valid_days
                ),
                "WAVE_AUC_COMPLETE": (
                    wave_auc_complete
                ),

                "SEED_METHOD": (
                    metrics["SEED_METHOD"]
                ),
                "OUTBREAK_METHOD": (
                    metrics[
                        "OUTBREAK_METHOD"
                    ]
                ),
                "WAVE_VALID": (
                    metrics["WAVE_VALID"]
                ),
                "FAILURE_REASON": (
                    metrics[
                        "FAILURE_REASON"
                    ]
                ),
            }
        )

        print(
            f"\r正在计算县级实际时间指标："
            f"{number}/{total}",
            end="",
            flush=True,
        )

    print()

    result = pd.DataFrame(records)

    for column in [
        "TROUGH_DATE",
        "TROUGH_DATE",
        "SEED_DATE",
        "OUTBREAK_DATE",
        "PEAK_DATE",
        "WAVE_END_DATE",
        "WAVE_END_DATE",
    ]:
        result[column] = pd.to_datetime(
            result[column],
            errors="coerce",
        )

    result["TROUGH_DAY_FROM_ANALYSIS_START"] = (
        result["TROUGH_DATE"]
        - ANALYSIS_START
    ).dt.days

    result["SEED_DAY_FROM_ANALYSIS_START"] = (
        result["SEED_DATE"]
        - ANALYSIS_START
    ).dt.days

    result[
        "OUTBREAK_DAY_FROM_ANALYSIS_START"
    ] = (
        result["OUTBREAK_DATE"]
        - ANALYSIS_START
    ).dt.days

    result["PEAK_DAY_FROM_ANALYSIS_START"] = (
        result["PEAK_DATE"]
        - ANALYSIS_START
    ).dt.days

    result["SEED_TO_OUTBREAK_DAYS"] = (
        result["OUTBREAK_DATE"]
        - result["SEED_DATE"]
    ).dt.days

    result["OUTBREAK_TO_PEAK_DAYS"] = (
        result["PEAK_DATE"]
        - result["OUTBREAK_DATE"]
    ).dt.days

    return result


def date_metric_is_valid(
    valid_count: int,
    total_count: int,
) -> bool:
    if total_count <= 0:
        return False

    return (
        valid_count
        >= MIN_VALID_COUNTIES_FOR_DATE_METRIC
        and valid_count / total_count
        >= MIN_VALID_DATE_FRACTION
    )


def cv_metric_is_valid(
    valid_count: int,
    total_count: int,
) -> bool:
    if total_count <= 0:
        return False

    return (
        valid_count
        >= MIN_VALID_COUNTIES_FOR_CV
        and valid_count / total_count
        >= MIN_VALID_CV_FRACTION
    )


def calculate_gisd_outbreak_slope(
    county_group: pd.DataFrame,
) -> Tuple[float, float, int]:
    work = county_group[
        [
            "GISD_BUND_SCORE_2019",
            "OUTBREAK_DAY_FROM_ANALYSIS_START",
        ]
    ].dropna()

    if (
        len(work)
        < MIN_COUNTIES_FOR_GISD_SLOPE
        or work[
            "GISD_BUND_SCORE_2019"
        ].nunique() < 2
    ):
        return (
            np.nan,
            np.nan,
            len(work),
        )

    x = (
        work[
            "GISD_BUND_SCORE_2019"
        ].to_numpy(dtype=float)
        / GISD_SLOPE_SCALE
    )
    y = work[
        "OUTBREAK_DAY_FROM_ANALYSIS_START"
    ].to_numpy(dtype=float)

    signed_slope = float(
        np.polyfit(
            x,
            y,
            1,
        )[0]
    )

    return (
        signed_slope,
        abs(signed_slope),
        len(work),
    )


def calculate_q5_minus_q1(
    county_group: pd.DataFrame,
) -> Tuple[float, int, int]:
    work = county_group[
        county_group[
            "OUTBREAK_DATE"
        ].notna()
        & county_group[
            "GISD_BUND_SCORE_2019"
        ].notna()
    ].copy()

    if len(work) < MIN_COUNTIES_FOR_Q1_Q5:
        return (
            np.nan,
            0,
            0,
        )

    work["LOCAL_GISD_GROUP5"] = (
        balanced_quintiles(
            work,
            "GISD_BUND_SCORE_2019",
        )
    )

    q1 = work[
        work[
            "LOCAL_GISD_GROUP5"
        ].eq(1)
    ][
        "OUTBREAK_DAY_FROM_ANALYSIS_START"
    ]

    q5 = work[
        work[
            "LOCAL_GISD_GROUP5"
        ].eq(5)
    ][
        "OUTBREAK_DAY_FROM_ANALYSIS_START"
    ]

    if q1.empty or q5.empty:
        return (
            np.nan,
            len(q1),
            len(q5),
        )

    return (
        float(
            q5.median()
            - q1.median()
        ),
        len(q1),
        len(q5),
    )


def build_nuts2_metrics(
    info: pd.DataFrame,
    nuts2_daily: pd.DataFrame,
    kreis_metrics: pd.DataFrame,
    wave: dict[str, object],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for (
        nuts2_code,
        nuts2_name,
    ), static_group in info.groupby(
        [
            "NUTS2_CODE",
            "NUTS2_NAME",
        ],
        sort=True,
        dropna=False,
    ):
        county_group = kreis_metrics[
            kreis_metrics[
                "NUTS2_CODE"
            ].eq(nuts2_code)
        ].copy()

        region_curve = nuts2_daily[
            nuts2_daily[
                "NUTS2_CODE"
            ].eq(nuts2_code)
        ].copy()

        total_counties = int(
            static_group[
                "KREIS_ID"
            ].nunique()
        )

        region_wave = identify_individual_wave_dates(
            curve=region_curve,
        )

        nuts2_seed_date = pd.to_datetime(
            region_wave["SEED_DATE"],
            errors="coerce",
        )
        nuts2_outbreak_date = pd.to_datetime(
            region_wave["OUTBREAK_DATE"],
            errors="coerce",
        )
        nuts2_peak_date = pd.to_datetime(
            region_wave["PEAK_DATE"],
            errors="coerce",
        )

        # ----------------------------------------------------
        # 美国四图口径：
        # B = NUTS2总体曲线峰值病例率
        # C = NUTS2播种后0—27天平均病例率
        # D = NUTS2峰值后0—27天平均病例率
        # C、D均为绝对平均病例率，不除以峰值病例率。
        # ----------------------------------------------------
        nuts2_peak_rate = pd.to_numeric(
            pd.Series(
                [region_wave["PEAK_RATE"]]
            ),
            errors="coerce",
        ).iloc[0]

        (
            nuts2_post_seed_0_27_mean_rate,
            nuts2_post_seed_0_27_valid_days,
            nuts2_post_seed_0_27_complete,
        ) = mean_rate_in_window(
            curve=region_curve,
            anchor_date=nuts2_seed_date,
            start_day=POST_SEED_START_DAY,
            end_day=POST_SEED_END_DAY,
        )

        (
            nuts2_post_peak_0_27_mean_rate,
            nuts2_post_peak_0_27_valid_days,
            nuts2_post_peak_0_27_complete,
        ) = mean_rate_in_window(
            curve=region_curve,
            anchor_date=nuts2_peak_date,
            start_day=POST_PEAK_START_DAY,
            end_day=POST_PEAK_END_DAY,
        )

        (
            nuts2_early_log_growth,
            nuts2_early_proportional_growth,
            growth_valid_days,
        ) = calculate_early_growth(
            curve=region_curve,
            outbreak_date=nuts2_outbreak_date,
        )

        valid_seed_count = int(
            county_group[
                "SEED_DATE"
            ].notna().sum()
        )
        valid_outbreak_count = int(
            county_group[
                "OUTBREAK_DATE"
            ].notna().sum()
        )
        valid_peak_count = int(
            county_group[
                "PEAK_DATE"
            ].notna().sum()
        )

        valid_amplitude_count = int(
            county_group[
                "PEAK_AMPLITUDE"
            ].notna().sum()
        )
        valid_auc_count = int(
            county_group[
                "INDIVIDUAL_WAVE_AUC"
            ].notna().sum()
        )
        valid_post_seed_count = int(
            county_group[
                "POST_SEED_0_21_MEAN_RATE"
            ].notna().sum()
        )
        valid_post_peak_count = int(
            county_group[
                "POST_PEAK_0_21_MEAN_RATE"
            ].notna().sum()
        )

        # ----------------------------------------------------
        # 保留指标：县级日期标准差
        # ----------------------------------------------------

        if date_metric_is_valid(
            valid_outbreak_count,
            total_counties,
        ):
            y1_outbreak_sd = sample_date_sd(
                county_group[
                    "OUTBREAK_DATE"
                ],
                ANALYSIS_START,
            )
            y7_outbreak_iqr = date_iqr(
                county_group[
                    "OUTBREAK_DATE"
                ],
                ANALYSIS_START,
            )
            outbreak_p90_p10 = (
                p90_minus_p10(
                    county_group[
                        "OUTBREAK_DATE"
                    ],
                    ANALYSIS_START,
                )
            )
        else:
            y1_outbreak_sd = np.nan
            y7_outbreak_iqr = np.nan
            outbreak_p90_p10 = np.nan

        if date_metric_is_valid(
            valid_seed_count,
            total_counties,
        ):
            y2_seed_sd = sample_date_sd(
                county_group["SEED_DATE"],
                ANALYSIS_START,
            )
            y8_seed_iqr = date_iqr(
                county_group["SEED_DATE"],
                ANALYSIS_START,
            )
        else:
            y2_seed_sd = np.nan
            y8_seed_iqr = np.nan

        if date_metric_is_valid(
            valid_peak_count,
            total_counties,
        ):
            y3_peak_sd = sample_date_sd(
                county_group["PEAK_DATE"],
                ANALYSIS_START,
            )
            y5_peak_iqr = date_iqr(
                county_group["PEAK_DATE"],
                ANALYSIS_START,
            )
        else:
            y3_peak_sd = np.nan
            y5_peak_iqr = np.nan

        # ----------------------------------------------------
        # Y4：NUTS2爆发日期
        # ----------------------------------------------------

        if (
            pd.notna(nuts2_outbreak_date)
            and pd.notna(
                wave[
                    "NATIONAL_OUTBREAK_DATE"
                ]
            )
        ):
            y4_outbreak_lag = int(
                (
                    nuts2_outbreak_date
                    - wave[
                        "NATIONAL_OUTBREAK_DATE"
                    ]
                ).days
            )
        else:
            y4_outbreak_lag = np.nan

        # ----------------------------------------------------
        # 新增：爆发日减播种日、NUTS2播种日期
        # ----------------------------------------------------

        if (
            pd.notna(nuts2_seed_date)
            and pd.notna(nuts2_outbreak_date)
        ):
            y15_seed_to_outbreak_days = int(
                (
                    nuts2_outbreak_date
                    - nuts2_seed_date
                ).days
            )
        else:
            y15_seed_to_outbreak_days = np.nan

        if (
            pd.notna(nuts2_seed_date)
            and pd.notna(
                wave[
                    "NATIONAL_SEED_DATE"
                ]
            )
        ):
            y16_seed_lag = int(
                (
                    nuts2_seed_date
                    - wave[
                        "NATIONAL_SEED_DATE"
                    ]
                ).days
            )
        else:
            y16_seed_lag = np.nan

        # ----------------------------------------------------
        # Y6：县级峰值病例率CV
        # ----------------------------------------------------

        if cv_metric_is_valid(
            valid_peak_count,
            total_counties,
        ):
            y6_peak_rate_cv = (
                coefficient_of_variation(
                    county_group[
                        "PEAK_RATE"
                    ]
                )
            )
        else:
            y6_peak_rate_cv = np.nan

        # ----------------------------------------------------
        # Y9-Y10：振幅CV、AUC CV
        # ----------------------------------------------------

        if cv_metric_is_valid(
            valid_amplitude_count,
            total_counties,
        ):
            y9_amplitude_cv = (
                coefficient_of_variation(
                    county_group[
                        "PEAK_AMPLITUDE"
                    ]
                )
            )
        else:
            y9_amplitude_cv = np.nan

        if cv_metric_is_valid(
            valid_auc_count,
            total_counties,
        ):
            y10_auc_cv = (
                coefficient_of_variation(
                    county_group[
                        "INDIVIDUAL_WAVE_AUC"
                    ]
                )
            )
        else:
            y10_auc_cv = np.nan

        # ----------------------------------------------------
        # Y11：GISD—县级爆发日斜率
        # ----------------------------------------------------

        (
            signed_gisd_outbreak_slope,
            y11_abs_gisd_outbreak_slope,
            gisd_slope_n,
        ) = calculate_gisd_outbreak_slope(
            county_group
        )

        (
            q5_minus_q1_outbreak,
            q1_n,
            q5_n,
        ) = calculate_q5_minus_q1(
            county_group
        )

        # ----------------------------------------------------
        # Y13-Y14：县级0—27天平均病例率
        # ----------------------------------------------------

        if cv_metric_is_valid(
            valid_post_peak_count,
            total_counties,
        ):
            y13_post_peak_mean = weighted_mean(
                county_group[
                    "POST_PEAK_0_21_MEAN_RATE"
                ],
                county_group[
                    "POPULATION_2019"
                ],
            )
            post_peak_mean_cv = (
                coefficient_of_variation(
                    county_group[
                        "POST_PEAK_0_21_MEAN_RATE"
                    ]
                )
            )
        else:
            y13_post_peak_mean = np.nan
            post_peak_mean_cv = np.nan

        if cv_metric_is_valid(
            valid_post_seed_count,
            total_counties,
        ):
            y14_post_seed_mean = weighted_mean(
                county_group[
                    "POST_SEED_0_21_MEAN_RATE"
                ],
                county_group[
                    "POPULATION_2019"
                ],
            )
            post_seed_mean_cv = (
                coefficient_of_variation(
                    county_group[
                        "POST_SEED_0_21_MEAN_RATE"
                    ]
                )
            )
        else:
            y14_post_seed_mean = np.nan
            post_seed_mean_cv = np.nan

        # ----------------------------------------------------
        # X：NUTS2内部GISD异质性
        # ----------------------------------------------------

        gisd_sd = (
            float(
                static_group[
                    "GISD_BUND_SCORE_2019"
                ].std(ddof=1)
            )
            if total_counties >= 2
            else np.nan
        )

        gisd_weighted_sd = weighted_std(
            static_group[
                "GISD_BUND_SCORE_2019"
            ],
            static_group[
                "POPULATION_2019"
            ],
        )

        # 全国县GISD排名在该NUTS2内部的非加权平均：
        # 这是用户指定的第二套横轴，不是原始GISD得分均值。
        gisd_national_rank_mean = float(
            static_group[
                "GISD_NATIONAL_PERCENTILE_2019"
            ].mean()
        )

        gisd_national_rank_pop_weighted_mean = (
            weighted_mean(
                static_group[
                    "GISD_NATIONAL_PERCENTILE_2019"
                ],
                static_group[
                    "POPULATION_2019"
                ],
            )
        )

        eligible = int(
            total_counties
            >= MIN_NUTS2_COUNTIES
            and np.isfinite(gisd_sd)
        )

        records.append(
            {
                "WAVE_NAME": WAVE_NAME,
                "NUTS2_CODE": nuts2_code,
                "NUTS2_NAME": nuts2_name,
                "N_KREIS_TOTAL": (
                    total_counties
                ),
                "POPULATION_2019": float(
                    static_group[
                        "POPULATION_2019"
                    ].sum()
                ),

                # X指标
                "X_GISD_SD": gisd_sd,
                "X_GISD_POP_WEIGHTED_SD": (
                    gisd_weighted_sd
                ),
                "X_GISD_NATIONAL_RANK_MEAN": (
                    gisd_national_rank_mean
                ),
                "X_GISD_NATIONAL_RANK_POP_WEIGHTED_MEAN": (
                    gisd_national_rank_pop_weighted_mean
                ),
                "GISD_MEAN": float(
                    static_group[
                        "GISD_BUND_SCORE_2019"
                    ].mean()
                ),
                "GISD_POP_WEIGHTED_MEAN": (
                    weighted_mean(
                        static_group[
                            "GISD_BUND_SCORE_2019"
                        ],
                        static_group[
                            "POPULATION_2019"
                        ],
                    )
                ),

                # 保留的前四项
                "Y1_COUNTY_OUTBREAK_DATE_SD_DAYS": (
                    y1_outbreak_sd
                ),
                "Y2_COUNTY_SEED_DATE_SD_DAYS": (
                    y2_seed_sd
                ),
                "Y3_COUNTY_PEAK_DATE_SD_DAYS": (
                    y3_peak_sd
                ),
                "Y4_NUTS2_OUTBREAK_DATE": (
                    nuts2_outbreak_date
                ),
                "Y4_NUTS2_OUTBREAK_LAG_VS_GERMANY_DAYS": (
                    y4_outbreak_lag
                ),

                # 新增：播种—爆发时间及播种日期
                "Y15_NUTS2_SEED_TO_OUTBREAK_DAYS": (
                    y15_seed_to_outbreak_days
                ),
                "Y16_NUTS2_SEED_DATE": (
                    nuts2_seed_date
                ),
                "Y16_NUTS2_SEED_LAG_VS_GERMANY_DAYS": (
                    y16_seed_lag
                ),

                # 保留第二版第二项和第八项
                "Y5_COUNTY_PEAK_DATE_IQR_DAYS": (
                    y5_peak_iqr
                ),
                "Y6_COUNTY_PEAK_RATE_CV": (
                    y6_peak_rate_cv
                ),

                # 新增稳健指标
                "Y7_COUNTY_OUTBREAK_DATE_IQR_DAYS": (
                    y7_outbreak_iqr
                ),
                "Y8_COUNTY_SEED_DATE_IQR_DAYS": (
                    y8_seed_iqr
                ),
                "Y9_COUNTY_PEAK_AMPLITUDE_CV": (
                    y9_amplitude_cv
                ),
                "Y10_COUNTY_INDIVIDUAL_WAVE_AUC_CV": (
                    y10_auc_cv
                ),
                "Y11_ABS_GISD_OUTBREAK_SLOPE_DAYS_PER_0P1": (
                    y11_abs_gisd_outbreak_slope
                ),
                "Y12_NUTS2_EARLY_LOG_GROWTH_PER_WEEK": (
                    nuts2_early_log_growth
                ),

                # 用户新增0—27天指标
                "Y13_POP_WEIGHTED_MEAN_COUNTY_POST_PEAK_0_21_RATE": (
                    y13_post_peak_mean
                ),
                "Y14_POP_WEIGHTED_MEAN_COUNTY_POST_SEED_0_21_RATE": (
                    y14_post_seed_mean
                ),

                # 辅助指标
                "COUNTY_OUTBREAK_DATE_P90_P10_DAYS": (
                    outbreak_p90_p10
                ),
                "GISD_OUTBREAK_SLOPE_SIGNED_DAYS_PER_0P1": (
                    signed_gisd_outbreak_slope
                ),
                "Q5_MINUS_Q1_MEDIAN_OUTBREAK_DAYS": (
                    q5_minus_q1_outbreak
                ),
                "COUNTY_POST_PEAK_0_21_RATE_CV": (
                    post_peak_mean_cv
                ),
                "COUNTY_POST_SEED_0_21_RATE_CV": (
                    post_seed_mean_cv
                ),
                "Y12_NUTS2_EARLY_PROPORTIONAL_GROWTH_PER_WEEK": (
                    nuts2_early_proportional_growth
                ),

                # NUTS2实际时间
                "NUTS2_TROUGH_DATE": (
                    pd.to_datetime(
                        region_wave["TROUGH_DATE"],
                        errors="coerce",
                    )
                ),
                "NUTS2_SEED_DATE": (
                    nuts2_seed_date
                ),
                "NUTS2_OUTBREAK_DATE": (
                    nuts2_outbreak_date
                ),
                "NUTS2_PEAK_DATE": (
                    nuts2_peak_date
                ),
                "NUTS2_WAVE_END_DATE": (
                    pd.to_datetime(
                        region_wave["WAVE_END_DATE"],
                        errors="coerce",
                    )
                ),
                "NUTS2_BASELINE_RATE": (
                    region_wave[
                        "BASELINE_RATE"
                    ]
                ),
                "NUTS2_SEED_THRESHOLD": (
                    region_wave[
                        "SEED_THRESHOLD"
                    ]
                ),
                "NUTS2_OUTBREAK_THRESHOLD": (
                    region_wave[
                        "OUTBREAK_THRESHOLD"
                    ]
                ),
                # 美国四图B—D
                "NUTS2_PEAK_RATE": (
                    nuts2_peak_rate
                ),
                "NUTS2_POST_SEED_0_27_MEAN_RATE": (
                    nuts2_post_seed_0_27_mean_rate
                ),
                "NUTS2_POST_PEAK_0_27_MEAN_RATE": (
                    nuts2_post_peak_0_27_mean_rate
                ),
                "NUTS2_POST_SEED_0_27_VALID_DAYS": (
                    nuts2_post_seed_0_27_valid_days
                ),
                "NUTS2_POST_PEAK_0_27_VALID_DAYS": (
                    nuts2_post_peak_0_27_valid_days
                ),
                "NUTS2_POST_SEED_0_27_COMPLETE": (
                    nuts2_post_seed_0_27_complete
                ),
                "NUTS2_POST_PEAK_0_27_COMPLETE": (
                    nuts2_post_peak_0_27_complete
                ),
                "NUTS2_AMPLITUDE": (
                    region_wave[
                        "AMPLITUDE"
                    ]
                ),
                "NUTS2_WAVE_VALID": (
                    region_wave[
                        "WAVE_VALID"
                    ]
                ),
                "NUTS2_FAILURE_REASON": (
                    region_wave[
                        "FAILURE_REASON"
                    ]
                ),

                # 有效县数量
                "N_KREIS_VALID_SEED": (
                    valid_seed_count
                ),
                "N_KREIS_VALID_OUTBREAK": (
                    valid_outbreak_count
                ),
                "N_KREIS_VALID_PEAK": (
                    valid_peak_count
                ),
                "N_KREIS_VALID_AMPLITUDE": (
                    valid_amplitude_count
                ),
                "N_KREIS_VALID_WAVE_AUC": (
                    valid_auc_count
                ),
                "N_KREIS_VALID_POST_SEED_0_21": (
                    valid_post_seed_count
                ),
                "N_KREIS_VALID_POST_PEAK_0_21": (
                    valid_post_peak_count
                ),
                "GISD_OUTBREAK_SLOPE_N": (
                    gisd_slope_n
                ),
                "Q1_N": q1_n,
                "Q5_N": q5_n,
                "EARLY_GROWTH_VALID_DAYS": (
                    growth_valid_days
                ),
                "ELIGIBLE_FOR_CORRELATION": (
                    eligible
                ),
            }
        )

    result = pd.DataFrame(records)

    for column in [
        "Y4_NUTS2_OUTBREAK_DATE",
        "Y16_NUTS2_SEED_DATE",
        "NUTS2_TROUGH_DATE",
        "NUTS2_SEED_DATE",
        "NUTS2_OUTBREAK_DATE",
        "NUTS2_PEAK_DATE",
        "NUTS2_WAVE_END_DATE",
    ]:
        result[column] = pd.to_datetime(
            result[column],
            errors="coerce",
        )

    return (
        result.sort_values("NUTS2_CODE")
        .reset_index(drop=True)
    )


# ============================================================
# 11. 保留十指标、相关性和两套多面板图
# ============================================================

# 保留原十四图中的：
# 原A、原C、原D、原E、原F、原G、原N、原M；
# 再加入：
# 1. NUTS2爆发日减播种日；
# 2. NUTS2播种日期。
#
# 新图重新按A—J连续编号。
CORE_Y_METRICS = [
    (
        "Y1_COUNTY_OUTBREAK_DATE_SD_DAYS",
        "县级爆发日标准差",
        "县级爆发日标准差（天）",
        "原A",
    ),
    (
        "Y3_COUNTY_PEAK_DATE_SD_DAYS",
        "县级峰值日标准差",
        "县级峰值日标准差（天）",
        "原C",
    ),
    (
        "Y4_NUTS2_OUTBREAK_LAG_VS_GERMANY_DAYS",
        "NUTS2爆发日",
        "相对德国全国爆发日滞后（天）",
        "原D",
    ),
    (
        "Y5_COUNTY_PEAK_DATE_IQR_DAYS",
        "县级峰值日IQR",
        "县级峰值日IQR（天）",
        "原E",
    ),
    (
        "Y6_COUNTY_PEAK_RATE_CV",
        "县级峰值病例率CV",
        "县级峰值病例率CV",
        "原F",
    ),
    (
        "Y7_COUNTY_OUTBREAK_DATE_IQR_DAYS",
        "县级爆发日IQR",
        "县级爆发日IQR（天）",
        "原G",
    ),
    (
        "Y14_POP_WEIGHTED_MEAN_COUNTY_POST_SEED_0_21_RATE",
        "播种后0—27天平均病例率",
        "人口加权县均值（例/10万人/日）",
        "原N",
    ),
    (
        "Y13_POP_WEIGHTED_MEAN_COUNTY_POST_PEAK_0_21_RATE",
        "峰值后0—27天平均病例率",
        "人口加权县均值（例/10万人/日）",
        "原M",
    ),
    (
        "Y15_NUTS2_SEED_TO_OUTBREAK_DAYS",
        "NUTS2播种至爆发时间",
        "爆发日−播种日（天）",
        "新增",
    ),
    (
        "Y16_NUTS2_SEED_LAG_VS_GERMANY_DAYS",
        "NUTS2播种日",
        "相对德国全国播种日滞后（天）",
        "新增",
    ),
]

# ============================================================
# 美国样式A—D四个面板
# ============================================================
# 第一行：A、B
# 第二行：C、D
#
# A：NUTS2爆发日－播种日
# B：县级峰值病例率CV（保留原E图）
# C：NUTS2播种后0—27天平均病例率
# D：NUTS2峰值后0—27天平均病例率
SELECTED_Y_METRICS = [
    (
        "Y15_NUTS2_SEED_TO_OUTBREAK_DAYS",
        "播种至爆发时间",
        "爆发日－播种日（天）",
        "A",
        "A_GISD标准差_播种至爆发时间",
    ),
    (
        "Y6_COUNTY_PEAK_RATE_CV",
        "县级峰值病例率CV",
        "县级峰值病例率CV",
        "B",
        "B_GISD标准差_县级峰值病例率CV",
    ),
    (
        "NUTS2_POST_SEED_0_27_MEAN_RATE",
        "播种后0—27天平均病例率",
        "平均病例率（例/10万人/日）",
        "C",
        "C_GISD标准差_播种后0至27天平均病例率",
    ),
    (
        "NUTS2_POST_PEAK_0_27_MEAN_RATE",
        "峰值后0—27天平均病例率",
        "平均病例率（例/10万人/日）",
        "D",
        "D_GISD标准差_峰值后0至27天平均病例率",
    ),
]



X_VARIABLES = [
    (
        "X_GISD_SD",
        "NUTS2内部GISD标准差",
        "GISD异质性",
    ),
    (
        "X_GISD_NATIONAL_RANK_MEAN",
        "NUTS2内全国县GISD排名均值",
        "GISD全国排名平均水平",
    ),
]


def calculate_correlations(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    analysis = metrics[
        metrics[
            "ELIGIBLE_FOR_CORRELATION"
        ].eq(1)
    ].copy()

    records: list[dict[str, object]] = []

    for (
        y_column,
        y_label,
        _,
        original_panel,
    ) in CORE_Y_METRICS:
        for (
            x_column,
            x_label,
            x_type,
        ) in X_VARIABLES:
            for method in [
                "pearson",
                "spearman",
            ]:
                (
                    coefficient,
                    p_value,
                    n,
                ) = safe_correlation(
                    analysis[x_column],
                    analysis[y_column],
                    method,
                )

                records.append(
                    {
                        "WAVE_NAME": WAVE_NAME,
                        "X_COLUMN": x_column,
                        "X_LABEL": x_label,
                        "X_TYPE": x_type,
                        "Y_COLUMN": y_column,
                        "Y_LABEL": y_label,
                        "ORIGINAL_PANEL": original_panel,
                        "METHOD": method,
                        "COEFFICIENT": coefficient,
                        "P_VALUE": p_value,
                        "N": n,
                    }
                )

    return pd.DataFrame(records)


def draw_scatter_panels(
    metrics: pd.DataFrame,
    x_column: str,
    x_axis_label: str,
    figure_title: str,
    output_path: Path,
) -> None:
    analysis = metrics[
        metrics[
            "ELIGIBLE_FOR_CORRELATION"
        ].eq(1)
    ].copy()

    n_panels = len(CORE_Y_METRICS)
    n_columns = PANEL_COLUMNS
    n_rows = math.ceil(
        n_panels / n_columns
    )

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(
            17.5,
            4.15 * n_rows,
        ),
        squeeze=False,
    )

    axes_flat = axes.ravel()
    letters = [
        chr(ord("A") + i)
        for i in range(n_panels)
    ]

    for panel_index, (
        metric,
        letter,
    ) in enumerate(
        zip(
            CORE_Y_METRICS,
            letters,
        )
    ):
        ax = axes_flat[panel_index]

        (
            y_column,
            y_title,
            y_axis_label,
            _,
        ) = metric

        work = analysis[
            [
                "NUTS2_CODE",
                x_column,
                y_column,
            ]
        ].copy()

        work[x_column] = pd.to_numeric(
            work[x_column],
            errors="coerce",
        )
        work[y_column] = pd.to_numeric(
            work[y_column],
            errors="coerce",
        )
        work = work.dropna()

        ax.scatter(
            work[x_column],
            work[y_column],
            s=36,
            alpha=0.86,
            edgecolor="black",
            linewidth=0.35,
        )

        if (
            len(work) >= 3
            and work[
                x_column
            ].nunique() >= 2
            and work[
                y_column
            ].nunique() >= 2
        ):
            slope, intercept = np.polyfit(
                work[x_column],
                work[y_column],
                1,
            )

            x_line = np.linspace(
                work[x_column].min(),
                work[x_column].max(),
                100,
            )

            ax.plot(
                x_line,
                slope * x_line + intercept,
                linestyle="--",
                linewidth=1.2,
            )

        if ANNOTATE_NUTS2:
            for row in work.itertuples(
                index=False
            ):
                ax.annotate(
                    row.NUTS2_CODE,
                    (
                        getattr(
                            row,
                            x_column,
                        ),
                        getattr(
                            row,
                            y_column,
                        ),
                    ),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6.6,
                    alpha=0.76,
                )

        (
            pearson_r,
            pearson_p,
            n,
        ) = safe_correlation(
            work[x_column],
            work[y_column],
            "pearson",
        )

        (
            spearman_r,
            spearman_p,
            _,
        ) = safe_correlation(
            work[x_column],
            work[y_column],
            "spearman",
        )

        if np.isfinite(pearson_r):
            pearson_text = (
                f"r={pearson_r:.3f}, "
                + (
                    f"p={pearson_p:.3g}"
                    if np.isfinite(pearson_p)
                    else "p=NA"
                )
            )
        else:
            pearson_text = "r/p=NA"

        if np.isfinite(spearman_r):
            spearman_text = (
                f"ρ={spearman_r:.3f}, "
                + (
                    f"p={spearman_p:.3g}"
                    if np.isfinite(spearman_p)
                    else "p=NA"
                )
            )
        else:
            spearman_text = "ρ/p=NA"

        ax.text(
            0.03,
            0.97,
            f"{pearson_text}\n"
            f"{spearman_text}\n"
            f"N={n}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
        )

        ax.set_title(
            f"({letter}) {y_title}",
            pad=5,
        )
        ax.set_xlabel(
            x_axis_label
        )
        ax.set_ylabel(
            y_axis_label
        )

        ax.spines["top"].set_visible(
            False
        )
        ax.spines["right"].set_visible(
            False
        )
        ax.grid(
            linewidth=0.4,
            alpha=0.22,
        )

    for unused_index in range(
        n_panels,
        len(axes_flat),
    ):
        axes_flat[
            unused_index
        ].axis("off")

    fig.suptitle(
        (
            f"{figure_title}\n"
            f"{WAVE_NAME}；统一峰值搜索 "
            f"{TARGET_PEAK_SEARCH_START.date()}—"
            f"{TARGET_PEAK_SEARCH_END.date()}"
        ),
        fontsize=14,
        y=0.997,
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
        output_path,
        dpi=SAVE_DPI,
        bbox_inches="tight",
    )

    plt.close(fig)



# ============================================================
# 11B. 美国样式 A、B、C、D 四图
# ============================================================

def _fmt_num(
    value: float,
    digits: int = 3,
) -> str:
    """美国散点图统计框中的统一数值格式。"""
    if value is None or not np.isfinite(value):
        return "NA"

    return f"{float(value):.{digits}f}"


def _format_axis_value(
    value: float,
) -> str:
    """与美国散点图一致的Y轴刻度格式。"""
    if abs(value) < 1:
        return f"{value:.3f}"
    if abs(value) < 10:
        return f"{value:.2f}"
    if abs(value) < 100:
        return f"{value:.1f}"
    return f"{value:.0f}"


def _merge_midpoints(
    major_ticks: Iterable[float],
) -> list[float]:
    ticks = [
        float(value)
        for value in major_ticks
    ]

    return [
        (
            ticks[index]
            + ticks[index + 1]
        )
        / 2.0
        for index in range(
            len(ticks) - 1
        )
    ]


def _choose_nice_step(
    raw_step: float,
) -> float:
    """
    与美国散点图一致的自动刻度步长。
    增加3和4，避免约27的跨度直接跳到50。
    """
    if (
        raw_step <= 0
        or not np.isfinite(raw_step)
    ):
        return 1.0

    exponent = math.floor(
        math.log10(raw_step)
    )
    base = (
        raw_step
        / (10 ** exponent)
    )

    candidates = [
        1.0,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        10.0,
    ]

    for candidate in candidates:
        if base <= candidate:
            return (
                candidate
                * (10 ** exponent)
            )

    return 10.0 * (
        10 ** exponent
    )


def _build_nice_ticks(
    values: np.ndarray,
    n_major: int = 3,
    pad_frac: float = 0.08,
) -> tuple[
    tuple[float, float],
    list[float],
    list[float],
]:
    """
    根据实际数据自动生成固定数量的主刻度。

    与美国散点图相同：
    - 默认3个主刻度；
    - 相邻主刻度中间各有1个次刻度；
    - 刻度本身不承担外侧留白。
    """
    array = np.asarray(
        values,
        dtype=float,
    )
    array = array[
        np.isfinite(array)
    ]

    if len(array) == 0:
        majors = [
            0.0,
            0.5,
            1.0,
        ][:n_major]

        return (
            (0.0, 1.0),
            majors,
            _merge_midpoints(majors),
        )

    value_min = float(
        array.min()
    )
    value_max = float(
        array.max()
    )

    if math.isclose(
        value_min,
        value_max,
    ):
        base = (
            abs(value_min)
            if value_min != 0
            else 1.0
        )
        value_min -= 0.1 * base
        value_max += 0.1 * base

    span = (
        value_max
        - value_min
    )
    pad = span * pad_frac

    display_min = (
        value_min - pad
    )
    display_max = (
        value_max + pad
    )

    raw_step = (
        display_max
        - display_min
    ) / max(
        n_major - 1,
        1,
    )

    step = _choose_nice_step(
        raw_step
    )

    axis_min = (
        math.floor(
            display_min / step
        )
        * step
    )
    axis_max = (
        axis_min
        + step * (
            n_major - 1
        )
    )

    if axis_max < display_max:
        axis_max = (
            math.ceil(
                display_max / step
            )
            * step
        )
        axis_min = (
            axis_max
            - step * (
                n_major - 1
            )
        )

    major_ticks = [
        axis_min
        + index * step
        for index in range(
            n_major
        )
    ]

    return (
        (
            axis_min,
            axis_max,
        ),
        major_ticks,
        _merge_midpoints(
            major_ticks
        ),
    )


def _style_selected_axes(
    ax: plt.Axes,
    x_values: pd.Series,
    y_values: pd.Series,
    panel_letter: str,
) -> None:
    """
    德国A—D散点图采用美国最终版坐标轴细节：

    - X轴保留德国自身的0.0、0.1、0.2主刻度；
    - X轴相邻主刻度中间各设1个次刻度；
    - 超出固定主刻度范围的数据仍完整保留；
    - Y_AXIS_SETTINGS为None时，Y轴按实际数据自动生成3个主刻度；
    - Y_AXIS_SETTINGS有设置时，使用指定Y轴范围和3个主刻度；
    - Y轴相邻主刻度中间各设1个次刻度；
    - X、Y轴数据与最外侧刻度之外均保留空白；
    - 四周边框保留，无网格，主次刻度均朝内。
    """
    finite_x = pd.to_numeric(
        x_values,
        errors="coerce",
    ).dropna().to_numpy(
        dtype=float
    )

    tick_x_min = float(
        X_MAJOR_TICKS[0]
    )
    tick_x_max = float(
        X_MAJOR_TICKS[-1]
    )

    data_x_min = (
        float(finite_x.min())
        if len(finite_x)
        else tick_x_min
    )
    data_x_max = (
        float(finite_x.max())
        if len(finite_x)
        else tick_x_max
    )

    x_min = min(
        tick_x_min,
        data_x_min,
    )
    x_max = max(
        tick_x_max,
        data_x_max,
    )

    x_span = (
        x_max - x_min
        if x_max > x_min
        else max(
            tick_x_max - tick_x_min,
            0.2,
        )
    )

    # 美国标准差散点图使用8%的X轴外侧空白。
    x_margin = (
        x_span * 0.08
    )

    ax.set_xlim(
        x_min - x_margin,
        x_max + x_margin,
    )

    ax.xaxis.set_major_locator(
        FixedLocator(
            X_MAJOR_TICKS
        )
    )
    ax.xaxis.set_major_formatter(
        FixedFormatter(
            [
                f"{value:.1f}"
                for value
                in X_MAJOR_TICKS
            ]
        )
    )
    ax.xaxis.set_minor_locator(
        FixedLocator(
            X_MINOR_TICKS
        )
    )

    finite_y = pd.to_numeric(
        y_values,
        errors="coerce",
    ).dropna().to_numpy(
        dtype=float
    )

    manual_setting = Y_AXIS_SETTINGS.get(
        panel_letter
    )

    if manual_setting is not None:
        # ----------------------------------------------------
        # 手动Y轴：由代码顶部Y_AXIS_SETTINGS控制
        # ----------------------------------------------------
        if (
            "ylim" not in manual_setting
            or "major" not in manual_setting
        ):
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]必须同时包含"
                " 'ylim' 和 'major'。"
            )

        y_limits = tuple(
            float(value)
            for value in manual_setting["ylim"]
        )
        major_ticks = [
            float(value)
            for value in manual_setting["major"]
        ]

        if (
            len(y_limits) != 2
            or y_limits[1] <= y_limits[0]
        ):
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]['ylim']"
                "必须为(下限, 上限)，且上限大于下限。"
            )

        if len(major_ticks) != Y_MAJOR_TICK_COUNT:
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]['major']"
                f"必须恰好包含{Y_MAJOR_TICK_COUNT}个主刻度。"
            )

        if major_ticks != sorted(major_ticks):
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]['major']"
                "必须按从小到大排列。"
            )

        if (
            major_ticks[0] < y_limits[0]
            or major_ticks[-1] > y_limits[1]
        ):
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]的主刻度"
                "必须位于ylim范围内。"
            )

        minor_ticks = _merge_midpoints(
            major_ticks
        )

        y_span = (
            y_limits[1]
            - y_limits[0]
        )
        y_margin = (
            y_span
            * AXIS_OUTER_MARGIN_FRACTION
        )

        display_y_min = (
            y_limits[0]
            - y_margin
        )
        display_y_max = (
            y_limits[1]
            + y_margin
        )

    else:
        # ----------------------------------------------------
        # 自动Y轴：根据实际数据生成3个主刻度
        # ----------------------------------------------------
        (
            _,
            major_ticks,
            minor_ticks,
        ) = _build_nice_ticks(
            finite_y,
            n_major=Y_MAJOR_TICK_COUNT,
            pad_frac=0.08,
        )

        y_tick_min = float(
            major_ticks[0]
        )
        y_tick_max = float(
            major_ticks[-1]
        )
        y_tick_span = (
            y_tick_max
            - y_tick_min
        )

        if y_tick_span <= 0:
            y_tick_span = 1.0

        y_margin = (
            y_tick_span
            * AXIS_OUTER_MARGIN_FRACTION
        )

        data_y_min = (
            float(finite_y.min())
            if len(finite_y)
            else y_tick_min
        )
        data_y_max = (
            float(finite_y.max())
            if len(finite_y)
            else y_tick_max
        )

        display_y_min = (
            min(
                y_tick_min,
                data_y_min,
            )
            - y_margin
        )
        display_y_max = (
            max(
                y_tick_max,
                data_y_max,
            )
            + y_margin
        )

    ax.set_ylim(
        display_y_min,
        display_y_max,
    )

    ax.yaxis.set_major_locator(
        FixedLocator(
            major_ticks
        )
    )
    ax.yaxis.set_major_formatter(
        FixedFormatter(
            [
                _format_axis_value(
                    value
                )
                for value
                in major_ticks
            ]
        )
    )
    ax.yaxis.set_minor_locator(
        FixedLocator(
            minor_ticks
        )
    )

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=5,
        width=0.9,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
    )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)

    ax.grid(False)


def regression_and_ci(
    x: np.ndarray,
    y: np.ndarray,
    x_display_min: Optional[float] = None,
    x_display_max: Optional[float] = None,
) -> tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """
    一元线性回归及回归平均趋势的95%置信区间。

    与美国最终版一致：
    当提供X轴边界时，拟合线和95%置信区间延伸至
    完整X轴左右边界，而非只画在真实散点范围内。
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
        return (
            None,
            None,
            None,
            None,
        )

    slope, intercept = np.polyfit(
        x,
        y,
        1,
    )

    x_min = float(
        x.min()
    )
    x_max = float(
        x.max()
    )

    if EXTEND_CI_TO_X_AXIS_LIMITS:
        if (
            x_display_min is not None
            and np.isfinite(
                x_display_min
            )
        ):
            x_min = float(
                x_display_min
            )

        if (
            x_display_max is not None
            and np.isfinite(
                x_display_max
            )
        ):
            x_max = float(
                x_display_max
            )

    if x_max <= x_min:
        x_min = float(
            x.min()
        )
        x_max = float(
            x.max()
        )

    x_line = np.linspace(
        x_min,
        x_max,
        300,
    )

    y_line = (
        intercept
        + slope * x_line
    )

    observed_fitted = (
        intercept
        + slope * x
    )
    residual = (
        y - observed_fitted
    )

    if len(x) <= 2:
        return (
            x_line,
            y_line,
            None,
            None,
        )

    sxx = np.sum(
        (
            x - x.mean()
        ) ** 2
    )

    if sxx <= 0:
        return (
            x_line,
            y_line,
            None,
            None,
        )

    residual_std = np.sqrt(
        np.sum(
            residual ** 2
        )
        / (
            len(x) - 2
        )
    )

    standard_error = (
        residual_std
        * np.sqrt(
            1.0 / len(x)
            + (
                (
                    x_line
                    - x.mean()
                ) ** 2
                / sxx
            )
        )
    )

    critical = (
        stats.t.ppf(
            0.975,
            len(x) - 2,
        )
        if stats is not None
        else 1.96
    )

    lower = (
        y_line
        - critical
        * standard_error
    )
    upper = (
        y_line
        + critical
        * standard_error
    )

    return (
        x_line,
        y_line,
        lower,
        upper,
    )


def draw_selected_panel(
    ax: plt.Axes,
    analysis: pd.DataFrame,
    metric: tuple,
    x_column: str,
    x_axis_label: str,
    nuts2_label_fontsize: float,
    short_nuts2_label: bool = False,
) -> dict[str, object]:
    """
    绘制单个德国A—D面板。

    散点、标签、拟合线、95%置信区间、统计框、图例、
    坐标轴和字号均与美国散点图最终版保持一致。
    """
    (
        y_column,
        y_title,
        y_axis_label,
        panel_letter,
        file_stem,
    ) = metric

    point_color = PANEL_POINT_COLORS[
        panel_letter
    ]
    line_color = PANEL_LINE_COLORS[
        panel_letter
    ]

    work = analysis[
        [
            "NUTS2_CODE",
            x_column,
            y_column,
        ]
    ].copy()

    work[x_column] = pd.to_numeric(
        work[x_column],
        errors="coerce",
    )
    work[y_column] = pd.to_numeric(
        work[y_column],
        errors="coerce",
    )

    work = (
        work
        .dropna()
        .sort_values(
            x_column
        )
        .reset_index(
            drop=True
        )
    )

    x = work[
        x_column
    ].to_numpy(
        dtype=float
    )
    y = work[
        y_column
    ].to_numpy(
        dtype=float
    )

    # 散点：与美国最终版一致。
    ax.scatter(
        x,
        y,
        s=POINT_SIZE,
        color=point_color,
        alpha=0.90,
        edgecolor="black",
        linewidth=POINT_EDGE_WIDTH,
        zorder=3,
    )

    ax.set_title(
        f"({panel_letter}) {y_title}",
        fontsize=12,
    )
    ax.set_xlabel(
        x_axis_label,
        fontsize=10.5,
    )
    ax.set_ylabel(
        y_axis_label,
        fontsize=10.5,
    )

    # 先设置完整坐标轴，再让拟合线和置信区间延伸至X轴边界。
    _style_selected_axes(
        ax=ax,
        x_values=work[
            x_column
        ],
        y_values=work[
            y_column
        ],
        panel_letter=panel_letter,
    )

    (
        x_display_min,
        x_display_max,
    ) = ax.get_xlim()

    (
        x_line,
        y_line,
        lower,
        upper,
    ) = regression_and_ci(
        x=x,
        y=y,
        x_display_min=(
            x_display_min
        ),
        x_display_max=(
            x_display_max
        ),
    )

    legend_handles: list[object] = []

    if (
        x_line is not None
        and y_line is not None
    ):
        ax.plot(
            x_line,
            y_line,
            linestyle="--",
            color=line_color,
            linewidth=(
                REGRESSION_LINEWIDTH
            ),
            zorder=2,
        )

        legend_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="--",
                color=line_color,
                linewidth=(
                    LEGEND_LINEWIDTH
                ),
                label="线性拟合",
            )
        )

        if (
            lower is not None
            and upper is not None
        ):
            ax.fill_between(
                x_line,
                lower,
                upper,
                color=point_color,
                alpha=CI_ALPHA,
                zorder=1,
            )

            legend_handles.append(
                Patch(
                    facecolor=(
                        point_color
                    ),
                    edgecolor="none",
                    alpha=CI_ALPHA,
                    label="95%置信区间",
                )
            )

    # NUTS2代码标签：单图和组合图使用不同字号。
    if ANNOTATE_NUTS2:
        for row in work.itertuples(
            index=False
        ):
            label_text = str(row.NUTS2_CODE)
            if short_nuts2_label:
                label_text = label_text[-2:]

            ax.annotate(
                label_text,
                (
                    getattr(
                        row,
                        x_column,
                    ),
                    getattr(
                        row,
                        y_column,
                    ),
                ),
                xytext=(
                    NUTS2_LABEL_OFFSET
                ),
                textcoords=(
                    "offset points"
                ),
                fontsize=(
                    nuts2_label_fontsize
                ),
                color=(
                    NUTS2_LABEL_COLOR
                ),
                ha="left",
                va="bottom",
                clip_on=True,
                zorder=4,
            )

    (
        pearson_r,
        pearson_p,
        n,
    ) = safe_correlation(
        work[x_column],
        work[y_column],
        "pearson",
    )

    (
        spearman_r,
        spearman_p,
        _,
    ) = safe_correlation(
        work[x_column],
        work[y_column],
        "spearman",
    )

    # 与美国图一致：N置于第一行，并使用白色圆角统计框。
    ax.text(
        0.02,
        0.98,
        f"N = {n}\n"
        f"Pearson r = "
        f"{_fmt_num(pearson_r)}, "
        f"p = {_fmt_num(pearson_p)}\n"
        f"Spearman ρ = "
        f"{_fmt_num(spearman_r)}, "
        f"p = {_fmt_num(spearman_p)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        bbox={
            "boxstyle": (
                "round,pad=0.25"
            ),
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.90,
        },
        zorder=6,
    )

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="best",
            fontsize=8,
            frameon=True,
        )

    return {
        "PANEL": panel_letter,
        "Y_COLUMN": y_column,
        "Y_TITLE": y_title,
        "FILE_STEM": file_stem,
        "POINT_COLOR": point_color,
        "LINE_COLOR": line_color,
        "N": n,
        "PEARSON_R": pearson_r,
        "PEARSON_P": pearson_p,
        "SPEARMAN_RHO": spearman_r,
        "SPEARMAN_P": spearman_p,
    }


def save_selected_figure(
    fig: plt.Figure,
    png_path: Path,
    pdf_path: Path,
) -> None:
    png_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    pdf_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        png_path,
        dpi=SAVE_DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def draw_selected_2x2_and_single(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    绘制顺序：
        左上：A 播种至爆发时间
        右上：B 县级峰值病例率CV
        左下：C 播种后0—27天平均病例率
        右下：D 峰值后0—27天平均病例率

    图形细节与美国最终散点图一致：
        - 1张2×2组合图 + 4张独立单图；
        - 每种图均保存PNG和PDF；
        - 单图NUTS2标签字号15；
        - 组合图NUTS2标签字号10；
        - 95%置信区间延伸至完整X轴边界。
    """
    SELECTED_FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    SELECTED_SINGLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis = metrics[
        metrics[
            "ELIGIBLE_FOR_CORRELATION"
        ].eq(1)
    ].copy()

    x_column = "X_GISD_SD"
    x_axis_label = (
        "NUTS2内部GISD标准差"
    )

    # --------------------------------------------------------
    # 1. 2×2组合图
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.6, 9.6),
        squeeze=False,
    )

    records: list[
        dict[str, object]
    ] = []

    for ax, metric in zip(
        axes.ravel(),
        SELECTED_Y_METRICS,
    ):
        records.append(
            draw_selected_panel(
                ax=ax,
                analysis=analysis,
                metric=metric,
                x_column=x_column,
                x_axis_label=(
                    x_axis_label
                ),
                nuts2_label_fontsize=(
                    NUTS2_LABEL_FONTSIZE_GROUP
                ),
                short_nuts2_label=False,
            )
        )

    fig.suptitle(
        (
            "德国NUTS2内部GISD异质性与COVID-19四项指标\n"
            f"{WAVE_NAME}；统一峰值搜索 "
            f"{TARGET_PEAK_SEARCH_START.date()}—"
            f"{TARGET_PEAK_SEARCH_END.date()}"
        ),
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

    save_selected_figure(
        fig=fig,
        png_path=(
            SELECTED_COMBINED_PNG
        ),
        pdf_path=(
            SELECTED_COMBINED_PDF
        ),
    )

    # --------------------------------------------------------
    # 2. 四张独立单图
    # --------------------------------------------------------
    for metric in SELECTED_Y_METRICS:
        (
            _,
            _,
            _,
            _,
            file_stem,
        ) = metric

        single_fig, single_ax = (
            plt.subplots(
                figsize=(7.0, 5.4),
            )
        )

        draw_selected_panel(
            ax=single_ax,
            analysis=analysis,
            metric=metric,
            x_column=x_column,
            x_axis_label=(
                x_axis_label
            ),
            nuts2_label_fontsize=(
                NUTS2_LABEL_FONTSIZE_SINGLE
            ),
            short_nuts2_label=True,
        )

        # 仅将四张独立单图的内部坐标轴线框设为正方形。
        # set_box_aspect(1)控制的是坐标框外观比例，
        # 不会强制X、Y数据单位等比例，也不会把圆形散点拉成椭圆。
        if SQUARE_SINGLE_AXES_FRAME:
            single_ax.set_box_aspect(1)

        single_fig.tight_layout()

        save_selected_figure(
            fig=single_fig,
            png_path=(
                SELECTED_SINGLE_DIR
                / f"{file_stem}.png"
            ),
            pdf_path=(
                SELECTED_SINGLE_DIR
                / f"{file_stem}.pdf"
            ),
        )

    selected_correlations = (
        pd.DataFrame(records)
    )

    selected_correlations.to_csv(
        SELECTED_FIGURE_DIR
        / "03_ABCD四图相关性.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    return selected_correlations


# ============================================================
# 12. 全国参考波次图
# ============================================================

def draw_national_wave(
    national: pd.DataFrame,
    wave: dict[str, object],
) -> None:
    fig, ax = plt.subplots(
        figsize=(9.4, 5.0),
    )

    ax.plot(
        national["DATE"],
        national["CASE_RATE_MA7"],
        linewidth=1.8,
        label="德国全国7日移动平均病例率",
    )

    ax.axvspan(
        wave["NATIONAL_TROUGH_DATE"],
        wave["NATIONAL_WAVE_END"],
        alpha=0.12,
        label="全国参考波次窗口",
    )

    marker_data = [
        (
            "全国局部波谷",
            wave["NATIONAL_TROUGH_DATE"],
            wave["NATIONAL_TROUGH_RATE"],
            "o",
        ),
        (
            "全国播种日",
            wave["NATIONAL_SEED_DATE"],
            wave[
                "NATIONAL_SEED_THRESHOLD"
            ],
            "^",
        ),
        (
            "全国爆发日",
            wave[
                "NATIONAL_OUTBREAK_DATE"
            ],
            wave[
                "NATIONAL_OUTBREAK_THRESHOLD"
            ],
            "D",
        ),
        (
            "全国峰值日",
            wave["NATIONAL_PEAK_DATE"],
            wave["NATIONAL_PEAK_RATE"],
            "s",
        ),
    ]

    for (
        label,
        date,
        rate,
        marker,
    ) in marker_data:
        if (
            pd.notna(date)
            and np.isfinite(rate)
        ):
            ax.scatter(
                [date],
                [rate],
                marker=marker,
                s=55,
                zorder=5,
                label=label,
            )

    ax.set_title(
        (
            "德国全国病例率及全国实际播种—爆发—峰值："
            f"{WAVE_NAME}"
        )
    )
    ax.set_xlabel("日期")
    ax.set_ylabel(
        "每日病例率（例/10万人，7日移动平均）"
    )

    ax.xaxis.set_major_locator(
        mdates.MonthLocator(interval=1)
    )
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m")
    )
    ax.tick_params(
        axis="x",
        rotation=30,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis="y",
        linewidth=0.45,
        alpha=0.25,
    )
    ax.legend(
        frameon=False,
        ncol=2,
    )

    fig.tight_layout()
    fig.savefig(
        NATIONAL_CURVE_FIGURE,
        dpi=SAVE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# 13. 保存结果和说明
# ============================================================

def save_outputs(
    national: pd.DataFrame,
    wave: dict[str, object],
    kreis_metrics: pd.DataFrame,
    nuts2_metrics: pd.DataFrame,
    correlations: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    national_output = (
        national.copy()
    )
    national_output["DATE"] = (
        national_output["DATE"]
        .dt.strftime("%Y-%m-%d")
    )

    national_output[
        "NATIONAL_TROUGH_DATE"
    ] = format_date(
        wave["NATIONAL_TROUGH_DATE"]
    )
    national_output[
        "NATIONAL_SEED_DATE"
    ] = format_date(
        wave["NATIONAL_SEED_DATE"]
    )
    national_output[
        "NATIONAL_OUTBREAK_DATE"
    ] = format_date(
        wave[
            "NATIONAL_OUTBREAK_DATE"
        ]
    )
    national_output[
        "NATIONAL_PEAK_DATE"
    ] = format_date(
        wave["NATIONAL_PEAK_DATE"]
    )
    national_output[
        "NATIONAL_WAVE_END"
    ] = format_date(
        wave["NATIONAL_WAVE_END"]
    )

    national_output.to_csv(
        NATIONAL_CURVE_FILE,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    kreis_output = (
        kreis_metrics.copy()
    )

    for column in [
        "TROUGH_DATE",
        "SEED_DATE",
        "OUTBREAK_DATE",
        "PEAK_DATE",
        "WAVE_END_DATE",
    ]:
        kreis_output[column] = (
            kreis_output[column]
            .map(format_date)
        )

    kreis_output.to_csv(
        KREIS_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    nuts2_output = (
        nuts2_metrics.copy()
    )

    for column in [
        "Y4_NUTS2_OUTBREAK_DATE",
        "Y16_NUTS2_SEED_DATE",
        "NUTS2_TROUGH_DATE",
        "NUTS2_SEED_DATE",
        "NUTS2_OUTBREAK_DATE",
        "NUTS2_PEAK_DATE",
        "NUTS2_WAVE_END_DATE",
    ]:
        nuts2_output[column] = (
            nuts2_output[column]
            .map(format_date)
        )

    nuts2_output.to_csv(
        NUTS2_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    correlations.to_csv(
        CORRELATION_FILE,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )


def write_readme(
    info: pd.DataFrame,
    wave: dict[str, object],
    nuts2_metrics: pd.DataFrame,
) -> None:
    nonmissing_counts = {
        column: int(
            nuts2_metrics[column]
            .notna()
            .sum()
        )
        for (
            column,
            _,
            _,
            _,
        ) in CORE_Y_METRICS
    }

    lines = [
        "德国NUTS2：GISD标准差与全国县排名均值 × COVID-19十指标",
        "=" * 82,
        "",
        f"波次名称：{WAVE_NAME}",
        (
            f"分析期：{ANALYSIS_START.date()}—"
            f"{ANALYSIS_END.date()}"
        ),
        (
            "统一峰值搜索："
            f"{TARGET_PEAK_SEARCH_START.date()}—"
            f"{TARGET_PEAK_SEARCH_END.date()}"
        ),
        "",
        "时间识别原则：",
        (
            "- 每个县和NUTS2依据自身病例曲线独立识别"
            "局部波谷、播种日、爆发日和峰值日。"
        ),
        (
            "- 所有地区使用同一峰值搜索窗口和同一套阈值公式，"
            "确保研究同一疫情波。"
        ),
        (
            "- 严格保证局部波谷≤播种日≤爆发日≤峰值日。"
        ),
        "",
        "第一套横轴：",
        (
            "- X_GISD_SD：NUTS2内部县级GISD得分的样本标准差。"
        ),
        (
            "- 数值越大，表示NUTS2内部社会经济剥夺异质性越高。"
        ),
        "",
        "第二套横轴：",
        (
            "- 先将德国全部有效Kreis按GISD由低到高进行全国排名。"
        ),
        (
            "- GISD_NATIONAL_PERCENTILE_2019为0—1全国百分位排名。"
        ),
        (
            "- X_GISD_NATIONAL_RANK_MEAN为该NUTS2内部县的"
            "全国排名百分位非加权平均。"
        ),
        (
            "- 数值越大，表示该NUTS2内县总体上更偏向全国高剥夺水平。"
        ),
        "",
        "保留和新增的十个Y指标：",
        *[
            (
                f"- {column}: {title}"
                f"（来源：{original_panel}）"
            )
            for (
                column,
                title,
                _,
                original_panel,
            ) in CORE_Y_METRICS
        ],
        "",
        "两个新增时间指标：",
        (
            "- Y15_NUTS2_SEED_TO_OUTBREAK_DAYS："
            "NUTS2实际爆发日减实际播种日。"
        ),
        (
            "- Y16_NUTS2_SEED_DATE：保留NUTS2实际播种日期。"
        ),
        (
            "- Y16_NUTS2_SEED_LAG_VS_GERMANY_DAYS："
            "用于散点图，表示NUTS2播种日相对德国全国播种日的滞后天数；"
            "负值表示早于全国，正值表示晚于全国。"
        ),
        "",
        "输出图：",
        (
            f"- {SELECTED_COMBINED_PNG.name}："
            "按A、B、C、D顺序排列的2×2组合图，"
            "横轴均为NUTS2内部GISD标准差。"
        ),
        (
            f"- {SELECTED_SINGLE_DIR.name}："
            "A、B、C、D四个面板分别保存为PNG和PDF。"
        ),
        "",
        "数据规模：",
        (
            f"- Kreis：{info['KREIS_ID'].nunique()}"
        ),
        (
            "- NUTS2："
            f"{nuts2_metrics['NUTS2_CODE'].nunique()}"
        ),
        (
            "- 纳入相关分析NUTS2："
            f"{int(nuts2_metrics['ELIGIBLE_FOR_CORRELATION'].sum())}"
        ),
        "",
        "各核心Y指标非空NUTS2数量：",
        *[
            (
                f"- {column}: "
                f"{nonmissing_counts[column]}"
            )
            for (
                column,
                _,
                _,
                _,
            ) in CORE_Y_METRICS
        ],
    ]

    README_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


# ============================================================
# 14. 参数检查和主程序
# ============================================================

def validate_parameters() -> None:
    if ANALYSIS_END < ANALYSIS_START:
        raise ValueError(
            "ANALYSIS_END不能早于ANALYSIS_START。"
        )

    if (
        TARGET_PEAK_SEARCH_START
        < ANALYSIS_START
    ):
        raise ValueError(
            "峰值搜索起点不能早于分析期。"
        )

    if (
        TARGET_PEAK_SEARCH_END
        > ANALYSIS_END
    ):
        raise ValueError(
            "峰值搜索终点不能晚于分析期。"
        )

    if (
        TARGET_PEAK_SEARCH_END
        < TARGET_PEAK_SEARCH_START
    ):
        raise ValueError(
            "峰值搜索时间设置错误。"
        )

    if (
        POST_SEED_END_DAY
        < POST_SEED_START_DAY
    ):
        raise ValueError(
            "播种后窗口设置错误。"
        )

    if (
        POST_PEAK_END_DAY
        < POST_PEAK_START_DAY
    ):
        raise ValueError(
            "峰值后窗口设置错误。"
        )

    if (
        EARLY_GROWTH_END_DAY
        < EARLY_GROWTH_START_DAY
    ):
        raise ValueError(
            "早期增长窗口设置错误。"
        )


def main() -> None:
    validate_parameters()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 82)
    print("德国NUTS2 GISD标准差/全国县排名均值 × COVID-19十指标")
    print("=" * 82)
    print(f"波次：{WAVE_NAME}")
    print(
        f"分析期：{ANALYSIS_START.date()} 至 "
        f"{ANALYSIS_END.date()}"
    )
    print(
        "峰值统一搜索："
        f"{TARGET_PEAK_SEARCH_START.date()} 至 "
        f"{TARGET_PEAK_SEARCH_END.date()}"
    )
    print(f"输出目录：{OUTPUT_DIR}")

    info, panel = load_data()

    print("\n1. 构造德国全国病例率曲线……")
    national = build_national_curve(
        panel
    )

    print("\n2. 识别全国参考曲线的实际波谷、播种、爆发和峰值……")
    wave = determine_national_wave(
        national
    )

    print(
        "   全国局部波谷："
        f"{format_date(wave['NATIONAL_TROUGH_DATE'])}"
    )
    print(
        "   全国播种日："
        f"{format_date(wave['NATIONAL_SEED_DATE'])}"
    )
    print(
        "   全国爆发日："
        f"{format_date(wave['NATIONAL_OUTBREAK_DATE'])}"
    )
    print(
        "   全国峰值日："
        f"{format_date(wave['NATIONAL_PEAK_DATE'])}"
    )
    print(
        "   全国参考波次终点："
        f"{format_date(wave['NATIONAL_WAVE_END'])}"
    )

    if not wave["NATIONAL_WAVE_VALID"]:
        raise RuntimeError(
            "全国参考波形未通过质量控制："
            f"{wave['NATIONAL_FAILURE_REASON']}"
        )

    # 全国参考曲线仍保存为CSV并用于识别时间节点，
    # 但不再单独输出全国参考波形图，确保最终仅生成5种散点图。

    print("\n3. 按各Kreis自身曲线计算实际时间和窗口指标……")
    kreis_metrics = (
        build_kreis_metrics(
            panel,
            wave,
        )
    )

    print("\n4. 构造38个NUTS2病例率曲线……")
    nuts2_daily = (
        build_nuts2_daily(
            panel
        )
    )

    print("\n5. 计算38个NUTS2的十个核心指标及两类X变量……")
    nuts2_metrics = (
        build_nuts2_metrics(
            info=info,
            nuts2_daily=nuts2_daily,
            kreis_metrics=(
                kreis_metrics
            ),
            wave=wave,
        )
    )

    print("\n6. 计算两类X变量与十个指标的相关性……")
    correlations = (
        calculate_correlations(
            nuts2_metrics
        )
    )

    print("\n7. 绘制美国样式A—D的2×2组合图及四张单图……")
    selected_correlations = (
        draw_selected_2x2_and_single(
            metrics=nuts2_metrics
        )
    )

    print(
        "   A—D四图有效相关结果数："
        f"{len(selected_correlations)}"
    )

    print("\n8. 保存数据表和方法说明……")
    save_outputs(
        national=national,
        wave=wave,
        kreis_metrics=(
            kreis_metrics
        ),
        nuts2_metrics=(
            nuts2_metrics
        ),
        correlations=(
            correlations
        ),
    )

    write_readme(
        info=info,
        wave=wave,
        nuts2_metrics=(
            nuts2_metrics
        ),
    )

    print("\n" + "=" * 82)
    print("运行完成")
    print("=" * 82)
    print(
        f"NUTS2总数：{len(nuts2_metrics)}"
    )
    print(
        "纳入相关分析："
        f"{int(nuts2_metrics['ELIGIBLE_FOR_CORRELATION'].sum())}"
    )
    print(
        f"县级指标表：{KREIS_METRICS_FILE}"
    )
    print(
        f"NUTS2指标表：{NUTS2_METRICS_FILE}"
    )
    print(
        f"相关性表：{CORRELATION_FILE}"
    )
    print(
        "精选2×2组合图PNG："
        f"{SELECTED_COMBINED_PNG}"
    )
    print(
        "精选2×2组合图PDF："
        f"{SELECTED_COMBINED_PDF}"
    )
    print(
        "四张独立图目录："
        f"{SELECTED_SINGLE_DIR}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(error)
        raise
