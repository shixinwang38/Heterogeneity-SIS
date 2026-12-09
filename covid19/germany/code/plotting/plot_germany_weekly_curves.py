# -*- coding: utf-8 -*-
"""
德国 COVID-19 × GISD 三分组周病例率折线图
美国病例图样式、蓝色系、仅全国三图、中文字体完整显示版
============================================================

空间层级
--------
上层区域为德国38个NUTS2，下层单位为Kreis。

分组方向
--------
T1 = 低社会经济剥夺
T2 = 中等社会经济剥夺
T3 = 高社会经济剥夺

周病例率口径
------------
1. 原始输入仍为Kreis日新增病例；
2. 每个自然周定义为周一至周日；
3. 周病例率 = 该周新增病例数 / 对应人口 × 100000；
4. 每周一个数据点，以折线连接；图中不额外绘制圆点。

输出图件
--------
正文主图：
    1. 38个NUTS2按GISD三分组，每个NUTS2等权平均。

全国敏感性图：
    2. 38个NUTS2按GISD三分组，人口合并法；
    3. 全国全部Kreis按GISD三分组，人口合并法。

不再输出38张NUTS2内部Kreis三分组图。

美国病例图样式
--------------
- 蓝色递进色系：T1浅蓝、T3深蓝；
- 灰色阴影表示研究波期；
- 绿色圆点：播种代理周；
- 黄色三角：暴发周；
- 红色五角星：峰值周；
- X轴固定显示2020、2021、2022、2023；
- X、Y轴均在数据及最外侧刻度之外保留3%空白；
- Y轴5个主刻度，相邻主刻度之间1个小刻度；
- 无背景网格，四周边框保留，刻度朝内。

代码放置位置
------------
德国/
├─ 预处理数据/
│  ├─ 01_GERMANY_KREIS_INFO_2019.csv
│  └─ 02_GERMANY_COVID_DAILY_KREIS.csv
└─ 日数据处理/
   └─ 本代码.py
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import math
import re
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator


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
    PREPROCESSED_DIR
    / "02_GERMANY_COVID_DAILY_KREIS.csv"
)

# 独立输出，不覆盖原周数据版或日数据版
OUTPUT_DIR = (
    SCRIPT_DIR
    / "德国GISD三分组周病例率折线_美国病例图样式_蓝色系_仅全国三图"
)
MAIN_OUTPUT_DIR = OUTPUT_DIR / "01_全国正文主图"
SENSITIVITY_OUTPUT_DIR = OUTPUT_DIR / "02_全国敏感性图"
DATA_OUTPUT_DIR = OUTPUT_DIR / "03_绘图数据"

# ------------------------------------------------------------
# 时间范围
# ------------------------------------------------------------

WAVE_NAME = "2022年初第一奥密克戎子波"

PLOT_START_DATE = "2020-01-01"
PLOT_END_DATE = "2023-06-30"

SHOW_RESEARCH_PERIOD = True
RESEARCH_PERIOD_START = "2021-12-20"
RESEARCH_PERIOD_END = "2022-02-20"

MARKER_PEAK_SEARCH_START = RESEARCH_PERIOD_START
MARKER_PEAK_SEARCH_END = RESEARCH_PERIOD_END

# ------------------------------------------------------------
# 周病例率
# ------------------------------------------------------------

CASE_COLUMN = "DAILY_CASES"
RATE_MULTIPLIER = 100_000

# 周一至周日，WEEK_START记录该周周一
WEEK_START_DAY = "MON"

# ------------------------------------------------------------
# 播种代理周与暴发周识别参数
# ------------------------------------------------------------

# 相当于日病例率增加0.5例/10万人/日后换算到一周
SEED_MIN_INCREASE_WEEKLY = 3.5
SEED_FRACTION_OF_AMPLITUDE = 0.03
SEED_CONSECUTIVE_WEEKS = 2

# 相当于日病例率5例/10万人/日后换算到一周
OUTBREAK_MIN_RATE_WEEKLY = 35.0
OUTBREAK_FRACTION_OF_PEAK = 0.10
OUTBREAK_CONSECUTIVE_WEEKS = 2

# ------------------------------------------------------------
# 分组与样本
# ------------------------------------------------------------

N_GROUPS = 3
MIN_KREIS_FOR_NUTS2_EQUAL_WEIGHT = 1

# ------------------------------------------------------------
# 绘图参数
# ------------------------------------------------------------

SAVE_PNG = True
SAVE_PDF = True
PNG_DPI = 350
SHOW_FIGURES = False

FIGURE_SIZE = (11.6, 6.8)
WEEKLY_LINE_WIDTH = 3.2

AXIS_OUTER_MARGIN_FRACTION = 0.03
Y_MAJOR_TICK_COUNT = 3

GROUP_COLORS = {
    1: "#C6DBEF",
    2: "#6BAED6",
    3: "#08519C",
}

GROUP_LABELS = {
    1: "T1 低剥夺",
    2: "T2 中等剥夺",
    3: "T3 高剥夺",
}

SEED_COLOR = "#2CA25F"
OUTBREAK_COLOR = "#F2B701"
PEAK_COLOR = "#D73027"

RESEARCH_PERIOD_COLOR = "#BDBDBD"
RESEARCH_PERIOD_ALPHA = 0.20


# ============================================================
# 2. 中文字体自动检测
# ============================================================

def choose_chinese_font() -> str:
    """
    自动选择系统中真正存在、且支持中文的字体。

    原代码把Arial放在候选列表第一位。Arial不包含完整中文字形，
    某些Matplotlib环境不会继续回退到后面的中文字体，
    因而标题、图例和坐标轴会显示为方框。

    本函数优先选择Windows常见中文字体，再兼容思源黑体、
    Noto CJK和文泉驿字体。若均未检测到，则返回DejaVu Sans，
    并在终端提示安装中文字体。
    """
    preferred_fonts = [
        "Microsoft YaHei",
        "Microsoft YaHei UI",
        "SimHei",
        "SimSun",
        "NSimSun",
        "DengXian",
        "FangSong",
        "KaiTi",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Source Han Sans SC",
        "Source Han Sans CN",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]

    installed_names = {
        font.name
        for font in font_manager.fontManager.ttflist
    }

    for font_name in preferred_fonts:
        if font_name in installed_names:
            print(f"绘图中文字体：{font_name}")
            return font_name

    print(
        "警告：未检测到常用中文字体，中文可能仍显示为方框。\n"
        "Windows建议确认系统已安装“微软雅黑”或“黑体”。"
    )
    return "DejaVu Sans"


CHINESE_FONT = choose_chinese_font()


# ============================================================
# 3. 全局绘图风格
# ============================================================

plt.rcParams.update(
    {
        # 中文字体必须排在第一位，避免Arial把中文显示成方框
        "font.family": CHINESE_FONT,
        "font.sans-serif": [
            CHINESE_FONT,
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


# ============================================================
# 3. 基础工具
# ============================================================

def ensure_input_files() -> None:
    missing = [
        path
        for path in [
            KREIS_INFO_FILE,
            COVID_DAILY_FILE,
        ]
        if not path.exists()
    ]

    if missing:
        message = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "缺少预处理数据文件：\n"
            f"{message}\n\n"
            "请确认本代码位于“日数据处理”文件夹中，"
            "且“预处理数据”与其处于同一级项目目录。"
        )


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
    required: Sequence[str],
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


def balanced_groups(
    frame: pd.DataFrame,
    score_column: str,
    id_column: str,
    output_column: str,
    n_groups: int = 3,
) -> pd.DataFrame:
    """
    按指标从低到高稳定排序，平衡划分为n_groups组。
    """
    result = frame.copy()

    result[output_column] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )

    valid = result[
        result[score_column].notna()
        & result[id_column].notna()
    ].copy()

    n = len(valid)

    if n < n_groups:
        return result

    valid = valid.sort_values(
        [score_column, id_column],
        kind="mergesort",
    )

    position = np.arange(n)
    group_number = (
        np.floor(position * n_groups / n)
        .astype(int)
        + 1
    )
    group_number = np.clip(
        group_number,
        1,
        n_groups,
    )

    result.loc[
        valid.index,
        output_column,
    ] = group_number

    return result


def population_weighted_mean(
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


# ============================================================
# 4. 读取数据并建立三分组
# ============================================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_input_files()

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

    info["KREIS_ID"] = info["KREIS_ID"].map(
        normalize_kreis_id
    )
    daily["KREIS_ID"] = daily["KREIS_ID"].map(
        normalize_kreis_id
    )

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
            & info["GISD_BUND_SCORE_2019"].notna()
        ]
        .drop_duplicates("KREIS_ID")
        .sort_values("KREIS_ID")
        .reset_index(drop=True)
    )

    # 全国全部Kreis按GISD划分T1—T3
    info = balanced_groups(
        info,
        score_column="GISD_BUND_SCORE_2019",
        id_column="KREIS_ID",
        output_column="GISD_GROUP3_GERMANY_2019",
        n_groups=N_GROUPS,
    )

    start_date = pd.Timestamp(PLOT_START_DATE)
    end_date = pd.Timestamp(PLOT_END_DATE)

    daily = daily[
        daily["DATE"].notna()
        & daily[CASE_COLUMN].notna()
        & daily["DATE"].between(
            start_date,
            end_date,
            inclusive="both",
        )
    ].copy()

    if daily.empty:
        raise RuntimeError(
            "设定时间范围内没有可用病例记录：\n"
            f"{PLOT_START_DATE} 至 {PLOT_END_DATE}"
        )

    static_columns = [
        "KREIS_ID",
        "KREIS_NAME",
        "NUTS2_CODE",
        "NUTS2_NAME",
        "POPULATION_2019",
        "GISD_BUND_SCORE_2019",
        "GISD_GROUP3_GERMANY_2019",
    ]

    merged = daily[
        [
            "KREIS_ID",
            "DATE",
            CASE_COLUMN,
        ]
    ].merge(
        info[static_columns],
        on="KREIS_ID",
        how="inner",
        validate="many_to_one",
    )

    if merged.empty:
        raise RuntimeError(
            "日病例与县级静态信息合并后没有有效记录。"
        )

    print(
        f"有效Kreis数量："
        f"{merged['KREIS_ID'].nunique()}"
    )
    print(
        f"有效NUTS2数量："
        f"{merged['NUTS2_CODE'].nunique()}"
    )
    print(
        "日期范围："
        f"{merged['DATE'].min().date()} 至 "
        f"{merged['DATE'].max().date()}"
    )

    return info, merged


# ============================================================
# 5. 构建NUTS2全国三分组
# ============================================================

def build_nuts2_national_tertiles(
    info: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for (
        nuts2_code,
        nuts2_name,
    ), group in info.groupby(
        ["NUTS2_CODE", "NUTS2_NAME"],
        sort=True,
        dropna=False,
    ):
        rows.append(
            {
                "NUTS2_CODE": nuts2_code,
                "NUTS2_NAME": nuts2_name,
                "N_KREIS": group[
                    "KREIS_ID"
                ].nunique(),
                "POPULATION_2019": group[
                    "POPULATION_2019"
                ].sum(),
                "NUTS2_GISD_WEIGHTED_MEAN_2019": (
                    population_weighted_mean(
                        group["GISD_BUND_SCORE_2019"],
                        group["POPULATION_2019"],
                    )
                ),
                "NUTS2_GISD_MEAN_2019": group[
                    "GISD_BUND_SCORE_2019"
                ].mean(),
                "NUTS2_GISD_SD_2019": group[
                    "GISD_BUND_SCORE_2019"
                ].std(ddof=1),
            }
        )

    nuts2 = pd.DataFrame(rows)

    nuts2["ELIGIBLE_EQUAL_WEIGHT"] = (
        nuts2["N_KREIS"]
        >= MIN_KREIS_FOR_NUTS2_EQUAL_WEIGHT
    )

    eligible = nuts2[
        nuts2["ELIGIBLE_EQUAL_WEIGHT"]
    ].copy()

    eligible = balanced_groups(
        eligible,
        score_column=(
            "NUTS2_GISD_WEIGHTED_MEAN_2019"
        ),
        id_column="NUTS2_CODE",
        output_column=(
            "NUTS2_GROUP3_GERMANY_2019"
        ),
        n_groups=N_GROUPS,
    )

    nuts2 = nuts2.merge(
        eligible[
            [
                "NUTS2_CODE",
                "NUTS2_GROUP3_GERMANY_2019",
            ]
        ],
        on="NUTS2_CODE",
        how="left",
        validate="one_to_one",
    )

    nuts2 = nuts2.sort_values(
        [
            "NUTS2_GROUP3_GERMANY_2019",
            "NUTS2_GISD_WEIGHTED_MEAN_2019",
            "NUTS2_CODE",
        ],
        na_position="last",
    ).reset_index(drop=True)

    if nuts2["NUTS2_CODE"].nunique() != 38:
        warnings.warn(
            "当前识别到的NUTS2数量不是38，"
            f"而是{nuts2['NUTS2_CODE'].nunique()}。"
        )

    return nuts2


# ============================================================
# 6. 周病例率计算
# ============================================================

def add_week_start(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    result = frame.copy()

    dates = pd.to_datetime(
        result["DATE"],
        errors="coerce",
    )

    # 周一至周日归入同一个WEEK_START
    result["WEEK_START"] = (
        dates
        - pd.to_timedelta(
            dates.dt.weekday,
            unit="D",
        )
    )

    return result


def aggregate_weekly_rate(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """
    先在每个Kreis内部汇总周病例数，再按目标组汇总。

    这样人口在每个空间组中只计一次，
    不会因一周包含7天而被重复累加。
    """
    work = add_week_start(frame)

    county_week = (
        work.groupby(
            [
                *group_columns,
                "WEEK_START",
                "KREIS_ID",
            ],
            as_index=False,
            dropna=False,
        )
        .agg(
            CASES=(
                CASE_COLUMN,
                "sum",
            ),
            POPULATION_2019=(
                "POPULATION_2019",
                "first",
            ),
        )
    )

    grouped = (
        county_week.groupby(
            [
                *group_columns,
                "WEEK_START",
            ],
            as_index=False,
            dropna=False,
        )
        .agg(
            CASES=("CASES", "sum"),
            POPULATION=(
                "POPULATION_2019",
                "sum",
            ),
            N_KREIS=(
                "KREIS_ID",
                "nunique",
            ),
        )
    )

    grouped[
        "WEEKLY_CASES_PER_100K"
    ] = (
        grouped["CASES"]
        / grouped["POPULATION"]
        * RATE_MULTIPLIER
    )

    grouped["DATE"] = grouped["WEEK_START"]

    return (
        grouped.sort_values(
            [
                *group_columns,
                "DATE",
            ]
        )
        .reset_index(drop=True)
    )


def build_overall_weekly_curve(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    work = frame.copy()
    work["_OVERALL_GROUP"] = 1

    overall = aggregate_weekly_rate(
        work,
        group_columns=[
            "_OVERALL_GROUP"
        ],
    )

    return overall[
        [
            "DATE",
            "WEEKLY_CASES_PER_100K",
        ]
    ].copy()


# ============================================================
# 7. 播种、暴发和峰值周识别
# ============================================================

def identify_reference_timing(
    overall_curve: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    根据全国总体周病例率识别播种代理周和暴发周。

    播种代理周：
        从研究期内峰前最低点之后开始，
        周病例率连续达到“最低点 + 最小增量/振幅比例阈值”，
        且短期斜率为正。

    暴发周：
        周病例率连续达到峰值一定比例或最低绝对阈值。
    """
    if overall_curve.empty:
        return None

    data = (
        overall_curve[
            [
                "DATE",
                "WEEKLY_CASES_PER_100K",
            ]
        ]
        .dropna()
        .drop_duplicates("DATE")
        .sort_values("DATE")
        .reset_index(drop=True)
        .copy()
    )

    dates = pd.to_datetime(data["DATE"])
    rates = pd.to_numeric(
        data["WEEKLY_CASES_PER_100K"],
        errors="coerce",
    ).to_numpy(dtype=float)

    peak_mask = (
        dates.between(
            pd.Timestamp(MARKER_PEAK_SEARCH_START),
            pd.Timestamp(MARKER_PEAK_SEARCH_END),
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )

    peak_candidates = np.flatnonzero(peak_mask)

    if len(peak_candidates) < 3:
        return None

    peak_index = int(
        peak_candidates[
            np.nanargmax(rates[peak_candidates])
        ]
    )
    peak_rate = float(rates[peak_index])

    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None

    pre_peak = np.flatnonzero(
        dates.ge(
            pd.Timestamp(RESEARCH_PERIOD_START)
        ).to_numpy()
        & (
            np.arange(len(dates))
            <= peak_index
        )
        & np.isfinite(rates)
    )

    if len(pre_peak) == 0:
        return None

    trough_min = float(
        np.nanmin(rates[pre_peak])
    )
    trough_candidates = pre_peak[
        np.isclose(
            rates[pre_peak],
            trough_min,
            rtol=1e-10,
            atol=1e-10,
        )
    ]
    trough_index = int(trough_candidates[-1])
    trough_rate = float(rates[trough_index])

    amplitude = max(
        0.0,
        peak_rate - trough_rate,
    )

    seed_threshold = (
        trough_rate
        + max(
            SEED_MIN_INCREASE_WEEKLY,
            SEED_FRACTION_OF_AMPLITUDE
            * amplitude,
        )
    )

    seed_index: Optional[int] = None

    latest_seed_start = (
        peak_index
        - SEED_CONSECUTIVE_WEEKS
        + 1
    )

    for start_index in range(
        trough_index,
        max(
            trough_index + 1,
            latest_seed_start + 1,
        ),
    ):
        segment = rates[
            start_index:
            start_index
            + SEED_CONSECUTIVE_WEEKS
        ]

        if (
            len(segment)
            == SEED_CONSECUTIVE_WEEKS
            and np.all(np.isfinite(segment))
            and np.all(
                segment >= seed_threshold
            )
        ):
            slope = float(
                np.polyfit(
                    np.arange(
                        SEED_CONSECUTIVE_WEEKS,
                        dtype=float,
                    ),
                    segment,
                    1,
                )[0]
            )

            if slope > 0:
                seed_index = start_index
                break

    if seed_index is None:
        candidates = np.flatnonzero(
            np.isfinite(
                rates[
                    trough_index:
                    peak_index + 1
                ]
            )
            & (
                rates[
                    trough_index:
                    peak_index + 1
                ]
                >= seed_threshold
            )
        )

        seed_index = (
            int(candidates[0] + trough_index)
            if len(candidates)
            else trough_index
        )

    outbreak_threshold = max(
        OUTBREAK_MIN_RATE_WEEKLY,
        OUTBREAK_FRACTION_OF_PEAK
        * peak_rate,
    )

    outbreak_index: Optional[int] = None

    latest_outbreak_start = (
        peak_index
        - OUTBREAK_CONSECUTIVE_WEEKS
        + 1
    )

    for start_index in range(
        seed_index,
        max(
            seed_index + 1,
            latest_outbreak_start + 1,
        ),
    ):
        segment = rates[
            start_index:
            start_index
            + OUTBREAK_CONSECUTIVE_WEEKS
        ]

        if (
            len(segment)
            == OUTBREAK_CONSECUTIVE_WEEKS
            and np.all(np.isfinite(segment))
            and np.all(
                segment >= outbreak_threshold
            )
        ):
            outbreak_index = start_index
            break

    if outbreak_index is None:
        candidates = np.flatnonzero(
            np.isfinite(
                rates[
                    seed_index:
                    peak_index + 1
                ]
            )
            & (
                rates[
                    seed_index:
                    peak_index + 1
                ]
                >= outbreak_threshold
            )
        )

        if len(candidates):
            outbreak_index = int(
                candidates[0]
                + seed_index
            )

    if outbreak_index is None:
        return None

    if not (
        seed_index
        <= outbreak_index
        <= peak_index
    ):
        return None

    return {
        "SEED_DATE": pd.Timestamp(
            dates.iloc[seed_index]
        ),
        "OUTBREAK_DATE": pd.Timestamp(
            dates.iloc[outbreak_index]
        ),
        "REFERENCE_PEAK_DATE": pd.Timestamp(
            dates.iloc[peak_index]
        ),
        "SEED_THRESHOLD": float(
            seed_threshold
        ),
        "OUTBREAK_THRESHOLD": float(
            outbreak_threshold
        ),
    }


def visible_rate_at_date(
    curves: pd.DataFrame,
    target_date: pd.Timestamp,
) -> float:
    subset = curves.loc[
        pd.to_datetime(curves["DATE"]).eq(
            pd.Timestamp(target_date)
        )
    ]

    values = pd.to_numeric(
        subset["WEEKLY_CASES_PER_100K"],
        errors="coerce",
    ).dropna()

    return (
        float(values.max())
        if not values.empty
        else np.nan
    )


def identify_visible_peak(
    curves: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    work = curves.copy()

    work["DATE"] = pd.to_datetime(
        work["DATE"],
        errors="coerce",
    )
    work[
        "WEEKLY_CASES_PER_100K"
    ] = pd.to_numeric(
        work["WEEKLY_CASES_PER_100K"],
        errors="coerce",
    )

    work = work[
        work["DATE"].between(
            pd.Timestamp(MARKER_PEAK_SEARCH_START),
            pd.Timestamp(MARKER_PEAK_SEARCH_END),
            inclusive="both",
        )
        & work[
            "WEEKLY_CASES_PER_100K"
        ].notna()
    ].copy()

    if work.empty:
        return None

    peak_row = work.loc[
        work[
            "WEEKLY_CASES_PER_100K"
        ].idxmax()
    ]

    return {
        "PEAK_DATE": pd.Timestamp(
            peak_row["DATE"]
        ),
        "PEAK_RATE": float(
            peak_row[
                "WEEKLY_CASES_PER_100K"
            ]
        ),
    }


# ============================================================
# 8. 坐标轴、图例与保存
# ============================================================

def choose_nice_step(
    raw_step: float,
) -> float:
    if (
        not np.isfinite(raw_step)
        or raw_step <= 0
    ):
        return 1.0

    exponent = math.floor(
        math.log10(raw_step)
    )
    base = raw_step / (10 ** exponent)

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
            return candidate * (
                10 ** exponent
            )

    return 10.0 * (10 ** exponent)


def build_y_ticks(
    y_values: np.ndarray,
) -> Tuple[list[float], list[float]]:
    finite = np.asarray(
        y_values,
        dtype=float,
    )
    finite = finite[np.isfinite(finite)]

    data_max = (
        float(finite.max())
        if len(finite)
        else 1.0
    )
    data_max = max(0.0, data_max)

    raw_step = (
        data_max
        / max(
            Y_MAJOR_TICK_COUNT - 1,
            1,
        )
    )
    step = choose_nice_step(raw_step)

    while (
        step
        * (
            Y_MAJOR_TICK_COUNT - 1
        )
        < data_max
    ):
        step = choose_nice_step(
            step * 1.01
        )

    major_ticks = [
        i * step
        for i in range(
            Y_MAJOR_TICK_COUNT
        )
    ]
    minor_ticks = [
        (
            major_ticks[i]
            + major_ticks[i + 1]
        )
        / 2.0
        for i in range(
            len(major_ticks) - 1
        )
    ]

    return major_ticks, minor_ticks


def format_y_tick(value: float) -> str:
    if abs(value) < 1:
        return f"{value:.2f}"
    if abs(value) < 10:
        return f"{value:.1f}"
    return f"{value:.0f}"


def configure_date_axis(
    ax: plt.Axes,
) -> None:
    major_dates = [
        pd.Timestamp(f"{year}-01-01")
        for year in [
            2020,
            2021,
            2022,
            2023,
        ]
    ]
    minor_dates = [
        pd.Timestamp(f"{year}-07-01")
        for year in [
            2020,
            2021,
            2022,
        ]
    ]

    ax.xaxis.set_major_locator(
        FixedLocator(
            [
                mdates.date2num(date)
                for date in major_dates
            ]
        )
    )
    ax.xaxis.set_major_formatter(
        FixedFormatter(
            [
                "2020",
                "2021",
                "2022",
                "2023",
            ]
        )
    )
    ax.xaxis.set_minor_locator(
        FixedLocator(
            [
                mdates.date2num(date)
                for date in minor_dates
            ]
        )
    )

    start = pd.Timestamp(PLOT_START_DATE)
    end = pd.Timestamp(PLOT_END_DATE)
    span = end - start
    margin = (
        span
        * AXIS_OUTER_MARGIN_FRACTION
    )

    ax.set_xlim(
        start - margin,
        end + margin,
    )


def style_axis(
    ax: plt.Axes,
    y_values: np.ndarray,
) -> None:
    major_ticks, minor_ticks = (
        build_y_ticks(y_values)
    )

    y_top = major_ticks[-1]
    y_span = max(
        y_top - major_ticks[0],
        1.0,
    )
    y_margin = (
        y_span
        * AXIS_OUTER_MARGIN_FRACTION
    )

    ax.set_ylim(
        -y_margin,
        y_top + y_margin,
    )

    ax.yaxis.set_major_locator(
        FixedLocator(major_ticks)
    )
    ax.yaxis.set_major_formatter(
        FixedFormatter(
            [
                format_y_tick(value)
                for value in major_ticks
            ]
        )
    )
    ax.yaxis.set_minor_locator(
        FixedLocator(minor_ticks)
    )

    for spine in [
        "top",
        "right",
        "bottom",
        "left",
    ]:
        ax.spines[spine].set_visible(True)

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6,
        width=0.9,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3.5,
        width=0.8,
    )

    ax.grid(False)
    ax.set_axisbelow(True)


def add_research_period(
    ax: plt.Axes,
) -> None:
    if not SHOW_RESEARCH_PERIOD:
        return

    ax.axvspan(
        pd.Timestamp(
            RESEARCH_PERIOD_START
        ),
        pd.Timestamp(
            RESEARCH_PERIOD_END
        ),
        color=RESEARCH_PERIOD_COLOR,
        alpha=RESEARCH_PERIOD_ALPHA,
        linewidth=0,
        zorder=0,
    )


def add_timing_markers(
    ax: plt.Axes,
    curves: pd.DataFrame,
    timing: Optional[
        Dict[str, object]
    ],
) -> Optional[Dict[str, object]]:
    visible_peak = identify_visible_peak(
        curves
    )

    if timing is not None:
        seed_date = pd.Timestamp(
            timing["SEED_DATE"]
        )
        outbreak_date = pd.Timestamp(
            timing["OUTBREAK_DATE"]
        )

        seed_y = visible_rate_at_date(
            curves,
            seed_date,
        )
        outbreak_y = visible_rate_at_date(
            curves,
            outbreak_date,
        )

        if np.isfinite(seed_y):
            ax.scatter(
                [seed_date],
                [seed_y],
                s=88,
                marker="o",
                color=SEED_COLOR,
                edgecolor="black",
                linewidth=0.8,
                zorder=7,
            )

        if np.isfinite(outbreak_y):
            ax.scatter(
                [outbreak_date],
                [outbreak_y],
                s=112,
                marker="^",
                color=OUTBREAK_COLOR,
                edgecolor="black",
                linewidth=0.8,
                zorder=7,
            )

    if visible_peak is not None:
        ax.scatter(
            [
                visible_peak[
                    "PEAK_DATE"
                ]
            ],
            [
                visible_peak[
                    "PEAK_RATE"
                ]
            ],
            s=190,
            marker="*",
            color=PEAK_COLOR,
            edgecolor="black",
            linewidth=0.9,
            zorder=8,
        )

    return visible_peak


def group_legend_handles(
    labels_with_counts: Dict[int, str],
) -> list[object]:
    handles: list[object] = []

    if SHOW_RESEARCH_PERIOD:
        handles.append(
            Patch(
                facecolor=(
                    RESEARCH_PERIOD_COLOR
                ),
                edgecolor="none",
                alpha=(
                    RESEARCH_PERIOD_ALPHA
                ),
                label="研究波期",
            )
        )

    for group_number in range(
        1,
        N_GROUPS + 1,
    ):
        handles.append(
            Line2D(
                [0],
                [0],
                color=GROUP_COLORS[
                    group_number
                ],
                linewidth=2.2,
                label=labels_with_counts.get(
                    group_number,
                    GROUP_LABELS[
                        group_number
                    ],
                ),
            )
        )

    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=SEED_COLOR,
                markeredgecolor="black",
                markersize=8,
                label="播种代理周",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="None",
                markerfacecolor=(
                    OUTBREAK_COLOR
                ),
                markeredgecolor="black",
                markersize=9,
                label="暴发周",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="None",
                markerfacecolor=PEAK_COLOR,
                markeredgecolor="black",
                markersize=12,
                label="峰值周",
            ),
        ]
    )

    return handles


def save_figure(
    fig: plt.Figure,
    stem: str,
    output_dir: Path,
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 先绘制画布，让Matplotlib完整计算中文标题和图例边界
    fig.canvas.draw()

    if SAVE_PNG:
        fig.savefig(
            output_dir / f"{stem}.png",
            dpi=PNG_DPI,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.06,
        )

    if SAVE_PDF:
        fig.savefig(
            output_dir / f"{stem}.pdf",
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.06,
        )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


# ============================================================
# 9. 通用三分组周病例率绘图
# ============================================================

def plot_three_group_curves(
    curves: pd.DataFrame,
    group_column: str,
    labels_with_counts: Dict[int, str],
    title: str,
    filename_stem: str,
    output_dir: Path,
    overall_curve: pd.DataFrame,
) -> Dict[str, object]:
    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    add_research_period(ax)

    all_y_values: list[float] = []

    for group_number in range(
        1,
        N_GROUPS + 1,
    ):
        subset = curves[
            pd.to_numeric(
                curves[group_column],
                errors="coerce",
            ).eq(group_number)
        ].sort_values("DATE")

        if subset.empty:
            continue

        x = pd.to_datetime(
            subset["DATE"]
        )
        y = pd.to_numeric(
            subset[
                "WEEKLY_CASES_PER_100K"
            ],
            errors="coerce",
        )

        # 周点以折线连接，不额外绘制圆点
        ax.plot(
            x,
            y,
            color=GROUP_COLORS[
                group_number
            ],
            linewidth=(
                WEEKLY_LINE_WIDTH
            ),
            solid_capstyle="round",
            zorder=3,
        )

        all_y_values.extend(
            y.dropna().tolist()
        )

    timing = identify_reference_timing(
        overall_curve
    )
    visible_peak = add_timing_markers(
        ax=ax,
        curves=curves,
        timing=timing,
    )

    if visible_peak is not None:
        all_y_values.append(
            float(
                visible_peak[
                    "PEAK_RATE"
                ]
            )
        )

    ax.set_title(
        title,
        pad=12,
        fontfamily=CHINESE_FONT,
    )
    ax.set_xlabel(
        "年份",
        fontfamily=CHINESE_FONT,
    )
    ax.set_ylabel(
        "周病例率（例/10万人/周）",
        fontfamily=CHINESE_FONT,
    )

    configure_date_axis(ax)
    style_axis(
        ax,
        np.asarray(
            all_y_values,
            dtype=float,
        ),
    )

    legend = ax.legend(
        handles=group_legend_handles(
            labels_with_counts
        ),
        loc="upper left",
        ncol=4,
        frameon=True,
        framealpha=0.92,
        borderpad=0.55,
        columnspacing=1.25,
        handlelength=2.1,
        prop={
            "family": CHINESE_FONT,
            "size": 9,
        },
    )

    # 显式设置图例中所有文字字体
    for legend_text in legend.get_texts():
        legend_text.set_fontfamily(
            CHINESE_FONT
        )

    fig.tight_layout(
        rect=[
            0.02,
            0.02,
            0.99,
            0.94,
        ]
    )

    save_figure(
        fig=fig,
        stem=filename_stem,
        output_dir=output_dir,
    )

    return {
        "FIGURE": filename_stem,
        "SEED_DATE": (
            timing["SEED_DATE"]
            if timing is not None
            else pd.NaT
        ),
        "OUTBREAK_DATE": (
            timing["OUTBREAK_DATE"]
            if timing is not None
            else pd.NaT
        ),
        "PEAK_DATE": (
            visible_peak[
                "PEAK_DATE"
            ]
            if visible_peak is not None
            else pd.NaT
        ),
        "PEAK_RATE": (
            visible_peak[
                "PEAK_RATE"
            ]
            if visible_peak is not None
            else np.nan
        ),
    }


# ============================================================
# 10. 正文主图：NUTS2等权平均
# ============================================================

def make_nuts2_equal_weight_plot(
    merged: pd.DataFrame,
    nuts2_tertiles: pd.DataFrame,
    national_overall_curve: pd.DataFrame,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, object],
]:
    mapping = nuts2_tertiles[
        [
            "NUTS2_CODE",
            "NUTS2_GROUP3_GERMANY_2019",
            "ELIGIBLE_EQUAL_WEIGHT",
        ]
    ]

    work = merged.merge(
        mapping,
        on="NUTS2_CODE",
        how="left",
        validate="many_to_one",
    )

    work = work[
        work[
            "ELIGIBLE_EQUAL_WEIGHT"
        ].eq(True)
        & work[
            "NUTS2_GROUP3_GERMANY_2019"
        ].notna()
    ].copy()

    # 先计算每个NUTS2自身周病例率
    nuts2_weekly = aggregate_weekly_rate(
        work,
        group_columns=[
            "NUTS2_CODE",
            "NUTS2_GROUP3_GERMANY_2019",
        ],
    )

    # 再对同组NUTS2作等权平均
    curves = (
        nuts2_weekly.groupby(
            [
                "NUTS2_GROUP3_GERMANY_2019",
                "DATE",
            ],
            as_index=False,
        )
        .agg(
            WEEKLY_CASES_PER_100K=(
                "WEEKLY_CASES_PER_100K",
                "mean",
            ),
            N_NUTS2=(
                "NUTS2_CODE",
                "nunique",
            ),
            BETWEEN_NUTS2_SD=(
                "WEEKLY_CASES_PER_100K",
                "std",
            ),
        )
        .sort_values(
            [
                "NUTS2_GROUP3_GERMANY_2019",
                "DATE",
            ]
        )
        .reset_index(drop=True)
    )

    region_counts = (
        nuts2_tertiles[
            nuts2_tertiles[
                "ELIGIBLE_EQUAL_WEIGHT"
            ].eq(True)
        ]
        .groupby(
            "NUTS2_GROUP3_GERMANY_2019"
        )[
            "NUTS2_CODE"
        ]
        .nunique()
        .to_dict()
    )

    legend_labels = {
        group_number: (
            f"T{group_number} "
            f"(n={region_counts.get(group_number, 0)} NUTS2)"
        )
        for group_number in range(
            1,
            N_GROUPS + 1,
        )
    }

    timing = plot_three_group_curves(
        curves=curves,
        group_column=(
            "NUTS2_GROUP3_GERMANY_2019"
        ),
        labels_with_counts=(
            legend_labels
        ),
        title=(
            "德国NUTS2 GISD三分组周病例率折线图\n"
            "T1剥夺程度最低，T3最高；"
            "NUTS2等权"
        ),
        filename_stem=(
            "01_德国NUTS2_GISD三分组周病例率_"
            "NUTS2等权_正文主图"
        ),
        output_dir=MAIN_OUTPUT_DIR,
        overall_curve=(
            national_overall_curve
        ),
    )

    return curves, nuts2_weekly, timing


# ============================================================
# 11. 敏感性图1：NUTS2人口合并
# ============================================================

def make_nuts2_pooled_population_plot(
    merged: pd.DataFrame,
    nuts2_tertiles: pd.DataFrame,
    national_overall_curve: pd.DataFrame,
) -> Tuple[
    pd.DataFrame,
    Dict[str, object],
]:
    mapping = nuts2_tertiles[
        [
            "NUTS2_CODE",
            "NUTS2_GROUP3_GERMANY_2019",
        ]
    ]

    work = merged.merge(
        mapping,
        on="NUTS2_CODE",
        how="left",
        validate="many_to_one",
    )

    work = work[
        work[
            "NUTS2_GROUP3_GERMANY_2019"
        ].notna()
    ].copy()

    curves = aggregate_weekly_rate(
        work,
        group_columns=[
            "NUTS2_GROUP3_GERMANY_2019"
        ],
    )

    region_counts = (
        nuts2_tertiles.groupby(
            "NUTS2_GROUP3_GERMANY_2019"
        )[
            "NUTS2_CODE"
        ]
        .nunique()
        .to_dict()
    )

    legend_labels = {
        group_number: (
            f"T{group_number} "
            f"(n={region_counts.get(group_number, 0)} NUTS2)"
        )
        for group_number in range(
            1,
            N_GROUPS + 1,
        )
    }

    timing = plot_three_group_curves(
        curves=curves,
        group_column=(
            "NUTS2_GROUP3_GERMANY_2019"
        ),
        labels_with_counts=(
            legend_labels
        ),
        title=(
            "德国NUTS2 GISD三分组周病例率折线图\n"
            "人口合并法；T1剥夺程度最低，T3最高"
        ),
        filename_stem=(
            "01_德国NUTS2_GISD三分组周病例率_"
            "人口合并_敏感性图"
        ),
        output_dir=(
            SENSITIVITY_OUTPUT_DIR
        ),
        overall_curve=(
            national_overall_curve
        ),
    )

    return curves, timing


# ============================================================
# 12. 敏感性图2：全国全部Kreis三分组
# ============================================================

def make_all_kreis_national_plot(
    merged: pd.DataFrame,
    info: pd.DataFrame,
    national_overall_curve: pd.DataFrame,
) -> Tuple[
    pd.DataFrame,
    Dict[str, object],
]:
    work = merged[
        merged[
            "GISD_GROUP3_GERMANY_2019"
        ].notna()
    ].copy()

    curves = aggregate_weekly_rate(
        work,
        group_columns=[
            "GISD_GROUP3_GERMANY_2019"
        ],
    )

    county_counts = (
        info.groupby(
            "GISD_GROUP3_GERMANY_2019"
        )[
            "KREIS_ID"
        ]
        .nunique()
        .to_dict()
    )

    legend_labels = {
        group_number: (
            f"T{group_number} "
            f"(n={county_counts.get(group_number, 0)} Kreis)"
        )
        for group_number in range(
            1,
            N_GROUPS + 1,
        )
    }

    timing = plot_three_group_curves(
        curves=curves,
        group_column=(
            "GISD_GROUP3_GERMANY_2019"
        ),
        labels_with_counts=(
            legend_labels
        ),
        title=(
            "德国全国Kreis GISD三分组周病例率折线图\n"
            "全国Kreis人口合并；T1剥夺程度最低，"
            "T3最高"
        ),
        filename_stem=(
            "02_德国全国Kreis_GISD三分组周病例率_"
            "人口合并_敏感性图"
        ),
        output_dir=(
            SENSITIVITY_OUTPUT_DIR
        ),
        overall_curve=(
            national_overall_curve
        ),
    )

    return curves, timing


# ============================================================
# 13. 保存数据
# ============================================================

def save_frame(
    frame: pd.DataFrame,
    filename: str,
) -> None:
    output = frame.copy()

    for date_column in [
        "DATE",
        "WEEK_START",
        "SEED_DATE",
        "OUTBREAK_DATE",
        "PEAK_DATE",
    ]:
        if date_column in output.columns:
            output[date_column] = (
                pd.to_datetime(
                    output[date_column],
                    errors="coerce",
                )
                .dt.strftime("%Y-%m-%d")
            )

    output.to_csv(
        DATA_OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )


def save_plot_data(
    info: pd.DataFrame,
    nuts2_tertiles: pd.DataFrame,
    equal_weight_curves: pd.DataFrame,
    nuts2_weekly: pd.DataFrame,
    pooled_curves: pd.DataFrame,
    county_curves: pd.DataFrame,
    national_timings: pd.DataFrame,
) -> None:
    DATA_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_frame(
        info,
        "00_Kreis_GISD全国三分组名单.csv",
    )
    save_frame(
        nuts2_tertiles,
        "01_38个NUTS2全国三分组名单.csv",
    )
    save_frame(
        equal_weight_curves,
        "02_正文主图_NUTS2等权周病例率曲线.csv",
    )
    save_frame(
        nuts2_weekly,
        "03_各NUTS2自身周病例率曲线.csv",
    )
    save_frame(
        pooled_curves,
        "04_敏感性_NUTS2人口合并周病例率曲线.csv",
    )
    save_frame(
        county_curves,
        "05_敏感性_全国Kreis周病例率曲线.csv",
    )
    save_frame(
        national_timings,
        "06_全国三图时间节点.csv",
    )


# ============================================================
# 14. 运行报告
# ============================================================

def write_report(
    info: pd.DataFrame,
    merged: pd.DataFrame,
    nuts2_tertiles: pd.DataFrame,
) -> None:
    nuts2_group_counts = (
        nuts2_tertiles.groupby(
            "NUTS2_GROUP3_GERMANY_2019"
        )[
            "NUTS2_CODE"
        ]
        .nunique()
        .to_dict()
    )

    county_group_counts = (
        info.groupby(
            "GISD_GROUP3_GERMANY_2019"
        )[
            "KREIS_ID"
        ]
        .nunique()
        .to_dict()
    )

    lines = [
        "德国COVID-19 × GISD三分组周病例率折线运行报告",
        "=" * 72,
        "",
        f"研究波次：{WAVE_NAME}",
        (
            f"完整绘图范围："
            f"{PLOT_START_DATE} 至 "
            f"{PLOT_END_DATE}"
        ),
        (
            f"灰色研究波期："
            f"{RESEARCH_PERIOD_START} 至 "
            f"{RESEARCH_PERIOD_END}"
        ),
        "",
        "周病例率处理：",
        "- 自然周定义：周一至周日",
        (
            "- 周病例率 = 该周新增病例数 / 人口 × 100000"
        ),
        "- 每周一个数据点，以折线连接，不额外绘制圆点",
        "",
        "分组方向：",
        "- T1：低社会经济剥夺",
        "- T2：中等社会经济剥夺",
        "- T3：高社会经济剥夺",
        "",
        "正文与敏感性：",
        (
            "- 正文主图：38个NUTS2按GISD三分组，"
            "每个NUTS2等权。"
        ),
        (
            "- 敏感性图1：同组NUTS2病例数和人口直接合并。"
        ),
        (
            "- 敏感性图2：全国全部Kreis按GISD三分组后人口合并。"
        ),
        "",
        "有效数据：",
        (
            f"- Kreis数量："
            f"{merged['KREIS_ID'].nunique()}"
        ),
        (
            f"- NUTS2数量："
            f"{merged['NUTS2_CODE'].nunique()}"
        ),
        "",
        "NUTS2全国三分组数量：",
        *[
            (
                f"- T{group_number}: "
                f"{nuts2_group_counts.get(group_number, 0)}个NUTS2"
            )
            for group_number in range(1, 4)
        ],
        "",
        "全国Kreis三分组数量：",
        *[
            (
                f"- T{group_number}: "
                f"{county_group_counts.get(group_number, 0)}个Kreis"
            )
            for group_number in range(1, 4)
        ],
        "",
        "图件数量：",
        "- 全国正文主图：1张",
        "- 全国敏感性图：2张",
        "- 不输出38张NUTS2内部县图",
        "- PNG合计：3张",
        (
            "- PDF合计：3张"
            if SAVE_PDF
            else "- PDF未输出"
        ),
        "",
        "输出目录：",
        f"- {OUTPUT_DIR}",
    ]

    (
        OUTPUT_DIR / "运行报告.txt"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


# ============================================================
# 15. 主程序
# ============================================================

def main() -> None:
    for folder in [
        OUTPUT_DIR,
        MAIN_OUTPUT_DIR,
        SENSITIVITY_OUTPUT_DIR,
        DATA_OUTPUT_DIR,
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    print("=" * 76)
    print(
        "德国COVID-19 × GISD三分组周病例率折线图"
    )
    print(
        "美国病例图样式、蓝色系、仅全国三图"
    )
    print(
        "输出：1张正文主图 + 2张全国敏感性图"
    )
    print("=" * 76)
    print(f"结果目录：{OUTPUT_DIR}")

    info, merged = load_data()

    print(
        "\n1. 建立38个NUTS2全国GISD三分组……"
    )
    nuts2_tertiles = (
        build_nuts2_national_tertiles(
            info
        )
    )

    national_overall_curve = (
        build_overall_weekly_curve(
            merged
        )
    )

    print(
        "2. 绘制正文主图：NUTS2等权平均……"
    )
    (
        equal_weight_curves,
        nuts2_weekly,
        equal_timing,
    ) = make_nuts2_equal_weight_plot(
        merged=merged,
        nuts2_tertiles=(
            nuts2_tertiles
        ),
        national_overall_curve=(
            national_overall_curve
        ),
    )

    print(
        "3. 绘制敏感性图1：NUTS2人口合并……"
    )
    (
        pooled_curves,
        pooled_timing,
    ) = make_nuts2_pooled_population_plot(
        merged=merged,
        nuts2_tertiles=(
            nuts2_tertiles
        ),
        national_overall_curve=(
            national_overall_curve
        ),
    )

    print(
        "4. 绘制敏感性图2：全国Kreis三分组……"
    )
    (
        county_curves,
        county_timing,
    ) = make_all_kreis_national_plot(
        merged=merged,
        info=info,
        national_overall_curve=(
            national_overall_curve
        ),
    )

    national_timings = pd.DataFrame(
        [
            {
                "FIGURE_TYPE": (
                    "正文主图_NUTS2等权"
                ),
                **equal_timing,
            },
            {
                "FIGURE_TYPE": (
                    "敏感性_NUTS2人口合并"
                ),
                **pooled_timing,
            },
            {
                "FIGURE_TYPE": (
                    "敏感性_全国Kreis"
                ),
                **county_timing,
            },
        ]
    )

    print(
        "5. 保存绘图数据和运行报告……"
    )
    save_plot_data(
        info=info,
        nuts2_tertiles=(
            nuts2_tertiles
        ),
        equal_weight_curves=(
            equal_weight_curves
        ),
        nuts2_weekly=nuts2_weekly,
        pooled_curves=(
            pooled_curves
        ),
        county_curves=(
            county_curves
        ),
        national_timings=(
            national_timings
        ),
    )

    write_report(
        info=info,
        merged=merged,
        nuts2_tertiles=(
            nuts2_tertiles
        ),
    )

    print(
        "\n" + "=" * 76
    )
    print("运行完成")
    print("=" * 76)
    print(f"结果保存在：{OUTPUT_DIR}")
    print()
    print("图件：")
    print("- 01_全国正文主图：1张")
    print("- 02_全国敏感性图：2张")
    print("- 不输出38张NUTS2内部县图")
    print("合计：3张PNG")
    if SAVE_PDF:
        print("同时输出3张PDF")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(error)
        raise
