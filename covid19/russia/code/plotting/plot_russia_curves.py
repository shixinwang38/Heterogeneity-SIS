# -*- coding: utf-8 -*-
"""
俄罗斯联邦主体 RSVI 异质性五分组日病例率曲线（蓝色系，2020—2023）
——美国病例图样式：灰色研究波期 + 播种代理日 + 暴发日 + 峰值日
================================================================

【输入文件】
程序自动寻找同时包含下列两张表的“可用数据”目录：
1. 01_Russia_COVID19_daily.csv
2. 03_Russia_federal_subject_RSVI2018_population2019.csv

【本程序只输出一类图】
俄罗斯联邦主体按 RSVI_POP_WEIGHTED_SD_2018 从低到高分成 Q1—Q5，
绘制五条人口加权日病例率曲线。

【与美国病例图统一的图形处理】
1. 研究波期使用灰色阴影；
2. 只显示 Q1—Q5 五条曲线，不显示总体灰线；
3. 总体人口加权曲线只在内部用于识别播种代理日和暴发日；
4. 峰值日取峰值搜索窗口内 Q1—Q5 五条可见曲线的最高点；
5. 播种代理日=绿色圆点，暴发日=黄色三角形，峰值日=红色星号；
6. X轴固定显示2020、2021、2022、2023，每年7月设置一个无标签小刻度；
7. Y轴显示3个主刻度，相邻主刻度之间设置1个无标签小刻度；
8. X轴左右各增加3%空白；
9. Y轴下方增加3%空白，最高主刻度上方增加12%空白；
10. 所有刻度朝内，不显示背景网格。

【默认研究波期】
灰色阴影：2022-01-01 至 2022-05-31
峰值搜索：2022-01-01 至 2022-05-31

日期均可在“2. 可修改参数”中直接修改。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np
import pandas as pd


# ============================================================
# 1. 路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent


def find_data_dir() -> Path:
    """自动寻找同时包含两张俄罗斯数据表的目录。"""
    candidates = [
        SCRIPT_DIR.parent / "可用数据",
        SCRIPT_DIR / "可用数据",
        SCRIPT_DIR,
        SCRIPT_DIR.parent,
    ]

    # 从当前目录向上再补充搜索若干常见位置。
    current = SCRIPT_DIR
    for _ in range(5):
        candidates.extend(
            [
                current / "可用数据",
                current / "日数据" / "可用数据",
                current / "数据处理" / "可用数据",
            ]
        )
        if current.parent == current:
            break
        current = current.parent

    checked: List[str] = []
    seen: set[str] = set()

    for folder in candidates:
        try:
            resolved = folder.resolve()
        except OSError:
            continue

        if str(resolved) in seen:
            continue
        seen.add(str(resolved))
        checked.append(str(resolved))

        if not resolved.is_dir():
            continue

        covid_files = list(
            resolved.glob("01_Russia_COVID19_daily*.csv")
        )
        rsvi_files = list(
            resolved.glob(
                "03_Russia_federal_subject_RSVI2018_population2019*.csv"
            )
        )

        if covid_files and rsvi_files:
            return resolved

    raise FileNotFoundError(
        "无法自动找到两张俄罗斯数据表。\n"
        "需要包含：\n"
        "01_Russia_COVID19_daily.csv\n"
        "03_Russia_federal_subject_RSVI2018_population2019.csv\n"
        "已检查目录：\n"
        + "\n".join(checked)
    )


def find_one_file(folder: Path, pattern: str) -> Path:
    files = sorted(folder.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"目录中没有找到匹配文件：{folder / pattern}"
        )

    exact = [
        path
        for path in files
        if "(" not in path.stem
        and ")" not in path.stem
    ]
    return exact[0] if exact else files[0]


DATA_DIR = _COUNTRY_DIR / "data/preprocessed"
COVID_FILE = find_one_file(
    DATA_DIR,
    "01_Russia_COVID19_daily*.csv",
)
RSVI_FILE = find_one_file(
    DATA_DIR,
    "03_Russia_federal_subject_RSVI2018_population2019*.csv",
)

OUTPUT_DIR = (
    SCRIPT_DIR
    / "俄罗斯_RSVI异质性五分组日病例率曲线_蓝色系_2020至2023"
)

FIGURE_PNG = (
    OUTPUT_DIR
    / "01_俄罗斯联邦主体_RSVI异质性五分组日病例率曲线.png"
)
FIGURE_PDF = (
    OUTPUT_DIR
    / "01_俄罗斯联邦主体_RSVI异质性五分组日病例率曲线.pdf"
)


# ============================================================
# 2. 可修改参数
# ============================================================

# "all_matched"：使用两张表成功匹配的全部主体。
# "main_analysis"：只使用 MAIN_ANALYSIS_ELIGIBLE=1 的主体。
SAMPLE_MODE = "all_matched"

HETEROGENEITY_COLUMN = "RSVI_POP_WEIGHTED_SD_2018"
POPULATION_COLUMN = "POPULATION_2019"

# 图中固定显示2020—2023四个年份。
START_DATE: Optional[str] = "2020-01-01"
END_DATE: Optional[str] = "2023-12-31"

# X轴固定显示的四个年份。
X_AXIS_MAJOR_YEARS = [2020, 2021, 2022, 2023]

# X轴以2020-01-01至2023-01-01为基础范围。
# 随后在左右两端各增加3%空白。
# 因此2023刻度后只保留少量空白，不再延伸到2023年末。
X_AXIS_DISPLAY_START = "2020-01-01"
X_AXIS_DISPLAY_END = "2023-01-01"

# 7日移动平均，与原俄罗斯日病例率程序一致。
MOVING_AVERAGE_DAYS = 7
ROLLING_CENTERED = True
MIN_PERIODS_IN_ROLLING = 4

# 当某组当日有效人口覆盖率低于该值时，该组当日病例率设为缺失。
MIN_POPULATION_COVERAGE = 0.90

# ------------------------------------------------------------
# 研究波期与节点搜索窗口
# ------------------------------------------------------------
SHOW_RESEARCH_PERIOD = True
RESEARCH_PERIOD_START = "2022-01-01"
RESEARCH_PERIOD_END = "2022-05-31"

# 峰值日只在该窗口内从Q1—Q5五条可见曲线中寻找最高点。
MARKER_PEAK_SEARCH_START = "2022-01-01"
MARKER_PEAK_SEARCH_END = "2022-05-31"

# 播种代理日识别参数（日数据版）。
SEED_MIN_INCREASE_DAILY = 0.5
SEED_FRACTION_OF_AMPLITUDE = 0.03
SEED_CONSECUTIVE_DAYS = 5

# 暴发日识别参数（日数据版）。
OUTBREAK_MIN_RATE_DAILY = 5.0
OUTBREAK_FRACTION_OF_PEAK = 0.10
OUTBREAK_CONSECUTIVE_DAYS = 5

# ------------------------------------------------------------
# 坐标轴，与美国病例图统一
# ------------------------------------------------------------
AXIS_END_MARGIN_FRACTION = 0.03
Y_AXIS_TOP_PADDING_FRACTION = 0.12

# Y轴有标签主刻度数量。
Y_MAJOR_TICK_COUNT = 3

# Q1—Q5五条病例率曲线的线宽。
GROUP_CURVE_LINEWIDTH = 2.8

SAVE_PDF = True
DPI = 300
FIGSIZE = (12.0, 7.2)

Q_LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]

# 与美国病例图一致：同一蓝色系，Q1浅、Q5深。
# Q1颜色没有使用过浅的接近白色，保证打印和投影时仍可辨认。
Q_COLORS = {
    "Q1": "#C6DBEF",
    "Q2": "#9ECAE1",
    "Q3": "#6BAED6",
    "Q4": "#3182BD",
    "Q5": "#08519C",
}

SEED_COLOR = "#2CA25F"
OUTBREAK_COLOR = "#F2B701"
PEAK_COLOR = "#D73027"


# ============================================================
# 3. 基础工具
# ============================================================

def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def read_csv_safely(
    path: Path,
    dtype: Optional[dict] = None,
) -> pd.DataFrame:
    errors: List[str] = []

    for encoding in (
        "utf-8-sig",
        "utf-8",
        "gbk",
        "latin1",
    ):
        try:
            return pd.read_csv(
                path,
                dtype=dtype,
                encoding=encoding,
                low_memory=False,
            )
        except UnicodeDecodeError as exc:
            errors.append(
                f"{encoding}: {exc}"
            )

    raise RuntimeError(
        f"无法读取CSV：{path}\n"
        + "\n".join(errors)
    )


def clean_region_name(
    series: pd.Series,
) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"\s+",
            " ",
            regex=True,
        )
    )


def smooth_series(
    series: pd.Series,
) -> pd.Series:
    return (
        series.astype(float)
        .rolling(
            window=MOVING_AVERAGE_DAYS,
            center=ROLLING_CENTERED,
            min_periods=MIN_PERIODS_IN_ROLLING,
        )
        .mean()
    )


def assign_balanced_quintiles(
    data: pd.DataFrame,
    value_column: str,
    group_column: str,
) -> pd.DataFrame:
    """按指标从低到高尽量等数量分成Q1—Q5。"""
    result = data.sort_values(
        [value_column, "REGION"],
        kind="mergesort",
    ).copy()

    n = len(result)

    if n == 0:
        result[group_column] = pd.Series(
            dtype="string"
        )
        return result

    if n >= 5:
        group_numbers = (
            np.floor(
                np.arange(n) * 5 / n
            ).astype(int)
            + 1
        )
    else:
        group_numbers = np.rint(
            np.linspace(1, 5, n)
        ).astype(int)

    group_numbers = np.clip(
        group_numbers,
        1,
        5,
    )
    result[group_column] = [
        f"Q{number}"
        for number in group_numbers
    ]
    return result


def _nice_tick_step(
    raw_step: float,
) -> float:
    """采用与美国病例图一致的整洁Y轴步长。"""
    if (
        not np.isfinite(raw_step)
        or raw_step <= 0
    ):
        return 1.0

    exponent = math.floor(
        math.log10(raw_step)
    )
    fraction = (
        raw_step
        / (10.0 ** exponent)
    )

    for nice_fraction in (
        1.0,
        2.0,
        2.5,
        4.0,
        5.0,
        10.0,
    ):
        if fraction <= nice_fraction:
            return (
                nice_fraction
                * (10.0 ** exponent)
            )

    return 10.0 ** (exponent + 1)


def style_daily_curve_axis(
    axis: plt.Axes,
) -> None:
    """
    与美国病例图统一的坐标轴处理。

    X轴：
    - 固定显示2020、2021、2022、2023四个主刻度；
    - 每年7月设置一个无标签小刻度；
    - 2020年初和2023年末之外各增加3%空白。

    Y轴：
    - 恰好3个有标签主刻度；
    - 相邻主刻度之间1个无标签小刻度；
    - 0刻度下方增加3%空白；
    - 最高主刻度上方增加12%空白。
    """
    major_dates = [
        pd.Timestamp(
            year=year,
            month=1,
            day=1,
        )
        for year in X_AXIS_MAJOR_YEARS
    ]
    minor_dates = [
        pd.Timestamp(
            year=year,
            month=7,
            day=1,
        )
        for year in X_AXIS_MAJOR_YEARS
    ]

    axis.set_xticks(
        major_dates,
        minor=False,
    )
    axis.set_xticklabels(
        [
            str(year)
            for year in X_AXIS_MAJOR_YEARS
        ]
    )
    axis.set_xticks(
        minor_dates,
        minor=True,
    )
    axis.xaxis.set_minor_formatter(
        NullFormatter()
    )

    x_start = pd.Timestamp(
        X_AXIS_DISPLAY_START
    )
    x_end = pd.Timestamp(
        X_AXIS_DISPLAY_END
    )
    x_span_days = max(
        (x_end - x_start).days,
        1,
    )
    x_pad = pd.Timedelta(
        days=(
            x_span_days
            * AXIS_END_MARGIN_FRACTION
        )
    )

    axis.set_xlim(
        x_start - x_pad,
        x_end + x_pad,
    )

    current_ymin, current_ymax = (
        axis.get_ylim()
    )

    if (
        not np.isfinite(current_ymax)
        or current_ymax <= 0
    ):
        current_ymax = 1.0

    if not np.isfinite(current_ymin):
        current_ymin = 0.0

    data_ymin = min(
        0.0,
        float(current_ymin),
    )
    data_ymax = float(current_ymax)
    data_span = max(
        data_ymax - data_ymin,
        1.0,
    )

    bottom_pad = (
        data_span
        * AXIS_END_MARGIN_FRACTION
    )
    target_ymax = (
        data_ymax
        * (
            1.0
            + Y_AXIS_TOP_PADDING_FRACTION
        )
    )

    major_step = _nice_tick_step(
        target_ymax
        / max(Y_MAJOR_TICK_COUNT - 1, 1)
    )
    major_ticks = (
        np.arange(
            Y_MAJOR_TICK_COUNT,
            dtype=float,
        )
        * major_step
    )

    while (
        major_ticks[-1]
        < target_ymax
    ):
        major_step = _nice_tick_step(
            major_step * 1.01
        )
        major_ticks = (
            np.arange(
                Y_MAJOR_TICK_COUNT,
                dtype=float,
            )
            * major_step
        )

    y_bottom = float(
        -bottom_pad
    )
    y_top = float(
        major_ticks[-1]
        + major_step
        * Y_AXIS_TOP_PADDING_FRACTION
    )

    axis.set_ylim(
        y_bottom,
        y_top,
    )
    axis.set_yticks(
        major_ticks
    )

    minor_ticks = (
        major_ticks[:-1]
        + np.diff(major_ticks) / 2.0
    )
    axis.yaxis.set_minor_locator(
        FixedLocator(minor_ticks)
    )
    axis.yaxis.set_minor_formatter(
        NullFormatter()
    )

    axis.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=6,
        width=0.9,
        top=False,
        right=False,
    )
    axis.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.75,
        top=False,
        right=False,
    )
    axis.grid(False)


def add_research_period_shading(
    axis: plt.Axes,
) -> None:
    """增加统一研究波期灰色阴影。"""
    if not SHOW_RESEARCH_PERIOD:
        return

    axis.axvspan(
        pd.Timestamp(
            RESEARCH_PERIOD_START
        ),
        pd.Timestamp(
            RESEARCH_PERIOD_END
        ),
        color="gray",
        alpha=0.10,
        zorder=0,
        label="研究波期",
    )


# ============================================================
# 4. 读取并合并数据
# ============================================================

def load_rsvi_info() -> pd.DataFrame:
    rsvi = read_csv_safely(
        RSVI_FILE,
        dtype={"REGION": "string"},
    )

    required = [
        "REGION",
        POPULATION_COLUMN,
        HETEROGENEITY_COLUMN,
        "MAIN_ANALYSIS_ELIGIBLE",
    ]
    missing = [
        column
        for column in required
        if column not in rsvi.columns
    ]

    if missing:
        raise KeyError(
            f"{RSVI_FILE.name}缺少字段："
            f"{missing}\n"
            f"当前字段：{list(rsvi.columns)}"
        )

    rsvi["REGION"] = clean_region_name(
        rsvi["REGION"]
    )

    for column in (
        POPULATION_COLUMN,
        HETEROGENEITY_COLUMN,
        "MAIN_ANALYSIS_ELIGIBLE",
    ):
        rsvi[column] = pd.to_numeric(
            rsvi[column],
            errors="coerce",
        )

    if rsvi["REGION"].duplicated().any():
        duplicated = sorted(
            rsvi.loc[
                rsvi["REGION"].duplicated(
                    keep=False
                ),
                "REGION",
            ]
            .dropna()
            .unique()
        )
        raise RuntimeError(
            "RSVI表中存在重复REGION：\n"
            + "\n".join(
                map(str, duplicated)
            )
        )

    rsvi = rsvi.loc[
        rsvi["REGION"].notna()
        & rsvi[
            POPULATION_COLUMN
        ].gt(0)
        & rsvi[
            HETEROGENEITY_COLUMN
        ].notna()
    ].copy()

    if SAMPLE_MODE == "all_matched":
        rsvi["IN_SELECTED_SAMPLE"] = 1

    elif SAMPLE_MODE == "main_analysis":
        rsvi["IN_SELECTED_SAMPLE"] = (
            rsvi[
                "MAIN_ANALYSIS_ELIGIBLE"
            ]
            .eq(1)
            .astype(int)
        )

    else:
        raise ValueError(
            "SAMPLE_MODE只能是"
            "'all_matched'或'main_analysis'。"
        )

    selected = rsvi.loc[
        rsvi[
            "IN_SELECTED_SAMPLE"
        ].eq(1)
    ].copy()

    return assign_balanced_quintiles(
        data=selected,
        value_column=HETEROGENEITY_COLUMN,
        group_column=(
            "RSVI_HETEROGENEITY_GROUP5"
        ),
    )


def load_covid_daily() -> pd.DataFrame:
    covid = read_csv_safely(
        COVID_FILE,
        dtype={"REGION": "string"},
    )

    required = [
        "DATE",
        "REGION",
        "NEW_CASES",
    ]
    missing = [
        column
        for column in required
        if column not in covid.columns
    ]

    if missing:
        raise KeyError(
            f"{COVID_FILE.name}缺少字段："
            f"{missing}\n"
            f"当前字段：{list(covid.columns)}"
        )

    covid["DATE"] = pd.to_datetime(
        covid["DATE"],
        errors="coerce",
    )
    covid["REGION"] = clean_region_name(
        covid["REGION"]
    )
    covid["NEW_CASES"] = pd.to_numeric(
        covid["NEW_CASES"],
        errors="coerce",
    )

    if "HAS_CASE_REPORT" in covid.columns:
        covid["HAS_CASE_REPORT"] = (
            pd.to_numeric(
                covid[
                    "HAS_CASE_REPORT"
                ],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )
        covid.loc[
            covid[
                "HAS_CASE_REPORT"
            ].eq(0),
            "NEW_CASES",
        ] = np.nan
    else:
        covid["HAS_CASE_REPORT"] = (
            covid["NEW_CASES"]
            .notna()
            .astype(int)
        )

    covid = covid.loc[
        covid["DATE"].notna()
        & covid["REGION"].notna()
    ].copy()

    covid = (
        covid.groupby(
            ["REGION", "DATE"],
            as_index=False,
        )
        .agg(
            NEW_CASES=(
                "NEW_CASES",
                "max",
            ),
            HAS_CASE_REPORT=(
                "HAS_CASE_REPORT",
                "max",
            ),
        )
        .sort_values(
            ["REGION", "DATE"]
        )
        .reset_index(drop=True)
    )

    negative_count = int(
        covid["NEW_CASES"].lt(0).sum()
    )

    if negative_count:
        print(
            f"警告：发现{negative_count}条"
            "负日新增病例，已设为缺失。"
        )
        covid.loc[
            covid["NEW_CASES"] < 0,
            "NEW_CASES",
        ] = np.nan

    if START_DATE is not None:
        covid = covid.loc[
            covid["DATE"]
            >= pd.Timestamp(START_DATE)
        ].copy()

    if END_DATE is not None:
        covid = covid.loc[
            covid["DATE"]
            <= pd.Timestamp(END_DATE)
        ].copy()

    return covid


# ============================================================
# 5. 计算异质性五分组曲线与隐藏总体曲线
# ============================================================

def build_group_curves(
    covid: pd.DataFrame,
    rsvi: pd.DataFrame,
) -> pd.DataFrame:
    group_column = (
        "RSVI_HETEROGENEITY_GROUP5"
    )

    merged = covid.merge(
        rsvi[
            [
                "REGION",
                POPULATION_COLUMN,
                HETEROGENEITY_COLUMN,
                group_column,
            ]
        ],
        on="REGION",
        how="inner",
        validate="many_to_one",
    )

    if merged.empty:
        raise RuntimeError(
            "COVID表与RSVI表按REGION合并后为空。"
        )

    merged[
        "VALID_POPULATION"
    ] = np.where(
        merged["NEW_CASES"].notna(),
        merged[POPULATION_COLUMN],
        0.0,
    )
    merged[
        "NEW_CASES_FOR_SUM"
    ] = merged["NEW_CASES"].fillna(0.0)

    group_static = (
        rsvi.groupby(
            group_column,
            as_index=False,
        )
        .agg(
            GROUP_TOTAL_POPULATION=(
                POPULATION_COLUMN,
                "sum",
            ),
            GROUP_TOTAL_REGIONS=(
                "REGION",
                "nunique",
            ),
        )
    )

    curves = (
        merged.groupby(
            [group_column, "DATE"],
            as_index=False,
            observed=True,
        )
        .agg(
            DAILY_CASES_SUM=(
                "NEW_CASES_FOR_SUM",
                "sum",
            ),
            VALID_POPULATION=(
                "VALID_POPULATION",
                "sum",
            ),
        )
    )

    curves = curves.merge(
        group_static,
        on=group_column,
        how="left",
        validate="many_to_one",
    )

    curves[
        "POPULATION_COVERAGE"
    ] = (
        curves["VALID_POPULATION"]
        / curves[
            "GROUP_TOTAL_POPULATION"
        ]
    )
    curves[
        "DAILY_RATE_PER_100K"
    ] = (
        curves["DAILY_CASES_SUM"]
        / curves["VALID_POPULATION"]
        * 100000.0
    )

    curves.loc[
        curves[
            "POPULATION_COVERAGE"
        ]
        < MIN_POPULATION_COVERAGE,
        "DAILY_RATE_PER_100K",
    ] = np.nan

    curves = curves.sort_values(
        [group_column, "DATE"]
    ).reset_index(drop=True)

    curves["DAILY_RATE_MA7"] = (
        curves.groupby(
            group_column,
            sort=False,
        )["DAILY_RATE_PER_100K"]
        .transform(smooth_series)
    )

    return curves


def build_overall_curve(
    covid: pd.DataFrame,
    rsvi: pd.DataFrame,
) -> pd.DataFrame:
    """
    构建隐藏的总体人口加权曲线。

    该曲线只用于识别播种代理日和暴发日，
    不在最终图中绘制。
    """
    merged = covid.merge(
        rsvi[
            [
                "REGION",
                POPULATION_COLUMN,
            ]
        ],
        on="REGION",
        how="inner",
        validate="many_to_one",
    )

    total_population = float(
        rsvi[
            POPULATION_COLUMN
        ].sum()
    )

    merged[
        "VALID_POPULATION"
    ] = np.where(
        merged["NEW_CASES"].notna(),
        merged[POPULATION_COLUMN],
        0.0,
    )
    merged[
        "NEW_CASES_FOR_SUM"
    ] = merged["NEW_CASES"].fillna(0.0)

    overall = (
        merged.groupby(
            "DATE",
            as_index=False,
        )
        .agg(
            OVERALL_CASES=(
                "NEW_CASES_FOR_SUM",
                "sum",
            ),
            VALID_POPULATION=(
                "VALID_POPULATION",
                "sum",
            ),
        )
        .sort_values("DATE")
        .reset_index(drop=True)
    )

    overall[
        "POPULATION_COVERAGE"
    ] = (
        overall["VALID_POPULATION"]
        / total_population
    )
    overall[
        "OVERALL_RATE_PER_100K"
    ] = (
        overall["OVERALL_CASES"]
        / overall["VALID_POPULATION"]
        * 100000.0
    )

    overall.loc[
        overall[
            "POPULATION_COVERAGE"
        ]
        < MIN_POPULATION_COVERAGE,
        "OVERALL_RATE_PER_100K",
    ] = np.nan

    overall[
        "OVERALL_RATE_MA7"
    ] = smooth_series(
        overall[
            "OVERALL_RATE_PER_100K"
        ]
    )
    return overall


# ============================================================
# 6. 节点识别
# ============================================================

def identify_reference_timing(
    overall_curve: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    从隐藏总体7日移动平均曲线识别播种代理日和暴发日。
    """
    if overall_curve.empty:
        return None

    data = (
        overall_curve[
            [
                "DATE",
                "OVERALL_RATE_MA7",
            ]
        ]
        .drop_duplicates("DATE")
        .sort_values("DATE")
        .reset_index(drop=True)
        .copy()
    )

    data[
        "OVERALL_RATE_MA7"
    ] = pd.to_numeric(
        data["OVERALL_RATE_MA7"],
        errors="coerce",
    )

    dates = pd.to_datetime(
        data["DATE"]
    )
    rates = data[
        "OVERALL_RATE_MA7"
    ].to_numpy(dtype=float)

    peak_mask = (
        dates.between(
            pd.Timestamp(
                MARKER_PEAK_SEARCH_START
            ),
            pd.Timestamp(
                MARKER_PEAK_SEARCH_END
            ),
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )
    peak_candidates = np.flatnonzero(
        peak_mask
    )

    if len(peak_candidates) < 7:
        return None

    reference_peak_index = int(
        peak_candidates[
            np.nanargmax(
                rates[
                    peak_candidates
                ]
            )
        ]
    )
    reference_peak_rate = float(
        rates[
            reference_peak_index
        ]
    )

    if (
        not np.isfinite(
            reference_peak_rate
        )
        or reference_peak_rate <= 0
    ):
        return None

    timing_start_candidates = (
        np.flatnonzero(
            dates.ge(
                pd.Timestamp(
                    RESEARCH_PERIOD_START
                )
            ).to_numpy()
            & (
                np.arange(
                    len(dates)
                )
                <= reference_peak_index
            )
            & np.isfinite(rates)
        )
    )

    if len(
        timing_start_candidates
    ) == 0:
        return None

    period_start_index = int(
        timing_start_candidates[0]
    )

    latest_trough_index = max(
        period_start_index,
        reference_peak_index
        - OUTBREAK_CONSECUTIVE_DAYS,
    )

    trough_candidates = np.arange(
        period_start_index,
        latest_trough_index + 1,
        dtype=int,
    )
    trough_candidates = (
        trough_candidates[
            np.isfinite(
                rates[
                    trough_candidates
                ]
            )
        ]
    )

    if len(trough_candidates) == 0:
        return None

    trough_min = float(
        np.nanmin(
            rates[
                trough_candidates
            ]
        )
    )
    near_minimum = (
        trough_candidates[
            np.isclose(
                rates[
                    trough_candidates
                ],
                trough_min,
                rtol=1e-10,
                atol=1e-10,
            )
        ]
    )

    trough_index = int(
        near_minimum[-1]
    )
    trough_rate = float(
        rates[trough_index]
    )

    amplitude = max(
        0.0,
        reference_peak_rate
        - trough_rate,
    )

    seed_threshold = (
        trough_rate
        + max(
            SEED_MIN_INCREASE_DAILY,
            SEED_FRACTION_OF_AMPLITUDE
            * amplitude,
        )
    )

    seed_index: Optional[int] = None
    k_seed = (
        SEED_CONSECUTIVE_DAYS
    )

    for start_index in range(
        trough_index,
        max(
            trough_index,
            reference_peak_index
            - k_seed
            + 2,
        ),
    ):
        segment = rates[
            start_index:
            start_index + k_seed
        ]

        if (
            len(segment) == k_seed
            and np.all(
                np.isfinite(segment)
            )
            and np.all(
                segment >= seed_threshold
            )
        ):
            slope = float(
                np.polyfit(
                    np.arange(
                        k_seed,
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
                    reference_peak_index + 1
                ]
            )
            & (
                rates[
                    trough_index:
                    reference_peak_index + 1
                ]
                >= seed_threshold
            )
        )

        if len(candidates):
            seed_index = int(
                candidates[0]
                + trough_index
            )
        else:
            seed_index = trough_index

    outbreak_threshold = max(
        OUTBREAK_MIN_RATE_DAILY,
        OUTBREAK_FRACTION_OF_PEAK
        * reference_peak_rate,
    )

    outbreak_index: Optional[int] = None
    k_outbreak = (
        OUTBREAK_CONSECUTIVE_DAYS
    )

    for start_index in range(
        seed_index,
        max(
            seed_index,
            reference_peak_index
            - k_outbreak
            + 2,
        ),
    ):
        segment = rates[
            start_index:
            start_index + k_outbreak
        ]

        if (
            len(segment) == k_outbreak
            and np.all(
                np.isfinite(segment)
            )
            and np.all(
                segment
                >= outbreak_threshold
            )
        ):
            outbreak_index = start_index
            break

    if outbreak_index is None:
        candidates = np.flatnonzero(
            np.isfinite(
                rates[
                    seed_index:
                    reference_peak_index + 1
                ]
            )
            & (
                rates[
                    seed_index:
                    reference_peak_index + 1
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
        <= reference_peak_index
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
            dates.iloc[
                reference_peak_index
            ]
        ),
        "SEED_THRESHOLD": float(
            seed_threshold
        ),
        "OUTBREAK_THRESHOLD": float(
            outbreak_threshold
        ),
    }


def visible_rate_at_date(
    group_curves: pd.DataFrame,
    target_date: pd.Timestamp,
) -> float:
    """
    返回指定日期Q1—Q5五条可见曲线的最高值，
    让播种和暴发标记落在可见曲线上。
    """
    subset = group_curves.loc[
        pd.to_datetime(
            group_curves["DATE"]
        ).eq(
            pd.Timestamp(target_date)
        )
    ]

    values = pd.to_numeric(
        subset["DAILY_RATE_MA7"],
        errors="coerce",
    ).dropna()

    if values.empty:
        return np.nan

    return float(
        values.max()
    )


def highest_visible_group_peak(
    group_curves: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    在峰值搜索窗口内直接寻找Q1—Q5五条可见曲线的最高点。
    """
    group_column = (
        "RSVI_HETEROGENEITY_GROUP5"
    )

    data = group_curves.copy()
    data["DATE"] = pd.to_datetime(
        data["DATE"]
    )
    data["DAILY_RATE_MA7"] = (
        pd.to_numeric(
            data["DAILY_RATE_MA7"],
            errors="coerce",
        )
    )

    data = data.loc[
        data["DATE"].between(
            pd.Timestamp(
                MARKER_PEAK_SEARCH_START
            ),
            pd.Timestamp(
                MARKER_PEAK_SEARCH_END
            ),
            inclusive="both",
        )
        & data[
            "DAILY_RATE_MA7"
        ].notna()
    ].copy()

    if data.empty:
        return None

    peak_row = data.loc[
        data[
            "DAILY_RATE_MA7"
        ].idxmax()
    ]

    return {
        "PEAK_DATE": pd.Timestamp(
            peak_row["DATE"]
        ),
        "PEAK_RATE": float(
            peak_row[
                "DAILY_RATE_MA7"
            ]
        ),
        "PEAK_GROUP": str(
            peak_row[group_column]
        ),
    }


def add_timing_markers(
    axis: plt.Axes,
    group_curves: pd.DataFrame,
    overall_curve: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    只添加三类节点，不绘制总体参考曲线。
    """
    timing = identify_reference_timing(
        overall_curve
    )
    visible_peak = (
        highest_visible_group_peak(
            group_curves
        )
    )

    if (
        timing is None
        or visible_peak is None
    ):
        return None

    seed_rate = visible_rate_at_date(
        group_curves,
        timing["SEED_DATE"],
    )
    outbreak_rate = visible_rate_at_date(
        group_curves,
        timing["OUTBREAK_DATE"],
    )

    if np.isfinite(seed_rate):
        axis.scatter(
            timing["SEED_DATE"],
            seed_rate,
            s=74,
            marker="o",
            color=SEED_COLOR,
            edgecolor="black",
            linewidth=0.7,
            label="播种代理日",
            zorder=7,
        )

    if np.isfinite(outbreak_rate):
        axis.scatter(
            timing["OUTBREAK_DATE"],
            outbreak_rate,
            s=86,
            marker="^",
            color=OUTBREAK_COLOR,
            edgecolor="black",
            linewidth=0.7,
            label="暴发日",
            zorder=7,
        )

    axis.scatter(
        visible_peak["PEAK_DATE"],
        visible_peak["PEAK_RATE"],
        s=126,
        marker="*",
        color=PEAK_COLOR,
        edgecolor="black",
        linewidth=0.7,
        label=(
            "峰值日"
            f"（{visible_peak['PEAK_GROUP']}）"
        ),
        zorder=8,
    )

    result = dict(timing)
    result.update(
        visible_peak
    )
    result[
        "SEED_PLOT_RATE"
    ] = seed_rate
    result[
        "OUTBREAK_PLOT_RATE"
    ] = outbreak_rate
    return result


# ============================================================
# 7. 绘图
# ============================================================

def plot_heterogeneity_curve(
    grouped_table: pd.DataFrame,
    curves: pd.DataFrame,
    overall_curve: pd.DataFrame,
) -> None:
    group_column = (
        "RSVI_HETEROGENEITY_GROUP5"
    )

    figure, axis = plt.subplots(
        figsize=FIGSIZE
    )

    add_research_period_shading(
        axis
    )

    group_counts = (
        grouped_table.groupby(
            group_column
        )["REGION"]
        .nunique()
        .to_dict()
    )

    for label in Q_LABELS:
        data = curves.loc[
            curves[
                group_column
            ].eq(label)
        ].sort_values("DATE")

        if data.empty:
            continue

        axis.plot(
            data["DATE"],
            data["DAILY_RATE_MA7"],
            color=Q_COLORS[label],
            linewidth=GROUP_CURVE_LINEWIDTH,
            label=(
                f"{label} "
                f"(n={group_counts.get(label, 0)})"
            ),
            zorder=3,
        )

    timing = add_timing_markers(
        axis=axis,
        group_curves=curves,
        overall_curve=overall_curve,
    )

    axis.set_title(
        "俄罗斯联邦主体RSVI异质性五分组日病例率曲线\n"
        "Q1异质性最低，Q5异质性最高；"
        f"人口加权，{MOVING_AVERAGE_DAYS}日移动平均"
    )
    axis.set_xlabel("年份")
    axis.set_ylabel(
        "日病例率（例/10万人/日）"
    )

    style_daily_curve_axis(
        axis
    )

    axis.legend(
        loc="upper left",
        ncol=4,
        frameon=True,
        fontsize=9,
    )

    figure.tight_layout()

    figure.savefig(
        FIGURE_PNG,
        dpi=DPI,
        bbox_inches="tight",
    )

    if SAVE_PDF:
        figure.savefig(
            FIGURE_PDF,
            bbox_inches="tight",
        )

    plt.close(figure)

    if timing is None:
        print(
            "警告：未能完整识别播种、暴发和峰值三个节点。"
        )
    else:
        print(
            "节点识别结果："
        )
        print(
            "  播种代理日：",
            timing["SEED_DATE"].date(),
        )
        print(
            "  暴发日：",
            timing[
                "OUTBREAK_DATE"
            ].date(),
        )
        print(
            "  峰值日：",
            timing["PEAK_DATE"].date(),
            "；峰值组：",
            timing["PEAK_GROUP"],
        )


# ============================================================
# 8. 主程序
# ============================================================

def main() -> None:
    configure_matplotlib()
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 80)
    print(
        "俄罗斯联邦主体RSVI异质性五分组日病例率曲线"
    )
    print("=" * 80)
    print(
        f"COVID文件：{COVID_FILE}"
    )
    print(
        f"RSVI文件：{RSVI_FILE}"
    )
    print(
        f"样本模式：{SAMPLE_MODE}"
    )
    print(
        "研究波期："
        f"{RESEARCH_PERIOD_START}"
        " 至 "
        f"{RESEARCH_PERIOD_END}"
    )

    print(
        "\n1. 读取RSVI与人口数据……"
    )
    rsvi = load_rsvi_info()
    print(
        f"实际纳入主体数："
        f"{rsvi['REGION'].nunique()}"
    )

    print(
        "\n2. 读取日疫情数据……"
    )
    covid = load_covid_daily()
    print(
        f"疫情主体数："
        f"{covid['REGION'].nunique()}；"
        f"日期："
        f"{covid['DATE'].min().date()}"
        " 至 "
        f"{covid['DATE'].max().date()}"
    )

    print(
        "\n3. 计算RSVI异质性五分组曲线……"
    )
    curves = build_group_curves(
        covid=covid,
        rsvi=rsvi,
    )

    print(
        "\n4. 构建隐藏总体参考曲线……"
    )
    overall_curve = build_overall_curve(
        covid=covid,
        rsvi=rsvi,
    )

    print(
        "\n5. 绘制唯一输出图……"
    )
    plot_heterogeneity_curve(
        grouped_table=rsvi,
        curves=curves,
        overall_curve=overall_curve,
    )

    print(
        "\n处理完成。"
    )
    print(
        f"PNG：{FIGURE_PNG}"
    )
    if SAVE_PDF:
        print(
            f"PDF：{FIGURE_PDF}"
        )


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
