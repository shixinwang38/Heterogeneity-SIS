# -*- coding: utf-8 -*-
"""
全国县级 SVI_TOTAL 五分组周病例率曲线
+ Kentucky 州内 SVI_TOTAL 五分组周病例率曲线
================================================================

本版只输出两张图：
1. 全国全部有效县按 SVI_TOTAL 统一分成 Q1—Q5 的周病例率曲线；
2. Kentucky 州内各县按 SVI_TOTAL 分成 Q1—Q5 的周病例率曲线。

主要调整：
- 只绘制 Q1—Q5 五条曲线，不绘制全国总体或全州总体灰线；
- 播种周和暴发周仍由内部总体参考曲线识别，但总体线不显示；
- 峰值周直接放在指定峰值窗口内 Q1—Q5 五条可见曲线的最高点；
- 使用同一蓝色系，Q1浅、Q5深；
- Y轴显示5个主刻度，主刻度之间保留1个无标签次刻度；
- Y轴最高曲线上方保留约12%的空白，且Y轴下方也增加与X轴两端相同百分比的空白；
- X轴只显示年份，年份之间保留1个无标签小刻度；
- 研究波期显示灰色阴影；
- 不显示背景网格。

输入目录自动寻找：
US-realdata/
└─ 全国数据/
   └─ 合并表/
      ├─ COUNTY_INFO.csv
      └─ COVID_WEEKLY.csv

输出目录：
脚本所在目录/
└─ 11_全国与Kentucky五分组曲线_蓝色系/
   ├─ 03_全国50州统一SVI_TOTAL五分组全时段曲线.png/.pdf
   ├─ 02_Kentucky州内SVI_TOTAL五分组周病例率曲线.png/.pdf
   ├─ 01_全国县级五分组曲线数据.csv
   ├─ 02_Kentucky州内五分组曲线数据.csv
   ├─ 03_全国与Kentucky节点日期.csv
   └─ 参数说明.txt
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

PROJECT_ROOT = _COUNTRY_DIR

MERGED_DIR_CANDIDATES = [_COUNTRY_DIR / "data/plot_inputs"]

MERGED_DIR = next(
    (
        path
        for path in MERGED_DIR_CANDIDATES
        if (path / "COUNTY_INFO.csv").exists()
        and (path / "COVID_WEEKLY.csv").exists()
    ),
    MERGED_DIR_CANDIDATES[0],
)

COUNTY_INFO_FILE = MERGED_DIR / "COUNTY_INFO.csv"
COVID_FILE = MERGED_DIR / "COVID_WEEKLY.csv"

OUTPUT_DIR = SCRIPT_DIR / "17_全国与Kentucky五分组曲线_蓝色系_Y轴0至2000_上下留白"

NATIONAL_DATA_FILE = OUTPUT_DIR / "01_全国县级五分组曲线数据.csv"
KY_DATA_FILE = OUTPUT_DIR / "02_Kentucky州内五分组曲线数据.csv"
TIMING_FILE = OUTPUT_DIR / "03_全国与Kentucky节点日期.csv"
PARAMETER_FILE = OUTPUT_DIR / "参数说明.txt"

NATIONAL_PNG = OUTPUT_DIR / "03_全国50州统一SVI_TOTAL五分组全时段曲线.png"
NATIONAL_PDF = OUTPUT_DIR / "03_全国50州统一SVI_TOTAL五分组全时段曲线.pdf"

KY_PNG = OUTPUT_DIR / "02_Kentucky州内SVI_TOTAL五分组周病例率曲线.png"
KY_PDF = OUTPUT_DIR / "02_Kentucky州内SVI_TOTAL五分组周病例率曲线.pdf"


# ============================================================
# 2. 参数
# ============================================================

SVI_COLUMN = "SVI_TOTAL"
POPULATION_COLUMN = "POPULATION_2019"

STATE_GROUP_COLUMN = "SVI_GROUP5_STATE_CALC"
US_GROUP_COLUMN = "SVI_GROUP5_US_CALC"

TARGET_STATE = "KY"
TARGET_STATE_NAME = "Kentucky"

MOVING_AVERAGE_WEEKS = 3
ROLLING_CENTERED = True
MAX_INTERPOLATE_GAP = 1

GROUP_RATE_MODE = "population_weighted"
MIN_GROUP_POPULATION_COVERAGE = 0.90
MIN_GROUP_COUNTY_COVERAGE = 0.80

SHOW_RESEARCH_PERIOD = True
RESEARCH_PERIOD_START = "2021-06-15"
RESEARCH_PERIOD_END = "2021-12-31"

# 红色峰值星号只在这个夏秋波窗口内寻找。
MARKER_PEAK_SEARCH_START = "2021-07-01"
MARKER_PEAK_SEARCH_END = "2021-11-15"

# 播种与暴发识别参数，沿用周数据版本。
SEED_MIN_INCREASE_WEEKLY = 1.0
SEED_FRACTION_OF_AMPLITUDE = 0.03
SEED_CONSECUTIVE_WEEKS = 2

OUTBREAK_MIN_RATE_WEEKLY = 10.0
OUTBREAK_FRACTION_OF_PEAK = 0.10
OUTBREAK_CONSECUTIVE_WEEKS = 2

# 旧版自动Y轴顶部留白参数；本版固定Y轴后不再用于坐标范围。
Y_AXIS_TOP_PADDING_FRACTION = 0.12

# X轴左右空白比例，同时把Y轴下方空白也设置为同样比例。
# 这样下方留白与X轴两端留白的“百分比”保持一致。
AXIS_END_MARGIN_FRACTION = 0.03

# 全国图和Kentucky图统一使用固定的有标签Y轴范围。
# 主刻度仍为0—2000；上下各增加与X轴相同的3%空白。
# 有标签的核心Y轴范围仍固定为0—2000。
Y_AXIS_MIN = 0.0
Y_AXIS_MAX = 2000.0

# Y轴上下留白比例，与X轴左右留白比例一致。
# 当前AXIS_END_MARGIN_FRACTION=0.03，因此上下各留60单位：
# 实际显示范围为 -60—2060，但有标签刻度仍是0—2000。
Y_AXIS_MARGIN_FRACTION = AXIS_END_MARGIN_FRACTION
Y_AXIS_MARGIN_VALUE = (
    (Y_AXIS_MAX - Y_AXIS_MIN)
    * Y_AXIS_MARGIN_FRACTION
)
Y_AXIS_DISPLAY_MIN = (
    Y_AXIS_MIN - Y_AXIS_MARGIN_VALUE
)
Y_AXIS_DISPLAY_MAX = (
    Y_AXIS_MAX + Y_AXIS_MARGIN_VALUE
)

Y_AXIS_MAJOR_TICKS = np.array(
    [0.0, 1000.0, 2000.0],
    dtype=float,
)
Y_AXIS_MINOR_TICKS = np.array(
    [500.0, 1500.0],
    dtype=float,
)

SAVE_PDF = True
DPI = 600
FIGSIZE = (10.5, 6.5)

Q_LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]

# 采用蓝色系。Q1是最低SVI，用浅蓝；Q5是最高SVI，用深蓝。
# 这样比紫色系更容易与绿色、黄色和红色时间节点区分。
Q_COLORS = {
    "Q1": "#BDD7E7",
    "Q2": "#6BAED6",
    "Q3": "#4292C6",
    "Q4": "#2171B5",
    "Q5": "#084594",
}

SEED_COLOR = "#2CA25F"
OUTBREAK_COLOR = "#F2B701"
PEAK_COLOR = "#D73027"

US_50_STATE_ABBRS = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}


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


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"没有找到输入文件：\n{path}")


def read_csv_safely(
    path: Path,
    dtype: Optional[dict] = None,
) -> pd.DataFrame:
    errors: List[str] = []

    for encoding in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            return pd.read_csv(
                path,
                dtype=dtype,
                encoding=encoding,
                low_memory=False,
            )
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")

    raise RuntimeError(
        f"无法读取文件：{path}\n"
        + "\n".join(errors)
    )


def clean_fips(series: pd.Series) -> pd.Series:
    result = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    invalid = ~result.str.fullmatch(r"\d{5}", na=False)

    if invalid.any():
        examples = result.loc[invalid].head(10).tolist()
        raise ValueError(f"发现无效FIPS，示例：{examples}")

    return result


def find_case_column(df: pd.DataFrame) -> str:
    for column in (
        "WEEKLY_CASES_CLEAN",
        "WEEKLY_CASES",
        "CASES_PER_100K",
    ):
        if column in df.columns:
            return column

    raise KeyError(
        "COVID_WEEKLY.csv 至少需要包含 "
        "WEEKLY_CASES_CLEAN、WEEKLY_CASES 或 CASES_PER_100K。"
    )


def interpolate_short_gaps(series: pd.Series) -> pd.Series:
    return series.interpolate(
        method="linear",
        limit=MAX_INTERPOLATE_GAP,
        limit_area="inside",
    )


def smooth_series(series: pd.Series) -> pd.Series:
    interpolated = interpolate_short_gaps(
        series.astype(float)
    )
    return interpolated.rolling(
        window=MOVING_AVERAGE_WEEKS,
        min_periods=MOVING_AVERAGE_WEEKS,
        center=ROLLING_CENTERED,
    ).mean()


def assign_balanced_quintiles(
    data: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    """按 SVI_TOTAL 从低到高，尽量等数量分为Q1—Q5。"""
    work = data.sort_values(
        [SVI_COLUMN, "FIPS"],
        kind="mergesort",
    ).copy()

    n = len(work)

    if n == 0:
        work[group_column] = pd.Series(dtype="string")
        return work

    if n >= 5:
        group_numbers = (
            np.floor(np.arange(n) * 5 / n).astype(int)
            + 1
        )
    else:
        group_numbers = np.rint(
            np.linspace(1, 5, n)
        ).astype(int)

    group_numbers = np.clip(group_numbers, 1, 5)
    work[group_column] = [
        f"Q{value}"
        for value in group_numbers
    ]
    return work


def _nice_tick_step(raw_step: float) -> float:
    """把原始Y轴步长向上调整为便于阅读的数值。"""
    if not np.isfinite(raw_step) or raw_step <= 0:
        return 1.0

    exponent = math.floor(math.log10(raw_step))
    fraction = raw_step / (10.0 ** exponent)

    for nice_fraction in (
        1.0,
        2.0,
        2.5,
        4.0,
        5.0,
        10.0,
    ):
        if fraction <= nice_fraction:
            return nice_fraction * (10.0 ** exponent)

    return 10.0 ** (exponent + 1)


def style_weekly_curve_axis(axis: plt.Axes) -> None:
    """
    X轴：
    - 主刻度每年一个，只显示年份；
    - 每年7月一个无标签次刻度；
    - 左右两端各保留AXIS_END_MARGIN_FRACTION比例的空白。

    Y轴：
    - 全国图与Kentucky图的有标签Y轴范围统一为0—2000；
    - 0下方和2000上方各额外保留3%空白；
    - 5个有标签主刻度：0、500、1000、1500、2000；
    - 每两个主刻度之间1个无标签次刻度；
    - 不再按各图数据自动改变Y轴范围。
    """
    axis.xaxis.set_major_locator(
        mdates.YearLocator()
    )
    axis.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y")
    )
    axis.xaxis.set_minor_locator(
        mdates.MonthLocator(bymonth=7)
    )
    axis.xaxis.set_minor_formatter(
        NullFormatter()
    )

    # 先让Matplotlib根据已绘制曲线确定X轴数据范围。
    axis.relim()
    axis.autoscale_view()

    # X轴左右继续保留相同比例空白。
    x_min, x_max = axis.get_xlim()
    x_span = x_max - x_min

    if np.isfinite(x_span) and x_span > 0:
        x_pad = (
            x_span
            * AXIS_END_MARGIN_FRACTION
        )
        axis.set_xlim(
            x_min - x_pad,
            x_max + x_pad,
        )

    # 两张图强制使用完全相同的Y轴范围和刻度。
    # 0和2000仍是最低、最高有标签主刻度；
    # 轴框在其下方和上方各额外留出3%的空白。
    axis.set_ylim(
        Y_AXIS_DISPLAY_MIN,
        Y_AXIS_DISPLAY_MAX,
    )
    axis.set_yticks(
        Y_AXIS_MAJOR_TICKS
    )
    axis.yaxis.set_minor_locator(
        FixedLocator(
            Y_AXIS_MINOR_TICKS
        )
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
    if not SHOW_RESEARCH_PERIOD:
        return

    axis.axvspan(
        pd.Timestamp(RESEARCH_PERIOD_START),
        pd.Timestamp(RESEARCH_PERIOD_END),
        color="gray",
        alpha=0.10,
        zorder=0,
        label="研究波期",
    )


# ============================================================
# 4. 读取数据
# ============================================================

def load_county_info() -> pd.DataFrame:
    require_file(COUNTY_INFO_FILE)

    info = read_csv_safely(
        COUNTY_INFO_FILE,
        dtype={
            "FIPS": "string",
            "ST_ABBR": "string",
        },
    )

    required = [
        "FIPS",
        "ST_ABBR",
        "STATE",
        "COUNTY",
        POPULATION_COLUMN,
        SVI_COLUMN,
    ]
    missing = [
        column
        for column in required
        if column not in info.columns
    ]

    if missing:
        raise KeyError(
            f"COUNTY_INFO.csv 缺少字段：{missing}"
        )

    info["FIPS"] = clean_fips(info["FIPS"])
    info["ST_ABBR"] = (
        info["ST_ABBR"]
        .astype("string")
        .str.strip()
        .str.upper()
    )
    info[POPULATION_COLUMN] = pd.to_numeric(
        info[POPULATION_COLUMN],
        errors="coerce",
    )
    info[SVI_COLUMN] = (
        pd.to_numeric(
            info[SVI_COLUMN],
            errors="coerce",
        )
        .replace([-999, -999.0], np.nan)
    )

    info = info.loc[
        info["ST_ABBR"].isin(US_50_STATE_ABBRS)
        & info[POPULATION_COLUMN].gt(0)
        & info[SVI_COLUMN].notna()
    ].copy()

    if info["FIPS"].duplicated().any():
        duplicates = info.loc[
            info["FIPS"].duplicated(keep=False),
            ["FIPS", "ST_ABBR", "COUNTY"],
        ].head(20)

        raise ValueError(
            "COUNTY_INFO.csv 存在重复FIPS：\n"
            + duplicates.to_string(index=False)
        )

    state_parts: List[pd.DataFrame] = []

    for _, state_info in info.groupby(
        "ST_ABBR",
        sort=False,
    ):
        state_parts.append(
            assign_balanced_quintiles(
                state_info,
                STATE_GROUP_COLUMN,
            )
        )

    info = pd.concat(
        state_parts,
        ignore_index=True,
    )

    info = assign_balanced_quintiles(
        info,
        US_GROUP_COLUMN,
    )
    return info


def load_covid_data(
    info: pd.DataFrame,
) -> Tuple[pd.DataFrame, str]:
    require_file(COVID_FILE)

    covid = read_csv_safely(
        COVID_FILE,
        dtype={"FIPS": "string"},
    )

    if (
        "FIPS" not in covid.columns
        or "WEEK_END" not in covid.columns
    ):
        raise KeyError(
            "COVID_WEEKLY.csv 必须包含 "
            "FIPS 和 WEEK_END。"
        )

    case_column = find_case_column(covid)

    covid["FIPS"] = clean_fips(
        covid["FIPS"]
    )
    covid["WEEK_END"] = pd.to_datetime(
        covid["WEEK_END"],
        errors="coerce",
    )
    covid[case_column] = pd.to_numeric(
        covid[case_column],
        errors="coerce",
    )
    covid = covid.loc[
        covid["WEEK_END"].notna()
    ].copy()

    if covid.duplicated(
        ["FIPS", "WEEK_END"]
    ).any():
        covid = (
            covid.groupby(
                ["FIPS", "WEEK_END"],
                as_index=False,
            )[case_column]
            .sum(min_count=1)
        )

    covid = covid.merge(
        info[
            [
                "FIPS",
                "ST_ABBR",
                "STATE",
                "COUNTY",
                POPULATION_COLUMN,
                SVI_COLUMN,
                STATE_GROUP_COLUMN,
                US_GROUP_COLUMN,
            ]
        ],
        on="FIPS",
        how="inner",
        validate="many_to_one",
    )

    if case_column == "CASES_PER_100K":
        covid["CASES_USED"] = (
            covid[case_column]
            * covid[POPULATION_COLUMN]
            / 100000.0
        )
    else:
        covid["CASES_USED"] = covid[case_column]

    covid.loc[
        covid["CASES_USED"] < 0,
        "CASES_USED",
    ] = np.nan

    return covid, case_column


def build_complete_county_week_panel(
    info: pd.DataFrame,
    covid: pd.DataFrame,
) -> pd.DataFrame:
    all_weeks = pd.DatetimeIndex(
        sorted(
            covid["WEEK_END"]
            .dropna()
            .unique()
        )
    )

    if len(all_weeks) == 0:
        raise ValueError(
            "疫情表中没有有效统计周。"
        )

    index = pd.MultiIndex.from_product(
        [
            info["FIPS"].tolist(),
            all_weeks,
        ],
        names=["FIPS", "WEEK_END"],
    )

    cases = (
        covid.set_index(
            ["FIPS", "WEEK_END"]
        )["CASES_USED"]
        .reindex(index)
        .rename("CASES_USED")
        .reset_index()
    )

    panel = cases.merge(
        info[
            [
                "FIPS",
                "ST_ABBR",
                "STATE",
                "COUNTY",
                POPULATION_COLUMN,
                SVI_COLUMN,
                STATE_GROUP_COLUMN,
                US_GROUP_COLUMN,
            ]
        ],
        on="FIPS",
        how="left",
        validate="many_to_one",
    )

    panel["COUNTY_RATE_PER_100K"] = (
        panel["CASES_USED"]
        / panel[POPULATION_COLUMN]
        * 100000.0
    )

    return panel.sort_values(
        ["FIPS", "WEEK_END"]
    ).reset_index(drop=True)


# ============================================================
# 5. 计算五分组曲线
# ============================================================

def _build_group_curve(
    panel: pd.DataFrame,
    info: pd.DataFrame,
    group_column: str,
    extra_group_columns: List[str],
) -> pd.DataFrame:
    group_keys = (
        extra_group_columns
        + [group_column]
    )

    total_population = (
        info.groupby(group_keys)[POPULATION_COLUMN]
        .sum()
        .to_dict()
    )
    total_counties = (
        info.groupby(group_keys)["FIPS"]
        .nunique()
        .to_dict()
    )

    work = panel.copy()
    work["VALID_POPULATION"] = np.where(
        work["CASES_USED"].notna(),
        work[POPULATION_COLUMN],
        0.0,
    )
    work["VALID_COUNTY"] = (
        work["CASES_USED"]
        .notna()
        .astype(int)
    )
    work["CASES_FOR_SUM"] = (
        work["CASES_USED"]
        .fillna(0.0)
    )

    full_keys = (
        group_keys
        + ["WEEK_END"]
    )

    if GROUP_RATE_MODE == "population_weighted":
        curves = (
            work.groupby(
                full_keys,
                as_index=False,
                observed=True,
            )
            .agg(
                CASES_SUM=(
                    "CASES_FOR_SUM",
                    "sum",
                ),
                VALID_POPULATION=(
                    "VALID_POPULATION",
                    "sum",
                ),
                VALID_COUNTIES=(
                    "VALID_COUNTY",
                    "sum",
                ),
            )
        )

        lookup_keys = [
            tuple(row[column] for column in group_keys)
            for _, row in curves.iterrows()
        ]

        curves["GROUP_TOTAL_POPULATION"] = [
            total_population.get(key, np.nan)
            for key in lookup_keys
        ]
        curves["GROUP_TOTAL_COUNTIES"] = [
            total_counties.get(key, np.nan)
            for key in lookup_keys
        ]

        curves["POPULATION_COVERAGE"] = (
            curves["VALID_POPULATION"]
            / curves["GROUP_TOTAL_POPULATION"]
        )
        curves["COUNTY_COVERAGE"] = (
            curves["VALID_COUNTIES"]
            / curves["GROUP_TOTAL_COUNTIES"]
        )
        curves["GROUP_RATE_PER_100K"] = (
            curves["CASES_SUM"]
            / curves["VALID_POPULATION"]
            * 100000.0
        )

        curves.loc[
            curves["POPULATION_COVERAGE"]
            < MIN_GROUP_POPULATION_COVERAGE,
            "GROUP_RATE_PER_100K",
        ] = np.nan

    elif GROUP_RATE_MODE == "county_equal":
        work["COUNTY_RATE_PER_100K"] = (
            work["CASES_USED"]
            / work[POPULATION_COLUMN]
            * 100000.0
        )

        curves = (
            work.groupby(
                full_keys,
                as_index=False,
                observed=True,
            )
            .agg(
                GROUP_RATE_PER_100K=(
                    "COUNTY_RATE_PER_100K",
                    "mean",
                ),
                VALID_COUNTIES=(
                    "VALID_COUNTY",
                    "sum",
                ),
            )
        )

        lookup_keys = [
            tuple(row[column] for column in group_keys)
            for _, row in curves.iterrows()
        ]

        curves["GROUP_TOTAL_COUNTIES"] = [
            total_counties.get(key, np.nan)
            for key in lookup_keys
        ]
        curves["COUNTY_COVERAGE"] = (
            curves["VALID_COUNTIES"]
            / curves["GROUP_TOTAL_COUNTIES"]
        )
        curves["POPULATION_COVERAGE"] = np.nan
        curves["GROUP_TOTAL_POPULATION"] = np.nan

        curves.loc[
            curves["COUNTY_COVERAGE"]
            < MIN_GROUP_COUNTY_COVERAGE,
            "GROUP_RATE_PER_100K",
        ] = np.nan

    else:
        raise ValueError(
            "GROUP_RATE_MODE 只能是 "
            "'population_weighted' 或 'county_equal'。"
        )

    curves = curves.sort_values(
        group_keys + ["WEEK_END"]
    ).reset_index(drop=True)

    curves["GROUP_RATE_MA3"] = (
        curves.groupby(
            group_keys,
            sort=False,
        )["GROUP_RATE_PER_100K"]
        .transform(smooth_series)
    )
    return curves


def build_national_quintile_curves(
    panel: pd.DataFrame,
    info: pd.DataFrame,
) -> pd.DataFrame:
    return _build_group_curve(
        panel=panel,
        info=info,
        group_column=US_GROUP_COLUMN,
        extra_group_columns=[],
    )


def build_kentucky_quintile_curves(
    panel: pd.DataFrame,
    info: pd.DataFrame,
) -> pd.DataFrame:
    ky_panel = panel.loc[
        panel["ST_ABBR"] == TARGET_STATE
    ].copy()
    ky_info = info.loc[
        info["ST_ABBR"] == TARGET_STATE
    ].copy()

    if ky_panel.empty or ky_info.empty:
        raise RuntimeError(
            "没有找到Kentucky的县级疫情或SVI数据。"
        )

    curves = _build_group_curve(
        panel=ky_panel,
        info=ky_info,
        group_column=STATE_GROUP_COLUMN,
        extra_group_columns=[
            "ST_ABBR",
            "STATE",
        ],
    )
    return curves


# ============================================================
# 6. 隐藏总体参考曲线
# ============================================================

def build_overall_curve(
    panel: pd.DataFrame,
    info: pd.DataFrame,
) -> pd.DataFrame:
    """
    构建总体人口加权周病例率。
    该曲线只用于识别播种和暴发日期，不在图中绘制。
    """
    total_population = float(
        info[POPULATION_COLUMN].sum()
    )

    work = panel.copy()
    work["VALID_POPULATION"] = np.where(
        work["CASES_USED"].notna(),
        work[POPULATION_COLUMN],
        0.0,
    )
    work["CASES_FOR_SUM"] = (
        work["CASES_USED"]
        .fillna(0.0)
    )

    overall = (
        work.groupby(
            "WEEK_END",
            as_index=False,
        )
        .agg(
            OVERALL_CASES=(
                "CASES_FOR_SUM",
                "sum",
            ),
            VALID_POPULATION=(
                "VALID_POPULATION",
                "sum",
            ),
        )
        .sort_values("WEEK_END")
        .reset_index(drop=True)
    )

    overall["POPULATION_COVERAGE"] = (
        overall["VALID_POPULATION"]
        / total_population
    )
    overall["OVERALL_RATE_PER_100K"] = (
        overall["OVERALL_CASES"]
        / overall["VALID_POPULATION"]
        * 100000.0
    )

    overall.loc[
        overall["POPULATION_COVERAGE"]
        < MIN_GROUP_POPULATION_COVERAGE,
        "OVERALL_RATE_PER_100K",
    ] = np.nan

    overall["OVERALL_RATE_MA3"] = smooth_series(
        overall["OVERALL_RATE_PER_100K"]
    )
    return overall


# ============================================================
# 7. 时间节点
# ============================================================

def identify_reference_timing(
    overall_curve: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    从隐藏总体曲线识别播种代理周和暴发周。

    总体曲线不绘制；峰值星号最终会改放到五条可见曲线的最高点。
    """
    if overall_curve.empty:
        return None

    data = (
        overall_curve[
            ["WEEK_END", "OVERALL_RATE_MA3"]
        ]
        .drop_duplicates("WEEK_END")
        .sort_values("WEEK_END")
        .reset_index(drop=True)
        .copy()
    )

    data["OVERALL_RATE_MA3"] = pd.to_numeric(
        data["OVERALL_RATE_MA3"],
        errors="coerce",
    )

    dates = pd.to_datetime(
        data["WEEK_END"]
    )
    rates = data[
        "OVERALL_RATE_MA3"
    ].to_numpy(dtype=float)

    peak_mask = (
        dates.between(
            pd.Timestamp(MARKER_PEAK_SEARCH_START),
            pd.Timestamp(MARKER_PEAK_SEARCH_END),
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )
    peak_candidates = np.flatnonzero(
        peak_mask
    )

    if len(peak_candidates) < 4:
        return None

    reference_peak_index = int(
        peak_candidates[
            np.nanargmax(
                rates[peak_candidates]
            )
        ]
    )
    reference_peak_rate = float(
        rates[reference_peak_index]
    )

    if (
        not np.isfinite(reference_peak_rate)
        or reference_peak_rate <= 0
    ):
        return None

    timing_start_candidates = np.flatnonzero(
        dates.ge(
            pd.Timestamp(RESEARCH_PERIOD_START)
        ).to_numpy()
        & (
            np.arange(len(dates))
            <= reference_peak_index
        )
        & np.isfinite(rates)
    )

    if len(timing_start_candidates) == 0:
        return None

    period_start_index = int(
        timing_start_candidates[0]
    )
    latest_trough_index = max(
        period_start_index,
        reference_peak_index
        - OUTBREAK_CONSECUTIVE_WEEKS,
    )

    trough_candidates = np.arange(
        period_start_index,
        latest_trough_index + 1,
        dtype=int,
    )
    trough_candidates = trough_candidates[
        np.isfinite(
            rates[trough_candidates]
        )
    ]

    if len(trough_candidates) == 0:
        return None

    trough_min = float(
        np.nanmin(
            rates[trough_candidates]
        )
    )
    near_minimum = trough_candidates[
        np.isclose(
            rates[trough_candidates],
            trough_min,
            rtol=1e-10,
            atol=1e-10,
        )
    ]
    trough_index = int(
        near_minimum[-1]
    )
    trough_rate = float(
        rates[trough_index]
    )

    amplitude = max(
        0.0,
        reference_peak_rate - trough_rate,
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
    k_seed = SEED_CONSECUTIVE_WEEKS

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
            and np.all(np.isfinite(segment))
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
        OUTBREAK_MIN_RATE_WEEKLY,
        OUTBREAK_FRACTION_OF_PEAK
        * reference_peak_rate,
    )

    outbreak_index: Optional[int] = None
    k_outbreak = (
        OUTBREAK_CONSECUTIVE_WEEKS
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

    return {
        "SEED_DATE": pd.Timestamp(
            dates.iloc[seed_index]
        ),
        "OUTBREAK_DATE": pd.Timestamp(
            dates.iloc[outbreak_index]
        ),
        "REFERENCE_PEAK_DATE": pd.Timestamp(
            dates.iloc[reference_peak_index]
        ),
        "SEED_THRESHOLD": float(
            seed_threshold
        ),
        "OUTBREAK_THRESHOLD": float(
            outbreak_threshold
        ),
    }


def highest_visible_group_peak(
    group_curves: pd.DataFrame,
    group_column: str,
) -> Optional[Dict[str, object]]:
    """
    从峰值搜索窗口内的Q1—Q5五条可见曲线中，
    直接寻找病例率最高的那个点。
    """
    data = group_curves.copy()
    data["WEEK_END"] = pd.to_datetime(
        data["WEEK_END"]
    )
    data["GROUP_RATE_MA3"] = pd.to_numeric(
        data["GROUP_RATE_MA3"],
        errors="coerce",
    )

    data = data.loc[
        data["WEEK_END"].between(
            pd.Timestamp(MARKER_PEAK_SEARCH_START),
            pd.Timestamp(MARKER_PEAK_SEARCH_END),
            inclusive="both",
        )
        & data["GROUP_RATE_MA3"].notna()
    ].copy()

    if data.empty:
        return None

    peak_row = data.loc[
        data["GROUP_RATE_MA3"].idxmax()
    ]

    return {
        "PEAK_DATE": pd.Timestamp(
            peak_row["WEEK_END"]
        ),
        "PEAK_RATE": float(
            peak_row["GROUP_RATE_MA3"]
        ),
        "PEAK_GROUP": str(
            peak_row[group_column]
        ),
    }


def visible_rate_at_date(
    group_curves: pd.DataFrame,
    target_date: pd.Timestamp,
) -> float:
    """
    返回指定日期五条可见曲线的最高值，
    让播种和暴发标记落到可见曲线上。
    """
    subset = group_curves.loc[
        pd.to_datetime(
            group_curves["WEEK_END"]
        ).eq(pd.Timestamp(target_date))
    ]

    values = pd.to_numeric(
        subset["GROUP_RATE_MA3"],
        errors="coerce",
    ).dropna()

    if values.empty:
        return np.nan

    return float(values.max())


def add_timing_markers(
    axis: plt.Axes,
    group_curves: pd.DataFrame,
    group_column: str,
    overall_curve: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    只添加节点，不绘制总体参考曲线。
    """
    timing = identify_reference_timing(
        overall_curve
    )
    visible_peak = highest_visible_group_peak(
        group_curves,
        group_column,
    )

    if timing is None or visible_peak is None:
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
            s=180,
            marker="o",
            color=SEED_COLOR,
            edgecolor="black",
            linewidth=1.2,
            label="播种日",
            zorder=7,
        )

    if np.isfinite(outbreak_rate):
        axis.scatter(
            timing["OUTBREAK_DATE"],
            outbreak_rate,
            s=220,
            marker="^",
            color=OUTBREAK_COLOR,
            edgecolor="black",
            linewidth=1.2,
            label="爆发日",
            zorder=7,
        )

    axis.scatter(
        visible_peak["PEAK_DATE"],
        visible_peak["PEAK_RATE"],
        s=260,
        marker="*",
        color=PEAK_COLOR,
        edgecolor="black",
        linewidth=1.2,
        label=(
            "峰值日"
            f"（{visible_peak['PEAK_GROUP']}）"
        ),
        zorder=8,
    )

    result = dict(timing)
    result.update(visible_peak)
    result["SEED_PLOT_RATE"] = seed_rate
    result["OUTBREAK_PLOT_RATE"] = outbreak_rate
    return result


# ============================================================
# 8. 绘图
# ============================================================

def plot_quintile_curve(
    curves: pd.DataFrame,
    group_column: str,
    group_counts: Dict[str, int],
    overall_curve: pd.DataFrame,
    title: str,
    png_path: Path,
    pdf_path: Path,
) -> Optional[Dict[str, object]]:
    figure, axis = plt.subplots(
        figsize=FIGSIZE
    )

    add_research_period_shading(axis)

    present_groups: List[str] = []

    for label in Q_LABELS:
        group_data = curves.loc[
            curves[group_column] == label
        ].sort_values("WEEK_END")

        if group_data.empty:
            continue

        present_groups.append(label)

        axis.plot(
            group_data["WEEK_END"],
            group_data["GROUP_RATE_MA3"],
            color=Q_COLORS[label],
            linewidth=2.2,
            marker="o",
            markersize=2.0,
            label=(
                f"{label} "
                f"(n={group_counts.get(label, 0)})"
            ),
            zorder=3,
        )

    timing = add_timing_markers(
        axis=axis,
        group_curves=curves,
        group_column=group_column,
        overall_curve=overall_curve,
    )

    missing_groups = [
        label
        for label in Q_LABELS
        if label not in present_groups
    ]

    if missing_groups:
        axis.text(
            0.99,
            0.02,
            "缺失组："
            + ", ".join(missing_groups),
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
        )

    mode_text = (
        "人口加权"
        if GROUP_RATE_MODE
        == "population_weighted"
        else "县等权"
    )

    axis.set_title(
        title
        + "\n"
        + (
            "Q1最低，Q5最高；"
            f"组病例率={mode_text}，"
            f"{MOVING_AVERAGE_WEEKS}周移动平均"
        )
    )
    axis.set_xlabel("年份")
    axis.set_ylabel(
        "周病例率（例/10万人/周）"
    )

    style_weekly_curve_axis(axis)

    axis.legend(
        loc="upper left",
        ncol=4,
        frameon=True,
        fontsize=10,
        markerscale=1.2,
    )

    figure.tight_layout()

    figure.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    if SAVE_PDF:
        figure.savefig(
            pdf_path,
            bbox_inches="tight",
        )

    plt.close(figure)
    return timing


# ============================================================
# 9. 主程序
# ============================================================

def main() -> None:
    configure_matplotlib()
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 88)
    print(
        "全国与Kentucky："
        "SVI_TOTAL五分组周病例率曲线"
    )
    print("=" * 88)
    print(f"县级信息：{COUNTY_INFO_FILE}")
    print(f"疫情数据：{COVID_FILE}")
    print(f"输出目录：{OUTPUT_DIR}")

    info = load_county_info()
    covid, case_column = load_covid_data(
        info
    )
    panel = build_complete_county_week_panel(
        info,
        covid,
    )

    # -------------------- 全国 --------------------
    print(
        "\n正在计算全国县级五分组曲线……"
    )

    national_curves = (
        build_national_quintile_curves(
            panel,
            info,
        )
    )
    national_curves.to_csv(
        NATIONAL_DATA_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    national_overall = build_overall_curve(
        panel,
        info,
    )

    national_counts = (
        info.groupby(US_GROUP_COLUMN)["FIPS"]
        .nunique()
        .to_dict()
    )

    national_timing = plot_quintile_curve(
        curves=national_curves,
        group_column=US_GROUP_COLUMN,
        group_counts=national_counts,
        overall_curve=national_overall,
        title=(
            "美国50州全部县总体SVI"
            "（SVI_TOTAL）全国统一五分组疫情曲线"
        ),
        png_path=NATIONAL_PNG,
        pdf_path=NATIONAL_PDF,
    )

    # -------------------- Kentucky --------------------
    print(
        "正在计算Kentucky州内五分组曲线……"
    )

    ky_curves = (
        build_kentucky_quintile_curves(
            panel,
            info,
        )
    )
    ky_curves.to_csv(
        KY_DATA_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    ky_info = info.loc[
        info["ST_ABBR"] == TARGET_STATE
    ].copy()
    ky_panel = panel.loc[
        panel["ST_ABBR"] == TARGET_STATE
    ].copy()

    ky_overall = build_overall_curve(
        ky_panel,
        ky_info,
    )

    ky_counts = (
        ky_info.groupby(
            STATE_GROUP_COLUMN
        )["FIPS"]
        .nunique()
        .to_dict()
    )

    ky_timing = plot_quintile_curve(
        curves=ky_curves,
        group_column=STATE_GROUP_COLUMN,
        group_counts=ky_counts,
        overall_curve=ky_overall,
        title=(
            "Kentucky（KY）："
            "州内总体SVI（SVI_TOTAL）"
            "五分组疫情曲线"
        ),
        png_path=KY_PNG,
        pdf_path=KY_PDF,
    )

    # -------------------- 节点表 --------------------
    timing_records: List[Dict[str, object]] = []

    for scope, timing in (
        ("全国县级五分组", national_timing),
        ("Kentucky州内五分组", ky_timing),
    ):
        if timing is None:
            continue

        timing_records.append(
            {
                "SCOPE": scope,
                "SEED_DATE": timing.get(
                    "SEED_DATE"
                ),
                "OUTBREAK_DATE": timing.get(
                    "OUTBREAK_DATE"
                ),
                "PEAK_DATE": timing.get(
                    "PEAK_DATE"
                ),
                "PEAK_RATE": timing.get(
                    "PEAK_RATE"
                ),
                "PEAK_GROUP": timing.get(
                    "PEAK_GROUP"
                ),
            }
        )

    pd.DataFrame(
        timing_records
    ).to_csv(
        TIMING_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    parameter_lines = [
        "全国与Kentucky五分组周病例率曲线",
        "=" * 72,
        f"COUNTY_INFO：{COUNTY_INFO_FILE}",
        f"COVID_WEEKLY：{COVID_FILE}",
        f"病例字段：{case_column}",
        f"SVI字段：{SVI_COLUMN}",
        (
            "分组曲线："
            f"{MOVING_AVERAGE_WEEKS}周移动平均，"
            f"center={ROLLING_CENTERED}"
        ),
        (
            "研究波期阴影："
            f"{RESEARCH_PERIOD_START}"
            "至"
            f"{RESEARCH_PERIOD_END}"
        ),
        (
            "峰值搜索窗口："
            f"{MARKER_PEAK_SEARCH_START}"
            "至"
            f"{MARKER_PEAK_SEARCH_END}"
        ),
        (
            "总体参考线：不绘制，"
            "仅用于识别播种周和暴发周"
        ),
        (
            "峰值点：取峰值搜索窗口内"
            "Q1—Q5五条可见曲线的最高点"
        ),
        "配色：同一蓝色系，Q1浅、Q5深",
        (
            "Y轴最高主刻度上方留白："
            f"{Y_AXIS_TOP_PADDING_FRACTION:.0%}"
        ),
        (
            "X轴两端与Y轴下方留白比例："
            f"{AXIS_END_MARGIN_FRACTION:.0%}"
        ),
        (
            "仅输出全国县级五分组图"
            "和Kentucky州内五分组图"
        ),
    ]

    PARAMETER_FILE.write_text(
        "\n".join(parameter_lines),
        encoding="utf-8-sig",
    )

    print("\n处理完成")
    print(f"全国图：{NATIONAL_PNG}")
    print(f"Kentucky图：{KY_PNG}")
    print(f"节点表：{TIMING_FILE}")
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            "\n程序运行失败：",
            file=sys.stderr,
        )
        print(
            str(exc),
            file=sys.stderr,
        )
        raise
