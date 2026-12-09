# -*- coding: utf-8 -*-
"""
州内SVI标准差与县级疫情过程异质性（日数据版）
================================================

放置位置：
日数据/
├─ 50州日处理/
│  └─ SVI标准差_县级疫情异质性_日数据.py
└─ 日原数据/
   ├─ COUNTY_INFO.csv
   ├─ us-counties-2021.csv
   └─ us-counties.csv

主要研究问题：
州内县级SVI差异越大，县级疫情的起始、扩散、峰值和消退过程
是否越不一致？

主图：
A. X=州内SVI标准差，Y=县级起始时间标准差
B. X=州内SVI标准差，Y=T90-T10州内扩散时长
C. X=州内SVI标准差，Y=县级峰值病例率变异系数
D. X=州内SVI标准差，Y=县级结束时间标准差

第二组图：
比较州内高SVI组Q5与低SVI组Q1的起始、增长、峰值和AUC差异。

注意：
1. NYT cases为累计病例，程序按县逐日差分得到日新增病例。
2. 各州先用州级曲线识别共同夏秋波窗口。
3. 同一州所有县都在该州共同波期内提取指标，避免不同县选到不同波次。
4. 四个程序的共同州由“至少10个阶段完整县”确定。
5. 本程序在共同州内使用全部基础有效县提取县级指标，并保留指标覆盖率二次筛选。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svi_unified_state_cohort import (
    UnifiedScreeningConfig,
    build_unified_state_cohort,
    save_unified_state_cohort,
)

try:
    from scipy import stats
except ImportError:
    stats = None


# ============================================================
# 1. 可修改参数
# ============================================================

# 完整处理期：6月中旬用于捕捉早期上升，12月底用于观察峰后回落
ANALYSIS_START = pd.Timestamp("2021-06-15")
ANALYSIS_END = pd.Timestamp("2021-12-31")

# 各州夏秋波主要峰值只在该窗口内寻找
PEAK_SEARCH_START = pd.Timestamp("2021-07-01")
PEAK_SEARCH_END = pd.Timestamp("2021-11-15")

# 至少保留多少个有效县的州
MIN_COUNTIES = 10

# 一个县在完整处理期内至少多少比例的日期可计算日新增病例
MIN_COUNTY_VALID_DAY_FRACTION = 0.50

# 某项县级指标至少覆盖州内多少比例的有效县，才生成州级异质性指标
MIN_METRIC_COVERAGE = 0.60

# 某项指标至少需要多少个县
MIN_METRIC_COUNTIES = 10

# 州级每日有效人口覆盖率下限
MIN_STATE_POPULATION_COVERAGE = 0.90

# 7日居中移动平均；与其余三个程序保持一致
MOVING_AVERAGE_DAYS = 7
ROLLING_CENTERED = True
ROLLING_MIN_PERIODS = 4

# 四个程序共同筛选所用的县级播种与完整窗口参数
COMMON_SEED_MIN_INCREASE_DAILY = 1.0 / 7.0
COMMON_SEED_FRACTION_OF_AMPLITUDE = 0.03
COMMON_SEED_CONSECUTIVE_DAYS = 7
COMMON_EARLY_START_DAY = 0
COMMON_EARLY_END_DAY = 27
COMMON_LATE_START_DAY_AFTER_PEAK = 0
COMMON_LATE_END_DAY_AFTER_PEAK = 27

# 州级波期起始定义
STATE_MIN_ONSET_RATE_DAILY = 10.0 / 7.0
STATE_ONSET_FRACTION_OF_PEAK = 0.10
STATE_ONSET_CONSECUTIVE_DAYS = 14

# 州级波期结束定义
STATE_END_FRACTION_OF_PEAK = 0.20
STATE_END_CONSECUTIVE_DAYS = 14
STATE_MIN_DAYS_AFTER_PEAK = 14

# 县级起始与结束定义
COUNTY_MIN_ONSET_RATE_DAILY = 10.0 / 7.0
COUNTY_ONSET_FRACTION_OF_PEAK = 0.10
COUNTY_ONSET_CONSECUTIVE_DAYS = 7

COUNTY_END_FRACTION_OF_PEAK = 0.20
COUNTY_END_CONSECUTIVE_DAYS = 7
COUNTY_MIN_DAYS_AFTER_PEAK = 7

# 县级增长率、下降率至少需要多少个有效日
MIN_GROWTH_DAYS = 14
MIN_DECLINE_DAYS = 14

# 默认优先识别总体SVI。固定字段时写成例如"SVI_TOTAL"或"SVI_THEME1"
FORCE_SVI_COLUMN: Optional[str] = None

# 负日新增病例："nan"推荐；也可写"zero"
NEGATIVE_DAILY_CASE_POLICY = "nan"

ANNOTATE_STATES = True
FIGSIZE = (14, 10)
DPI = 300


# ============================================================
# 2. 路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

RAW_DIR_CANDIDATES = [_COUNTRY_DIR / "data/raw/daily"]

RAW_DIR = _COUNTRY_DIR / "data/raw/daily"

COUNTY_INFO_FILE = _COUNTRY_DIR / "data/plot_inputs/COUNTY_INFO.csv"

# 只研究2021年，优先读取与其余程序相同的总文件；不存在时回退到2021年度文件
COVID_FILE_CANDIDATES = [
    RAW_DIR / "us-counties.csv",
    RAW_DIR / "us-counties-2021.csv",
]

OUTPUT_DIR = (
    SCRIPT_DIR
    / f"11_SVI标准差_县级疫情异质性_州名单统一_阶段县至少{MIN_COUNTIES}"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTY_PANEL_FILE = OUTPUT_DIR / "01_县级日面板.csv"
STATE_WAVE_FILE = OUTPUT_DIR / "02_州级共同波期.csv"
COUNTY_METRICS_FILE = OUTPUT_DIR / "03_县级疫情指标.csv"
STATE_METRICS_FILE = OUTPUT_DIR / "04_州级SVI与县级疫情异质性指标.csv"
CORRELATION_FILE = OUTPUT_DIR / "05_相关分析.csv"
CORE_FIGURE = OUTPUT_DIR / "06_SVI标准差_县级疫情异质性_2x2核心图.png"
Q5_Q1_FIGURE = OUTPUT_DIR / "07_SVI标准差_Q5与Q1差异_2x2图.png"
README_FILE = OUTPUT_DIR / "08_指标与参数说明.txt"


US_50_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}


# ============================================================
# 3. 字段别名
# ============================================================

FIPS_ALIASES = [
    "FIPS", "fips", "GEOID", "COUNTY_FIPS", "county_fips",
]

STATE_ABBR_ALIASES = [
    "ST_ABBR", "STATE_ABBR", "State Abbreviation", "ST",
]

COUNTY_ALIASES = [
    "COUNTY", "County", "county", "COUNTY_NAME", "County Name",
]

POPULATION_ALIASES = [
    "POPULATION_2019", "population_2019",
    "POPULATION", "population", "Population",
    "POPESTIMATE2019", "POP_2019", "POP", "pop",
]

DENSITY_ALIASES = [
    "POP_DENSITY_KM2", "population_density_km2",
    "POP_DENSITY", "population_density", "DENSITY", "density",
]

SVI_ALIASES = [
    "SVI_TOTAL", "RPL_THEMES", "SVI_OVERALL", "SVI",
    "SVI_THEME1", "RPL_THEME1", "svi", "rpl_themes",
]


# ============================================================
# 4. 基础工具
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
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["pdf.fonttype"] = 42


def read_csv_safely(
    path: Path,
    dtype: Optional[dict] = None,
    usecols: Optional[List[str]] = None,
) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                dtype=dtype,
                usecols=usecols,
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue

    raise RuntimeError(f"无法读取CSV：{path}")


def find_column(
    data: pd.DataFrame,
    aliases: List[str],
    label: str,
) -> str:
    column_map = {
        str(column).strip().lower(): str(column)
        for column in data.columns
    }

    for alias in aliases:
        if alias.lower() in column_map:
            return column_map[alias.lower()]

    raise KeyError(
        f"无法识别{label}字段。\n"
        f"尝试过：{aliases}\n"
        f"当前表头：{list(data.columns)}"
    )


def find_optional_column(
    data: pd.DataFrame,
    aliases: List[str],
) -> Optional[str]:
    column_map = {
        str(column).strip().lower(): str(column)
        for column in data.columns
    }

    for alias in aliases:
        if alias.lower() in column_map:
            return column_map[alias.lower()]

    return None


def normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).astype("Int64")

    return numeric.astype("string").str.zfill(5)


def sample_std(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()

    if len(values) < 2:
        return np.nan

    return float(values.std(ddof=1))


def weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    if not np.any(valid):
        return np.nan

    return float(
        np.average(
            values[valid],
            weights=weights[valid],
        )
    )


def weighted_std(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    if np.sum(valid) < 2:
        return np.nan

    values = values[valid]
    weights = weights[valid]

    mean_value = np.average(
        values,
        weights=weights,
    )

    variance = np.average(
        (values - mean_value) ** 2,
        weights=weights,
    )

    return float(np.sqrt(variance))


def safe_correlation(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
) -> Tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if (
        len(x) < 3
        or np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        return np.nan, np.nan

    if stats is None:
        if method == "spearman":
            x = pd.Series(x).rank().to_numpy()
            y = pd.Series(y).rank().to_numpy()

        return float(np.corrcoef(x, y)[0, 1]), np.nan

    if method == "pearson":
        result = stats.pearsonr(x, y)
    else:
        result = stats.spearmanr(x, y)

    return float(result.statistic), float(result.pvalue)


def format_number(value: float) -> str:
    return f"{value:.3f}" if np.isfinite(value) else "NA"


def enough_metric_count(
    count: int,
    state_counties: int,
) -> bool:
    required = max(
        MIN_METRIC_COUNTIES,
        int(np.ceil(
            MIN_METRIC_COVERAGE
            * state_counties
        )),
    )

    return count >= required


def first_consecutive_index(
    values: np.ndarray,
    start_index: int,
    end_index: int,
    threshold: float,
    consecutive_days: int,
    relation: str,
) -> Optional[int]:
    """
    在[start_index, end_index]内寻找第一个连续满足阈值的区间。

    relation:
        "ge"：连续大于等于阈值
        "le"：连续小于等于阈值
    """
    last_start = (
        end_index
        - consecutive_days
        + 1
    )

    if last_start < start_index:
        return None

    for index in range(
        start_index,
        last_start + 1,
    ):
        segment = values[
            index:index + consecutive_days
        ]

        if (
            len(segment) != consecutive_days
            or not np.all(np.isfinite(segment))
        ):
            continue

        if relation == "ge":
            condition = np.all(
                segment >= threshold
            )
        elif relation == "le":
            condition = np.all(
                segment <= threshold
            )
        else:
            raise ValueError(
                "relation只能为'ge'或'le'"
            )

        if condition:
            return index

    return None


def fit_log_slope_per_week(
    rates: np.ndarray,
    minimum_days: int,
) -> float:
    valid = np.isfinite(rates)
    rates = rates[valid]

    if len(rates) < minimum_days:
        return np.nan

    time_weeks = (
        np.arange(
            len(rates),
            dtype=float,
        )
        / 7.0
    )

    return float(
        np.polyfit(
            time_weeks,
            np.log1p(rates),
            1,
        )[0]
    )


def date_std_days(dates: pd.Series) -> float:
    dates = pd.to_datetime(
        dates,
        errors="coerce",
    ).dropna()

    if len(dates) < 2:
        return np.nan

    day_values = (
        dates - dates.min()
    ).dt.days.to_numpy(dtype=float)

    return float(
        np.std(
            day_values,
            ddof=1,
        )
    )


def date_iqr_days(dates: pd.Series) -> float:
    dates = pd.to_datetime(
        dates,
        errors="coerce",
    ).dropna()

    if len(dates) < 2:
        return np.nan

    day_values = (
        dates - dates.min()
    ).dt.days.to_numpy(dtype=float)

    return float(
        np.quantile(day_values, 0.75)
        - np.quantile(day_values, 0.25)
    )


# ============================================================
# 5. 读取县信息
# ============================================================

def load_county_info() -> Tuple[
    pd.DataFrame,
    Dict[str, str],
]:
    if not COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(
            f"没有找到县信息表：\n{COUNTY_INFO_FILE}"
        )

    raw = read_csv_safely(
        COUNTY_INFO_FILE
    )

    fips_column = find_column(
        raw,
        FIPS_ALIASES,
        "县FIPS",
    )
    state_column = find_column(
        raw,
        STATE_ABBR_ALIASES,
        "州缩写",
    )
    population_column = find_column(
        raw,
        POPULATION_ALIASES,
        "人口",
    )
    county_column = find_optional_column(
        raw,
        COUNTY_ALIASES,
    )
    density_column = find_optional_column(
        raw,
        DENSITY_ALIASES,
    )

    if FORCE_SVI_COLUMN is not None:
        if FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(
                f"指定的SVI字段不存在："
                f"{FORCE_SVI_COLUMN}"
            )
        svi_column = FORCE_SVI_COLUMN
    else:
        svi_column = find_column(
            raw,
            SVI_ALIASES,
            "SVI",
        )

    selected_columns = [
        fips_column,
        state_column,
        population_column,
        svi_column,
    ]

    if county_column is not None:
        selected_columns.append(
            county_column
        )

    if density_column is not None:
        selected_columns.append(
            density_column
        )

    rename_map = {
        fips_column: "FIPS",
        state_column: "STATE",
        population_column: "POPULATION",
        svi_column: "SVI",
    }

    if county_column is not None:
        rename_map[county_column] = (
            "COUNTY_NAME"
        )

    if density_column is not None:
        rename_map[density_column] = (
            "POP_DENSITY_KM2"
        )

    info = raw[
        selected_columns
    ].rename(
        columns=rename_map
    ).copy()

    info["FIPS"] = normalize_fips(
        info["FIPS"]
    )

    info["STATE"] = (
        info["STATE"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    info["POPULATION"] = pd.to_numeric(
        info["POPULATION"],
        errors="coerce",
    )

    info["SVI"] = pd.to_numeric(
        info["SVI"],
        errors="coerce",
    )

    info.loc[
        info["SVI"] < 0,
        "SVI",
    ] = np.nan

    if "POP_DENSITY_KM2" in info.columns:
        info["POP_DENSITY_KM2"] = (
            pd.to_numeric(
                info["POP_DENSITY_KM2"],
                errors="coerce",
            )
        )

    info = info.loc[
        info["FIPS"].notna()
        & info["STATE"].isin(
            US_50_STATES
        )
        & info["POPULATION"].gt(0)
        & info["SVI"].notna()
    ].copy()

    info = (
        info.sort_values("FIPS")
        .drop_duplicates(
            "FIPS",
            keep="first",
        )
        .reset_index(drop=True)
    )

    detected = {
        "FIPS": fips_column,
        "STATE": state_column,
        "POPULATION": population_column,
        "SVI": svi_column,
        "DENSITY": (
            density_column
            if density_column is not None
            else "未识别"
        ),
    }

    return info, detected


# ============================================================
# 6. 读取NYT累计病例并计算日新增
# ============================================================

def choose_covid_file() -> Path:
    for path in COVID_FILE_CANDIDATES:
        if path.exists():
            return path

    raise FileNotFoundError(
        "没有找到疫情文件。\n"
        "需要日原数据/us-counties-2021.csv"
        "或日原数据/us-counties.csv。"
    )


def load_daily_cases() -> Tuple[
    pd.DataFrame,
    Path,
]:
    covid_file = choose_covid_file()

    print(
        f"读取疫情文件：{covid_file}"
    )

    raw = read_csv_safely(
        covid_file,
        dtype={"fips": "string"},
        usecols=["date", "fips", "cases"],
    )

    raw["DATE"] = pd.to_datetime(
        raw["date"],
        errors="coerce",
    )

    raw["FIPS"] = normalize_fips(
        raw["fips"]
    )

    raw["CUMULATIVE_CASES"] = (
        pd.to_numeric(
            raw["cases"],
            errors="coerce",
        )
    )

    raw = raw.dropna(
        subset=[
            "DATE",
            "FIPS",
            "CUMULATIVE_CASES",
        ]
    )

    # 仅保留研究期前一天到研究期结束，前一天用于计算第一天差分
    load_start = (
        ANALYSIS_START
        - pd.Timedelta(days=1)
    )

    raw = raw.loc[
        raw["DATE"].between(
            load_start,
            ANALYSIS_END,
            inclusive="both",
        )
    ].copy()

    daily = (
        raw.groupby(
            ["FIPS", "DATE"],
            as_index=False,
        )
        .agg(
            CUMULATIVE_CASES=(
                "CUMULATIVE_CASES",
                "max",
            )
        )
        .sort_values(
            ["FIPS", "DATE"]
        )
    )

    daily["DAY_GAP"] = (
        daily.groupby("FIPS")["DATE"]
        .diff()
        .dt.days
    )

    daily["DAILY_CASES"] = (
        daily.groupby("FIPS")[
            "CUMULATIVE_CASES"
        ]
        .diff()
    )

    # 日期不连续时，差值代表多日累计，不当作单日新增
    daily.loc[
        daily["DAY_GAP"] != 1,
        "DAILY_CASES",
    ] = np.nan

    if NEGATIVE_DAILY_CASE_POLICY == "nan":
        daily.loc[
            daily["DAILY_CASES"] < 0,
            "DAILY_CASES",
        ] = np.nan

    elif NEGATIVE_DAILY_CASE_POLICY == "zero":
        daily["DAILY_CASES"] = (
            daily["DAILY_CASES"]
            .clip(lower=0)
        )

    else:
        raise ValueError(
            "NEGATIVE_DAILY_CASE_POLICY"
            "只能为'nan'或'zero'"
        )

    daily = daily.loc[
        daily["DATE"].between(
            ANALYSIS_START,
            ANALYSIS_END,
            inclusive="both",
        )
    ].copy()

    return (
        daily[
            ["FIPS", "DATE", "DAILY_CASES"]
        ],
        covid_file,
    )


# ============================================================
# 7. 构造完整县—日面板并筛选有效县
# ============================================================

def build_county_day_panel(
    info: pd.DataFrame,
    daily: pd.DataFrame,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    dates = pd.date_range(
        ANALYSIS_START,
        ANALYSIS_END,
        freq="D",
    )

    full_index = pd.MultiIndex.from_product(
        [
            info["FIPS"].tolist(),
            dates,
        ],
        names=["FIPS", "DATE"],
    )

    panel = (
        daily.set_index(
            ["FIPS", "DATE"]
        )["DAILY_CASES"]
        .reindex(full_index)
        .rename("DAILY_CASES")
        .reset_index()
        .merge(
            info,
            on="FIPS",
            how="left",
            validate="many_to_one",
        )
    )

    valid_fraction = (
        panel.groupby(
            "FIPS",
            as_index=False,
        )
        .agg(
            VALID_DAY_FRACTION=(
                "DAILY_CASES",
                lambda values: (
                    values.notna().mean()
                ),
            )
        )
    )

    valid_info = info.merge(
        valid_fraction,
        on="FIPS",
        how="left",
    )

    valid_info = valid_info.loc[
        valid_info[
            "VALID_DAY_FRACTION"
        ].ge(
            MIN_COUNTY_VALID_DAY_FRACTION
        )
    ].copy()

    panel = panel.loc[
        panel["FIPS"].isin(
            valid_info["FIPS"]
        )
    ].copy()

    panel = panel.sort_values(
        ["FIPS", "DATE"]
    )

    panel["COUNTY_RATE_PER_100K_DAY"] = (
        panel["DAILY_CASES"]
        / panel["POPULATION"]
        * 100000.0
    )

    panel["COUNTY_RATE_MA7"] = (
        panel.groupby("FIPS")[
            "COUNTY_RATE_PER_100K_DAY"
        ]
        .transform(
            lambda values: values.rolling(
                window=MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    panel.to_csv(
        COUNTY_PANEL_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    return panel, valid_info


# ============================================================
# 8. 州级共同波期
# ============================================================

def build_state_daily(
    panel: pd.DataFrame,
    valid_info: pd.DataFrame,
) -> pd.DataFrame:
    state_population = (
        valid_info.groupby("STATE")[
            "POPULATION"
        ]
        .sum()
    )

    work = panel.copy()

    work["VALID_POPULATION"] = np.where(
        work["DAILY_CASES"].notna(),
        work["POPULATION"],
        0.0,
    )

    work["CASES_FOR_SUM"] = (
        work["DAILY_CASES"]
        .fillna(0.0)
    )

    state_daily = (
        work.groupby(
            ["STATE", "DATE"],
            as_index=False,
        )
        .agg(
            DAILY_CASES=(
                "CASES_FOR_SUM",
                "sum",
            ),
            POPULATION_COVERED=(
                "VALID_POPULATION",
                "sum",
            ),
            N_COUNTIES_DAY=(
                "DAILY_CASES",
                "count",
            ),
        )
    )

    state_daily["TOTAL_POPULATION"] = (
        state_daily["STATE"]
        .map(state_population)
    )

    state_daily[
        "POPULATION_COVERAGE"
    ] = (
        state_daily[
            "POPULATION_COVERED"
        ]
        / state_daily[
            "TOTAL_POPULATION"
        ]
    )

    state_daily[
        "STATE_RATE_PER_100K_DAY"
    ] = (
        state_daily["DAILY_CASES"]
        / state_daily[
            "POPULATION_COVERED"
        ]
        * 100000.0
    )

    state_daily.loc[
        state_daily[
            "POPULATION_COVERAGE"
        ].lt(
            MIN_STATE_POPULATION_COVERAGE
        ),
        "STATE_RATE_PER_100K_DAY",
    ] = np.nan

    state_daily = state_daily.sort_values(
        ["STATE", "DATE"]
    )

    state_daily["STATE_RATE_MA7"] = (
        state_daily.groupby("STATE")[
            "STATE_RATE_PER_100K_DAY"
        ]
        .transform(
            lambda values: values.rolling(
                window=MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    return state_daily


def detect_one_state_wave(
    state_data: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    data = (
        state_data.sort_values("DATE")
        .reset_index(drop=True)
    )

    rates = data[
        "STATE_RATE_MA7"
    ].to_numpy(dtype=float)

    peak_candidates = np.flatnonzero(
        data["DATE"].between(
            PEAK_SEARCH_START,
            PEAK_SEARCH_END,
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )

    if len(peak_candidates) < 30:
        return None

    peak_index = int(
        peak_candidates[
            np.nanargmax(
                rates[peak_candidates]
            )
        ]
    )

    peak_rate = float(
        rates[peak_index]
    )

    if (
        not np.isfinite(peak_rate)
        or peak_rate <= 0
    ):
        return None

    onset_threshold = max(
        STATE_MIN_ONSET_RATE_DAILY,
        STATE_ONSET_FRACTION_OF_PEAK
        * peak_rate,
    )

    onset_index = first_consecutive_index(
        rates,
        start_index=0,
        end_index=peak_index,
        threshold=onset_threshold,
        consecutive_days=(
            STATE_ONSET_CONSECUTIVE_DAYS
        ),
        relation="ge",
    )

    if onset_index is None:
        candidates = np.flatnonzero(
            np.isfinite(
                rates[:peak_index + 1]
            )
            & (
                rates[:peak_index + 1]
                >= onset_threshold
            )
        )

        if len(candidates) == 0:
            return None

        onset_index = int(candidates[0])

    first_valid = np.flatnonzero(
        np.isfinite(
            rates[:peak_index + 1]
        )
    )

    first_valid_index = (
        int(first_valid[0])
        if len(first_valid)
        else 0
    )

    left_censored = bool(
        onset_index <= first_valid_index
        and rates[onset_index]
        >= onset_threshold
    )

    end_threshold = max(
        STATE_MIN_ONSET_RATE_DAILY,
        STATE_END_FRACTION_OF_PEAK
        * peak_rate,
    )

    end_search_start = min(
        peak_index
        + STATE_MIN_DAYS_AFTER_PEAK,
        len(rates) - 1,
    )

    end_index = first_consecutive_index(
        rates,
        start_index=end_search_start,
        end_index=len(rates) - 1,
        threshold=end_threshold,
        consecutive_days=(
            STATE_END_CONSECUTIVE_DAYS
        ),
        relation="le",
    )

    end_method = (
        "连续低于终点阈值"
    )

    if end_index is None:
        # 回退到峰后最低点，避免直接丢失整个州
        valid_after_peak = np.flatnonzero(
            np.isfinite(
                rates[end_search_start:]
            )
        )

        if len(valid_after_peak) == 0:
            return None

        valid_after_peak = (
            valid_after_peak
            + end_search_start
        )

        end_index = int(
            valid_after_peak[
                np.nanargmin(
                    rates[
                        valid_after_peak
                    ]
                )
            ]
        )

        end_method = (
            "峰后最低点回退"
        )

    if end_index <= peak_index:
        return None

    return {
        "STATE": str(
            data.loc[0, "STATE"]
        ),
        "WAVE_START_DATE": pd.Timestamp(
            data.loc[
                onset_index,
                "DATE",
            ]
        ),
        "WAVE_PEAK_DATE": pd.Timestamp(
            data.loc[
                peak_index,
                "DATE",
            ]
        ),
        "WAVE_END_DATE": pd.Timestamp(
            data.loc[
                end_index,
                "DATE",
            ]
        ),
        "STATE_PEAK_RATE": peak_rate,
        "STATE_ONSET_THRESHOLD": (
            onset_threshold
        ),
        "STATE_END_THRESHOLD": (
            end_threshold
        ),
        "STATE_ONSET_LEFT_CENSORED": (
            left_censored
        ),
        "STATE_WAVE_END_METHOD": (
            end_method
        ),
    }


def detect_state_waves(
    state_daily: pd.DataFrame,
    valid_info: pd.DataFrame,
) -> pd.DataFrame:
    county_counts = (
        valid_info.groupby(
            "STATE"
        )["FIPS"]
        .nunique()
    )

    valid_states = set(
        county_counts.loc[
            county_counts.ge(
                MIN_COUNTIES
            )
        ].index
    )

    records: List[
        Dict[str, object]
    ] = []

    for state, group in (
        state_daily.loc[
            state_daily["STATE"].isin(
                valid_states
            )
        ]
        .groupby("STATE")
    ):
        result = detect_one_state_wave(
            group
        )

        if result is not None:
            result["N_VALID_COUNTIES"] = (
                int(county_counts[state])
            )
            records.append(result)

    waves = pd.DataFrame(records)

    if len(waves) < 8:
        raise RuntimeError(
            f"成功识别共同波期的州只有"
            f"{len(waves)}个。"
        )

    waves = waves.sort_values(
        "STATE"
    ).reset_index(drop=True)

    waves.to_csv(
        STATE_WAVE_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    return waves


# ============================================================
# 9. 在州级共同波期内提取每个县的疫情指标
# ============================================================

def extract_one_county_metrics(
    county_data: pd.DataFrame,
    wave_start: pd.Timestamp,
    wave_end: pd.Timestamp,
) -> Optional[Dict[str, object]]:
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
    )

    if len(data) < 30:
        return None

    rates = data[
        "COUNTY_RATE_MA7"
    ].to_numpy(dtype=float)

    valid_fraction = float(
        np.isfinite(rates).mean()
    )

    if (
        valid_fraction
        < MIN_METRIC_COVERAGE
    ):
        return None

    valid_indices = np.flatnonzero(
        np.isfinite(rates)
    )

    if len(valid_indices) < 20:
        return None

    peak_index = int(
        valid_indices[
            np.nanargmax(
                rates[valid_indices]
            )
        ]
    )

    peak_rate = float(
        rates[peak_index]
    )

    if (
        not np.isfinite(peak_rate)
        or peak_rate <= 0
    ):
        return None

    onset_threshold = max(
        COUNTY_MIN_ONSET_RATE_DAILY,
        COUNTY_ONSET_FRACTION_OF_PEAK
        * peak_rate,
    )

    onset_index = first_consecutive_index(
        rates,
        start_index=0,
        end_index=peak_index,
        threshold=onset_threshold,
        consecutive_days=(
            COUNTY_ONSET_CONSECUTIVE_DAYS
        ),
        relation="ge",
    )

    if onset_index is None:
        onset_candidates = np.flatnonzero(
            np.isfinite(
                rates[:peak_index + 1]
            )
            & (
                rates[:peak_index + 1]
                >= onset_threshold
            )
        )

        if len(onset_candidates) == 0:
            onset_index = None
        else:
            onset_index = int(
                onset_candidates[0]
            )

    first_valid_index = int(
        valid_indices[0]
    )

    onset_left_censored = bool(
        onset_index is not None
        and onset_index <= first_valid_index
        and rates[onset_index]
        >= onset_threshold
    )

    end_threshold = max(
        COUNTY_MIN_ONSET_RATE_DAILY,
        COUNTY_END_FRACTION_OF_PEAK
        * peak_rate,
    )

    end_search_start = min(
        peak_index
        + COUNTY_MIN_DAYS_AFTER_PEAK,
        len(rates) - 1,
    )

    end_index = first_consecutive_index(
        rates,
        start_index=end_search_start,
        end_index=len(rates) - 1,
        threshold=end_threshold,
        consecutive_days=(
            COUNTY_END_CONSECUTIVE_DAYS
        ),
        relation="le",
    )

    end_right_censored = (
        end_index is None
    )

    onset_date = (
        pd.Timestamp(
            data.loc[
                onset_index,
                "DATE",
            ]
        )
        if onset_index is not None
        else pd.NaT
    )

    peak_date = pd.Timestamp(
        data.loc[
            peak_index,
            "DATE",
        ]
    )

    end_date = (
        pd.Timestamp(
            data.loc[
                end_index,
                "DATE",
            ]
        )
        if end_index is not None
        else pd.NaT
    )

    if (
        onset_index is not None
        and not onset_left_censored
        and peak_index > onset_index
    ):
        growth_rate = (
            fit_log_slope_per_week(
                rates[
                    onset_index:
                    peak_index + 1
                ],
                MIN_GROWTH_DAYS,
            )
        )
    else:
        growth_rate = np.nan

    if (
        end_index is not None
        and end_index > peak_index
    ):
        decline_slope = (
            fit_log_slope_per_week(
                rates[
                    peak_index:
                    end_index + 1
                ],
                MIN_DECLINE_DAYS,
            )
        )

        # 转为正的下降速度：值越大，下降越快
        decline_rate = (
            -decline_slope
            if np.isfinite(
                decline_slope
            )
            else np.nan
        )
    else:
        decline_rate = np.nan

    # 共同州级波期内的县级病例率曲线面积
    auc_rate = float(
        np.nansum(rates)
    )

    return {
        "STATE": str(
            data.loc[0, "STATE"]
        ),
        "FIPS": str(
            data.loc[0, "FIPS"]
        ),
        "COUNTY_NAME": (
            str(
                data.loc[
                    0,
                    "COUNTY_NAME",
                ]
            )
            if (
                "COUNTY_NAME"
                in data.columns
            )
            else ""
        ),
        "POPULATION": float(
            data.loc[
                0,
                "POPULATION",
            ]
        ),
        "SVI": float(
            data.loc[0, "SVI"]
        ),
        "VALID_RATE_FRACTION_IN_WAVE": (
            valid_fraction
        ),
        "COUNTY_ONSET_DATE": onset_date,
        "COUNTY_PEAK_DATE": peak_date,
        "COUNTY_END_DATE": end_date,
        "ONSET_LEFT_CENSORED": (
            onset_left_censored
        ),
        "END_RIGHT_CENSORED": (
            end_right_censored
        ),
        "ONSET_THRESHOLD": (
            onset_threshold
        ),
        "END_THRESHOLD": (
            end_threshold
        ),
        "PEAK_RATE_PER_100K_DAY": (
            peak_rate
        ),
        "EARLY_LOG_GROWTH_PER_WEEK": (
            growth_rate
        ),
        "DECLINE_RATE_PER_WEEK": (
            decline_rate
        ),
        "AUC_RATE_PER_100K": (
            auc_rate
        ),
    }


def build_county_metrics(
    panel: pd.DataFrame,
    state_waves: pd.DataFrame,
) -> pd.DataFrame:
    records: List[
        Dict[str, object]
    ] = []

    wave_index = (
        state_waves.set_index("STATE")
    )

    for state, state_panel in (
        panel.loc[
            panel["STATE"].isin(
                wave_index.index
            )
        ]
        .groupby("STATE")
    ):
        wave = wave_index.loc[state]

        wave_start = pd.Timestamp(
            wave["WAVE_START_DATE"]
        )

        wave_end = pd.Timestamp(
            wave["WAVE_END_DATE"]
        )

        print(
            f"提取{state}县级指标："
            f"{wave_start.date()}—"
            f"{wave_end.date()}"
        )

        for _, county_data in (
            state_panel.groupby("FIPS")
        ):
            result = (
                extract_one_county_metrics(
                    county_data,
                    wave_start,
                    wave_end,
                )
            )

            if result is not None:
                result[
                    "STATE_WAVE_START_DATE"
                ] = wave_start

                result[
                    "STATE_WAVE_PEAK_DATE"
                ] = pd.Timestamp(
                    wave[
                        "WAVE_PEAK_DATE"
                    ]
                )

                result[
                    "STATE_WAVE_END_DATE"
                ] = wave_end

                records.append(result)

    county_metrics = pd.DataFrame(
        records
    )

    if county_metrics.empty:
        raise RuntimeError(
            "没有成功提取任何县级疫情指标。"
        )

    county_metrics.to_csv(
        COUNTY_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    return county_metrics


# ============================================================
# 10. 汇总州级SVI异质性和县级疫情异质性
# ============================================================

def assign_svi_quintiles(
    data: pd.DataFrame,
) -> pd.DataFrame:
    result = data.copy()

    if len(result) < 5:
        result["SVI_GROUP"] = pd.NA
        return result

    rank = result["SVI"].rank(
        method="first"
    )

    result["SVI_GROUP"] = pd.qcut(
        rank,
        q=5,
        labels=[
            "Q1",
            "Q2",
            "Q3",
            "Q4",
            "Q5",
        ],
    ).astype("string")

    return result


def q5_q1_gap(
    data: pd.DataFrame,
    column: str,
) -> float:
    valid = data[
        ["SVI_GROUP", column]
    ].dropna()

    q1 = valid.loc[
        valid["SVI_GROUP"].eq("Q1"),
        column,
    ]

    q5 = valid.loc[
        valid["SVI_GROUP"].eq("Q5"),
        column,
    ]

    if (
        len(q1) < 2
        or len(q5) < 2
    ):
        return np.nan

    return float(
        q5.median()
        - q1.median()
    )


def build_state_heterogeneity_metrics(
    valid_info: pd.DataFrame,
    county_metrics: pd.DataFrame,
    state_waves: pd.DataFrame,
) -> pd.DataFrame:
    records: List[
        Dict[str, object]
    ] = []

    wave_index = (
        state_waves.set_index("STATE")
    )

    for state in sorted(
        set(valid_info["STATE"])
        & set(wave_index.index)
    ):
        state_info = valid_info.loc[
            valid_info["STATE"].eq(
                state
            )
        ].copy()

        n_counties = int(
            state_info["FIPS"].nunique()
        )

        if n_counties < MIN_COUNTIES:
            continue

        metrics = county_metrics.loc[
            county_metrics["STATE"].eq(
                state
            )
        ].copy()

        metrics = assign_svi_quintiles(
            metrics
        )

        svi_values = (
            state_info["SVI"]
            .to_numpy(dtype=float)
        )

        populations = (
            state_info["POPULATION"]
            .to_numpy(dtype=float)
        )

        record: Dict[str, object] = {
            "STATE": state,
            "N_VALID_COUNTIES": n_counties,
            "N_COUNTIES_WITH_METRICS": int(
                metrics["FIPS"].nunique()
            ),
            "METRIC_COUNTY_COVERAGE": (
                metrics["FIPS"].nunique()
                / n_counties
            ),
            "SVI_MEAN": float(
                np.nanmean(svi_values)
            ),
            "SVI_STD": float(
                np.nanstd(
                    svi_values,
                    ddof=1,
                )
            ),
            "SVI_IQR": float(
                np.nanquantile(
                    svi_values,
                    0.75,
                )
                - np.nanquantile(
                    svi_values,
                    0.25,
                )
            ),
            "SVI_WEIGHTED_MEAN": (
                weighted_mean(
                    svi_values,
                    populations,
                )
            ),
            "SVI_WEIGHTED_STD": (
                weighted_std(
                    svi_values,
                    populations,
                )
            ),
            "TOTAL_POPULATION": float(
                np.nansum(populations)
            ),
            "STATE_WAVE_START_DATE": (
                wave_index.loc[
                    state,
                    "WAVE_START_DATE",
                ]
            ),
            "STATE_WAVE_PEAK_DATE": (
                wave_index.loc[
                    state,
                    "WAVE_PEAK_DATE",
                ]
            ),
            "STATE_WAVE_END_DATE": (
                wave_index.loc[
                    state,
                    "WAVE_END_DATE",
                ]
            ),
        }

        if (
            "POP_DENSITY_KM2"
            in state_info.columns
        ):
            record[
                "POP_DENSITY_KM2_MEAN"
            ] = weighted_mean(
                state_info[
                    "POP_DENSITY_KM2"
                ].to_numpy(dtype=float),
                populations,
            )

        # ----------------------------------------------------
        # 起始时间异质性
        # ----------------------------------------------------
        onset = metrics.loc[
            metrics[
                "COUNTY_ONSET_DATE"
            ].notna()
            & ~metrics[
                "ONSET_LEFT_CENSORED"
            ].fillna(True)
        ].copy()

        onset_count = len(onset)

        record[
            "N_COUNTIES_ONSET"
        ] = onset_count

        if enough_metric_count(
            onset_count,
            n_counties,
        ):
            onset_days = (
                pd.to_datetime(
                    onset[
                        "COUNTY_ONSET_DATE"
                    ]
                )
                - pd.Timestamp(
                    wave_index.loc[
                        state,
                        "WAVE_START_DATE",
                    ]
                )
            ).dt.days.astype(float)

            record[
                "COUNTY_ONSET_STD_DAYS"
            ] = float(
                onset_days.std(ddof=1)
            )

            record[
                "COUNTY_ONSET_IQR_DAYS"
            ] = float(
                onset_days.quantile(0.75)
                - onset_days.quantile(0.25)
            )

            t10 = float(
                onset_days.quantile(0.10)
            )
            t50 = float(
                onset_days.quantile(0.50)
            )
            t90 = float(
                onset_days.quantile(0.90)
            )

            record["T10_DAYS"] = t10
            record["T50_DAYS"] = t50
            record["T90_DAYS"] = t90
            record[
                "T90_MINUS_T10_DAYS"
            ] = t90 - t10

        else:
            record[
                "COUNTY_ONSET_STD_DAYS"
            ] = np.nan
            record[
                "COUNTY_ONSET_IQR_DAYS"
            ] = np.nan
            record["T10_DAYS"] = np.nan
            record["T50_DAYS"] = np.nan
            record["T90_DAYS"] = np.nan
            record[
                "T90_MINUS_T10_DAYS"
            ] = np.nan

        # ----------------------------------------------------
        # 增长率异质性
        # ----------------------------------------------------
        growth = metrics[
            "EARLY_LOG_GROWTH_PER_WEEK"
        ].dropna()

        record[
            "N_COUNTIES_GROWTH"
        ] = len(growth)

        record[
            "COUNTY_GROWTH_STD"
        ] = (
            float(growth.std(ddof=1))
            if enough_metric_count(
                len(growth),
                n_counties,
            )
            else np.nan
        )

        # ----------------------------------------------------
        # 峰值时间与峰值大小异质性
        # ----------------------------------------------------
        peak = metrics.loc[
            metrics[
                "COUNTY_PEAK_DATE"
            ].notna()
            & metrics[
                "PEAK_RATE_PER_100K_DAY"
            ].notna()
        ].copy()

        peak_count = len(peak)

        record[
            "N_COUNTIES_PEAK"
        ] = peak_count

        if enough_metric_count(
            peak_count,
            n_counties,
        ):
            peak_days = (
                pd.to_datetime(
                    peak[
                        "COUNTY_PEAK_DATE"
                    ]
                )
                - pd.Timestamp(
                    wave_index.loc[
                        state,
                        "WAVE_START_DATE",
                    ]
                )
            ).dt.days.astype(float)

            peak_rates = peak[
                "PEAK_RATE_PER_100K_DAY"
            ].astype(float)

            peak_mean = float(
                peak_rates.mean()
            )

            peak_std = float(
                peak_rates.std(ddof=1)
            )

            record[
                "COUNTY_PEAK_DATE_STD_DAYS"
            ] = float(
                peak_days.std(ddof=1)
            )

            record[
                "COUNTY_PEAK_RATE_MEAN"
            ] = peak_mean

            record[
                "COUNTY_PEAK_RATE_STD"
            ] = peak_std

            record[
                "COUNTY_PEAK_RATE_CV"
            ] = (
                peak_std / peak_mean
                if peak_mean > 0
                else np.nan
            )

            record[
                "COUNTY_PEAK_RATE_IQR"
            ] = float(
                peak_rates.quantile(0.75)
                - peak_rates.quantile(0.25)
            )

        else:
            record[
                "COUNTY_PEAK_DATE_STD_DAYS"
            ] = np.nan
            record[
                "COUNTY_PEAK_RATE_MEAN"
            ] = np.nan
            record[
                "COUNTY_PEAK_RATE_STD"
            ] = np.nan
            record[
                "COUNTY_PEAK_RATE_CV"
            ] = np.nan
            record[
                "COUNTY_PEAK_RATE_IQR"
            ] = np.nan

        # ----------------------------------------------------
        # 消退时间与下降率异质性
        # ----------------------------------------------------
        end_data = metrics.loc[
            metrics[
                "COUNTY_END_DATE"
            ].notna()
            & ~metrics[
                "END_RIGHT_CENSORED"
            ].fillna(True)
        ].copy()

        end_count = len(end_data)

        record[
            "N_COUNTIES_END"
        ] = end_count

        if enough_metric_count(
            end_count,
            n_counties,
        ):
            end_days = (
                pd.to_datetime(
                    end_data[
                        "COUNTY_END_DATE"
                    ]
                )
                - pd.Timestamp(
                    wave_index.loc[
                        state,
                        "WAVE_START_DATE",
                    ]
                )
            ).dt.days.astype(float)

            record[
                "COUNTY_END_STD_DAYS"
            ] = float(
                end_days.std(ddof=1)
            )

            record[
                "COUNTY_END_IQR_DAYS"
            ] = float(
                end_days.quantile(0.75)
                - end_days.quantile(0.25)
            )

        else:
            record[
                "COUNTY_END_STD_DAYS"
            ] = np.nan
            record[
                "COUNTY_END_IQR_DAYS"
            ] = np.nan

        decline = metrics[
            "DECLINE_RATE_PER_WEEK"
        ].dropna()

        record[
            "N_COUNTIES_DECLINE"
        ] = len(decline)

        record[
            "COUNTY_DECLINE_STD"
        ] = (
            float(
                decline.std(ddof=1)
            )
            if enough_metric_count(
                len(decline),
                n_counties,
            )
            else np.nan
        )

        # ----------------------------------------------------
        # 高SVI组Q5 - 低SVI组Q1
        # ----------------------------------------------------
        if "SVI_GROUP" in metrics.columns:
            onset_gap_data = (
                metrics.loc[
                    metrics[
                        "COUNTY_ONSET_DATE"
                    ].notna()
                    & ~metrics[
                        "ONSET_LEFT_CENSORED"
                    ].fillna(True)
                ]
                .copy()
            )

            if not onset_gap_data.empty:
                onset_gap_data[
                    "ONSET_DAY"
                ] = (
                    pd.to_datetime(
                        onset_gap_data[
                            "COUNTY_ONSET_DATE"
                        ]
                    )
                    - pd.Timestamp(
                        wave_index.loc[
                            state,
                            "WAVE_START_DATE",
                        ]
                    )
                ).dt.days

                record[
                    "Q5_Q1_ONSET_GAP_DAYS"
                ] = q5_q1_gap(
                    onset_gap_data,
                    "ONSET_DAY",
                )
            else:
                record[
                    "Q5_Q1_ONSET_GAP_DAYS"
                ] = np.nan

            record[
                "Q5_Q1_GROWTH_GAP"
            ] = q5_q1_gap(
                metrics,
                "EARLY_LOG_GROWTH_PER_WEEK",
            )

            record[
                "Q5_Q1_PEAK_RATE_GAP"
            ] = q5_q1_gap(
                metrics,
                "PEAK_RATE_PER_100K_DAY",
            )

            record[
                "Q5_Q1_AUC_GAP"
            ] = q5_q1_gap(
                metrics,
                "AUC_RATE_PER_100K",
            )

            end_gap_data = (
                metrics.loc[
                    metrics[
                        "COUNTY_END_DATE"
                    ].notna()
                    & ~metrics[
                        "END_RIGHT_CENSORED"
                    ].fillna(True)
                ]
                .copy()
            )

            if not end_gap_data.empty:
                end_gap_data["END_DAY"] = (
                    pd.to_datetime(
                        end_gap_data[
                            "COUNTY_END_DATE"
                        ]
                    )
                    - pd.Timestamp(
                        wave_index.loc[
                            state,
                            "WAVE_START_DATE",
                        ]
                    )
                ).dt.days

                record[
                    "Q5_Q1_END_GAP_DAYS"
                ] = q5_q1_gap(
                    end_gap_data,
                    "END_DAY",
                )
            else:
                record[
                    "Q5_Q1_END_GAP_DAYS"
                ] = np.nan

        records.append(record)

    state_metrics = pd.DataFrame(
        records
    )

    if len(state_metrics) < 8:
        raise RuntimeError(
            f"成功汇总州级指标的州只有"
            f"{len(state_metrics)}个。"
        )

    state_metrics = state_metrics.sort_values(
        "SVI_STD"
    ).reset_index(drop=True)

    state_metrics.to_csv(
        STATE_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    return state_metrics


# ============================================================
# 11. 相关分析与绘图
# ============================================================

PRIMARY_METRICS = [
    (
        "COUNTY_ONSET_STD_DAYS",
        "县级疫情起始时间标准差（天）",
    ),
    (
        "T90_MINUS_T10_DAYS",
        "州内扩散时长 T90−T10（天）",
    ),
    (
        "COUNTY_PEAK_RATE_CV",
        "县级峰值病例率变异系数",
    ),
    (
        "COUNTY_END_STD_DAYS",
        "县级疫情结束时间标准差（天）",
    ),
]

Q5_Q1_METRICS = [
    (
        "Q5_Q1_ONSET_GAP_DAYS",
        "Q5−Q1起始时间差（天）",
    ),
    (
        "Q5_Q1_GROWTH_GAP",
        "Q5−Q1早期增长率差（每周）",
    ),
    (
        "Q5_Q1_PEAK_RATE_GAP",
        "Q5−Q1峰值病例率差",
    ),
    (
        "Q5_Q1_AUC_GAP",
        "Q5−Q1波期累计病例率差",
    ),
]


def calculate_correlations(
    data: pd.DataFrame,
) -> pd.DataFrame:
    records: List[
        Dict[str, object]
    ] = []

    all_metrics = (
        PRIMARY_METRICS
        + Q5_Q1_METRICS
        + [
            (
                "COUNTY_GROWTH_STD",
                "县级增长率标准差",
            ),
            (
                "COUNTY_PEAK_DATE_STD_DAYS",
                "县级峰值日期标准差",
            ),
            (
                "COUNTY_DECLINE_STD",
                "县级下降率标准差",
            ),
        ]
    )

    for x_column, x_label in [
        ("SVI_STD", "州内SVI标准差"),
        ("SVI_IQR", "州内SVI四分位距"),
        (
            "SVI_WEIGHTED_STD",
            "人口加权SVI标准差",
        ),
    ]:
        for y_column, y_label in all_metrics:
            if y_column not in data.columns:
                continue

            pair = data[
                [x_column, y_column]
            ].dropna()

            x = pair[
                x_column
            ].to_numpy(dtype=float)

            y = pair[
                y_column
            ].to_numpy(dtype=float)

            pearson_r, pearson_p = (
                safe_correlation(
                    x,
                    y,
                    "pearson",
                )
            )

            spearman_rho, spearman_p = (
                safe_correlation(
                    x,
                    y,
                    "spearman",
                )
            )

            records.append({
                "X_VARIABLE": x_column,
                "X_LABEL": x_label,
                "Y_VARIABLE": y_column,
                "Y_LABEL": y_label,
                "N_STATES": len(pair),
                "PEARSON_R": pearson_r,
                "PEARSON_P": pearson_p,
                "SPEARMAN_RHO": (
                    spearman_rho
                ),
                "SPEARMAN_P": (
                    spearman_p
                ),
            })

    result = pd.DataFrame(records)

    result.to_csv(
        CORRELATION_FILE,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    return result


def draw_scatter_panel(
    axis: plt.Axes,
    data: pd.DataFrame,
    y_column: str,
    y_label: str,
    title: str,
    draw_zero_line: bool = False,
) -> None:
    pair = data[
        ["STATE", "SVI_STD", y_column]
    ].dropna()

    x = pair[
        "SVI_STD"
    ].to_numpy(dtype=float)

    y = pair[
        y_column
    ].to_numpy(dtype=float)

    axis.scatter(
        x,
        y,
        s=58,
        alpha=0.86,
        edgecolors="black",
        linewidths=0.45,
    )

    if draw_zero_line:
        axis.axhline(
            0,
            linestyle=":",
            linewidth=1.1,
        )

    if ANNOTATE_STATES:
        for _, row in pair.iterrows():
            axis.annotate(
                str(row["STATE"]),
                (
                    row["SVI_STD"],
                    row[y_column],
                ),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
            )

    if (
        len(pair) >= 3
        and np.unique(x).size >= 2
    ):
        slope, intercept = np.polyfit(
            x,
            y,
            1,
        )

        x_line = np.linspace(
            x.min(),
            x.max(),
            200,
        )

        y_line = (
            intercept
            + slope * x_line
        )

        axis.plot(
            x_line,
            y_line,
            linestyle="--",
            linewidth=1.6,
            label="线性拟合",
        )

        fitted = (
            intercept
            + slope * x
        )

        residual = y - fitted

        if len(x) > 2:
            residual_std = np.sqrt(
                np.sum(residual ** 2)
                / (len(x) - 2)
            )

            x_mean = x.mean()

            sxx = np.sum(
                (x - x_mean) ** 2
            )

            if sxx > 0:
                se_line = (
                    residual_std
                    * np.sqrt(
                        1.0 / len(x)
                        + (
                            x_line
                            - x_mean
                        ) ** 2
                        / sxx
                    )
                )

                critical = (
                    stats.t.ppf(
                        0.975,
                        df=len(x) - 2,
                    )
                    if stats is not None
                    else 1.96
                )

                axis.fill_between(
                    x_line,
                    y_line
                    - critical * se_line,
                    y_line
                    + critical * se_line,
                    alpha=0.18,
                    label="95%置信区间",
                )

    pearson_r, pearson_p = (
        safe_correlation(
            x,
            y,
            "pearson",
        )
    )

    spearman_rho, spearman_p = (
        safe_correlation(
            x,
            y,
            "spearman",
        )
    )

    axis.text(
        0.02,
        0.98,
        (
            f"N = {len(pair)}\n"
            f"Pearson r = "
            f"{format_number(pearson_r)}, "
            f"p = "
            f"{format_number(pearson_p)}\n"
            f"Spearman ρ = "
            f"{format_number(spearman_rho)}, "
            f"p = "
            f"{format_number(spearman_p)}"
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.87,
        },
    )

    axis.set_title(title)
    axis.set_xlabel(
        "州内县级SVI标准差"
    )
    axis.set_ylabel(y_label)
    axis.grid(alpha=0.25)

    handles, labels = (
        axis.get_legend_handles_labels()
    )

    if handles:
        axis.legend(loc="best")


def plot_two_by_two(
    data: pd.DataFrame,
    metrics: List[
        Tuple[str, str]
    ],
    figure_title: str,
    output_path: Path,
    draw_zero_line: bool,
) -> None:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE,
    )

    panel_letters = [
        "A", "B", "C", "D"
    ]

    for axis, letter, (
        y_column,
        y_label,
    ) in zip(
        axes.ravel(),
        panel_letters,
        metrics,
    ):
        draw_scatter_panel(
            axis,
            data,
            y_column,
            y_label,
            f"({letter}) {y_label}",
            draw_zero_line=(
                draw_zero_line
            ),
        )

    figure.suptitle(
        figure_title,
        fontsize=16,
        y=0.985,
    )

    figure.text(
        0.5,
        0.012,
        (
            f"研究期："
            f"{ANALYSIS_START.date()}—"
            f"{ANALYSIS_END.date()}；"
            f"州至少{MIN_COUNTIES}个有效县；"
            f"日病例率使用"
            f"{MOVING_AVERAGE_DAYS}日居中移动平均。"
        ),
        ha="center",
        va="bottom",
        fontsize=10,
    )

    figure.tight_layout(
        rect=[
            0.02,
            0.04,
            0.99,
            0.96,
        ]
    )

    figure.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# 12. 主程序
# ============================================================

def main() -> None:
    configure_matplotlib()

    print("=" * 80)
    print(
        "州内SVI标准差与"
        "县级疫情过程异质性"
    )
    print("=" * 80)
    print(f"原数据目录：{RAW_DIR}")

    info, detected = (
        load_county_info()
    )

    daily, covid_file = (
        load_daily_cases()
    )

    panel, valid_info = (
        build_county_day_panel(
            info,
            daily,
        )
    )

    print(
        f"COUNTY_INFO有效县："
        f"{len(info):,}"
    )

    print(
        f"满足日数据完整度的县："
        f"{len(valid_info):,}"
    )

    common_config = UnifiedScreeningConfig(
        peak_search_start=PEAK_SEARCH_START,
        peak_search_end=PEAK_SEARCH_END,
        min_stage_counties=MIN_COUNTIES,
        seed_min_increase_daily=COMMON_SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=COMMON_SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=COMMON_SEED_CONSECUTIVE_DAYS,
        early_start_day=COMMON_EARLY_START_DAY,
        early_end_day=COMMON_EARLY_END_DAY,
        late_start_day_after_peak=COMMON_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=COMMON_LATE_END_DAY_AFTER_PEAK,
    )
    common_cohort = build_unified_state_cohort(
        panel=panel,
        valid_info=valid_info,
        rate_column="COUNTY_RATE_MA7",
        config=common_config,
    )
    stage_county_file, valid_county_file, common_state_file = save_unified_state_cohort(
        common_cohort,
        OUTPUT_DIR,
    )

    # 只统一州范围；州级波期、县级指标和SVI均使用共同州内全部基础有效县。
    panel = common_cohort.valid_panel
    valid_info = common_cohort.valid_info

    print(
        f"共同州内基础有效县："
        f"{valid_info['FIPS'].nunique():,}"
    )
    print(
        f"共同分析州："
        f"{valid_info['STATE'].nunique()}"
    )

    state_daily = build_state_daily(
        panel,
        valid_info,
    )

    state_waves = detect_state_waves(
        state_daily,
        valid_info,
    )

    print(
        f"成功识别共同波期的州："
        f"{len(state_waves)}"
    )

    county_metrics = (
        build_county_metrics(
            panel,
            state_waves,
        )
    )

    print(
        f"成功提取县级指标的县："
        f"{county_metrics['FIPS'].nunique():,}"
    )

    state_metrics = (
        build_state_heterogeneity_metrics(
            valid_info,
            county_metrics,
            state_waves,
        )
    )

    calculate_correlations(
        state_metrics
    )

    plot_two_by_two(
        state_metrics,
        PRIMARY_METRICS,
        (
            "州内SVI异质性与"
            "县级疫情过程异质性"
        ),
        CORE_FIGURE,
        draw_zero_line=False,
    )

    plot_two_by_two(
        state_metrics,
        Q5_Q1_METRICS,
        (
            "州内SVI异质性与"
            "高低SVI县组疫情差异"
        ),
        Q5_Q1_FIGURE,
        draw_zero_line=True,
    )

    README_FILE.write_text(
        "\n".join([
            "州内SVI标准差与县级疫情过程异质性",
            "=" * 72,
            f"COUNTY_INFO：{COUNTY_INFO_FILE}",
            f"COVID日数据：{covid_file}",
            f"识别SVI字段：{detected['SVI']}",
            "",
            f"完整处理期：{ANALYSIS_START.date()}—{ANALYSIS_END.date()}",
            f"州峰值搜索：{PEAK_SEARCH_START.date()}—{PEAK_SEARCH_END.date()}",
            f"州有效县下限：{MIN_COUNTIES}",
            f"县有效日比例下限：{MIN_COUNTY_VALID_DAY_FRACTION:.0%}",
            f"指标县覆盖率下限：{MIN_METRIC_COVERAGE:.0%}",
            f"指标最少县数：{MIN_METRIC_COUNTIES}",
            "",
            "主图四个指标：",
            "A COUNTY_ONSET_STD_DAYS：州内县级起始时间标准差。",
            "B T90_MINUS_T10_DAYS：10%到90%县进入疫情的时间差。",
            "C COUNTY_PEAK_RATE_CV：县级峰值病例率标准差/均值。",
            "D COUNTY_END_STD_DAYS：州内县级疫情结束时间标准差。",
            "",
            "Q5-Q1图解释：",
            "Q5为州内高SVI县组，Q1为低SVI县组。",
            "起始时间差<0：高SVI组更早开始。",
            "增长率差>0：高SVI组增长更快。",
            "峰值差>0：高SVI组峰值病例率更高。",
            "AUC差>0：高SVI组波期累计病例率更高。",
            "",
            "重要说明：",
            "四个程序只统一共同州名单；本程序使用共同州内全部基础有效县。",
            "每个州先识别共同波期，同一州所有县在相同时间窗口内比较。",
            "县级峰值CV用于跨州比较峰值大小的相对离散程度。",
            "若某州某项指标缺失，通常是可识别该指标的县数不足。",
        ]),
        encoding="utf-8-sig",
    )

    print("\n处理完成")
    print(
        f"州级结果数："
        f"{len(state_metrics)}"
    )
    print(
        f"输出目录：{OUTPUT_DIR}"
    )
    print(
        f"核心图：{CORE_FIGURE}"
    )
    print(
        f"Q5-Q1图：{Q5_Q1_FIGURE}"
    )
    print(
        f"共同阶段完整县名单：{stage_county_file}"
    )
    print(
        f"共同州基础有效县名单：{valid_county_file}"
    )
    print(
        f"共同州名单：{common_state_file}"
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
            str(exc),
            file=sys.stderr,
        )
        raise
