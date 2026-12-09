# -*- coding: utf-8 -*-
"""
州内县级SVI标准差与2021年夏秋COVID-19暴发时间：播种校正版

本程序只输出两个独立PNG图：

1. 州内县级SVI标准差 vs 暴发时间－播种代理时间
2. 州内县级SVI标准差 vs 暴发日距2021-06-15的天数

推荐放置位置：
日数据/
├─ 50州日处理/
│  └─ SVI标准差_播种校正_双图版.py
└─ 日原数据/
   ├─ COUNTY_INFO.csv
   ├─ us-counties.csv
   └─ us-counties-2020.csv ... us-counties-2023.csv

说明
----
NYT的cases为累计病例，本程序先按县差分得到日新增病例，再汇总为州级
每10万人日新增病例率，并计算7日移动平均。

真实的病毒输入时间无法从病例表中直接观测，因此本程序使用“播种代理日”：
在主峰前找到波前谷值；谷值之后，病例率首次连续7天高于
“谷值 + max(1例/10万人/周折算日值, 峰谷振幅的3%)”，且该7天趋势为正，
将第1天定义为播种代理日。

暴发日沿用参考代码的定义：
病例率首次连续14天不低于
max(10例/10万人/周折算日值, 主峰值的10%)。

因此：
暴发延迟 = 暴发日 - 播种代理日

注意：播种代理日是病例曲线中的可观测代理，不等于病毒真实进入日期。

新版口径：四个程序只统一共同州名单；本程序的SVI和州级病例率均使用共同州内全部基础有效县。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import sys
from pathlib import Path
from typing import List, Optional, Tuple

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
# 1. 参数
# ============================================================

# 为了寻找夏秋波之前的谷值，数据读取时间早于6月15日
DATA_START = pd.Timestamp("2021-06-15")
DATA_END = pd.Timestamp("2021-12-31")

# 第二幅图使用的统一日历参照日
REFERENCE_DATE = pd.Timestamp("2021-06-15")

# 各州2021年夏秋主要峰值搜索窗口
PEAK_SEARCH_START = pd.Timestamp("2021-07-01")
PEAK_SEARCH_END = pd.Timestamp("2021-11-15")

# 至少多少个有效县的州才进入分析
MIN_COUNTIES = 10

# 一个县在研究期内至少有多少比例的有效日新增病例
MIN_COUNTY_VALID_DAY_FRACTION = 0.50

# 州级某日的有效人口覆盖率下限
MIN_STATE_POPULATION_COVERAGE = 0.90

# 州级病例率平滑
MOVING_AVERAGE_DAYS = 7
ROLLING_CENTERED = True
ROLLING_MIN_PERIODS = 4

# ------------------------------------------------------------
# 播种代理日参数
# ------------------------------------------------------------
# 播种阈值 = 波前谷值 + max(下面的绝对增量, 峰谷振幅×比例)
SEED_MIN_INCREASE_DAILY = 1.0 / 7.0
SEED_FRACTION_OF_AMPLITUDE = 0.03
SEED_CONSECUTIVE_DAYS = 7

# 四个程序共同筛选使用的完整窗口：0—27天，共28天
COMMON_EARLY_START_DAY = 0
COMMON_EARLY_END_DAY = 27
COMMON_LATE_START_DAY_AFTER_PEAK = 0
COMMON_LATE_END_DAY_AFTER_PEAK = 27

# ------------------------------------------------------------
# 暴发日参数：与参考代码保持一致
# ------------------------------------------------------------
MIN_OUTBREAK_RATE_DAILY = 10.0 / 7.0
OUTBREAK_FRACTION_OF_PEAK = 0.10
OUTBREAK_CONSECUTIVE_DAYS = 14

# 默认优先总体SVI；固定字段时可改为 "SVI_THEME1" 等
FORCE_SVI_COLUMN: Optional[str] = None

# 负日新增病例的处理方式："nan" 或 "zero"
NEGATIVE_DAILY_CASE_POLICY = "nan"

ANNOTATE_STATES = True
FIGSIZE = (9.2, 7.0)
DPI = 300


# ============================================================
# 2. 路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

RAW_DIR_CANDIDATES = [_COUNTRY_DIR / "data/raw/daily"]
RAW_DIR = _COUNTRY_DIR / "data/raw/daily"

COUNTY_INFO_FILE = _COUNTRY_DIR / "data/plot_inputs/COUNTY_INFO.csv"
ALL_COVID_FILE = _COUNTRY_DIR / "data/raw/daily/us-counties.csv"
YEARLY_COVID_FILES = [_COUNTRY_DIR / f"data/raw/daily/us-counties-{year}.csv" for year in range(2020, 2024)]

# 新建独立目录；本程序只在其中写入两个PNG
OUTPUT_DIR = (
    SCRIPT_DIR
    / f"13_SVI标准差_播种校正_州名单统一_阶段县至少{MIN_COUNTIES}"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_DELAY = OUTPUT_DIR / "01_SVI标准差_暴发减播种延迟.png"
FIG_CALENDAR = OUTPUT_DIR / "02_SVI标准差_暴发日距6月15日.png"
STATE_METRICS_CSV = OUTPUT_DIR / "03_共同州播种与暴发指标.csv"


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
    "FIPS", "fips", "GEOID", "COUNTY_FIPS", "county_fips"
]
STATE_ABBR_ALIASES = [
    "ST_ABBR", "STATE_ABBR", "State Abbreviation", "ST"
]
POPULATION_ALIASES = [
    "POPULATION_2019", "population_2019", "POPULATION", "population",
    "Population", "POPESTIMATE2019", "POP_2019", "POP", "pop",
]
SVI_ALIASES = [
    "SVI_TOTAL", "RPL_THEMES", "SVI_OVERALL", "SVI",
    "SVI_THEME1", "RPL_THEME1", "svi", "rpl_themes",
]


# ============================================================
# 4. 通用工具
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
    for encoding in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                dtype=dtype,
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法读取CSV：{path}")


def find_column(
    df: pd.DataFrame,
    aliases: List[str],
    label: str,
) -> str:
    mapping = {
        str(column).strip().lower(): str(column)
        for column in df.columns
    }

    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]

    raise KeyError(
        f"无法识别{label}字段；当前字段：{list(df.columns)}"
    )


def normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).astype("Int64")

    return numeric.astype("string").str.zfill(5)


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


# ============================================================
# 5. 读取县级人口和SVI
# ============================================================

def load_county_info() -> Tuple[pd.DataFrame, str]:
    if not COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(
            f"没有找到县信息文件：{COUNTY_INFO_FILE}"
        )

    raw = read_csv_safely(COUNTY_INFO_FILE)

    fips_col = find_column(raw, FIPS_ALIASES, "FIPS")
    state_col = find_column(raw, STATE_ABBR_ALIASES, "州缩写")
    population_col = find_column(
        raw,
        POPULATION_ALIASES,
        "人口",
    )

    if FORCE_SVI_COLUMN is not None:
        if FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(
                f"指定的SVI字段不存在：{FORCE_SVI_COLUMN}"
            )
        svi_col = FORCE_SVI_COLUMN
    else:
        svi_col = find_column(raw, SVI_ALIASES, "SVI")

    info = raw[
        [fips_col, state_col, population_col, svi_col]
    ].rename(
        columns={
            fips_col: "FIPS",
            state_col: "STATE",
            population_col: "POPULATION",
            svi_col: "SVI",
        }
    ).copy()

    info["FIPS"] = normalize_fips(info["FIPS"])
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

    # CDC SVI中负值通常表示缺失
    info.loc[info["SVI"] < 0, "SVI"] = np.nan

    info = info.loc[
        info["FIPS"].notna()
        & info["STATE"].isin(US_50_STATES)
        & info["POPULATION"].gt(0)
        & info["SVI"].notna()
    ].copy()

    info = (
        info.sort_values("FIPS")
        .drop_duplicates("FIPS", keep="first")
        .reset_index(drop=True)
    )

    return info, svi_col


# ============================================================
# 6. 读取NYT累计病例并计算日新增病例
# ============================================================

def load_daily_cases() -> pd.DataFrame:
    if ALL_COVID_FILE.exists():
        files = [ALL_COVID_FILE]
    else:
        files = [
            path
            for path in YEARLY_COVID_FILES
            if path.exists()
        ]

    if not files:
        raise FileNotFoundError(
            "没有找到us-counties.csv，也没有找到"
            "us-counties-2020.csv至us-counties-2023.csv。"
        )

    parts = []

    for path in files:
        print(f"读取疫情文件：{path.name}")

        raw = read_csv_safely(
            path,
            dtype={"fips": "string"},
        )

        required = {"date", "fips", "cases"}
        missing = required - set(raw.columns)

        if missing:
            raise KeyError(
                f"{path.name}缺少字段：{missing}"
            )

        parts.append(
            raw[["date", "fips", "cases"]].copy()
        )

    data = pd.concat(parts, ignore_index=True)

    data["DATE"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    )
    data["FIPS"] = normalize_fips(data["fips"])
    data["CUMULATIVE_CASES"] = pd.to_numeric(
        data["cases"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["DATE", "FIPS", "CUMULATIVE_CASES"]
    )

    data = (
        data.groupby(["FIPS", "DATE"], as_index=False)
        .agg(CUMULATIVE_CASES=("CUMULATIVE_CASES", "max"))
        .sort_values(["FIPS", "DATE"])
    )

    data["DAY_GAP"] = (
        data.groupby("FIPS")["DATE"]
        .diff()
        .dt.days
    )

    data["DAILY_CASES"] = (
        data.groupby("FIPS")["CUMULATIVE_CASES"]
        .diff()
    )

    # 间隔不是1天时，差值可能代表多日累计补报
    data.loc[
        data["DAY_GAP"] != 1,
        "DAILY_CASES",
    ] = np.nan

    if NEGATIVE_DAILY_CASE_POLICY == "nan":
        data.loc[
            data["DAILY_CASES"] < 0,
            "DAILY_CASES",
        ] = np.nan
    elif NEGATIVE_DAILY_CASE_POLICY == "zero":
        data["DAILY_CASES"] = (
            data["DAILY_CASES"].clip(lower=0)
        )
    else:
        raise ValueError(
            "NEGATIVE_DAILY_CASE_POLICY只能是'nan'或'zero'"
        )

    data = data.loc[
        data["DATE"].between(
            DATA_START,
            DATA_END,
            inclusive="both",
        )
    ].copy()

    return data[["FIPS", "DATE", "DAILY_CASES"]]


# ============================================================
# 7. 构造完整县—日面板并筛选有效县
# ============================================================

def prepare_county_day_panel(
    info: pd.DataFrame,
    daily: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range(
        DATA_START,
        DATA_END,
        freq="D",
    )

    full_index = pd.MultiIndex.from_product(
        [info["FIPS"].tolist(), dates],
        names=["FIPS", "DATE"],
    )

    panel = (
        daily.set_index(["FIPS", "DATE"])["DAILY_CASES"]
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
        panel.groupby("FIPS")["DAILY_CASES"]
        .apply(lambda values: values.notna().mean())
        .rename("VALID_DAY_FRACTION")
        .reset_index()
    )

    valid_info = info.merge(
        valid_fraction,
        on="FIPS",
        how="left",
    )

    valid_info = valid_info.loc[
        valid_info["VALID_DAY_FRACTION"]
        >= MIN_COUNTY_VALID_DAY_FRACTION
    ].copy()

    panel = panel.loc[
        panel["FIPS"].isin(valid_info["FIPS"])
    ].copy()

    panel["CASE_RATE_PER_100K_DAY"] = (
        panel["DAILY_CASES"]
        / panel["POPULATION"]
        * 100000.0
    )
    panel = panel.sort_values(["FIPS", "DATE"])
    panel["CASE_RATE_MA7"] = (
        panel.groupby("FIPS")["CASE_RATE_PER_100K_DAY"]
        .transform(
            lambda values: values.rolling(
                MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    return panel, valid_info


# ============================================================
# 8. 计算州内SVI标准差和州级日病例率
# ============================================================

def build_state_tables(
    panel: pd.DataFrame,
    valid_info: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    state_svi = (
        valid_info.groupby("STATE", as_index=False)
        .agg(
            N_COUNTIES=("FIPS", "nunique"),
            SVI_MEAN=("SVI", "mean"),
            SVI_STD=("SVI", lambda values: values.std(ddof=1)),
            TOTAL_POPULATION=("POPULATION", "sum"),
        )
    )

    state_svi = state_svi.loc[
        state_svi["N_COUNTIES"] >= MIN_COUNTIES
    ].copy()

    if len(state_svi) < 8:
        raise RuntimeError(
            f"有效县数至少{MIN_COUNTIES}的州只有"
            f"{len(state_svi)}个，无法进行稳定分析。"
        )

    valid_states = set(state_svi["STATE"])

    work = panel.loc[
        panel["STATE"].isin(valid_states)
    ].copy()

    work["VALID_POPULATION"] = np.where(
        work["DAILY_CASES"].notna(),
        work["POPULATION"],
        0.0,
    )

    work["CASES_FOR_SUM"] = (
        work["DAILY_CASES"].fillna(0.0)
    )

    state_daily = (
        work.groupby(["STATE", "DATE"], as_index=False)
        .agg(
            DAILY_CASES=("CASES_FOR_SUM", "sum"),
            POPULATION_COVERED=("VALID_POPULATION", "sum"),
        )
    )

    total_population = (
        state_svi.set_index("STATE")["TOTAL_POPULATION"]
    )

    state_daily["TOTAL_POPULATION"] = (
        state_daily["STATE"].map(total_population)
    )

    state_daily["POPULATION_COVERAGE"] = (
        state_daily["POPULATION_COVERED"]
        / state_daily["TOTAL_POPULATION"]
    )

    state_daily["CASE_RATE_PER_100K_DAY"] = (
        state_daily["DAILY_CASES"]
        / state_daily["POPULATION_COVERED"]
        * 100000.0
    )

    state_daily.loc[
        state_daily["POPULATION_COVERAGE"]
        < MIN_STATE_POPULATION_COVERAGE,
        "CASE_RATE_PER_100K_DAY",
    ] = np.nan

    state_daily = state_daily.sort_values(
        ["STATE", "DATE"]
    )

    state_daily["CASE_RATE_MA7"] = (
        state_daily.groupby("STATE")[
            "CASE_RATE_PER_100K_DAY"
        ]
        .transform(
            lambda values: values.rolling(
                MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    return state_svi, state_daily


# ============================================================
# 9. 识别播种代理日和暴发日
# ============================================================

def find_seed_proxy_index(
    rates: np.ndarray,
    peak_index: int,
) -> Tuple[Optional[int], Optional[int], float, str]:
    """
    返回：
    seed_index, trough_index, seed_threshold, method

    播种代理日识别：
    1. 在主峰前寻找波前谷值；
    2. 谷值以后，病例率首次连续7天超过播种阈值；
    3. 同时要求该7天线性斜率为正。
    """
    pre_peak_rates = rates[:peak_index + 1]

    valid_indices = np.flatnonzero(
        np.isfinite(pre_peak_rates)
    )

    if len(valid_indices) < 21:
        return None, None, np.nan, "峰前有效数据不足"

    # 至少给暴发识别保留14天，因此谷值不在峰值最后13天寻找
    latest_trough_index = max(
        valid_indices[0],
        peak_index - OUTBREAK_CONSECUTIVE_DAYS,
    )

    trough_candidates = valid_indices[
        valid_indices <= latest_trough_index
    ]

    if len(trough_candidates) == 0:
        return None, None, np.nan, "没有有效谷值候选"

    candidate_rates = rates[trough_candidates]
    minimum_rate = np.nanmin(candidate_rates)

    # 若多个日期达到相同最低值，取最后一个，更接近本轮波开始前谷底
    near_minimum = trough_candidates[
        np.isclose(
            rates[trough_candidates],
            minimum_rate,
            rtol=1e-10,
            atol=1e-10,
        )
    ]

    trough_index = int(near_minimum[-1])
    trough_rate = float(rates[trough_index])
    peak_rate = float(rates[peak_index])

    amplitude = max(0.0, peak_rate - trough_rate)

    seed_threshold = (
        trough_rate
        + max(
            SEED_MIN_INCREASE_DAILY,
            SEED_FRACTION_OF_AMPLITUDE * amplitude,
        )
    )

    n_days = SEED_CONSECUTIVE_DAYS

    for start_index in range(
        trough_index,
        max(trough_index, peak_index - n_days + 2),
    ):
        segment = rates[
            start_index:start_index + n_days
        ]

        if (
            len(segment) == n_days
            and np.all(np.isfinite(segment))
            and np.all(segment >= seed_threshold)
        ):
            x = np.arange(n_days, dtype=float)
            slope = float(np.polyfit(x, segment, 1)[0])

            if slope > 0:
                return (
                    start_index,
                    trough_index,
                    seed_threshold,
                    "谷值后持续上升",
                )

    # 回退：谷值后首次达到阈值
    candidates = np.flatnonzero(
        np.isfinite(
            rates[trough_index:peak_index + 1]
        )
        & (
            rates[trough_index:peak_index + 1]
            >= seed_threshold
        )
    )

    if len(candidates):
        return (
            int(candidates[0] + trough_index),
            trough_index,
            seed_threshold,
            "首次达到播种阈值回退",
        )

    # 再回退：直接使用波前谷值作为播种代理
    return (
        trough_index,
        trough_index,
        seed_threshold,
        "谷值回退",
    )


def find_outbreak_index(
    rates: np.ndarray,
    dates: pd.Series,
    peak_index: int,
    seed_index: int,
    threshold: float,
) -> Optional[int]:
    """
    暴发日：
    从max(2021-06-15, 播种代理日)开始搜索，
    首次连续14天不低于暴发阈值。
    """
    reference_candidates = np.flatnonzero(
        dates.ge(REFERENCE_DATE).to_numpy()
    )

    if len(reference_candidates) == 0:
        return None

    search_start = max(
        int(reference_candidates[0]),
        seed_index,
    )

    n_days = OUTBREAK_CONSECUTIVE_DAYS

    for start_index in range(
        search_start,
        max(search_start, peak_index - n_days + 2),
    ):
        segment = rates[
            start_index:start_index + n_days
        ]

        if (
            len(segment) == n_days
            and np.all(np.isfinite(segment))
            and np.all(segment >= threshold)
        ):
            return start_index

    # 回退：搜索区间内首次达到阈值
    candidates = np.flatnonzero(
        np.isfinite(rates[search_start:peak_index + 1])
        & (
            rates[search_start:peak_index + 1]
            >= threshold
        )
    )

    if len(candidates):
        return int(candidates[0] + search_start)

    return None


def extract_state_timing(
    state_data: pd.DataFrame,
) -> Optional[dict]:
    data = (
        state_data.sort_values("DATE")
        .reset_index(drop=True)
    )

    if len(data) < 90:
        return None

    dates = data["DATE"]
    rates = data["CASE_RATE_MA7"].to_numpy(dtype=float)

    peak_mask = (
        dates.between(
            PEAK_SEARCH_START,
            PEAK_SEARCH_END,
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )

    peak_candidates = np.flatnonzero(peak_mask)

    if len(peak_candidates) < 30:
        return None

    peak_index = int(
        peak_candidates[
            np.nanargmax(rates[peak_candidates])
        ]
    )

    peak_rate = float(rates[peak_index])

    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None

    (
        seed_index,
        trough_index,
        seed_threshold,
        seed_method,
    ) = find_seed_proxy_index(
        rates=rates,
        peak_index=peak_index,
    )

    if seed_index is None or trough_index is None:
        return None

    outbreak_threshold = max(
        MIN_OUTBREAK_RATE_DAILY,
        OUTBREAK_FRACTION_OF_PEAK * peak_rate,
    )

    outbreak_index = find_outbreak_index(
        rates=rates,
        dates=dates,
        peak_index=peak_index,
        seed_index=seed_index,
        threshold=outbreak_threshold,
    )

    if outbreak_index is None:
        return None

    # 播种必须不晚于暴发
    if seed_index > outbreak_index:
        return None

    seed_date = pd.Timestamp(
        data.loc[seed_index, "DATE"]
    )
    trough_date = pd.Timestamp(
        data.loc[trough_index, "DATE"]
    )
    outbreak_date = pd.Timestamp(
        data.loc[outbreak_index, "DATE"]
    )
    peak_date = pd.Timestamp(
        data.loc[peak_index, "DATE"]
    )

    # 如果暴发日落在统一搜索起点，且该日已经高于阈值，
    # 表示真实暴发可能发生在6月15日之前，视为左删失并排除
    reference_index_candidates = np.flatnonzero(
        dates.ge(REFERENCE_DATE).to_numpy()
    )

    reference_index = (
        int(reference_index_candidates[0])
        if len(reference_index_candidates)
        else 0
    )

    outbreak_left_censored = bool(
        outbreak_index <= reference_index
        and np.isfinite(rates[outbreak_index])
        and rates[outbreak_index] >= outbreak_threshold
    )

    if outbreak_left_censored:
        return None

    # 如果波前谷值正好落在数据读取第一批有效日附近，
    # 播种代理可能仍然左删失，排除该州
    first_valid_indices = np.flatnonzero(
        np.isfinite(rates[:peak_index + 1])
    )

    first_valid_index = (
        int(first_valid_indices[0])
        if len(first_valid_indices)
        else 0
    )

    seed_left_censored = bool(
        trough_index <= first_valid_index + 1
    )

    if seed_left_censored:
        return None

    outbreak_delay_days = (
        outbreak_date - seed_date
    ).days

    outbreak_day_from_reference = (
        outbreak_date - REFERENCE_DATE
    ).days

    if outbreak_delay_days < 0:
        return None

    return {
        "SEED_PROXY_DATE": seed_date,
        "PREWAVE_TROUGH_DATE": trough_date,
        "OUTBREAK_DATE": outbreak_date,
        "PEAK_DATE": peak_date,
        "SEED_METHOD": seed_method,
        "SEED_THRESHOLD_PER_100K_DAY": seed_threshold,
        "OUTBREAK_THRESHOLD_PER_100K_DAY": outbreak_threshold,
        "OUTBREAK_DELAY_FROM_SEED_DAYS": outbreak_delay_days,
        "OUTBREAK_DAY_FROM_2021_06_15": outbreak_day_from_reference,
    }


def build_state_metrics(
    state_svi: pd.DataFrame,
    state_daily: pd.DataFrame,
) -> pd.DataFrame:
    """
    保留共同分析队列中的全部州。

    若某州因州级播种/暴发左删失等原因无法计算该指标，
    仅将相应指标记为NaN，不再改变共同州名单。
    """
    records = []

    timing_columns = [
        "SEED_PROXY_DATE",
        "PREWAVE_TROUGH_DATE",
        "OUTBREAK_DATE",
        "PEAK_DATE",
        "SEED_METHOD",
        "SEED_THRESHOLD_PER_100K_DAY",
        "OUTBREAK_THRESHOLD_PER_100K_DAY",
        "OUTBREAK_DELAY_FROM_SEED_DAYS",
        "OUTBREAK_DAY_FROM_2021_06_15",
    ]

    for _, svi_row in state_svi.iterrows():
        state = str(svi_row["STATE"])
        group = state_daily.loc[
            state_daily["STATE"].eq(state)
        ].copy()

        timing = (
            extract_state_timing(group)
            if not group.empty
            else None
        )

        record = {
            "STATE": state,
            "N_COUNTIES": int(svi_row["N_COUNTIES"]),
            "SVI_MEAN": float(svi_row["SVI_MEAN"]),
            "SVI_STD": float(svi_row["SVI_STD"]),
            "TIMING_METRIC_AVAILABLE": timing is not None,
        }

        if timing is None:
            for column in timing_columns:
                record[column] = (
                    pd.NaT
                    if column.endswith("_DATE")
                    else np.nan
                )
            record["SEED_METHOD"] = "无法可靠识别"
        else:
            record.update(timing)

        records.append(record)

    metrics = pd.DataFrame(records)

    if len(metrics) < 8:
        raise RuntimeError(
            f"共同分析队列只有{len(metrics)}个州，无法稳定绘图。"
        )

    metrics = (
        metrics.sort_values("SVI_STD")
        .reset_index(drop=True)
    )

    metrics.to_csv(
        STATE_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    return metrics


# ============================================================
# 10. 只绘制两个单图
# ============================================================

def draw_one_scatter(
    data: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    output_path: Path,
    footer: str,
) -> None:
    pair = data[
        ["STATE", "SVI_STD", y_col]
    ].dropna()

    x = pair["SVI_STD"].to_numpy(dtype=float)
    y = pair[y_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.scatter(
        x,
        y,
        s=58,
        alpha=0.88,
        edgecolors="black",
        linewidths=0.45,
        zorder=3,
    )

    if ANNOTATE_STATES:
        for _, row in pair.iterrows():
            ax.annotate(
                str(row["STATE"]),
                (
                    float(row["SVI_STD"]),
                    float(row[y_col]),
                ),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                zorder=4,
            )

    if len(pair) >= 3 and np.unique(x).size >= 2:
        slope, intercept = np.polyfit(x, y, 1)

        xx = np.linspace(
            x.min(),
            x.max(),
            250,
        )

        yy = intercept + slope * xx

        ax.plot(
            xx,
            yy,
            "--",
            linewidth=1.8,
            label="线性拟合",
            zorder=2,
        )

        residual = y - (intercept + slope * x)

        if len(x) > 2:
            residual_std = np.sqrt(
                np.sum(residual ** 2)
                / (len(x) - 2)
            )

            centered_sum = np.sum(
                (x - x.mean()) ** 2
            )

            if centered_sum > 0:
                standard_error = (
                    residual_std
                    * np.sqrt(
                        1.0 / len(x)
                        + (
                            (xx - x.mean()) ** 2
                            / centered_sum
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

                ax.fill_between(
                    xx,
                    yy - critical * standard_error,
                    yy + critical * standard_error,
                    alpha=0.18,
                    label="95%置信区间",
                    zorder=1,
                )

    pearson_r, pearson_p = safe_correlation(
        x,
        y,
        "pearson",
    )

    spearman_rho, spearman_p = safe_correlation(
        x,
        y,
        "spearman",
    )

    ax.text(
        0.02,
        0.98,
        (
            f"N = {len(pair)}\n"
            f"Pearson r = {format_number(pearson_r)}, "
            f"p = {format_number(pearson_p)}\n"
            f"Spearman ρ = {format_number(spearman_rho)}, "
            f"p = {format_number(spearman_p)}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.72",
            "alpha": 0.90,
        },
        zorder=5,
    )

    ax.set_title(
        title,
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel(
        "州内县级SVI标准差",
        fontsize=12,
    )
    ax.set_ylabel(
        y_label,
        fontsize=12,
    )
    ax.grid(alpha=0.25)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best")

    fig.text(
        0.5,
        0.012,
        footer,
        ha="center",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0.02, 0.055, 0.99, 0.98]
    )

    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 11. 主程序
# ============================================================

def main() -> None:
    configure_matplotlib()

    print("=" * 78)
    print("州内SVI标准差与暴发时间：播种校正双图版")
    print("=" * 78)
    print(f"原数据目录：{RAW_DIR}")

    county_info, svi_field = load_county_info()
    daily_cases = load_daily_cases()

    panel, valid_info = prepare_county_day_panel(
        county_info,
        daily_cases,
    )

    common_config = UnifiedScreeningConfig(
        peak_search_start=PEAK_SEARCH_START,
        peak_search_end=PEAK_SEARCH_END,
        min_stage_counties=MIN_COUNTIES,
        seed_min_increase_daily=SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=SEED_CONSECUTIVE_DAYS,
        early_start_day=COMMON_EARLY_START_DAY,
        early_end_day=COMMON_EARLY_END_DAY,
        late_start_day_after_peak=COMMON_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=COMMON_LATE_END_DAY_AFTER_PEAK,
    )
    common_cohort = build_unified_state_cohort(
        panel=panel,
        valid_info=valid_info,
        rate_column="CASE_RATE_MA7",
        config=common_config,
    )
    stage_county_file, valid_county_file, common_state_file = save_unified_state_cohort(
        common_cohort,
        OUTPUT_DIR,
    )

    # 只统一州范围；SVI和州级病例率使用共同州内全部基础有效县。
    panel = common_cohort.valid_panel
    valid_info = common_cohort.valid_info

    state_svi, state_daily = build_state_tables(
        panel,
        valid_info,
    )

    metrics = build_state_metrics(
        state_svi,
        state_daily,
    )

    common_footer = (
        f"共同州要求至少{MIN_COUNTIES}个阶段完整县；州级病例率使用全部基础有效县，为每10万人日新增病例的"
        f"{MOVING_AVERAGE_DAYS}日移动平均；主峰搜索窗口："
        f"{PEAK_SEARCH_START.date()}—{PEAK_SEARCH_END.date()}。"
    )

    draw_one_scatter(
        data=metrics,
        y_col="OUTBREAK_DELAY_FROM_SEED_DAYS",
        y_label="暴发时间－播种代理时间（天）",
        title=(
            "州内县级SVI标准差与播种后暴发延迟"
        ),
        output_path=FIG_DELAY,
        footer=(
            common_footer
            + " 播种代理日为波前谷值后的首次持续上升日。"
        ),
    )

    draw_one_scatter(
        data=metrics,
        y_col="OUTBREAK_DAY_FROM_2021_06_15",
        y_label="暴发日距2021-06-15的天数",
        title=(
            "州内县级SVI标准差与日历暴发时间"
        ),
        output_path=FIG_CALENDAR,
        footer=(
            common_footer
            + " 暴发日从2021-06-15起搜索。"
        ),
    )

    print("\n处理完成")
    print(f"识别的SVI字段：{svi_field}")
    print(f"共同分析州数：{len(metrics)}")
    print(
        "具有有效播种和暴发指标的州数："
        f"{int(metrics['TIMING_METRIC_AVAILABLE'].sum())}"
    )
    print(f"共同阶段完整县名单：{stage_county_file}")
    print(f"共同州基础有效县名单：{valid_county_file}")
    print(f"共同州名单：{common_state_file}")
    print(f"州级指标表：{STATE_METRICS_CSV}")
    print("本程序只输出以下两个图：")
    print(f"1. {FIG_DELAY}")
    print(f"2. {FIG_CALENDAR}")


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
