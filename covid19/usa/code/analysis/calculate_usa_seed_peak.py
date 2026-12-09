# -*- coding: utf-8 -*-
"""
SVI标准差与COVID-19州级播种—峰值指标（2021年夏秋）

程序优先读取 us-counties.csv；若不存在，则自动合并分年份文件。
NYT的cases为累计病例，本程序先按县差分为日新增病例，再计算州级
每10万人日病例率和7日居中移动平均。

本版不再要求识别完整的“起始—峰值—终点”波期，只识别：
1. 州级播种代理日：主峰前谷值后的首次持续上升日；
2. 州级主峰：在2021-07-01至2021-11-15内寻找；
3. 峰后固定窗口：直接计算峰值后21—42天，不再受波期终点或峰后谷底限制。

州筛选规则与B/C双图版保持一致：
一个州必须至少有MIN_COUNTIES个县同时具备完整的县级播种后窗口
和县级峰值后窗口，才进入共同州名单。
州一旦进入，SVI和州级病例率均使用该州全部基础有效县计算。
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
# 1. 参数
# ============================================================

# 全国候选期从6月中旬开始，避免南部州在7月初已经进入上升期
ANALYSIS_START = pd.Timestamp("2021-06-15")

# 保留到12月底，用于识别峰后回落并计算峰后指标
ANALYSIS_END = pd.Timestamp("2021-12-31")

# 各州只在该窗口内寻找2021年夏秋波的主要峰值
PEAK_SEARCH_START = pd.Timestamp("2021-07-01")
PEAK_SEARCH_END = pd.Timestamp("2021-11-15")

# 本版不识别州级波期终点。
# 只识别州级播种代理日和主峰。

# 州筛选阈值：至少有多少个县同时具备完整的B/C阶段窗口
MIN_COUNTIES = 10

# 一个县在研究期内至少有50%的有效日新增病例，才计为基础有效县
MIN_COUNTY_VALID_DAY_FRACTION = 0.50

# ------------------------------------------------------------
# 与B/C双图版完全一致的县级阶段完整性筛选参数
# ------------------------------------------------------------

# 县级播种代理日
BC_SEED_MIN_INCREASE_DAILY = 1.0 / 7.0
BC_SEED_FRACTION_OF_AMPLITUDE = 0.03
BC_SEED_CONSECUTIVE_DAYS = 7

# B图窗口：县级播种代理日后第0—27天
BC_EARLY_START_DAY = 0
BC_EARLY_END_DAY = 27
BC_EARLY_WINDOW_LENGTH = (
    BC_EARLY_END_DAY - BC_EARLY_START_DAY + 1
)

# C图窗口：县级峰值后第0—27天
BC_LATE_START_DAY_AFTER_PEAK = 0
BC_LATE_END_DAY_AFTER_PEAK = 27
BC_LATE_WINDOW_LENGTH = (
    BC_LATE_END_DAY_AFTER_PEAK
    - BC_LATE_START_DAY_AFTER_PEAK
    + 1
)

# 州级某日有效人口覆盖率至少达到90%，才保留该日病例率
MIN_STATE_POPULATION_COVERAGE = 0.90

MOVING_AVERAGE_DAYS = 7
ROLLING_CENTERED = True
ROLLING_MIN_PERIODS = 4

# 州级播种代理日参数：与播种校正程序保持一致
SEED_MIN_INCREASE_DAILY = 1.0 / 7.0
SEED_FRACTION_OF_AMPLITUDE = 0.03
SEED_CONSECUTIVE_DAYS = 7
# 谷值至少位于主峰前14天，避免把临近峰值的小波动当作波前谷值
SEED_TROUGH_MIN_DAYS_BEFORE_PEAK = 14
# 播种至峰值增长率至少需要的有效日数
MIN_SEED_TO_PEAK_VALID_DAYS = 14
# 峰后21—42天指标至少需要的有效日数
MIN_POST_PEAK_VALID_DAYS = 7

# 波峰后第0—27天平均病例率/波峰病例率
POST_PEAK_START_DAY = 0
POST_PEAK_END_DAY = 27

# 默认优先总体SVI；如固定使用某字段，可写成 "SVI_THEME1"
FORCE_SVI_COLUMN: Optional[str] = None

# 负日新增病例处理："nan"推荐；或"zero"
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
ALL_COVID_FILE = _COUNTRY_DIR / "data/raw/daily/us-counties.csv"
YEARLY_COVID_FILES = [_COUNTRY_DIR / f"data/raw/daily/us-counties-{year}.csv" for year in range(2020, 2024)]

OUTPUT_DIR = (
    SCRIPT_DIR
    / (
        f"10_SVI日数据验证_州名单统一_阶段完整县至少{MIN_COUNTIES}_"
        f"州级播种峰值版"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MERGE_CHECK_FILE = OUTPUT_DIR / "01_县级日合并检查表.csv"
STATE_DAILY_FILE = OUTPUT_DIR / "02_州级日病例率.csv"
STATE_METRICS_FILE = OUTPUT_DIR / "03_州级SVI与日波次指标.csv"
CORRELATION_FILE = OUTPUT_DIR / "04_相关分析.csv"
REGRESSION_FILE = OUTPUT_DIR / "05_多元回归.csv"
STD_FIGURE = OUTPUT_DIR / "06_SVI标准差_2x2核心图.png"
MEAN_FIGURE = OUTPUT_DIR / "07_SVI均值_2x2核心图.png"
README_FILE = OUTPUT_DIR / "08_参数与字段说明.txt"


US_50_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
    "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
    "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
    "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY",
}


# ============================================================
# 3. 字段别名
# ============================================================

FIPS_ALIASES = ["FIPS","fips","GEOID","COUNTY_FIPS","county_fips"]
STATE_ABBR_ALIASES = ["ST_ABBR","STATE_ABBR","State Abbreviation","ST"]
STATE_NAME_ALIASES = ["STATE","State","state","STATE_NAME","state_name"]
COUNTY_ALIASES = ["COUNTY","County","county","COUNTY_NAME","County Name"]
POPULATION_ALIASES = [
    "POPULATION_2019","population_2019","POPULATION","population",
    "Population","POPESTIMATE2019","POP_2019","POP","pop",
]
SVI_ALIASES = [
    "SVI_TOTAL","RPL_THEMES","SVI_OVERALL","SVI",
    "SVI_THEME1","RPL_THEME1","svi","rpl_themes",
]


# ============================================================
# 4. 工具函数
# ============================================================

def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei","SimHei","Arial Unicode MS","DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 11
    plt.rcParams["pdf.fonttype"] = 42


def read_csv_safely(path: Path, dtype: Optional[dict] = None) -> pd.DataFrame:
    for encoding in ("utf-8-sig","utf-8","gbk","latin1"):
        try:
            return pd.read_csv(
                path, encoding=encoding, dtype=dtype, low_memory=False
            )
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法读取CSV：{path}")


def find_column(df: pd.DataFrame, aliases: List[str], label: str) -> str:
    mapping = {str(c).strip().lower(): str(c) for c in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    raise KeyError(f"无法识别{label}字段；当前字段：{list(df.columns)}")


def find_optional_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    mapping = {str(c).strip().lower(): str(c) for c in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    return None


def normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype("Int64")
    return numeric.astype("string").str.zfill(5)


def safe_correlation(
    x: np.ndarray, y: np.ndarray, method: str
) -> Tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan, np.nan
    if stats is None:
        if method == "spearman":
            x = pd.Series(x).rank().to_numpy()
            y = pd.Series(y).rank().to_numpy()
        return float(np.corrcoef(x, y)[0, 1]), np.nan
    result = stats.pearsonr(x, y) if method == "pearson" else stats.spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)


def fmt(value: float) -> str:
    return f"{value:.3f}" if np.isfinite(value) else "NA"


# ============================================================
# 5. 读取县信息
# ============================================================

def load_county_info() -> Tuple[pd.DataFrame, Dict[str, str]]:
    if not COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(f"没有找到：{COUNTY_INFO_FILE}")

    raw = read_csv_safely(COUNTY_INFO_FILE)

    fips_col = find_column(raw, FIPS_ALIASES, "FIPS")
    abbr_col = find_column(raw, STATE_ABBR_ALIASES, "州缩写")
    pop_col = find_column(raw, POPULATION_ALIASES, "人口")
    county_col = find_optional_column(raw, COUNTY_ALIASES)

    if FORCE_SVI_COLUMN is not None:
        if FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(f"指定SVI字段不存在：{FORCE_SVI_COLUMN}")
        svi_col = FORCE_SVI_COLUMN
    else:
        svi_col = find_column(raw, SVI_ALIASES, "SVI")

    selected = [fips_col, abbr_col, pop_col, svi_col]
    if county_col is not None:
        selected.append(county_col)

    info = raw[selected].rename(columns={
        fips_col: "FIPS",
        abbr_col: "STATE",
        pop_col: "POPULATION",
        svi_col: "SVI",
        **({county_col: "COUNTY"} if county_col else {}),
    }).copy()

    info["FIPS"] = normalize_fips(info["FIPS"])
    info["STATE"] = info["STATE"].astype("string").str.strip().str.upper()
    info["POPULATION"] = pd.to_numeric(info["POPULATION"], errors="coerce")
    info["SVI"] = pd.to_numeric(info["SVI"], errors="coerce")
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

    detected = {
        "FIPS": fips_col,
        "STATE": abbr_col,
        "POPULATION": pop_col,
        "SVI": svi_col,
    }
    return info, detected


# ============================================================
# 6. 读取NYT累计病例并计算日新增
# ============================================================

def load_daily_cases() -> Tuple[pd.DataFrame, str]:
    if ALL_COVID_FILE.exists():
        files = [ALL_COVID_FILE]
    else:
        files = [p for p in YEARLY_COVID_FILES if p.exists()]

    if not files:
        raise FileNotFoundError(
            "没有找到us-counties.csv或us-counties-2020—2023.csv"
        )

    parts = []
    for path in files:
        print(f"读取疫情文件：{path.name}")
        raw = read_csv_safely(path, dtype={"fips": "string"})
        required = {"date","fips","cases"}
        if not required.issubset(raw.columns):
            raise KeyError(f"{path.name}缺少字段：{required - set(raw.columns)}")
        parts.append(raw[["date","fips","cases"]].copy())

    data = pd.concat(parts, ignore_index=True)
    data["DATE"] = pd.to_datetime(data["date"], errors="coerce")
    data["FIPS"] = normalize_fips(data["fips"])
    data["CUMULATIVE_CASES"] = pd.to_numeric(data["cases"], errors="coerce")

    data = data.dropna(subset=["DATE","FIPS","CUMULATIVE_CASES"])
    data = (
        data.groupby(["FIPS","DATE"], as_index=False)
        .agg(CUMULATIVE_CASES=("CUMULATIVE_CASES","max"))
        .sort_values(["FIPS","DATE"])
    )

    data["DAY_GAP"] = data.groupby("FIPS")["DATE"].diff().dt.days
    data["DAILY_CASES"] = data.groupby("FIPS")["CUMULATIVE_CASES"].diff()

    # 非连续日期的差值可能是多日累计补报，不作为单日新增
    data.loc[data["DAY_GAP"] != 1, "DAILY_CASES"] = np.nan

    if NEGATIVE_DAILY_CASE_POLICY == "nan":
        data.loc[data["DAILY_CASES"] < 0, "DAILY_CASES"] = np.nan
    elif NEGATIVE_DAILY_CASE_POLICY == "zero":
        data["DAILY_CASES"] = data["DAILY_CASES"].clip(lower=0)
    else:
        raise ValueError("NEGATIVE_DAILY_CASE_POLICY只能为nan或zero")

    data = data.loc[
        data["DATE"].between(ANALYSIS_START, ANALYSIS_END, inclusive="both")
    ].copy()

    return data[["FIPS","DATE","DAILY_CASES"]], " + ".join(str(p) for p in files)


# ============================================================
# 7. 建立县—日面板、筛选有效县
# ============================================================

def prepare_county_day_panel(
    info: pd.DataFrame, daily: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range(ANALYSIS_START, ANALYSIS_END, freq="D")
    index = pd.MultiIndex.from_product(
        [info["FIPS"].tolist(), dates],
        names=["FIPS","DATE"],
    )

    panel = (
        daily.set_index(["FIPS","DATE"])["DAILY_CASES"]
        .reindex(index)
        .rename("DAILY_CASES")
        .reset_index()
        .merge(info, on="FIPS", how="left", validate="many_to_one")
    )

    valid_fraction = (
        panel.groupby("FIPS")["DAILY_CASES"]
        .apply(lambda x: x.notna().mean())
        .rename("VALID_DAY_FRACTION")
        .reset_index()
    )

    info_valid = info.merge(valid_fraction, on="FIPS", how="left")
    info_valid = info_valid.loc[
        info_valid["VALID_DAY_FRACTION"] >= MIN_COUNTY_VALID_DAY_FRACTION
    ].copy()

    panel = panel.loc[panel["FIPS"].isin(info_valid["FIPS"])].copy()
    panel["COUNTY_RATE_PER_100K"] = (
        panel["DAILY_CASES"] / panel["POPULATION"] * 100000.0
    )

    # 与B/C双图版一致：县级病例率先计算7日居中移动平均，
    # 后续用该序列识别县级播种代理日、峰值和完整阶段窗口。
    panel = panel.sort_values(["FIPS", "DATE"])
    panel["COUNTY_RATE_MA7"] = (
        panel.groupby("FIPS")["COUNTY_RATE_PER_100K"]
        .transform(
            lambda x: x.rolling(
                MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    panel.to_csv(
        MERGE_CHECK_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )
    return panel, info_valid



# ============================================================
# 8. 按B/C双图规则识别“阶段完整县”
# ============================================================

def find_bc_seed_proxy_index(
    rates: np.ndarray,
    peak_index: int,
) -> Tuple[Optional[int], Optional[int], float, str]:
    """
    完全复用B/C双图版的县级播种代理日识别逻辑。

    返回：
    seed_index、trough_index、seed_threshold、seed_method
    """
    pre_peak_rates = rates[:peak_index + 1]
    valid_indices = np.flatnonzero(np.isfinite(pre_peak_rates))

    if len(valid_indices) < 21:
        return None, None, np.nan, "峰前有效数据不足"

    latest_trough_index = max(
        int(valid_indices[0]),
        peak_index - BC_SEED_CONSECUTIVE_DAYS,
    )

    trough_candidates = valid_indices[
        valid_indices <= latest_trough_index
    ]

    if len(trough_candidates) == 0:
        return None, None, np.nan, "没有谷值候选"

    minimum_rate = np.nanmin(rates[trough_candidates])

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
            BC_SEED_MIN_INCREASE_DAILY,
            BC_SEED_FRACTION_OF_AMPLITUDE * amplitude,
        )
    )

    n_days = BC_SEED_CONSECUTIVE_DAYS
    last_start = peak_index - n_days + 1

    for start_index in range(
        trough_index,
        last_start + 1,
    ):
        segment = rates[
            start_index:start_index + n_days
        ]

        if (
            len(segment) == n_days
            and np.all(np.isfinite(segment))
            and np.all(segment >= seed_threshold)
        ):
            slope = float(
                np.polyfit(
                    np.arange(n_days, dtype=float),
                    segment,
                    1,
                )[0]
            )

            if slope > 0:
                return (
                    start_index,
                    trough_index,
                    seed_threshold,
                    "谷值后连续7天持续上升",
                )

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

    return (
        trough_index,
        trough_index,
        seed_threshold,
        "谷值回退",
    )


def extract_bc_county_stage_status(
    county_data: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    判断一个县是否满足B/C双图版的全部阶段完整性要求。

    必须同时满足：
    1. 统一峰值搜索期内至少30个有效移动平均值；
    2. 峰值为正；
    3. 能识别县级播种代理日和峰前谷值；
    4. 谷值不紧贴首批有效日，避免左删失；
    5. 播种后0—27天窗口完整且全部有效；
    6. 峰值后0—27天窗口完整且全部有效。
    """
    data = (
        county_data.sort_values("DATE")
        .reset_index(drop=True)
    )

    dates = data["DATE"]
    rates = data["COUNTY_RATE_MA7"].to_numpy(dtype=float)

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
    ) = find_bc_seed_proxy_index(
        rates=rates,
        peak_index=peak_index,
    )

    if seed_index is None or trough_index is None:
        return None

    first_valid_indices = np.flatnonzero(
        np.isfinite(rates[:peak_index + 1])
    )

    if len(first_valid_indices) == 0:
        return None

    first_valid_index = int(first_valid_indices[0])

    # 与B/C代码一致的县级播种左删失排除
    if trough_index <= first_valid_index + 1:
        return None

    early_start_index = (
        seed_index + BC_EARLY_START_DAY
    )
    early_end_index = (
        seed_index + BC_EARLY_END_DAY
    )

    late_start_index = (
        peak_index + BC_LATE_START_DAY_AFTER_PEAK
    )
    late_end_index = (
        peak_index + BC_LATE_END_DAY_AFTER_PEAK
    )

    if (
        early_end_index >= len(data)
        or late_end_index >= len(data)
    ):
        return None

    early_segment = rates[
        early_start_index:early_end_index + 1
    ]
    late_segment = rates[
        late_start_index:late_end_index + 1
    ]

    if (
        len(early_segment) != BC_EARLY_WINDOW_LENGTH
        or len(late_segment) != BC_LATE_WINDOW_LENGTH
        or not np.all(np.isfinite(early_segment))
        or not np.all(np.isfinite(late_segment))
    ):
        return None

    return {
        "SEED_PROXY_DATE": pd.Timestamp(
            data.loc[seed_index, "DATE"]
        ),
        "PEAK_DATE": pd.Timestamp(
            data.loc[peak_index, "DATE"]
        ),
        "SEED_THRESHOLD_PER_100K_DAY": seed_threshold,
        "SEED_METHOD": seed_method,
    }


def build_bc_stage_count_table(
    panel: pd.DataFrame,
) -> pd.DataFrame:
    """
    统计每州满足B/C完整窗口要求的县数。

    这里的N_STAGE_COUNTIES与B/C双图版中用于州筛选的
    N_STAGE_COUNTIES含义完全一致。
    """
    records = []

    for fips, group in panel.groupby("FIPS"):
        stage = extract_bc_county_stage_status(group)

        if stage is None:
            continue

        records.append({
            "FIPS": fips,
            "STATE": str(group["STATE"].iloc[0]),
            **stage,
        })

    county_stage = pd.DataFrame(records)

    if county_stage.empty:
        raise RuntimeError(
            "没有县同时满足B/C前期和后期完整窗口要求。"
        )

    stage_count = (
        county_stage.groupby("STATE", as_index=False)
        .agg(
            N_STAGE_COUNTIES=("FIPS", "nunique")
        )
    )

    return stage_count


# ============================================================
# 9. 州级SVI与州级日病例率
# ============================================================

def build_state_tables(
    panel: pd.DataFrame,
    info_valid: pd.DataFrame,
    common_state_summary: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    在统一共同州中，使用全部基础有效县计算SVI和州级病例率。

    common_state_summary中的N_STAGE_COUNTIES只用于说明州为何进入分析，
    不用于限制州级病例率的县样本。
    """
    state_svi = (
        info_valid.groupby("STATE", as_index=False)
        .agg(
            N_COUNTIES=("FIPS", "nunique"),
            SVI_MEAN=("SVI", "mean"),
            SVI_STD=("SVI", lambda x: x.std(ddof=1)),
            SVI_MEDIAN=("SVI", "median"),
            TOTAL_POPULATION=("POPULATION", "sum"),
        )
    )

    stage_summary = common_state_summary[[
        "STATE",
        "N_STAGE_COUNTIES",
        "STAGE_COUNTY_COVERAGE",
    ]].copy()

    state_svi = state_svi.merge(
        stage_summary,
        on="STATE",
        how="inner",
        validate="one_to_one",
    )

    if len(state_svi) < 8:
        raise RuntimeError(
            f"共同分析州只有{len(state_svi)}个。"
        )

    valid_states = set(state_svi["STATE"])
    work = panel.loc[panel["STATE"].isin(valid_states)].copy()

    work["VALID_POPULATION"] = np.where(
        work["DAILY_CASES"].notna(), work["POPULATION"], 0.0
    )
    work["CASES_FOR_SUM"] = work["DAILY_CASES"].fillna(0.0)

    state_daily = (
        work.groupby(["STATE", "DATE"], as_index=False)
        .agg(
            DAILY_CASES=("CASES_FOR_SUM", "sum"),
            POPULATION_COVERED=("VALID_POPULATION", "sum"),
            N_COUNTIES_DAY=("DAILY_CASES", "count"),
        )
    )

    total_pop = state_svi.set_index("STATE")["TOTAL_POPULATION"]
    state_daily["TOTAL_POPULATION"] = state_daily["STATE"].map(total_pop)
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

    state_daily = state_daily.sort_values(["STATE", "DATE"])
    state_daily["CASE_RATE_MA7"] = (
        state_daily.groupby("STATE")["CASE_RATE_PER_100K_DAY"]
        .transform(
            lambda x: x.rolling(
                MOVING_AVERAGE_DAYS,
                center=ROLLING_CENTERED,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    state_daily.to_csv(
        STATE_DAILY_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )
    return state_svi, state_daily


# ============================================================
# 10. 州级指标：只识别播种代理日和主峰，不筛选波期终点
# ============================================================

def find_seed_proxy_index(
    rates: np.ndarray,
    peak_index: int,
) -> Tuple[Optional[int], Optional[int], float, str]:
    """
    返回：seed_index, trough_index, seed_threshold, method。

    规则与播种校正程序一致：
    1. 在主峰前寻找波前谷值；
    2. 谷值后首次连续7天不低于播种阈值；
    3. 同时要求这7天的线性趋势为正；
    4. 若连续条件失败，则回退到首次达到阈值，最后回退到谷值。
    """
    valid_indices = np.flatnonzero(
        np.isfinite(rates[:peak_index + 1])
    )

    if len(valid_indices) < 21:
        return None, None, np.nan, "峰前有效数据不足"

    latest_trough_index = max(
        int(valid_indices[0]),
        peak_index - SEED_TROUGH_MIN_DAYS_BEFORE_PEAK,
    )

    trough_candidates = valid_indices[
        valid_indices <= latest_trough_index
    ]

    if len(trough_candidates) == 0:
        return None, None, np.nan, "没有有效谷值候选"

    minimum_rate = np.nanmin(rates[trough_candidates])
    near_minimum = trough_candidates[
        np.isclose(
            rates[trough_candidates],
            minimum_rate,
            rtol=1e-10,
            atol=1e-10,
        )
    ]

    # 多个相同最低值时取最后一个，更接近本轮上升前的谷底。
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
    last_start = peak_index - n_days + 1

    for start_index in range(
        trough_index,
        last_start + 1,
    ):
        segment = rates[
            start_index:start_index + n_days
        ]

        if (
            len(segment) == n_days
            and np.all(np.isfinite(segment))
            and np.all(segment >= seed_threshold)
        ):
            slope = float(
                np.polyfit(
                    np.arange(n_days, dtype=float),
                    segment,
                    1,
                )[0]
            )

            if slope > 0:
                return (
                    start_index,
                    trough_index,
                    seed_threshold,
                    "谷值后连续7天持续上升",
                )

    candidates = np.flatnonzero(
        np.isfinite(rates[trough_index:peak_index + 1])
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

    return (
        trough_index,
        trough_index,
        seed_threshold,
        "谷值回退",
    )


def extract_one_state_seed_peak(
    state_data: pd.DataFrame,
) -> Optional[Dict[str, object]]:
    """
    只要求州级播种代理日和主峰能够可靠识别。

    不再识别波期终点，也不因12月31日前病例率仍较高而排除州。
    峰后相对病例水平直接使用峰值后21—42天固定窗口。
    """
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

    first_valid_indices = np.flatnonzero(
        np.isfinite(rates[:peak_index + 1])
    )

    if len(first_valid_indices) == 0:
        return None

    first_valid_index = int(first_valid_indices[0])

    # 谷值紧靠研究期首批有效日，说明播种可能发生在6月15日前。
    if trough_index <= first_valid_index + 1:
        return None

    seed_date = pd.Timestamp(data.loc[seed_index, "DATE"])
    trough_date = pd.Timestamp(data.loc[trough_index, "DATE"])
    peak_date = pd.Timestamp(data.loc[peak_index, "DATE"])

    seed_day = int((seed_date - ANALYSIS_START).days)
    time_seed_to_peak = int(peak_index - seed_index)

    # 播种代理日至主峰的早期增长率。
    growth_segment = rates[seed_index:peak_index + 1]
    growth_segment = growth_segment[np.isfinite(growth_segment)]

    if len(growth_segment) >= MIN_SEED_TO_PEAK_VALID_DAYS:
        time_in_weeks = (
            np.arange(len(growth_segment), dtype=float)
            / 7.0
        )
        growth_rate = float(
            np.polyfit(
                time_in_weeks,
                np.log1p(growth_segment),
                1,
            )[0]
        )
    else:
        growth_rate = np.nan

    # 播种代理日前后7天，共约15天。
    fluctuation_segment = rates[
        max(0, seed_index - 7):
        min(len(rates), seed_index + 8)
    ]
    fluctuation_segment = fluctuation_segment[
        np.isfinite(fluctuation_segment)
    ]

    seed_fluctuation = (
        float(np.std(fluctuation_segment, ddof=1))
        if len(fluctuation_segment) >= 7
        else np.nan
    )

    # 固定峰后21—42天，不再按波期终点或峰后谷底截断。
    post_start_index = peak_index + POST_PEAK_START_DAY
    post_end_index = min(
        peak_index + POST_PEAK_END_DAY + 1,
        len(rates),
    )

    if post_start_index < post_end_index:
        post_segment = rates[post_start_index:post_end_index]
        post_segment = post_segment[np.isfinite(post_segment)]
    else:
        post_segment = np.array([], dtype=float)

    if len(post_segment) >= MIN_POST_PEAK_VALID_DAYS:
        post_peak_mean = float(np.mean(post_segment))
        post_peak_relative = post_peak_mean / peak_rate
    else:
        post_peak_mean = np.nan
        post_peak_relative = np.nan

    return {
        "SEED_PROXY_DATE": seed_date,
        "PREWAVE_TROUGH_DATE": trough_date,
        "PEAK_DATE": peak_date,
        "SEED_METHOD": seed_method,
        "SEED_THRESHOLD_PER_100K_DAY": seed_threshold,
        "SEED_DAY_FROM_2021_06_15": seed_day,
        "TIME_SEED_TO_PEAK_DAYS": time_seed_to_peak,
        "EARLY_LOG_GROWTH_RATE_PER_WEEK": growth_rate,
        "SEED_FLUCTUATION_STD": seed_fluctuation,
        "PEAK_CASE_RATE_PER_100K_DAY": peak_rate,
        "POST_PEAK_MEAN_RATE_PER_100K_DAY": post_peak_mean,
        "POST_PEAK_RELATIVE_LEVEL": post_peak_relative,
    }


def build_state_metrics(
    state_svi: pd.DataFrame,
    state_daily: pd.DataFrame,
) -> pd.DataFrame:
    """
    从共同州名单出发，只保留能可靠识别州级播种代理日和主峰的州。
    不再以波期终点作为州级筛选条件。
    """
    svi_index = state_svi.set_index("STATE")
    records = []

    for state, group in state_daily.groupby("STATE"):
        metrics = extract_one_state_seed_peak(group)

        if metrics is None:
            continue

        row = svi_index.loc[state]
        record = {
            "STATE": state,
            "N_COUNTIES": int(row["N_COUNTIES"]),
            "N_STAGE_COUNTIES": int(row["N_STAGE_COUNTIES"]),
            "STAGE_COUNTY_COVERAGE": float(
                row["STAGE_COUNTY_COVERAGE"]
            ),
            "SVI_MEAN": float(row["SVI_MEAN"]),
            "SVI_STD": float(row["SVI_STD"]),
            "SVI_MEDIAN": float(row["SVI_MEDIAN"]),
            "TOTAL_POPULATION": float(row["TOTAL_POPULATION"]),
        }
        record.update(metrics)
        records.append(record)

    result = pd.DataFrame(records)

    if len(result) < 8:
        raise RuntimeError(
            f"成功提取州级播种—峰值指标的州只有{len(result)}个。"
        )

    result = result.sort_values("SVI_STD").reset_index(drop=True)
    result.to_csv(
        STATE_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )
    return result


# ============================================================
# 11. 相关、回归和绘图
# ============================================================

Y_METRICS = [
    (
        "SEED_DAY_FROM_2021_06_15",
        "州级播种代理日（距2021-06-15的天数）",
    ),
    (
        "EARLY_LOG_GROWTH_RATE_PER_WEEK",
        "播种至峰值早期对数增长率（每周）",
    ),
    (
        "SEED_FLUCTUATION_STD",
        "播种附近病例率波动",
    ),
    (
        "POST_PEAK_RELATIVE_LEVEL",
        "峰值后0—27天相对病例水平",
    ),
]


def calculate_correlations(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for x_col, x_label in [("SVI_STD","SVI标准差"),("SVI_MEAN","SVI均值")]:
        for y_col, y_label in Y_METRICS:
            pair = data[[x_col,y_col]].dropna()
            x = pair[x_col].to_numpy(float)
            y = pair[y_col].to_numpy(float)
            pr, pp = safe_correlation(x,y,"pearson")
            sr, sp = safe_correlation(x,y,"spearman")
            records.append({
                "X_VARIABLE": x_col, "X_LABEL": x_label,
                "Y_VARIABLE": y_col, "Y_LABEL": y_label,
                "N_STATES": len(pair),
                "PEARSON_R": pr, "PEARSON_P": pp,
                "SPEARMAN_RHO": sr, "SPEARMAN_P": sp,
            })
    result = pd.DataFrame(records)
    result.to_csv(CORRELATION_FILE,index=False,encoding="utf-8-sig",float_format="%.8f")
    return result


def calculate_regressions(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for y_col, y_label in Y_METRICS:
        subset = data[[y_col,"SVI_STD","SVI_MEAN"]].dropna()
        if len(subset) < 8:
            continue

        y = subset[y_col].to_numpy(float)
        z_std = (subset["SVI_STD"] - subset["SVI_STD"].mean()) / subset["SVI_STD"].std(ddof=1)
        z_mean = (subset["SVI_MEAN"] - subset["SVI_MEAN"].mean()) / subset["SVI_MEAN"].std(ddof=1)
        X = np.column_stack([np.ones(len(subset)), z_std, z_mean])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ beta
        residual = y - fitted
        df = len(y) - X.shape[1]

        try:
            sigma2 = np.sum(residual**2) / df
            cov = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(cov))
            t = beta / se
            p = 2 * stats.t.sf(np.abs(t), df=df) if stats is not None else np.full(3,np.nan)
        except np.linalg.LinAlgError:
            p = np.full(3,np.nan)

        tss = np.sum((y-y.mean())**2)
        r2 = 1 - np.sum(residual**2)/tss if tss > 0 else np.nan

        records.append({
            "Y_VARIABLE": y_col,
            "Y_LABEL": y_label,
            "N_STATES": len(subset),
            "BETA_Z_SVI_STD": beta[1],
            "P_Z_SVI_STD": p[1],
            "BETA_Z_SVI_MEAN": beta[2],
            "P_Z_SVI_MEAN": p[2],
            "R_SQUARED": r2,
        })

    result = pd.DataFrame(records)
    result.to_csv(REGRESSION_FILE,index=False,encoding="utf-8-sig",float_format="%.8f")
    return result


def draw_scatter_panel(
    ax: plt.Axes, data: pd.DataFrame,
    x_col: str, y_col: str,
    x_label: str, y_label: str, title: str
) -> None:
    pair = data[["STATE",x_col,y_col]].dropna()
    x = pair[x_col].to_numpy(float)
    y = pair[y_col].to_numpy(float)

    ax.scatter(x,y,s=55,alpha=0.85,edgecolors="black",linewidths=0.4)

    if ANNOTATE_STATES:
        for _, row in pair.iterrows():
            ax.annotate(
                str(row["STATE"]),
                (row[x_col],row[y_col]),
                xytext=(4,4),
                textcoords="offset points",
                fontsize=7.5,
            )

    if len(pair) >= 3 and np.unique(x).size >= 2:
        slope, intercept = np.polyfit(x,y,1)
        xx = np.linspace(x.min(),x.max(),200)
        yy = intercept + slope*xx
        ax.plot(xx,yy,"--",linewidth=1.6,label="线性拟合")

        residual = y - (intercept+slope*x)
        if len(x) > 2:
            s = np.sqrt(np.sum(residual**2)/(len(x)-2))
            sxx = np.sum((x-x.mean())**2)
            if sxx > 0:
                se = s*np.sqrt(1/len(x)+(xx-x.mean())**2/sxx)
                critical = stats.t.ppf(0.975,len(x)-2) if stats is not None else 1.96
                ax.fill_between(xx,yy-critical*se,yy+critical*se,alpha=0.18,label="95%置信区间")

    pr, pp = safe_correlation(x,y,"pearson")
    sr, sp = safe_correlation(x,y,"spearman")
    ax.text(
        0.02,0.98,
        f"N = {len(pair)}\nPearson r = {fmt(pr)}, p = {fmt(pp)}\n"
        f"Spearman ρ = {fmt(sr)}, p = {fmt(sp)}",
        transform=ax.transAxes,ha="left",va="top",fontsize=9,
        bbox={"boxstyle":"round,pad=0.3","facecolor":"white","edgecolor":"0.75","alpha":0.87},
    )
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")


def plot_core_figure(
    data: pd.DataFrame, x_col: str, x_label: str,
    title: str, output: Path
) -> None:
    fig, axes = plt.subplots(2,2,figsize=FIGSIZE)
    for ax, letter, (y_col,y_label) in zip(
        axes.ravel(), ["A","B","C","D"], Y_METRICS
    ):
        draw_scatter_panel(
            ax,data,x_col,y_col,x_label,y_label,
            f"({letter}) {x_label}与{y_label}",
        )

    fig.suptitle(title,fontsize=16,y=0.985)
    fig.text(
        0.5,0.012,
        f"每州至少{MIN_COUNTIES}个县同时具备B/C完整窗口；"
        f"州级病例率为每10万人日新增病例的"
        f"{MOVING_AVERAGE_DAYS}日移动平均；播种代理日由峰前谷值后的首次持续上升确定；"
        f"峰值搜索窗口为{PEAK_SEARCH_START.date()}至{PEAK_SEARCH_END.date()}；"
        f"不识别波期终点，峰后指标固定使用峰值后{POST_PEAK_START_DAY}—{POST_PEAK_END_DAY}天。",
        ha="center",fontsize=10,
    )
    fig.tight_layout(rect=[0.02,0.04,0.99,0.96])
    fig.savefig(output,dpi=DPI,bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 12. 主程序
# ============================================================

def main() -> None:
    configure_matplotlib()

    print("="*80)
    print("SVI与COVID-19州级播种—峰值指标")
    print("="*80)
    print(f"原数据目录：{RAW_DIR}")

    info, detected = load_county_info()
    daily, source = load_daily_cases()
    panel, info_valid = prepare_county_day_panel(info,daily)

    print(f"县信息有效县：{len(info):,}")
    print(f"满足日数据完整度的县：{len(info_valid):,}")

    common_config = UnifiedScreeningConfig(
        peak_search_start=PEAK_SEARCH_START,
        peak_search_end=PEAK_SEARCH_END,
        min_stage_counties=MIN_COUNTIES,
        seed_min_increase_daily=BC_SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=BC_SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=BC_SEED_CONSECUTIVE_DAYS,
        early_start_day=BC_EARLY_START_DAY,
        early_end_day=BC_EARLY_END_DAY,
        late_start_day_after_peak=BC_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=BC_LATE_END_DAY_AFTER_PEAK,
    )
    common_cohort = build_unified_state_cohort(
        panel=panel,
        valid_info=info_valid,
        rate_column="COUNTY_RATE_MA7",
        config=common_config,
    )
    stage_county_file, valid_county_file, common_state_file = save_unified_state_cohort(
        common_cohort,
        OUTPUT_DIR,
    )

    # 只统一州范围；州级SVI和州级病例率使用共同州内全部基础有效县。
    panel = common_cohort.valid_panel
    info_valid = common_cohort.valid_info

    state_svi, state_daily = build_state_tables(
        panel,
        info_valid,
        common_cohort.state_summary,
    )
    print(
        f"至少有{MIN_COUNTIES}个县同时具备B/C完整窗口的州："
        f"{len(state_svi)}"
    )
    print(
        "进入州级分析的州："
        + ", ".join(state_svi["STATE"].astype(str).tolist())
    )

    metrics = build_state_metrics(state_svi,state_daily)
    calculate_correlations(metrics)
    calculate_regressions(metrics)

    plot_core_figure(
        metrics,"SVI_STD","州内县级SVI标准差",
        "美国州内SVI异质性与2021年夏秋COVID-19播种—峰值指标",
        STD_FIGURE,
    )
    plot_core_figure(
        metrics,"SVI_MEAN","州内县级SVI均值",
        "美国州整体SVI水平与2021年夏秋COVID-19播种—峰值指标",
        MEAN_FIGURE,
    )

    README_FILE.write_text(
        "\n".join([
            "SVI州级播种—峰值日数据版",
            "="*70,
            f"COUNTY_INFO：{COUNTY_INFO_FILE}",
            f"NYT数据：{source}",
            f"识别SVI字段：{detected['SVI']}",
            f"完整数据处理期：{ANALYSIS_START.date()}—{ANALYSIS_END.date()}",
            f"峰值搜索窗口：{PEAK_SEARCH_START.date()}—{PEAK_SEARCH_END.date()}",
            f"州级播种阈值：谷值 + max({SEED_MIN_INCREASE_DAILY:.4f}, 峰谷振幅×{SEED_FRACTION_OF_AMPLITUDE:.0%})",
            f"播种持续上升天数：{SEED_CONSECUTIVE_DAYS}",
            "本版不识别、不要求州级波期终点。",
            (
                f"州筛选：每州至少{MIN_COUNTIES}个县同时具备"
                "B/C前期和后期完整窗口"
            ),
            (
                f"B窗口：县级播种代理日后"
                f"{BC_EARLY_START_DAY}—{BC_EARLY_END_DAY}天"
            ),
            (
                f"C窗口：县级峰值后"
                f"{BC_LATE_START_DAY_AFTER_PEAK}—"
                f"{BC_LATE_END_DAY_AFTER_PEAK}天"
            ),
            f"县级有效日比例下限：{MIN_COUNTY_VALID_DAY_FRACTION:.0%}",
            f"州级人口覆盖率下限：{MIN_STATE_POPULATION_COVERAGE:.0%}",
            f"移动平均：{MOVING_AVERAGE_DAYS}日",
            "共同州由阶段完整县数量决定；SVI和州级病例率使用全部基础有效县。",
            f"峰后相对病例水平窗口：固定为峰值后{POST_PEAK_START_DAY}—{POST_PEAK_END_DAY}天，不按波期终点或谷底截断。",
            "",
            "日新增病例=当日累计病例-前一日累计病例。",
            "非连续日期的差值不作为单日新增；负修订值按参数处理。",
            "多元回归：Y ~ z(SVI标准差) + z(SVI均值)",
        ]),
        encoding="utf-8-sig",
    )

    print("\n处理完成")
    print(f"成功提取播种—峰值指标的州：{len(metrics)}")
    print(f"共同阶段完整县名单：{stage_county_file}")
    print(f"共同州基础有效县名单：{valid_county_file}")
    print(f"共同州名单：{common_state_file}")
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        raise
