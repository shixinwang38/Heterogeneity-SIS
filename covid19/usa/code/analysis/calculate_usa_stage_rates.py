# -*- coding: utf-8 -*-
"""
州内县级SVI标准差与COVID-19前期、后期病例率：B/C双图版

本程序参考“SVI标准差_播种校正_双图版.py”的数据读取、
有效县筛选、SVI标准差、播种代理日和主峰识别方法，只输出两个图：

B图：
    X = 州内县级SVI标准差
    Y = 州内各县“播种代理日后指定窗口平均病例率”的等权平均

C图：
    X = 州内县级SVI标准差
    Y = 州内各县“峰值后指定窗口平均病例率”的等权平均

理论预期：
    B图前期效应：异质性越高，病例率可能越高；
    C图后期效应：异质性越高，病例率可能越低。

注意：
1. 每个县分别识别自己的播种代理日和峰值日，再汇总到州级，
   避免把州内尚未播种的县混入同一早期窗口。
2. 四个程序使用同一共同州名单；州必须至少有10个阶段完整县。
3. X轴SVI标准差使用共同州内全部基础有效县；B、C两图的Y轴只使用同时具备完整前后窗口的县。
4. 主图采用县等权平均，更贴近“县作为网络节点”的理论设定；
   人口加权结果也会保存到CSV中，供敏感性分析使用。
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

DATA_START = pd.Timestamp("2021-06-15")
DATA_END = pd.Timestamp("2021-12-31")

PEAK_SEARCH_START = pd.Timestamp("2021-07-01")
PEAK_SEARCH_END = pd.Timestamp("2021-11-15")

MIN_COUNTIES = 10
MIN_COUNTY_VALID_DAY_FRACTION = 0.50

MOVING_AVERAGE_DAYS = 7
ROLLING_CENTERED = True
ROLLING_MIN_PERIODS = 4

# 县级播种代理日
SEED_MIN_INCREASE_DAILY = 1.0 / 7.0
SEED_FRACTION_OF_AMPLITUDE = 0.03
SEED_CONSECUTIVE_DAYS = 7

# B图：播种代理日后的早期窗口
EARLY_START_DAY = 0
EARLY_END_DAY = 27
EARLY_WINDOW_LENGTH = EARLY_END_DAY - EARLY_START_DAY + 1

# C图：峰值日后的后期窗口
LATE_START_DAY_AFTER_PEAK = 0
LATE_END_DAY_AFTER_PEAK = 27
LATE_WINDOW_LENGTH = (
    LATE_END_DAY_AFTER_PEAK
    - LATE_START_DAY_AFTER_PEAK
    + 1
)

# 自动生成图题、坐标轴、页脚、CSV字段名和输出文件名。
# 以后只修改上面的四个时间参数即可。
EARLY_RANGE_TEXT = f"{EARLY_START_DAY}—{EARLY_END_DAY}"
LATE_RANGE_TEXT = (
    f"{LATE_START_DAY_AFTER_PEAK}—{LATE_END_DAY_AFTER_PEAK}"
)
EARLY_RANGE_FILE = f"{EARLY_START_DAY}到{EARLY_END_DAY}"
LATE_RANGE_FILE = (
    f"{LATE_START_DAY_AFTER_PEAK}到{LATE_END_DAY_AFTER_PEAK}"
)

EARLY_METRIC_COL = (
    f"EARLY_MEAN_RATE_SEED_PLUS_"
    f"{EARLY_START_DAY}_{EARLY_END_DAY}"
)
LATE_METRIC_COL = (
    f"LATE_MEAN_RATE_PEAK_PLUS_"
    f"{LATE_START_DAY_AFTER_PEAK}_{LATE_END_DAY_AFTER_PEAK}"
)
EARLY_POP_WEIGHTED_COL = EARLY_METRIC_COL + "_POP_WEIGHTED"
LATE_POP_WEIGHTED_COL = LATE_METRIC_COL + "_POP_WEIGHTED"

FORCE_SVI_COLUMN: Optional[str] = None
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

OUTPUT_DIR = (
    SCRIPT_DIR
    / (
        f"18_SVI标准差_前期后期病例率_州名单统一_"
        f"B播种后{EARLY_RANGE_FILE}天_"
        f"C峰值后{LATE_RANGE_FILE}天_"
        f"有效县至少{MIN_COUNTIES}"
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTY_METRICS_CSV = OUTPUT_DIR / "01_县级前期后期病例率指标.csv"
STATE_METRICS_CSV = OUTPUT_DIR / "02_州级BC指标.csv"

FIG_B = (
    OUTPUT_DIR
    / (
        f"图B_SVI标准差_县级播种后"
        f"{EARLY_RANGE_FILE}天平均病例率.png"
    )
)
FIG_C = (
    OUTPUT_DIR
    / (
        f"图C_SVI标准差_县级峰值后"
        f"{LATE_RANGE_FILE}天平均病例率.png"
    )
)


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
COUNTY_ALIASES = [
    "COUNTY", "County", "county", "COUNTY_NAME", "County Name"
]
POPULATION_ALIASES = [
    "POPULATION_2019", "population_2019", "POPULATION",
    "population", "Population", "POPESTIMATE2019",
    "POP_2019", "POP", "pop",
]
SVI_ALIASES = [
    "SVI_TOTAL", "RPL_THEMES", "SVI_OVERALL", "SVI",
    "SVI_THEME1", "RPL_THEME1", "svi", "rpl_themes",
]


# ============================================================
# 4. 通用工具
# ============================================================

def validate_window_parameters() -> None:
    """检查前、后期时间窗口是否合法。"""
    if EARLY_START_DAY < 0:
        raise ValueError("EARLY_START_DAY不能小于0。")
    if EARLY_END_DAY < EARLY_START_DAY:
        raise ValueError(
            "EARLY_END_DAY必须大于或等于EARLY_START_DAY。"
        )
    if LATE_START_DAY_AFTER_PEAK < 0:
        raise ValueError(
            "LATE_START_DAY_AFTER_PEAK不能小于0。"
        )
    if LATE_END_DAY_AFTER_PEAK < LATE_START_DAY_AFTER_PEAK:
        raise ValueError(
            "LATE_END_DAY_AFTER_PEAK必须大于或等于"
            "LATE_START_DAY_AFTER_PEAK。"
        )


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


def find_optional_column(
    df: pd.DataFrame,
    aliases: List[str],
) -> Optional[str]:
    mapping = {
        str(column).strip().lower(): str(column)
        for column in df.columns
    }

    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]

    return None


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
    county_col = find_optional_column(
        raw,
        COUNTY_ALIASES,
    )

    if FORCE_SVI_COLUMN is not None:
        if FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(
                f"指定的SVI字段不存在：{FORCE_SVI_COLUMN}"
            )
        svi_col = FORCE_SVI_COLUMN
    else:
        svi_col = find_column(raw, SVI_ALIASES, "SVI")

    selected = [
        fips_col,
        state_col,
        population_col,
        svi_col,
    ]

    if county_col is not None:
        selected.append(county_col)

    info = raw[selected].rename(
        columns={
            fips_col: "FIPS",
            state_col: "STATE",
            population_col: "POPULATION",
            svi_col: "SVI",
            **(
                {county_col: "COUNTY"}
                if county_col is not None
                else {}
            ),
        }
    ).copy()

    if "COUNTY" not in info.columns:
        info["COUNTY"] = ""

    info["FIPS"] = normalize_fips(info["FIPS"])
    info["STATE"] = (
        info["STATE"]
        .astype("string")
        .str.strip()
        .str.upper()
    )
    info["COUNTY"] = (
        info["COUNTY"]
        .astype("string")
        .str.strip()
    )
    info["POPULATION"] = pd.to_numeric(
        info["POPULATION"],
        errors="coerce",
    )
    info["SVI"] = pd.to_numeric(
        info["SVI"],
        errors="coerce",
    )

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
# 6. 读取NYT累计病例并计算日新增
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
        .agg(
            CUMULATIVE_CASES=("CUMULATIVE_CASES", "max")
        )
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

    panel = panel.sort_values(
        ["FIPS", "DATE"]
    )

    panel["CASE_RATE_MA7"] = (
        panel.groupby("FIPS")[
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

    return panel, valid_info


# ============================================================
# 8. 县级播种、峰值及前后期指标
# ============================================================

def find_seed_proxy_index(
    rates: np.ndarray,
    peak_index: int,
) -> Tuple[Optional[int], Optional[int], float, str]:
    pre_peak_rates = rates[:peak_index + 1]

    valid_indices = np.flatnonzero(
        np.isfinite(pre_peak_rates)
    )

    if len(valid_indices) < 21:
        return None, None, np.nan, "峰前有效数据不足"

    latest_trough_index = max(
        int(valid_indices[0]),
        peak_index - SEED_CONSECUTIVE_DAYS,
    )

    trough_candidates = valid_indices[
        valid_indices <= latest_trough_index
    ]

    if len(trough_candidates) == 0:
        return None, None, np.nan, "没有谷值候选"

    minimum_rate = np.nanmin(
        rates[trough_candidates]
    )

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


def extract_county_stage_metrics(
    county_data: pd.DataFrame,
) -> Optional[dict]:
    data = (
        county_data.sort_values("DATE")
        .reset_index(drop=True)
    )

    dates = data["DATE"]
    rates = data["CASE_RATE_MA7"].to_numpy(
        dtype=float
    )

    peak_mask = (
        dates.between(
            PEAK_SEARCH_START,
            PEAK_SEARCH_END,
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )

    peak_candidates = np.flatnonzero(
        peak_mask
    )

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

    # 县级播种左删失：谷值紧靠首批有效日
    first_valid_indices = np.flatnonzero(
        np.isfinite(rates[:peak_index + 1])
    )

    if len(first_valid_indices) == 0:
        return None

    first_valid_index = int(
        first_valid_indices[0]
    )

    if trough_index <= first_valid_index + 1:
        return None

    early_start_index = (
        seed_index + EARLY_START_DAY
    )
    early_end_index = (
        seed_index + EARLY_END_DAY
    )

    late_start_index = (
        peak_index + LATE_START_DAY_AFTER_PEAK
    )
    late_end_index = (
        peak_index + LATE_END_DAY_AFTER_PEAK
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
        len(early_segment) != EARLY_WINDOW_LENGTH
        or len(late_segment) != LATE_WINDOW_LENGTH
        or not np.all(np.isfinite(early_segment))
        or not np.all(np.isfinite(late_segment))
    ):
        return None

    return {
        "SEED_PROXY_DATE": pd.Timestamp(
            data.loc[seed_index, "DATE"]
        ),
        "PREWAVE_TROUGH_DATE": pd.Timestamp(
            data.loc[trough_index, "DATE"]
        ),
        "PEAK_DATE": pd.Timestamp(
            data.loc[peak_index, "DATE"]
        ),
        "PEAK_RATE_PER_100K_DAY": peak_rate,
        "SEED_THRESHOLD_PER_100K_DAY": (
            seed_threshold
        ),
        "SEED_METHOD": seed_method,

        "EARLY_WINDOW_START_DATE": pd.Timestamp(
            data.loc[early_start_index, "DATE"]
        ),
        "EARLY_WINDOW_END_DATE": pd.Timestamp(
            data.loc[early_end_index, "DATE"]
        ),
        EARLY_METRIC_COL: float(
            np.mean(early_segment)
        ),

        "LATE_WINDOW_START_DATE": pd.Timestamp(
            data.loc[late_start_index, "DATE"]
        ),
        "LATE_WINDOW_END_DATE": pd.Timestamp(
            data.loc[late_end_index, "DATE"]
        ),
        LATE_METRIC_COL: float(
            np.mean(late_segment)
        ),
    }


def build_county_metrics(
    panel: pd.DataFrame,
    valid_info: pd.DataFrame,
) -> pd.DataFrame:
    info_index = valid_info.set_index("FIPS")
    records = []

    for fips, group in panel.groupby("FIPS"):
        stage = extract_county_stage_metrics(
            group
        )

        if stage is None:
            continue

        row = info_index.loc[fips]

        records.append({
            "FIPS": fips,
            "STATE": str(row["STATE"]),
            "COUNTY": str(row["COUNTY"]),
            "POPULATION": float(row["POPULATION"]),
            "SVI": float(row["SVI"]),
            **stage,
        })

    result = pd.DataFrame(records)

    if result.empty:
        raise RuntimeError(
            "没有县同时满足前期和后期窗口要求。"
        )

    result.to_csv(
        COUNTY_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    return result


# ============================================================
# 9. 汇总为州级B/C指标
# ============================================================

def build_state_metrics(
    valid_info: pd.DataFrame,
    county_metrics: pd.DataFrame,
) -> pd.DataFrame:
    # X轴与A图保持一致：基于全部有效县计算州内SVI标准差
    state_svi = (
        valid_info.groupby(
            "STATE",
            as_index=False,
        )
        .agg(
            N_VALID_COUNTIES=("FIPS", "nunique"),
            SVI_MEAN=("SVI", "mean"),
            SVI_STD=(
                "SVI",
                lambda values: values.std(ddof=1),
            ),
        )
    )

    records = []

    for state, group in county_metrics.groupby("STATE"):
        if len(group) < MIN_COUNTIES:
            continue

        records.append({
            "STATE": state,
            "N_STAGE_COUNTIES": int(len(group)),

            # B图：县等权平均
            EARLY_METRIC_COL: float(
                group[EARLY_METRIC_COL].mean()
            ),

            # C图：县等权平均
            LATE_METRIC_COL: float(
                group[LATE_METRIC_COL].mean()
            ),

            # 人口加权敏感性结果
            EARLY_POP_WEIGHTED_COL: float(
                np.average(
                    group[EARLY_METRIC_COL],
                    weights=group["POPULATION"],
                )
            ),
            LATE_POP_WEIGHTED_COL: float(
                np.average(
                    group[LATE_METRIC_COL],
                    weights=group["POPULATION"],
                )
            ),
        })

    stage_state = pd.DataFrame(records)

    if stage_state.empty:
        raise RuntimeError(
            f"没有州满足至少{MIN_COUNTIES}个县同时具备"
            "前期和后期窗口。"
        )

    result = state_svi.merge(
        stage_state,
        on="STATE",
        how="inner",
    )

    result["STAGE_COUNTY_COVERAGE"] = (
        result["N_STAGE_COUNTIES"]
        / result["N_VALID_COUNTIES"]
    )

    result = (
        result.dropna(
            subset=[
                "SVI_STD",
                EARLY_METRIC_COL,
                LATE_METRIC_COL,
            ]
        )
        .sort_values("SVI_STD")
        .reset_index(drop=True)
    )

    if len(result) < 8:
        raise RuntimeError(
            f"最终只有{len(result)}个州，无法稳定绘图。"
        )

    result.to_csv(
        STATE_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    return result


# ============================================================
# 10. 绘图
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

    x = pair["SVI_STD"].to_numpy(
        dtype=float
    )
    y = pair[y_col].to_numpy(
        dtype=float
    )

    fig, ax = plt.subplots(
        figsize=FIGSIZE
    )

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
        slope, intercept = np.polyfit(
            x,
            y,
            1,
        )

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

        residual = y - (
            intercept + slope * x
        )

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

    handles, labels = (
        ax.get_legend_handles_labels()
    )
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
    validate_window_parameters()
    configure_matplotlib()

    print("=" * 82)
    print("州内SVI标准差与前期、后期病例率：B/C双图版")
    print("=" * 82)
    print(f"原数据目录：{RAW_DIR}")
    print(
        f"B图窗口：播种后第{EARLY_RANGE_TEXT}天，"
        f"共{EARLY_WINDOW_LENGTH}天"
    )
    print(
        f"C图窗口：峰值后第{LATE_RANGE_TEXT}天，"
        f"共{LATE_WINDOW_LENGTH}天"
    )

    county_info, svi_field = load_county_info()
    daily_cases = load_daily_cases()

    panel, valid_info = prepare_county_day_panel(
        county_info,
        daily_cases,
    )

    # 四个程序使用同一共同州名单；共同州由阶段完整县数量确定。
    common_config = UnifiedScreeningConfig(
        peak_search_start=PEAK_SEARCH_START,
        peak_search_end=PEAK_SEARCH_END,
        min_stage_counties=MIN_COUNTIES,
        seed_min_increase_daily=SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=SEED_CONSECUTIVE_DAYS,
        early_start_day=EARLY_START_DAY,
        early_end_day=EARLY_END_DAY,
        late_start_day_after_peak=LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=LATE_END_DAY_AFTER_PEAK,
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

    # SVI标准差使用共同州内全部基础有效县；B/C的Y轴只使用阶段完整县。
    panel = common_cohort.valid_panel
    valid_info = common_cohort.valid_info

    county_metrics = common_cohort.stage_county.rename(
        columns={
            "COMMON_EARLY_MEAN_RATE": EARLY_METRIC_COL,
            "COMMON_LATE_MEAN_RATE": LATE_METRIC_COL,
        }
    ).copy()

    county_metrics.to_csv(
        COUNTY_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    state_metrics = build_state_metrics(
        valid_info,
        county_metrics,
    )

    common_footer = (
        f"共同州要求至少{MIN_COUNTIES}个县同时具备前、后期完整窗口；"
        f"县级病例率采用{MOVING_AVERAGE_DAYS}日居中移动平均；"
        f"主峰搜索窗口："
        f"{PEAK_SEARCH_START.date()}—{PEAK_SEARCH_END.date()}。"
    )

    draw_one_scatter(
        data=state_metrics,
        y_col=EARLY_METRIC_COL,
        y_label=(
            f"县级播种后第{EARLY_RANGE_TEXT}天平均病例率"
            "（每10万人每日）"
        ),
        title=(
            f"(B) 州内SVI标准差与县级播种后"
            f"第{EARLY_RANGE_TEXT}天平均病例率"
        ),
        output_path=FIG_B,
        footer=(
            common_footer
            + (
                f" B图为各县播种后第{EARLY_RANGE_TEXT}天"
                f"均值的县等权平均，共{EARLY_WINDOW_LENGTH}天。"
            )
        ),
    )

    draw_one_scatter(
        data=state_metrics,
        y_col=LATE_METRIC_COL,
        y_label=(
            f"县级峰值后第{LATE_RANGE_TEXT}天平均病例率"
            "（每10万人每日）"
        ),
        title=(
            f"(C) 州内SVI标准差与县级峰值后"
            f"第{LATE_RANGE_TEXT}天平均病例率"
        ),
        output_path=FIG_C,
        footer=(
            common_footer
            + (
                f" C图为各县峰值后第{LATE_RANGE_TEXT}天"
                f"均值的县等权平均，共{LATE_WINDOW_LENGTH}天。"
            )
        ),
    )

    print("\n处理完成")
    print(f"识别的SVI字段：{svi_field}")
    print(f"最终进入B/C两图的州数：{len(state_metrics)}")
    print(f"县级指标：{COUNTY_METRICS_CSV}")
    print(f"州级指标：{STATE_METRICS_CSV}")
    print(f"共同阶段完整县名单：{stage_county_file}")
    print(f"共同州基础有效县名单：{valid_county_file}")
    print(f"共同州名单：{common_state_file}")
    print(f"B图：{FIG_B}")
    print(f"C图：{FIG_C}")
    print(
        "\n说明：州级CSV中同时保存了人口加权B/C指标，"
        "可作为敏感性分析。"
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
