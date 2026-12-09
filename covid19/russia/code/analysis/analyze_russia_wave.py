# -*- coding: utf-8 -*-
"""
俄罗斯 2022 年初 COVID-19 疫情波 × RSVI 综合分析（均值五分组·主体等权）

放置位置：
    项目根目录/数据处理-1/analyze_russia_wave.py

默认读取：
    项目根目录/可用数据/01_Russia_COVID19_daily.csv
    项目根目录/可用数据/03_Russia_federal_subject_RSVI2018_population2019.*

默认输出：
    数据处理-1/03_俄罗斯2022年初疫情波_RSVI均值五分组_主体等权综合分析_输出/
        图件/
        数据表/
        诊断/

主要输出：
1. RSVI 人口加权均值五分组：主体等权日历曲线、播种日对齐、峰值日对齐与峰值归一化曲线
2. RSVI 异质性（标准差）2×2 核心图
3. RSVI 整体水平（均值）2×2 核心图
4. 俄罗斯主体级疫情波形 2×2 特有图
5. 每个联邦主体的播种日、爆发日、峰值日和全部衍生指标 CSV
6. 固定样本名单、排除原因、名称匹配诊断、相关系数汇总

说明：
- 播种代理日：波前低谷后首次持续达到本波振幅 10% 的日期。
- 爆发日：播种日后首次持续达到本波振幅 30% 的日期。
- 波结束日：峰值后首次连续 14 天低于本波振幅 20% 的起始日。
- 所有时间均从每个联邦主体自身的 7 日移动平均病例率曲线识别。
- 五分组按主体 RSVI 人口加权均值划分；组曲线为联邦主体病例率的等权平均，不再按主体人口加权。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import math
import re
import sys
import unicodedata
import warnings
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import AutoMinorLocator

try:
    from scipy.stats import pearsonr, spearmanr, t as student_t
except ImportError as exc:
    raise ImportError(
        "缺少 scipy。请在当前 Python 环境中运行：pip install scipy"
    ) from exc

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. 用户可修改参数
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR
DATA_DIR = _COUNTRY_DIR / "data/preprocessed"

COVID_FILE = DATA_DIR / "01_Russia_COVID19_daily.csv"
RSVI_FILE_GLOB = "03_Russia_federal_subject_RSVI2018_population2019*"

OUTPUT_DIR = SCRIPT_DIR / "03_俄罗斯2022年初疫情波_RSVI均值五分组_主体等权综合分析_输出"
FIG_DIR = OUTPUT_DIR / "图件"
TABLE_DIR = OUTPUT_DIR / "数据表"
DIAG_DIR = OUTPUT_DIR / "诊断"

# 为识别完整波形，需要比 2022-01—05 读取得更宽。
READ_START = pd.Timestamp("2021-12-01")
READ_END = pd.Timestamp("2022-06-30")

# 日历时间描述图显示范围。
CALENDAR_PLOT_START = pd.Timestamp("2022-01-01")
CALENDAR_PLOT_END = pd.Timestamp("2022-05-31")

# 在该区间内识别本次主峰，避免识别到前一波或后续秋季波。
PEAK_SEARCH_START = pd.Timestamp("2022-01-15")
PEAK_SEARCH_END = pd.Timestamp("2022-04-15")

REFERENCE_DATE = pd.Timestamp("2022-01-01")

ROLLING_DAYS = 7
ROLLING_CENTER = False  # 为与常见疫情程序一致，默认右对齐；若美国程序为中心平均可改为 True。

# 波形识别阈值：相对于“低谷—峰值”振幅。
SEED_FRACTION = 0.10
OUTBREAK_FRACTION = 0.30
END_FRACTION = 0.20
HALF_FRACTION = 0.50

# “持续达到阈值”的判定。
SUSTAIN_WINDOW_DAYS = 7
SUSTAIN_MIN_DAYS = 5
END_SUSTAIN_DAYS = 14
HALF_DOWN_SUSTAIN_DAYS = 5

# 波前低谷搜索：峰值前 70—14 天。
TROUGH_LOOKBACK_MAX_DAYS = 70
TROUGH_LOOKBACK_MIN_DAYS = 14

# 数据质量控制。
MIN_DATA_COVERAGE = 0.90
MAX_CONSECUTIVE_MISSING = 3
MIN_INTERNAL_UNITS = 10  # 若 RSVI 表没有下级单元数字段，则不执行这一项。
MIN_PEAK_RATE = 1.0      # 峰值至少 1 例/10万人/日，避免纯噪声曲线。
BASELINE_SIGNAL_MULTIPLIER = 3.0

# 对齐曲线范围。
SEED_ALIGN_START = -14
SEED_ALIGN_END = 70
PEAK_ALIGN_START = -28
PEAK_ALIGN_END = 42

# 输出设置。
SAVE_PNG_DPI = 500
SAVE_PDF = True

# 五分组曲线：每个联邦主体权重相同，并显示主体间均值的95%置信区间。
PLOT_GROUP_CI = True
GROUP_CI_LEVEL = 0.95

# 散点图仅标注最异常/最有影响的少数主体，避免78个标签重叠。
ANNOTATE_MODE = "extreme"   # 可选："none"、"all"、"extreme"
ANNOTATE_MAX_POINTS = 8


# ============================================================
# 2. 绘图风格
# ============================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "Arial Unicode MS", "DejaVu Sans"
    ],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})


# ============================================================
# 3. 字段候选与名称统一
# ============================================================
DATE_CANDIDATES = [
    "date", "Date", "DATE", "report_date", "observation_date",
    "日期", "day"
]
REGION_CANDIDATES = [
    "region", "Region", "REGION", "federal_subject", "subject",
    "region_name", "region_en", "Federal_subject", "地区", "联邦主体"
]
DAILY_CASE_CANDIDATES = [
    "new_cases", "daily_cases", "cases_new", "new_confirmed",
    "daily_confirmed", "confirmed_new", "new_infections",
    "新增病例", "日新增病例", "cases"
]
CUM_CASE_CANDIDATES = [
    "cumulative_cases", "total_cases", "confirmed", "cases_total",
    "cum_cases", "累计病例", "累计确诊"
]
POP_CANDIDATES = [
    "POPULATION_2019", "population_2019", "Population_2019",
    "POP2019", "pop_2019", "population", "POPULATION", "人口"
]
RSVI_MEAN_CANDIDATES = [
    "RSVI_POP_WEIGHTED_MEAN_2018", "RSVI_WEIGHTED_MEAN_2018",
    "RSVI_MEAN_2018", "RSVI_POP_WEIGHTED_MEAN", "RSVI_MEAN"
]
RSVI_SD_CANDIDATES = [
    "RSVI_POP_WEIGHTED_SD_2018", "RSVI_WEIGHTED_SD_2018",
    "RSVI_SD_2018", "RSVI_POP_WEIGHTED_SD", "RSVI_SD"
]
N_UNITS_CANDIDATES = [
    "N_MUNICIPALITY", "N_MUNICIPALITIES", "N_MUNICIPAL_UNITS",
    "N_UNITS", "N_DISTRICTS", "MUNICIPALITY_COUNT", "n_units",
    "下级单元数", "市政单元数"
]
FEDERAL_DISTRICT_CANDIDATES = [
    "FEDERAL_DISTRICT", "federal_district", "Federal_District",
    "district", "联邦管区"
]
LABEL_CANDIDATES = [
    "ABBR", "abbr", "SHORT_NAME", "short_name", "CODE", "code"
]

# 常见英文名称差异。键和值都会先经过 normalize_name。
RAW_NAME_ALIASES = {
    "st petersburg": "saint petersburg",
    "saint-petersburg": "saint petersburg",
    "st. petersburg": "saint petersburg",
    "moscow city": "moscow",
    "city of moscow": "moscow",
    "sevastopol city": "sevastopol",
    "city of sevastopol": "sevastopol",
    "altay krai": "altai krai",
    "altay republic": "altai republic",
    "republic of altay": "altai republic",
    "republic of altai": "altai republic",
    "sakha yakutia": "republic of sakha yakutia",
    "sakha republic yakutia": "republic of sakha yakutia",
    "republic of sakha": "republic of sakha yakutia",
    "north ossetia alania": "republic of north ossetia alania",
    "north ossetia–alania": "republic of north ossetia alania",
    "khanty mansi autonomous okrug yugra": "khanty mansi autonomous okrug",
    "khanty-mansi autonomous okrug - yugra": "khanty mansi autonomous okrug",
    "khanty-mansi autonomous okrug—yugra": "khanty mansi autonomous okrug",
    "yamalo nenets autonomous okrug": "yamalo nenets autonomous okrug",
    "yamal nenets autonomous okrug": "yamalo nenets autonomous okrug",
    "nenetsia": "nenets autonomous okrug",
    "jewish ao": "jewish autonomous oblast",
    "chukotka ao": "chukotka autonomous okrug",
}


def normalize_name(value: object) -> str:
    """将地区名称转换为适合匹配的统一键。"""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = text.replace("ё", "е")
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = re.sub(r"[\.,;:()\[\]{}'\"]", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


NAME_ALIASES = {
    normalize_name(k): normalize_name(v) for k, v in RAW_NAME_ALIASES.items()
}


def canonical_region_key(value: object) -> str:
    key = normalize_name(value)
    return NAME_ALIASES.get(key, key)


# ============================================================
# 4. 通用读表和字段识别
# ============================================================
def ensure_directories() -> None:
    for folder in [OUTPUT_DIR, FIG_DIR, TABLE_DIR, DIAG_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到文件：{path}")

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(path, engine="openpyxl")
        except ImportError as exc:
            raise ImportError("读取 Excel 需要 openpyxl：pip install openpyxl") from exc

    last_error: Optional[Exception] = None
    for encoding in ["utf-8-sig", "utf-8", "gbk", "cp1251", "latin1"]:
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"无法读取 {path}，最后错误：{last_error}")


def find_rsvi_file() -> Path:
    matches = sorted(DATA_DIR.glob(RSVI_FILE_GLOB))
    matches = [p for p in matches if p.suffix.lower() in {".csv", ".xlsx", ".xls"}]
    if not matches:
        raise FileNotFoundError(
            f"在 {DATA_DIR} 中未找到匹配 {RSVI_FILE_GLOB} 的 CSV/Excel 文件。"
        )
    if len(matches) > 1:
        print("检测到多个 RSVI 文件，默认使用第一个：")
        for p in matches:
            print("  -", p.name)
    return matches[0]


def find_column(
    df: pd.DataFrame,
    candidates: Sequence[str],
    label: str,
    required: bool = True,
) -> Optional[str]:
    direct = {str(c).strip(): c for c in df.columns}
    lower = {str(c).strip().lower(): c for c in df.columns}

    for cand in candidates:
        if cand in direct:
            return direct[cand]
        if cand.lower() in lower:
            return lower[cand.lower()]

    # 宽松匹配：删除空格和符号后比较。
    def compact(s: object) -> str:
        return re.sub(r"[^a-z0-9一-龥]+", "", str(s).lower())

    compact_map = {compact(c): c for c in df.columns}
    for cand in candidates:
        key = compact(cand)
        if key in compact_map:
            return compact_map[key]

    if required:
        raise KeyError(
            f"无法识别{label}字段。\n"
            f"尝试过：{list(candidates)}\n"
            f"当前表头：{list(df.columns)}"
        )
    return None


def parse_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=False)
    if parsed.notna().mean() < 0.80:
        parsed_alt = pd.to_datetime(series, errors="coerce", dayfirst=True)
        if parsed_alt.notna().sum() > parsed.notna().sum():
            parsed = parsed_alt
    return parsed.dt.normalize()


def to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.replace(r"[^0-9eE+\-.]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def looks_cumulative(df: pd.DataFrame, region_col: str, date_col: str, value_col: str) -> bool:
    name = value_col.lower()
    if any(token in name for token in ["new", "daily", "新增", "日增"]):
        return False
    if any(token in name for token in ["cumulative", "total", "confirmed", "累计"]):
        return True

    test = df[[region_col, date_col, value_col]].dropna().copy()
    if test.empty:
        return False
    test = test.sort_values([region_col, date_col])
    diffs = test.groupby(region_col)[value_col].diff()
    valid = diffs.dropna()
    if valid.empty:
        return False
    nondecreasing_ratio = (valid >= 0).mean()
    return bool(nondecreasing_ratio >= 0.93)


# ============================================================
# 5. 数据加载与整理
# ============================================================
def load_rsvi_info(path: Path) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    raw = read_table(path)

    region_col = find_column(raw, REGION_CANDIDATES, "联邦主体名称")
    pop_col = find_column(raw, POP_CANDIDATES, "2019年人口")
    mean_col = find_column(raw, RSVI_MEAN_CANDIDATES, "RSVI人口加权均值")
    sd_col = find_column(raw, RSVI_SD_CANDIDATES, "RSVI人口加权标准差")
    units_col = find_column(raw, N_UNITS_CANDIDATES, "下级行政单元数量", required=False)
    district_col = find_column(raw, FEDERAL_DISTRICT_CANDIDATES, "联邦管区", required=False)
    label_col = find_column(raw, LABEL_CANDIDATES, "主体简称", required=False)

    keep = [region_col, pop_col, mean_col, sd_col]
    for col in [units_col, district_col, label_col]:
        if col is not None and col not in keep:
            keep.append(col)

    info = raw[keep].copy()
    rename_map = {
        region_col: "region_info",
        pop_col: "population",
        mean_col: "rsvi_mean",
        sd_col: "rsvi_sd",
    }
    if units_col is not None:
        rename_map[units_col] = "n_units"
    if district_col is not None:
        rename_map[district_col] = "federal_district"
    if label_col is not None:
        rename_map[label_col] = "label"
    info = info.rename(columns=rename_map)

    info["region_key"] = info["region_info"].map(canonical_region_key)
    info["population"] = to_numeric(info["population"])
    info["rsvi_mean"] = to_numeric(info["rsvi_mean"])
    info["rsvi_sd"] = to_numeric(info["rsvi_sd"])
    if "n_units" in info.columns:
        info["n_units"] = to_numeric(info["n_units"])
    else:
        info["n_units"] = np.nan
    if "federal_district" not in info.columns:
        info["federal_district"] = np.nan
    if "label" not in info.columns:
        info["label"] = info["region_info"].astype(str)

    info = info.replace([np.inf, -np.inf], np.nan)
    info = info.dropna(subset=["region_key", "population", "rsvi_mean", "rsvi_sd"])
    info = info[info["population"] > 0].copy()

    # 若同一主体出现重复行，优先保留非缺失最多的一行。
    info["_nonnull"] = info.notna().sum(axis=1)
    info = (
        info.sort_values(["region_key", "_nonnull"], ascending=[True, False])
        .drop_duplicates("region_key", keep="first")
        .drop(columns="_nonnull")
        .reset_index(drop=True)
    )

    used = {
        "region": region_col,
        "population": pop_col,
        "rsvi_mean": mean_col,
        "rsvi_sd": sd_col,
        "n_units": units_col,
        "federal_district": district_col,
        "label": label_col,
    }
    return info, used


def load_covid_daily(path: Path) -> Tuple[pd.DataFrame, Dict[str, str], bool, int]:
    raw = read_table(path)

    region_col = find_column(raw, REGION_CANDIDATES, "联邦主体名称")
    date_col = find_column(raw, DATE_CANDIDATES, "日期")

    daily_col = find_column(raw, DAILY_CASE_CANDIDATES, "日新增病例", required=False)
    cumulative_col = find_column(raw, CUM_CASE_CANDIDATES, "累计病例", required=False)

    if daily_col is None and cumulative_col is None:
        raise KeyError(
            "无法识别病例字段。至少需要日新增病例或累计病例字段。\n"
            f"当前表头：{list(raw.columns)}"
        )

    value_col = daily_col if daily_col is not None else cumulative_col
    assert value_col is not None

    df = raw[[region_col, date_col, value_col]].copy()
    df = df.rename(columns={region_col: "region_covid", date_col: "date", value_col: "cases_raw"})
    df["date"] = parse_dates(df["date"])
    df["cases_raw"] = to_numeric(df["cases_raw"])
    df["region_key"] = df["region_covid"].map(canonical_region_key)
    df = df.dropna(subset=["date", "region_key", "cases_raw"])

    is_cumulative = looks_cumulative(
        df.rename(columns={"region_covid": region_col, "date": date_col, "cases_raw": value_col}),
        region_col,
        date_col,
        value_col,
    )

    if is_cumulative:
        agg = (
            df.groupby(["region_key", "date"], as_index=False)
            .agg(region_covid=("region_covid", "first"), cumulative_cases=("cases_raw", "max"))
            .sort_values(["region_key", "date"])
        )
        agg["new_cases"] = agg.groupby("region_key")["cumulative_cases"].diff()
    else:
        agg = (
            df.groupby(["region_key", "date"], as_index=False)
            .agg(region_covid=("region_covid", "first"), new_cases=("cases_raw", "sum"))
            .sort_values(["region_key", "date"])
        )

    negative_count = int((agg["new_cases"] < 0).sum())
    agg.loc[agg["new_cases"] < 0, "new_cases"] = 0.0
    agg = agg[(agg["date"] >= READ_START) & (agg["date"] <= READ_END)].copy()

    used = {"region": region_col, "date": date_col, "cases": value_col}
    return agg, used, is_cumulative, negative_count


def max_consecutive_true(values: Iterable[bool]) -> int:
    best = 0
    current = 0
    for value in values:
        if bool(value):
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def build_subject_series(
    covid: pd.DataFrame,
    info: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    covid_keys = set(covid["region_key"].dropna())
    info_keys = set(info["region_key"].dropna())

    unmatched_covid = sorted(covid_keys - info_keys)
    unmatched_info = sorted(info_keys - covid_keys)

    match_rows: List[dict] = []
    info_key_list = sorted(info_keys)
    covid_key_list = sorted(covid_keys)
    for key in unmatched_covid:
        suggestions = get_close_matches(key, info_key_list, n=3, cutoff=0.45)
        match_rows.append({
            "source": "仅病例表存在",
            "region_key": key,
            "suggestions": " | ".join(suggestions),
        })
    for key in unmatched_info:
        suggestions = get_close_matches(key, covid_key_list, n=3, cutoff=0.45)
        match_rows.append({
            "source": "仅RSVI表存在",
            "region_key": key,
            "suggestions": " | ".join(suggestions),
        })
    match_diag = pd.DataFrame(match_rows)

    common_info = info[info["region_key"].isin(covid_keys)].copy()
    full_index = pd.date_range(READ_START, READ_END, freq="D")

    panel_rows: List[pd.DataFrame] = []
    quality_rows: List[dict] = []

    for row in common_info.itertuples(index=False):
        sub = covid[covid["region_key"] == row.region_key][["date", "new_cases"]].copy()
        sub = sub.groupby("date", as_index=True)["new_cases"].sum().sort_index()
        reindexed = sub.reindex(full_index)

        coverage = float(reindexed.notna().mean())
        max_gap = max_consecutive_true(reindexed.isna().to_numpy())

        reasons: List[str] = []
        if coverage < MIN_DATA_COVERAGE:
            reasons.append(f"病例覆盖率<{MIN_DATA_COVERAGE:.0%}")
        if max_gap > MAX_CONSECUTIVE_MISSING:
            reasons.append(f"最长连续缺失>{MAX_CONSECUTIVE_MISSING}天")
        if not np.isfinite(row.population) or row.population <= 0:
            reasons.append("人口无效")
        if not np.isfinite(row.rsvi_mean):
            reasons.append("RSVI均值缺失")
        if not np.isfinite(row.rsvi_sd):
            reasons.append("RSVI标准差缺失")
        if np.isfinite(row.n_units) and row.n_units < MIN_INTERNAL_UNITS:
            reasons.append(f"下级单元数<{MIN_INTERNAL_UNITS}")

        quality_rows.append({
            "region": row.region_info,
            "region_key": row.region_key,
            "coverage": coverage,
            "max_consecutive_missing": max_gap,
            "n_units": row.n_units,
            "base_valid": len(reasons) == 0,
            "base_exclusion_reason": "; ".join(reasons),
        })

        if reasons:
            continue

        # 已保证所有缺失段不超过 3 天，可安全做线性插值。
        filled = reindexed.interpolate(method="time", limit_direction="both")
        filled = filled.clip(lower=0)
        rate = filled / float(row.population) * 100000.0
        smooth = rate.rolling(
            ROLLING_DAYS,
            min_periods=ROLLING_DAYS,
            center=ROLLING_CENTER,
        ).mean()

        subject_panel = pd.DataFrame({
            "date": full_index,
            "region": row.region_info,
            "region_key": row.region_key,
            "label": row.label,
            "population": float(row.population),
            "rsvi_mean": float(row.rsvi_mean),
            "rsvi_sd": float(row.rsvi_sd),
            "n_units": row.n_units,
            "federal_district": row.federal_district,
            "new_cases": filled.to_numpy(),
            "daily_rate": rate.to_numpy(),
            "rate_ma7": smooth.to_numpy(),
        })
        panel_rows.append(subject_panel)

    panel = pd.concat(panel_rows, ignore_index=True) if panel_rows else pd.DataFrame()
    quality = pd.DataFrame(quality_rows)
    return panel, quality, match_diag


# ============================================================
# 6. 波形识别与指标计算
# ============================================================
def sustained_above(series: pd.Series, date: pd.Timestamp, threshold: float) -> bool:
    future = series.loc[date: date + pd.Timedelta(days=SUSTAIN_WINDOW_DAYS - 1)].dropna()
    if len(future) < SUSTAIN_WINDOW_DAYS:
        return False
    return int((future >= threshold).sum()) >= SUSTAIN_MIN_DAYS


def sustained_below(series: pd.Series, date: pd.Timestamp, threshold: float, days: int) -> bool:
    future = series.loc[date: date + pd.Timedelta(days=days - 1)].dropna()
    return len(future) == days and bool((future <= threshold).all())


def first_sustained_crossing(
    series: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    threshold: float,
    require_weekly_increase: bool,
) -> Optional[pd.Timestamp]:
    dates = pd.date_range(start, end, freq="D")
    for date in dates:
        if date not in series.index or pd.isna(series.loc[date]):
            continue
        if series.loc[date] < threshold:
            continue
        if require_weekly_increase:
            previous = date - pd.Timedelta(days=7)
            if previous not in series.index or pd.isna(series.loc[previous]):
                continue
            if series.loc[date] <= series.loc[previous]:
                continue
        if sustained_above(series, date, threshold):
            return date
    return None


def window_values(
    series: pd.Series,
    anchor: pd.Timestamp,
    start_offset: int,
    end_offset: int,
) -> pd.Series:
    expected = pd.date_range(
        anchor + pd.Timedelta(days=start_offset),
        anchor + pd.Timedelta(days=end_offset),
        freq="D",
    )
    return series.reindex(expected)


def complete_window(
    series: pd.Series,
    anchor: pd.Timestamp,
    start_offset: int,
    end_offset: int,
) -> Optional[pd.Series]:
    values = window_values(series, anchor, start_offset, end_offset)
    if values.isna().any():
        return None
    return values.astype(float)


def detect_wave_for_subject(subject_panel: pd.DataFrame) -> dict:
    subject_panel = subject_panel.sort_values("date")
    series = subject_panel.set_index("date")["rate_ma7"].astype(float)
    first = subject_panel.iloc[0]

    result = {
        "region": first["region"],
        "region_key": first["region_key"],
        "label": first["label"],
        "population": first["population"],
        "rsvi_mean": first["rsvi_mean"],
        "rsvi_sd": first["rsvi_sd"],
        "n_units": first["n_units"],
        "federal_district": first["federal_district"],
        "wave_valid": False,
        "wave_exclusion_reason": "",
    }

    reasons: List[str] = []

    peak_segment = series.loc[PEAK_SEARCH_START:PEAK_SEARCH_END].dropna()
    if peak_segment.empty:
        reasons.append("峰值搜索区间无有效数据")
        result["wave_exclusion_reason"] = "; ".join(reasons)
        return result

    peak_date = pd.Timestamp(peak_segment.idxmax())
    peak_rate = float(peak_segment.loc[peak_date])
    if peak_date in {peak_segment.index.min(), peak_segment.index.max()}:
        reasons.append("峰值位于搜索区间边界")
    if peak_rate < MIN_PEAK_RATE:
        reasons.append(f"峰值病例率<{MIN_PEAK_RATE}")

    trough_start = max(
        READ_START,
        peak_date - pd.Timedelta(days=TROUGH_LOOKBACK_MAX_DAYS),
    )
    trough_end = peak_date - pd.Timedelta(days=TROUGH_LOOKBACK_MIN_DAYS)
    trough_segment = series.loc[trough_start:trough_end].dropna()
    if trough_segment.empty:
        reasons.append("波前低谷搜索区间无有效数据")
        result.update({"peak_date": peak_date, "peak_rate": peak_rate})
        result["wave_exclusion_reason"] = "; ".join(reasons)
        return result

    trough_date = pd.Timestamp(trough_segment.idxmin())
    trough_rate = float(trough_segment.loc[trough_date])
    amplitude = peak_rate - trough_rate
    baseline_sd = float(trough_segment.std(ddof=1)) if len(trough_segment) > 1 else 0.0

    if not np.isfinite(amplitude) or amplitude <= 0:
        reasons.append("低谷—峰值振幅<=0")
    if baseline_sd > 0 and amplitude <= BASELINE_SIGNAL_MULTIPLIER * baseline_sd:
        reasons.append(f"波幅不高于波前噪声的{BASELINE_SIGNAL_MULTIPLIER:g}倍")

    seed_threshold = trough_rate + SEED_FRACTION * amplitude
    outbreak_threshold = trough_rate + OUTBREAK_FRACTION * amplitude
    end_threshold = trough_rate + END_FRACTION * amplitude
    half_threshold = trough_rate + HALF_FRACTION * amplitude

    seed_date = first_sustained_crossing(
        series,
        trough_date + pd.Timedelta(days=1),
        peak_date - pd.Timedelta(days=1),
        seed_threshold,
        require_weekly_increase=True,
    )
    if seed_date is None:
        reasons.append("未识别播种代理日")

    outbreak_date: Optional[pd.Timestamp] = None
    if seed_date is not None:
        outbreak_date = first_sustained_crossing(
            series,
            seed_date + pd.Timedelta(days=1),
            peak_date - pd.Timedelta(days=1),
            outbreak_threshold,
            require_weekly_increase=True,
        )
    if outbreak_date is None:
        reasons.append("未识别爆发日")

    end_date: Optional[pd.Timestamp] = None
    end_search_start = peak_date + pd.Timedelta(days=1)
    end_search_end = READ_END - pd.Timedelta(days=END_SUSTAIN_DAYS - 1)
    for date in pd.date_range(end_search_start, end_search_end, freq="D"):
        if date in series.index and pd.notna(series.loc[date]):
            if series.loc[date] <= end_threshold and sustained_below(
                series, date, end_threshold, END_SUSTAIN_DAYS
            ):
                end_date = date
                break

    result.update({
        "trough_date": trough_date,
        "trough_rate": trough_rate,
        "peak_date": peak_date,
        "peak_rate": peak_rate,
        "wave_amplitude": amplitude,
        "baseline_sd": baseline_sd,
        "seed_threshold": seed_threshold,
        "outbreak_threshold": outbreak_threshold,
        "end_threshold": end_threshold,
        "half_threshold": half_threshold,
        "seed_date": seed_date,
        "outbreak_date": outbreak_date,
        "end_date": end_date,
    })

    # 以下核心指标要求播种和爆发均识别成功。
    if seed_date is not None:
        result["seed_day_from_ref"] = int((seed_date - REFERENCE_DATE).days)
        result["seed_to_peak_days"] = int((peak_date - seed_date).days)

        seed_auc = complete_window(series, seed_date, 0, 27)
        result["seed_auc_0_27"] = float(seed_auc.sum()) if seed_auc is not None else np.nan
        result["seed_mean_0_27"] = float(seed_auc.mean()) if seed_auc is not None else np.nan

        growth_window = complete_window(series, seed_date, 0, 14)
        if growth_window is not None:
            x = np.arange(len(growth_window), dtype=float)
            y = np.log(growth_window.to_numpy(dtype=float) + 0.1)
            slope = float(np.polyfit(x, y, 1)[0])
            result["growth_log_slope_day_0_14"] = slope
            result["growth_week_seed_0_14"] = float(np.exp(7.0 * slope) - 1.0)
        else:
            result["growth_log_slope_day_0_14"] = np.nan
            result["growth_week_seed_0_14"] = np.nan

        seed_vol = complete_window(series, seed_date, -7, 14)
        if seed_vol is not None and amplitude > 0:
            result["seed_volatility_amp"] = float(seed_vol.std(ddof=1) / amplitude)
            mean_seed_vol = float(seed_vol.mean())
            result["seed_cv"] = (
                float(seed_vol.std(ddof=1) / mean_seed_vol)
                if mean_seed_vol > 0 else np.nan
            )
        else:
            result["seed_volatility_amp"] = np.nan
            result["seed_cv"] = np.nan

    if outbreak_date is not None:
        result["outbreak_day_from_ref"] = int((outbreak_date - REFERENCE_DATE).days)
        result["outbreak_to_peak_days"] = int((peak_date - outbreak_date).days)
    if seed_date is not None and outbreak_date is not None:
        result["seed_to_outbreak_days"] = int((outbreak_date - seed_date).days)

    post_0_14 = complete_window(series, peak_date, 0, 14)
    result["post_peak_auc_0_14"] = float(post_0_14.sum()) if post_0_14 is not None else np.nan
    result["post_peak_rel_0_14"] = (
        float(post_0_14.mean() / peak_rate)
        if post_0_14 is not None and peak_rate > 0 else np.nan
    )

    post_21_42 = complete_window(series, peak_date, 21, 42)
    result["post_peak_rel_21_42"] = (
        float(post_21_42.mean() / peak_rate)
        if post_21_42 is not None and peak_rate > 0 else np.nan
    )

    peak_shape = complete_window(series, peak_date, -14, 14)
    result["peak_sharpness"] = (
        float(peak_rate / peak_shape.mean())
        if peak_shape is not None and peak_shape.mean() > 0 else np.nan
    )

    # 半峰宽：只统计包含主峰的连续高于半峰阈值时段。
    if peak_date in series.index and pd.notna(series.loc[peak_date]):
        left = peak_date
        while left - pd.Timedelta(days=1) in series.index:
            prev = left - pd.Timedelta(days=1)
            if pd.isna(series.loc[prev]) or series.loc[prev] < half_threshold:
                break
            left = prev
        right = peak_date
        while right + pd.Timedelta(days=1) in series.index:
            nxt = right + pd.Timedelta(days=1)
            if pd.isna(series.loc[nxt]) or series.loc[nxt] < half_threshold:
                break
            right = nxt
        result["half_peak_width_days"] = int((right - left).days + 1)
    else:
        result["half_peak_width_days"] = np.nan

    # 峰后下降半衰期：首次降到半峰阈值并连续 5 天不反弹。
    decline_half_date: Optional[pd.Timestamp] = None
    half_end = READ_END - pd.Timedelta(days=HALF_DOWN_SUSTAIN_DAYS - 1)
    for date in pd.date_range(peak_date + pd.Timedelta(days=1), half_end, freq="D"):
        if date in series.index and pd.notna(series.loc[date]):
            if series.loc[date] <= half_threshold and sustained_below(
                series, date, half_threshold, HALF_DOWN_SUSTAIN_DAYS
            ):
                decline_half_date = date
                break
    result["decline_half_date"] = decline_half_date
    result["decline_half_life_days"] = (
        int((decline_half_date - peak_date).days)
        if decline_half_date is not None else np.nan
    )

    if seed_date is not None and end_date is not None:
        result["wave_duration_days"] = int((end_date - seed_date).days)
        wave_values = complete_window(series, seed_date, 0, int((end_date - seed_date).days))
        result["wave_auc"] = float(wave_values.sum()) if wave_values is not None else np.nan
    else:
        result["wave_duration_days"] = np.nan
        result["wave_auc"] = np.nan

    # 核心顺序检查。
    if seed_date is not None and outbreak_date is not None:
        if not (trough_date < seed_date < outbreak_date < peak_date):
            reasons.append("时间顺序不满足 低谷<播种<爆发<峰值")

    result["wave_valid"] = len(reasons) == 0
    result["wave_exclusion_reason"] = "; ".join(reasons)
    return result


def calculate_all_metrics(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region_key, sub in panel.groupby("region_key", sort=True):
        _ = region_key
        rows.append(detect_wave_for_subject(sub))
    metrics = pd.DataFrame(rows)

    date_cols = [
        "trough_date", "seed_date", "outbreak_date", "peak_date",
        "end_date", "decline_half_date"
    ]
    for col in date_cols:
        if col in metrics.columns:
            metrics[col] = pd.to_datetime(metrics[col], errors="coerce")
    return metrics


# ============================================================
# 7. 固定样本和五分组
# ============================================================
CORE_REQUIRED_METRICS = [
    "seed_day_from_ref",
    "outbreak_day_from_ref",
    "seed_to_outbreak_days",
    "outbreak_to_peak_days",
    "seed_auc_0_27",
    "post_peak_rel_0_14",
    "growth_week_seed_0_14",
    "seed_volatility_amp",
    "post_peak_rel_21_42",
    "seed_to_peak_days",
    "peak_rate",
    "half_peak_width_days",
    "decline_half_life_days",
]


def build_fixed_sample(metrics: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out = metrics.copy()
    missing_cols = [c for c in CORE_REQUIRED_METRICS if c not in out.columns]
    if missing_cols:
        raise KeyError(f"核心指标字段缺失：{missing_cols}")

    core_complete = out[CORE_REQUIRED_METRICS].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    out["core_complete"] = core_complete
    out["fixed_sample"] = out["wave_valid"].fillna(False) & out["core_complete"]

    def sample_reason(row: pd.Series) -> str:
        reasons = []
        if not bool(row.get("wave_valid", False)):
            reasons.append(str(row.get("wave_exclusion_reason", "波形无效")))
        missing = [c for c in CORE_REQUIRED_METRICS if pd.isna(row.get(c, np.nan))]
        if missing:
            reasons.append("核心指标缺失:" + ",".join(missing))
        return "; ".join([r for r in reasons if r and r != "nan"])

    out["fixed_exclusion_reason"] = out.apply(sample_reason, axis=1)
    fixed = out[out["fixed_sample"]].copy().reset_index(drop=True)

    if len(fixed) < 20:
        raise RuntimeError(
            f"固定核心样本仅 {len(fixed)} 个，数量过少。请检查字段匹配、病例数据完整性和阈值设置。"
        )

    # 按主体 RSVI 人口加权均值从低到高分为五组。
    # rank(method="first") 用于稳定处理并列值，确保 qcut 能形成五个数量尽量相等的组。
    rank = fixed["rsvi_mean"].rank(method="first")
    fixed["rsvi_mean_group"] = pd.qcut(
        rank,
        q=5,
        labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
    ).astype(str)
    return fixed, out


# ============================================================
# 8. 曲线计算与绘制
# ============================================================
def equal_subject_group_curve(
    df: pd.DataFrame,
    time_col: str,
    value_col: str = "rate_ma7",
) -> pd.DataFrame:
    """
    计算主体等权五分组曲线。

    第一步确保每个“主体-时间点”只有一个值；第二步在组内直接平均主体病例率。
    因此莫斯科等大人口主体与小人口主体具有相同权重。
    同时输出主体间标准差、标准误和 t 分布95%置信区间。
    """
    cols = ["rsvi_mean_group", "region_key", time_col, value_col]
    work = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()

    per_subject = (
        work.groupby(["rsvi_mean_group", "region_key", time_col], as_index=False)[value_col]
        .mean()
    )
    curve = (
        per_subject.groupby(["rsvi_mean_group", time_col], as_index=False)[value_col]
        .agg(value="mean", subject_sd="std", n_subjects="count")
    )
    curve["subject_sem"] = curve["subject_sd"] / np.sqrt(curve["n_subjects"])

    alpha = 1.0 - GROUP_CI_LEVEL
    dof = (curve["n_subjects"] - 1).clip(lower=1)
    curve["t_critical"] = student_t.ppf(1.0 - alpha / 2.0, dof)
    curve.loc[curve["n_subjects"] < 2, "t_critical"] = np.nan
    margin = curve["t_critical"] * curve["subject_sem"]
    curve["ci_lower"] = curve["value"] - margin
    curve["ci_upper"] = curve["value"] + margin
    return curve


def save_figure(fig: plt.Figure, stem: str) -> None:
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=SAVE_PNG_DPI, facecolor="white")
    if SAVE_PDF:
        fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def group_colors() -> Dict[str, str]:
    # 连续色阶：Q1低 RSVI 均值，Q5高 RSVI 均值。
    cmap = plt.get_cmap("viridis")
    return {
        "Q1": cmap(0.05),
        "Q2": cmap(0.28),
        "Q3": cmap(0.50),
        "Q4": cmap(0.72),
        "Q5": cmap(0.95),
    }


def group_label(group: str, counts: Dict[str, int]) -> str:
    suffix = "低RSVI水平" if group == "Q1" else ("高RSVI水平" if group == "Q5" else "")
    label = f"{group} (n={counts.get(group, 0)})"
    return f"{label}：{suffix}" if suffix else label


def draw_group_curves(
    ax: plt.Axes,
    curve: pd.DataFrame,
    x_col: str,
    counts: Dict[str, int],
) -> None:
    colors = group_colors()
    for group in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        sub = curve[curve["rsvi_mean_group"] == group].sort_values(x_col)
        if sub.empty:
            continue
        ax.plot(
            sub[x_col], sub["value"],
            lw=2.15, color=colors[group],
            label=group_label(group, counts), zorder=3,
        )
        if PLOT_GROUP_CI and sub["ci_lower"].notna().any():
            ax.fill_between(
                sub[x_col], sub["ci_lower"], sub["ci_upper"],
                color=colors[group], alpha=0.075, linewidth=0, zorder=1,
            )


def plot_calendar_curves(panel_fixed: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    group_map = fixed.set_index("region_key")["rsvi_mean_group"]
    work = panel_fixed.copy()
    work["rsvi_mean_group"] = work["region_key"].map(group_map)
    work = work[
        (work["date"] >= CALENDAR_PLOT_START)
        & (work["date"] <= CALENDAR_PLOT_END)
    ].copy()

    curve = equal_subject_group_curve(work, "date")
    counts = fixed["rsvi_mean_group"].value_counts().to_dict()

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    draw_group_curves(ax, curve, "date", counts)
    ax.set_title(
        "俄罗斯联邦主体整体RSVI水平全国五分组日病例率\n"
        "主体等权平均；2022年1—5月；7日移动平均"
    )
    ax.set_xlabel("日期")
    ax.set_ylabel("日新增病例率（例/10万人/日）")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, alpha=0.22, lw=0.6)
    ax.legend(ncol=2, frameon=True, loc="upper right")
    ax.margins(x=0.01)
    fig.tight_layout()
    save_figure(fig, "01A_RSVI均值五分组_主体等权_日历时间病例率_2022年1到5月")
    return curve


def make_aligned_panel(
    panel_fixed: pd.DataFrame,
    fixed: pd.DataFrame,
    anchor_col: str,
    rel_start: int,
    rel_end: int,
    normalize_by_peak: bool = False,
) -> pd.DataFrame:
    anchor_map = fixed.set_index("region_key")[anchor_col]
    group_map = fixed.set_index("region_key")["rsvi_mean_group"]
    peak_map = fixed.set_index("region_key")["peak_rate"]

    work = panel_fixed.copy()
    work["anchor"] = work["region_key"].map(anchor_map)
    work["rsvi_mean_group"] = work["region_key"].map(group_map)
    work["subject_peak_rate"] = work["region_key"].map(peak_map)
    work = work.dropna(subset=["anchor", "rsvi_mean_group", "rate_ma7"])
    work["relative_day"] = (work["date"] - work["anchor"]).dt.days
    work = work[(work["relative_day"] >= rel_start) & (work["relative_day"] <= rel_end)].copy()

    if normalize_by_peak:
        work["curve_value"] = work["rate_ma7"] / work["subject_peak_rate"].replace(0, np.nan)
    else:
        work["curve_value"] = work["rate_ma7"]
    return work


def plot_aligned_curves(
    panel_fixed: pd.DataFrame,
    fixed: pd.DataFrame,
    anchor_col: str,
    rel_start: int,
    rel_end: int,
    title: str,
    xlabel: str,
    stem: str,
    normalize_by_peak: bool = False,
) -> pd.DataFrame:
    aligned = make_aligned_panel(
        panel_fixed, fixed, anchor_col, rel_start, rel_end,
        normalize_by_peak=normalize_by_peak,
    )
    curve = equal_subject_group_curve(aligned, "relative_day", value_col="curve_value")
    counts = fixed["rsvi_mean_group"].value_counts().to_dict()

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    draw_group_curves(ax, curve, "relative_day", counts)
    ax.axvline(0, color="0.25", lw=1.0, ls="--", zorder=2)
    if normalize_by_peak:
        ax.axhline(1.0, color="0.45", lw=0.8, ls=":", zorder=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("峰值归一化病例率" if normalize_by_peak else "日新增病例率（例/10万人/日）")
    ax.grid(True, alpha=0.22, lw=0.6)
    ax.legend(ncol=2, frameon=True)
    ax.margins(x=0.01)
    fig.tight_layout()
    save_figure(fig, stem)
    return curve


def build_group_summary(fixed: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    membership_cols = [
        c for c in [
            "region_key", "region", "label", "population", "rsvi_mean", "rsvi_sd",
            "rsvi_mean_group", "seed_date", "outbreak_date", "peak_date", "peak_rate"
        ] if c in fixed.columns
    ]
    membership = fixed[membership_cols].sort_values(["rsvi_mean_group", "rsvi_mean"]).copy()

    summary = (
        fixed.groupby("rsvi_mean_group", as_index=False)
        .agg(
            n_subjects=("region_key", "nunique"),
            rsvi_mean_min=("rsvi_mean", "min"),
            rsvi_mean_median=("rsvi_mean", "median"),
            rsvi_mean_max=("rsvi_mean", "max"),
            rsvi_sd_mean=("rsvi_sd", "mean"),
            population_median=("population", "median"),
        )
        .sort_values("rsvi_mean_group")
    )
    return membership, summary


# ============================================================
# 9. 散点图、相关和 95% 置信区间
# ============================================================
def safe_correlations(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, np.nan, np.nan
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return float(pr), float(pp), float(sr), float(sp)


def format_p(value: float) -> str:
    if not np.isfinite(value):
        return "= NA"
    return "< 0.001" if value < 0.001 else f"= {value:.3f}"


def linear_fit_with_ci(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(x)
    x_sorted = x[order]
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    y_fit = intercept + slope * x_sorted

    if n <= 2:
        return x_sorted, y_fit, np.full_like(y_fit, np.nan), np.full_like(y_fit, np.nan)

    residual = y - (intercept + slope * x)
    s_err = math.sqrt(np.sum(residual ** 2) / max(n - 2, 1))
    x_mean = float(np.mean(x))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0:
        return x_sorted, y_fit, np.full_like(y_fit, np.nan), np.full_like(y_fit, np.nan)

    tcrit = float(student_t.ppf(0.975, df=max(n - 2, 1)))
    ci = tcrit * s_err * np.sqrt(1.0 / n + (x_sorted - x_mean) ** 2 / sxx)
    return x_sorted, y_fit, y_fit - ci, y_fit + ci


def select_annotation_rows(work: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    if ANNOTATE_MODE == "none" or ANNOTATE_MAX_POINTS <= 0 or work.empty:
        return work.iloc[0:0]
    if ANNOTATE_MODE == "all":
        return work

    x = work[x_col].to_numpy(dtype=float)
    y = work[y_col].to_numpy(dtype=float)
    zx = np.abs((x - np.mean(x)) / (np.std(x, ddof=0) or 1.0))
    zy = np.abs((y - np.mean(y)) / (np.std(y, ddof=0) or 1.0))

    if len(work) >= 3 and np.std(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (intercept + slope * x)
        zr = np.abs((residual - np.mean(residual)) / (np.std(residual, ddof=0) or 1.0))
    else:
        zr = np.zeros(len(work))

    scored = work.copy()
    scored["_annotation_score"] = np.maximum.reduce([zx, zy, zr])
    return scored.nlargest(min(ANNOTATE_MAX_POINTS, len(scored)), "_annotation_score")


def scatter_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    panel_label: str,
    correlation_rows: List[dict],
    figure_group: str,
) -> None:
    work = data[["region", "label", x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    x = work[x_col].to_numpy(dtype=float)
    y = work[y_col].to_numpy(dtype=float)
    pr, pp, sr, sp = safe_correlations(x, y)

    ax.scatter(
        x, y, s=35, alpha=0.80,
        edgecolors="white", linewidths=0.55, zorder=3,
    )
    if len(work) >= 3 and np.nanstd(x) > 0:
        xs, fit, lo, hi = linear_fit_with_ci(x, y)
        ax.plot(xs, fit, ls="--", lw=1.55, label="线性拟合", zorder=2)
        if np.isfinite(lo).any():
            ax.fill_between(xs, lo, hi, alpha=0.15, label="95%置信区间", zorder=1)

    for row in select_annotation_rows(work, x_col, y_col).itertuples(index=False):
        label = str(row.label)
        if len(label) > 12:
            label = str(row.region)[:12]
        ax.annotate(
            label,
            (getattr(row, x_col), getattr(row, y_col)),
            xytext=(4, 4), textcoords="offset points", fontsize=6.8,
            alpha=0.90,
        )

    text_box = (
        f"N = {len(work)}\n"
        f"Pearson r = {pr:.3f}, p {format_p(pp)}\n"
        f"Spearman ρ = {sr:.3f}, p {format_p(sp)}"
    )
    ax.text(
        0.02, 0.98, text_box,
        transform=ax.transAxes,
        ha="left", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", alpha=0.88, edgecolor="0.72"),
        zorder=5,
    )
    ax.set_title(f"({panel_label}) {title}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.20, lw=0.55)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.margins(x=0.06, y=0.09)
    if np.nanmin(y) < 0 < np.nanmax(y):
        ax.axhline(0, color="0.55", lw=0.7, ls=":", zorder=0)
    if len(work) >= 3 and np.nanstd(x) > 0:
        ax.legend(loc="best", frameon=True, fontsize=7.8)

    correlation_rows.append({
        "figure_group": figure_group,
        "panel": panel_label,
        "x": x_col,
        "y": y_col,
        "N": len(work),
        "pearson_r": pr,
        "pearson_p": pp,
        "spearman_rho": sr,
        "spearman_p": sp,
    })


def plot_2x2(
    data: pd.DataFrame,
    panels: Sequence[dict],
    suptitle: str,
    stem: str,
    correlation_rows: List[dict],
    figure_group: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    for ax, cfg in zip(axes.ravel(), panels):
        scatter_panel(
            ax=ax,
            data=data,
            x_col=cfg["x"],
            y_col=cfg["y"],
            title=cfg["title"],
            xlabel=cfg["xlabel"],
            ylabel=cfg["ylabel"],
            panel_label=cfg["panel"],
            correlation_rows=correlation_rows,
            figure_group=figure_group,
        )
    fig.suptitle(suptitle, fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975], h_pad=2.1, w_pad=1.7)
    save_figure(fig, stem)


# ============================================================
# 10. 输出汇总表
# ============================================================
def export_tables(
    metrics_all: pd.DataFrame,
    fixed: pd.DataFrame,
    quality: pd.DataFrame,
    match_diag: pd.DataFrame,
    curve_calendar: pd.DataFrame,
    curve_seed: pd.DataFrame,
    curve_peak: pd.DataFrame,
    curve_peak_normalized: pd.DataFrame,
    group_membership: pd.DataFrame,
    group_summary: pd.DataFrame,
    correlation_rows: List[dict],
    metadata: Dict[str, object],
) -> None:
    metrics_export = metrics_all.copy()
    for col in [
        "trough_date", "seed_date", "outbreak_date", "peak_date",
        "end_date", "decline_half_date"
    ]:
        if col in metrics_export.columns:
            metrics_export[col] = pd.to_datetime(metrics_export[col], errors="coerce").dt.strftime("%Y-%m-%d")

    fixed_export = fixed.copy()
    for col in [
        "trough_date", "seed_date", "outbreak_date", "peak_date",
        "end_date", "decline_half_date"
    ]:
        if col in fixed_export.columns:
            fixed_export[col] = pd.to_datetime(fixed_export[col], errors="coerce").dt.strftime("%Y-%m-%d")

    metrics_export.to_csv(TABLE_DIR / "01_全部主体_疫情波识别与指标.csv", index=False, encoding="utf-8-sig")
    fixed_export.to_csv(TABLE_DIR / "02_固定核心样本_疫情波指标.csv", index=False, encoding="utf-8-sig")
    quality.to_csv(DIAG_DIR / "01_基础数据质量与排除原因.csv", index=False, encoding="utf-8-sig")
    match_diag.to_csv(DIAG_DIR / "02_地区名称未匹配诊断.csv", index=False, encoding="utf-8-sig")

    curve_calendar.to_csv(TABLE_DIR / "03_RSVI均值五分组_主体等权_日历时间曲线数据.csv", index=False, encoding="utf-8-sig")
    curve_seed.to_csv(TABLE_DIR / "04_RSVI均值五分组_主体等权_播种日对齐曲线数据.csv", index=False, encoding="utf-8-sig")
    curve_peak.to_csv(TABLE_DIR / "05_RSVI均值五分组_主体等权_峰值日对齐曲线数据.csv", index=False, encoding="utf-8-sig")
    curve_peak_normalized.to_csv(
        TABLE_DIR / "06_RSVI均值五分组_主体等权_峰值归一化曲线数据.csv",
        index=False, encoding="utf-8-sig",
    )
    group_membership.to_csv(
        TABLE_DIR / "07_RSVI均值五分组_主体名单.csv",
        index=False, encoding="utf-8-sig",
    )
    group_summary.to_csv(
        TABLE_DIR / "08_RSVI均值五分组_范围与汇总.csv",
        index=False, encoding="utf-8-sig",
    )
    pd.DataFrame(correlation_rows).to_csv(
        TABLE_DIR / "09_全部散点图相关系数汇总.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame([metadata]).to_csv(
        TABLE_DIR / "00_运行参数与数据字段识别.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 11. 主程序
# ============================================================
def main() -> None:
    ensure_directories()

    print("=" * 72)
    print("俄罗斯 2022 年初 COVID-19 疫情波 × RSVI 综合分析（均值五分组·主体等权）")
    print("脚本目录：", SCRIPT_DIR)
    print("数据目录：", DATA_DIR)
    print("输出目录：", OUTPUT_DIR)
    print("=" * 72)

    rsvi_file = find_rsvi_file()
    print("读取病例文件：", COVID_FILE.name)
    print("读取RSVI文件：", rsvi_file.name)

    info, rsvi_fields = load_rsvi_info(rsvi_file)
    covid, covid_fields, is_cumulative, negative_count = load_covid_daily(COVID_FILE)

    print(f"RSVI表可用主体数：{len(info)}")
    print(f"病例表主体数：{covid['region_key'].nunique()}")
    print("病例字段判断：", "累计病例，已差分为日新增" if is_cumulative else "日新增病例")
    if negative_count > 0:
        print(f"发现 {negative_count} 个负日新增修订值，已截断为0。")

    panel, quality, match_diag = build_subject_series(covid, info)
    if panel.empty:
        raise RuntimeError("没有构建出任何有效联邦主体时间序列，请查看诊断信息。")

    print(f"基础质量筛选后主体数：{panel['region_key'].nunique()}")
    metrics = calculate_all_metrics(panel)
    fixed, metrics_all = build_fixed_sample(metrics)
    print(f"波形有效主体数：{int(metrics_all['wave_valid'].sum())}")
    print(f"固定核心样本数：{len(fixed)}")

    fixed_keys = set(fixed["region_key"])
    panel_fixed = panel[panel["region_key"].isin(fixed_keys)].copy()

    # 1. 按主体 RSVI 人口加权均值五分组；组曲线采用主体等权平均。
    calendar_curve = plot_calendar_curves(panel_fixed, fixed)
    seed_curve = plot_aligned_curves(
        panel_fixed,
        fixed,
        anchor_col="seed_date",
        rel_start=SEED_ALIGN_START,
        rel_end=SEED_ALIGN_END,
        title="俄罗斯联邦主体整体RSVI水平五分组：播种代理日对齐病例率（主体等权）",
        xlabel="相对播种代理日（天）",
        stem="01B_RSVI均值五分组_主体等权_播种日对齐病例率",
    )
    peak_curve = plot_aligned_curves(
        panel_fixed,
        fixed,
        anchor_col="peak_date",
        rel_start=PEAK_ALIGN_START,
        rel_end=PEAK_ALIGN_END,
        title="俄罗斯联邦主体整体RSVI水平五分组：峰值日对齐病例率（主体等权）",
        xlabel="相对峰值日（天）",
        stem="01C_RSVI均值五分组_主体等权_峰值日对齐病例率",
    )
    peak_normalized_curve = plot_aligned_curves(
        panel_fixed,
        fixed,
        anchor_col="peak_date",
        rel_start=PEAK_ALIGN_START,
        rel_end=PEAK_ALIGN_END,
        title="俄罗斯联邦主体整体RSVI水平五分组：峰值归一化波形（主体等权）",
        xlabel="相对峰值日（天）",
        stem="01D_RSVI均值五分组_主体等权_峰值归一化病例率",
        normalize_by_peak=True,
    )
    group_membership, group_summary = build_group_summary(fixed)

    correlations: List[dict] = []

    # 2. RSVI 异质性（标准差）核心图。
    heterogeneity_panels = [
        {
            "panel": "A", "x": "rsvi_sd", "y": "seed_day_from_ref",
            "title": "RSVI标准差与播种代理日",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "播种代理日（距2022-01-01的天数）",
        },
        {
            "panel": "B", "x": "rsvi_sd", "y": "seed_to_outbreak_days",
            "title": "RSVI标准差与播种—爆发延迟",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "爆发日－播种日（天）",
        },
        {
            "panel": "C", "x": "rsvi_sd", "y": "seed_auc_0_27",
            "title": "RSVI标准差与播种后0—27天累计病例率",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "播种后0—27天AUC（例/10万人）",
        },
        {
            "panel": "D", "x": "rsvi_sd", "y": "post_peak_rel_0_14",
            "title": "RSVI标准差与峰后0—14天相对病例水平",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "峰后0—14天均值／峰值",
        },
    ]
    plot_2x2(
        fixed,
        heterogeneity_panels,
        suptitle="俄罗斯联邦主体RSVI异质性与2022年初COVID-19疫情波核心指标",
        stem="02_RSVI异质性_2×2核心图",
        correlation_rows=correlations,
        figure_group="RSVI异质性核心图",
    )

    # 3. RSVI 整体水平（均值）核心图。
    mean_panels = [
        {
            "panel": "A", "x": "rsvi_mean", "y": "seed_day_from_ref",
            "title": "RSVI均值与播种代理日",
            "xlabel": "主体RSVI人口加权均值",
            "ylabel": "播种代理日（距2022-01-01的天数）",
        },
        {
            "panel": "B", "x": "rsvi_mean", "y": "growth_week_seed_0_14",
            "title": "RSVI均值与播种后0—14天早期增长率",
            "xlabel": "主体RSVI人口加权均值",
            "ylabel": "早期对数增长率换算值（每周）",
        },
        {
            "panel": "C", "x": "rsvi_mean", "y": "seed_volatility_amp",
            "title": "RSVI均值与播种附近病例率波动",
            "xlabel": "主体RSVI人口加权均值",
            "ylabel": "播种前7日至后14日标准差／波幅",
        },
        {
            "panel": "D", "x": "rsvi_mean", "y": "post_peak_rel_21_42",
            "title": "RSVI均值与峰后21—42天相对病例水平",
            "xlabel": "主体RSVI人口加权均值",
            "ylabel": "峰后21—42天均值／峰值",
        },
    ]
    plot_2x2(
        fixed,
        mean_panels,
        suptitle="俄罗斯联邦主体整体RSVI水平与2022年初COVID-19传播—峰后指标",
        stem="03_RSVI整体水平_2×2核心图",
        correlation_rows=correlations,
        figure_group="RSVI整体水平核心图",
    )

    # 4. 俄罗斯特有波形图。
    russia_panels = [
        {
            "panel": "A", "x": "rsvi_sd", "y": "seed_to_peak_days",
            "title": "RSVI标准差与播种至峰值时间",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "峰值日－播种日（天）",
        },
        {
            "panel": "B", "x": "rsvi_sd", "y": "peak_rate",
            "title": "RSVI标准差与峰值病例率",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "峰值病例率（例/10万人/日）",
        },
        {
            "panel": "C", "x": "rsvi_sd", "y": "half_peak_width_days",
            "title": "RSVI标准差与半峰宽",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "高于半峰阈值的连续天数",
        },
        {
            "panel": "D", "x": "rsvi_sd", "y": "decline_half_life_days",
            "title": "RSVI标准差与峰后下降半衰期",
            "xlabel": "主体内部RSVI人口加权标准差",
            "ylabel": "峰值后降至半峰阈值所需天数",
        },
    ]
    plot_2x2(
        fixed,
        russia_panels,
        suptitle="俄罗斯联邦主体RSVI异质性与2022年初疫情波形态指标",
        stem="04_俄罗斯特有疫情波形_2×2图",
        correlation_rows=correlations,
        figure_group="俄罗斯特有疫情波形图",
    )

    metadata = {
        "covid_file": str(COVID_FILE),
        "rsvi_file": str(rsvi_file),
        "read_start": READ_START.date(),
        "read_end": READ_END.date(),
        "calendar_plot_start": CALENDAR_PLOT_START.date(),
        "calendar_plot_end": CALENDAR_PLOT_END.date(),
        "peak_search_start": PEAK_SEARCH_START.date(),
        "peak_search_end": PEAK_SEARCH_END.date(),
        "reference_date": REFERENCE_DATE.date(),
        "rolling_days": ROLLING_DAYS,
        "rolling_center": ROLLING_CENTER,
        "five_group_variable": "rsvi_mean",
        "five_group_curve_weighting": "equal_subject",
        "group_ci_level": GROUP_CI_LEVEL,
        "seed_fraction": SEED_FRACTION,
        "outbreak_fraction": OUTBREAK_FRACTION,
        "end_fraction": END_FRACTION,
        "min_data_coverage": MIN_DATA_COVERAGE,
        "max_consecutive_missing": MAX_CONSECUTIVE_MISSING,
        "min_internal_units": MIN_INTERNAL_UNITS,
        "fixed_sample_n": len(fixed),
        "covid_is_cumulative": is_cumulative,
        "negative_daily_values_clipped": negative_count,
        "covid_region_field": covid_fields["region"],
        "covid_date_field": covid_fields["date"],
        "covid_cases_field": covid_fields["cases"],
        "rsvi_region_field": rsvi_fields["region"],
        "population_field": rsvi_fields["population"],
        "rsvi_mean_field": rsvi_fields["rsvi_mean"],
        "rsvi_sd_field": rsvi_fields["rsvi_sd"],
    }

    export_tables(
        metrics_all=metrics_all,
        fixed=fixed,
        quality=quality,
        match_diag=match_diag,
        curve_calendar=calendar_curve,
        curve_seed=seed_curve,
        curve_peak=peak_curve,
        curve_peak_normalized=peak_normalized_curve,
        group_membership=group_membership,
        group_summary=group_summary,
        correlation_rows=correlations,
        metadata=metadata,
    )

    print("\n运行完成。")
    print("固定样本按RSVI均值五分组数量：")
    print(fixed["rsvi_mean_group"].value_counts().sort_index().to_string())
    print("\n图件目录：", FIG_DIR)
    print("数据表目录：", TABLE_DIR)
    print("诊断目录：", DIAG_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print("\n程序运行失败：")
        print(exc)
        raise
