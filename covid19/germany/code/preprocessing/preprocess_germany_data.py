# -*- coding: utf-8 -*-
"""
德国 COVID-19 × GISD 最终修正版V2统一预处理
====================================

目录结构
--------
将本脚本放在“原数据”和“预处理数据”文件夹的同一级目录：

德国/
├─ preprocess_germany_data.py
├─ 原数据/
│  ├─ Aktuell_Deutschland_SarsCov2_Infektionen.csv
│  ├─ GISD_Release_2022_v1.3_Fortschreibung.zip
│  ├─ 31122019_Auszug_GV.xlsx
│  ├─ NUTS_RG_01M_2016_4326_LEVL_2.shp.zip
│  └─ NUTS_RG_01M_2016_4326_LEVL_3.shp.zip
└─ 预处理数据/

主要输出
--------
1. 01_GERMANY_KREIS_INFO_2019.csv
   每个德国 Kreis 一行，共约401行。包含：
   - 2019人口、面积、人口密度；
   - GISD全国得分；
   - 德国全国县级0–1排名及五分组；
   - 联邦州内部县级0–1排名及五分组；
   - NUTS2内部县级0–1排名及五分组；
   - NUTS2/NUTS3归属。

2. 02_GERMANY_COVID_DAILY_KREIS.csv
   每个 Kreis × 每日一行。包含：
   - 县级每日病例；
   - 每10万人每日病例率；
   - 州和NUTS2代码。

辅助输出
--------
3. 03_GERMANY_NUTS2_SUMMARY_2019.csv
4. 04_GERMANY_STATE_SUMMARY_2019.csv
5. 诊断/预处理报告.txt
6. 各类未匹配或低置信度清单

依赖
----
pip install pandas numpy openpyxl geopandas pyogrio

重要原则
--------
- 以 GISD_Bund_Kreis.csv 中约401个县为唯一主表；
- 不再使用 outer merge，因此不会错误产生530个县；
- 2019人口表的行政代码候选必须与GISD县代码进行交叉验证；
- 人口面积匹配不足、NUTS匹配不足时，程序直接停止，不输出错误主表；
- 柏林RKI的11001–11012自动合并为标准县代码11000；
- 不使用 NeuerFall == 1 过滤历史病例；
- 所有GISD方向均为：数值越大，社会经济剥夺越高。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import difflib
import math
import re
from datetime import datetime
import shutil
import unicodedata
import warnings
import zipfile
from pathlib import Path
from typing import Iterable, NamedTuple

import numpy as np
import pandas as pd


# ============================================================
# 1. 用户配置
# ============================================================

PROJECT_DIR = _COUNTRY_DIR
RAW_DIR = _COUNTRY_DIR / "data/raw"
OUT_DIR = _COUNTRY_DIR / "data/preprocessed"
DIAG_DIR = OUT_DIR / "诊断"

BASE_YEAR = 2019

# 主分析推荐使用报告日期；敏感性分析可改为 Refdatum
COVID_DATE_FIELD = "Meldedatum"

# RKI文件约数百MB，按块读取
COVID_CHUNK_SIZE = 800_000

# None表示保留完整时间；也可设置为"2020-01-01"等
COVID_START_DATE: str | None = None
COVID_END_DATE: str | None = None

# 是否为每个县补齐完整日历，缺失日填0
FILL_MISSING_DATES = True

# DAILY_CASES_RAW保留RKI官方修订值；
# DAILY_CASES默认将少数负修订日截断为0，便于后续疫情曲线分析
CLIP_NEGATIVE_DAILY_TO_ZERO = True

# 质量控制阈值
MIN_GISD_KREIS = 395
MIN_POPULATION_MATCH = 390
MIN_NUTS3_MATCH = 390
MIN_STATIC_COMPLETE = 385

# 只有下层县数量达到该值时才划分五组
MIN_UNITS_FOR_GROUP5 = 5

# NUTS名称匹配最低接受分数
NUTS_MATCH_MIN_SCORE = 70.0

# 完成后是否删除临时解压目录
REMOVE_TEMP_DIRS = True


# ============================================================
# 2. 文件查找
# ============================================================

def find_one_file(patterns: Iterable[str], description: str) -> Path:
    matches: list[Path] = []

    for pattern in patterns:
        matches.extend(RAW_DIR.rglob(pattern))

    matches = sorted(
        {
            p.resolve()
            for p in matches
            if p.is_file() and not p.name.startswith("~$")
        },
        key=lambda p: (len(str(p)), p.name.lower()),
    )

    if not matches:
        raise FileNotFoundError(
            f"\n没有找到{description}。\n"
            f"搜索目录：{RAW_DIR}\n"
            f"搜索模式：{list(patterns)}"
        )

    if len(matches) > 1:
        print(f"[提示] {description}找到多个候选，使用：{matches[0].name}")
        for other in matches[1:]:
            print(f"       其他候选：{other}")

    return matches[0]


def locate_input_files() -> dict[str, Path]:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"原数据目录不存在：{RAW_DIR}")

    return {
        "covid": find_one_file(
            [
                "Aktuell_Deutschland_SarsCov2_Infektionen.csv",
                "*Deutschland*SarsCov2*Infektionen*.csv",
                "*Deutschland*SARSCoV2*Infektionen*.csv",
            ],
            "RKI COVID-19 CSV",
        ),
        "gisd": find_one_file(
            [
                "GISD_Release_2022_v1.3_Fortschreibung.zip",
                "*GISD*2022*v1.3*Fortschreibung*.zip",
                "*GISD*Fortschreibung*.zip",
            ],
            "GISD压缩包",
        ),
        "gv": find_one_file(
            [
                "31122019_Auszug_GV.xlsx",
                "*31122019*Auszug*GV*.xlsx",
                "*2019*Auszug*GV*.xlsx",
            ],
            "2019人口面积Excel",
        ),
        "nuts2": find_one_file(
            [
                "NUTS_RG_01M_2016_4326_LEVL_2.shp.zip",
                "*2016*4326*LEVL_2*.zip",
                "*2016*LEVL_2*.zip",
            ],
            "NUTS2边界压缩包",
        ),
        "nuts3": find_one_file(
            [
                "NUTS_RG_01M_2016_4326_LEVL_3.shp.zip",
                "*2016*4326*LEVL_3*.zip",
                "*2016*LEVL_3*.zip",
            ],
            "NUTS3边界压缩包",
        ),
    }


# ============================================================
# 3. 通用工具
# ============================================================

def clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\xa0", " ").strip()


def normalize_text(value: object) -> str:
    text = clean_text(value).lower()

    replacements = {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
        "²": "2",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_column_name(value: object) -> str:
    return normalize_text(value).replace(" ", "_")


def digits_only(value: object) -> str:
    text = clean_text(value)

    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]

    return re.sub(r"\D", "", text)


def normalize_kreis_id(value: object) -> str | None:
    """
    支持：
    - 5位Kreis代码；
    - 8位AGS；
    - 12位ARS；
    - Excel丢失首位0后的数值形式。
    """
    digits = digits_only(value)
    if not digits:
        return None

    if len(digits) <= 5:
        return digits.zfill(5)

    if len(digits) <= 8:
        return digits.zfill(8)[:5]

    if len(digits) <= 12:
        return digits.zfill(12)[:5]

    return digits[:5]


def parse_number_value(value: object) -> float:
    if value is None:
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) if pd.notna(value) else np.nan

    text = clean_text(value)
    if text in {"", "-", "—", "..", "...", "nan", "NaN"}:
        return np.nan

    text = (
        text.replace("\xa0", "")
        .replace(" ", "")
        .replace("'", "")
        .replace("%", "")
    )

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")

    text = re.sub(r"[^0-9eE+\-.]", "", text)

    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_number_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return series.map(parse_number_value)


def first_nonempty(series: pd.Series) -> object:
    for value in series:
        if pd.notna(value) and clean_text(value):
            return value
    return np.nan


def extract_zip(zip_path: Path, target_dir: Path) -> Path:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    return target_dir


def safe_read_small_table(path: Path) -> pd.DataFrame:
    """用于读取GISD小型CSV/TSV/TXT。"""
    errors: list[str] = []

    for encoding in ["utf-8-sig", "utf-8", "latin1"]:
        for sep in [None, "\t", ";", ","]:
            try:
                kwargs = {
                    "encoding": encoding,
                    "dtype": str,
                    "low_memory": False,
                }
                if sep is None:
                    kwargs.update({"sep": None, "engine": "python"})
                else:
                    kwargs.update({"sep": sep})

                df = pd.read_csv(path, **kwargs)
                if df.shape[1] >= 3:
                    return df
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{encoding}/{sep}: {exc}")

    raise RuntimeError(
        f"无法读取表格：{path}\n"
        f"最后错误：{errors[-1] if errors else '未知'}"
    )


def find_alias_column(
    df: pd.DataFrame,
    aliases: Iterable[str],
) -> str | None:
    normalized = {
        normalize_column_name(column): column
        for column in df.columns
    }

    for alias in aliases:
        key = normalize_column_name(alias)
        if key in normalized:
            return normalized[key]

    for alias in aliases:
        key = normalize_column_name(alias)
        for normalized_name, original in normalized.items():
            if key and key in normalized_name:
                return original

    return None


def normalize_nuts_code(
    value: object,
    length: int | None = None,
) -> str | None:
    text = re.sub(
        r"[^A-Za-z0-9]",
        "",
        clean_text(value),
    ).upper()

    if not text:
        return None

    if length is not None:
        text = text[:length]

    return text


# ============================================================
# 4. GISD：读取2019全国Kreis结果
# ============================================================

GISD_ID_ALIASES = [
    "kreis_id",
    "region_id",
    "raum_id",
    "ags",
    "ars",
    "regionalschluessel",
    "schluessel",
]

GISD_NAME_ALIASES = [
    "kreis_name",
    "region_name",
    "raum_name",
    "gebietsname",
    "name",
]

GISD_YEAR_ALIASES = [
    "year",
    "jahr",
    "beobachtungsjahr",
]

GISD_SCORE_ALIASES = [
    "gisd_score",
    "gisdscore",
    "gisd_index",
    "gisd",
    "score",
]

GISD_Q5_ALIASES = [
    "gisd_5",
    "gisd5",
    "quintil",
    "quintile",
]

GISD_Q10_ALIASES = [
    "gisd_10",
    "gisd10",
    "dezil",
    "decile",
]


class GISDCandidate(NamedTuple):
    score: float
    source: str
    data: pd.DataFrame
    id_column: str
    name_column: str | None
    year_column: str | None
    score_column: str


def read_gisd_candidate(path: Path) -> pd.DataFrame | None:
    suffix = path.suffix.lower()

    try:
        if suffix in {".csv", ".tsv", ".txt"}:
            return safe_read_small_table(path)

        if suffix == ".dta":
            return pd.read_stata(
                path,
                convert_categoricals=False,
            )

        if suffix == ".xlsx" and not path.name.startswith("~$"):
            return pd.read_excel(
                path,
                dtype=str,
                engine="openpyxl",
            )
    except Exception:
        return None

    return None


def load_gisd_2019(gisd_zip: Path) -> pd.DataFrame:
    print("\n[1/4] 正在处理GISD 2019……")

    extract_dir = extract_zip(
        gisd_zip,
        OUT_DIR / "_临时解压_GISD",
    )

    paths = sorted(extract_dir.rglob("*"))

    # 最优先读取已确认存在的最终结果文件
    preferred = [
        path
        for path in paths
        if path.is_file()
        and normalize_text(path.name) == "gisd bund kreis csv"
    ]

    other_candidates = [
        path
        for path in paths
        if path.is_file()
        and path.suffix.lower() in {".csv", ".tsv", ".txt", ".dta", ".xlsx"}
        and not path.name.startswith("~$")
        and not any(
            token in normalize_text(str(path.parent))
            for token in [
                "kontextmaterialien",
                "rohdaten",
                "referenz",
                "syntax",
            ]
        )
    ]

    scan_paths = preferred + [
        path for path in other_candidates
        if path not in preferred
    ]

    candidates: list[GISDCandidate] = []

    for path in scan_paths:
        df = read_gisd_candidate(path)
        if df is None or df.empty:
            continue

        id_col = find_alias_column(df, GISD_ID_ALIASES)
        score_col = find_alias_column(df, GISD_SCORE_ALIASES)

        if id_col is None or score_col is None:
            continue

        name_col = find_alias_column(df, GISD_NAME_ALIASES)
        year_col = find_alias_column(df, GISD_YEAR_ALIASES)
        q5_col = find_alias_column(df, GISD_Q5_ALIASES)
        q10_col = find_alias_column(df, GISD_Q10_ALIASES)

        work = df.copy()

        if year_col is not None:
            years = parse_number_series(work[year_col])
            work = work[years.eq(BASE_YEAR)].copy()

        if work.empty:
            continue

        out = pd.DataFrame()
        out["KREIS_ID"] = work[id_col].map(normalize_kreis_id)
        out["KREIS_NAME"] = (
            work[name_col].map(clean_text)
            if name_col is not None
            else np.nan
        )
        out["GISD_BUND_SCORE_2019"] = parse_number_series(
            work[score_col]
        )
        out["GISD_OFFICIAL_Q5_GERMANY_2019"] = (
            parse_number_series(work[q5_col])
            if q5_col is not None
            else np.nan
        )
        out["GISD_OFFICIAL_Q10_GERMANY_2019"] = (
            parse_number_series(work[q10_col])
            if q10_col is not None
            else np.nan
        )

        out = out[
            out["KREIS_ID"].str.fullmatch(r"\d{5}", na=False)
            & out["GISD_BUND_SCORE_2019"].between(
                0,
                1,
                inclusive="both",
            )
        ].copy()

        out = (
            out.sort_values(
                ["KREIS_ID", "GISD_BUND_SCORE_2019"]
            )
            .groupby("KREIS_ID", as_index=False)
            .agg(
                KREIS_NAME=("KREIS_NAME", first_nonempty),
                GISD_BUND_SCORE_2019=(
                    "GISD_BUND_SCORE_2019",
                    "mean",
                ),
                GISD_OFFICIAL_Q5_GERMANY_2019=(
                    "GISD_OFFICIAL_Q5_GERMANY_2019",
                    "first",
                ),
                GISD_OFFICIAL_Q10_GERMANY_2019=(
                    "GISD_OFFICIAL_Q10_GERMANY_2019",
                    "first",
                ),
            )
        )

        n = len(out)
        score = n * 10.0

        source_key = normalize_text(path.name)
        if "gisd bund kreis" in source_key:
            score += 2000
        if 395 <= n <= 405:
            score += 2000

        candidates.append(
            GISDCandidate(
                score=score,
                source=str(path.relative_to(extract_dir)),
                data=out,
                id_column=id_col,
                name_column=name_col,
                year_column=year_col,
                score_column=score_col,
            )
        )

    if not candidates:
        raise RuntimeError(
            "GISD压缩包中没有识别到2019年全国Kreis级GISD。"
        )

    selected = max(candidates, key=lambda item: item.score)
    result = selected.data.copy()

    print(f"      使用GISD数据源：{selected.source}")
    print(f"      行政代码字段：{selected.id_column}")
    print(f"      地区名称字段：{selected.name_column}")
    print(f"      年份字段：{selected.year_column}")
    print(f"      GISD总分字段：{selected.score_column}")
    print(f"      GISD Kreis数量：{len(result)}")

    if len(result) < MIN_GISD_KREIS:
        raise RuntimeError(
            f"GISD只识别到{len(result)}个Kreis，"
            f"低于质量阈值{MIN_GISD_KREIS}。"
        )

    if result["KREIS_ID"].duplicated().any():
        raise RuntimeError("GISD主表存在重复KREIS_ID。")

    return result.sort_values("KREIS_ID").reset_index(drop=True)


# ============================================================
# 5. 2019人口面积：使用GISD县代码反向验证Excel解析
# ============================================================

def make_header_labels(
    raw: pd.DataFrame,
    start_row: int,
    depth: int,
) -> list[str]:
    header = raw.iloc[start_row : start_row + depth].copy()
    header = header.ffill(axis=1)

    labels: list[str] = []

    for column in header.columns:
        parts: list[str] = []

        for value in header[column].tolist():
            text = clean_text(value)
            if not text:
                continue
            if re.fullmatch(r"-?\d+(\.\d+)?", text):
                continue
            if text not in parts:
                parts.append(text)

        labels.append(" ".join(parts))

    return labels


def header_score(label: str, role: str) -> float:
    text = normalize_text(label)
    tokens = set(text.split())
    score = 0.0

    if role == "population":
        if "bevoelkerung" in text or "einwohner" in text:
            score += 20
        if "insgesamt" in text or "gesamt" in text:
            score += 15
        if "maennlich" in text or "weiblich" in text:
            score -= 25
        if "dichte" in text or "je km" in text:
            score -= 25

    elif role == "area":
        # 真正的面积列通常含 Fläche / Flaeche 和 km²。
        if "flaeche" in text:
            score += 60
        if "km2" in text or ("km" in tokens and "2" in tokens):
            score += 12

        # “je km2”在Destatis表中是人口密度，不是面积。
        if "je km2" in text or "je km 2" in text:
            score -= 120
        if "dichte" in text:
            score -= 120
        if "bevoelkerung" in text or "einwohner" in text:
            score -= 80

    elif role == "single_code":
        if "ags" in tokens or "ars" in tokens:
            score += 35
        if "gemeindeschluessel" in text:
            score += 30
        if "regionalschluessel" in text:
            score += 30
        if "schluessel" in text:
            score += 8

    elif role == "land":
        if text in {"land", "schluessel land", "land schluessel"}:
            score += 30
        if "land" in tokens:
            score += 10
        if "name" in tokens or "bezeichnung" in tokens:
            score -= 25
        if "flaeche" in text:
            score -= 40

    elif role == "rb":
        if text in {"rb", "schluessel rb", "rb schluessel"}:
            score += 35
        if "regierungsbezirk" in text:
            score += 20
        if "name" in tokens or "bezeichnung" in tokens:
            score -= 25

    elif role == "kreis":
        if text in {"kreis", "schluessel kreis", "kreis schluessel"}:
            score += 35
        if "kreis" in tokens:
            score += 15
        if "name" in tokens or "bezeichnung" in tokens:
            score -= 30
        if "nuts" in tokens:
            score -= 30

    elif role == "nuts3":
        if "nuts3" in text or "nuts 3" in text:
            score += 35
        if "nuts" in tokens and "3" in tokens:
            score += 30

    return score


def top_header_indices(
    labels: list[str],
    role: str,
    limit: int = 6,
) -> list[int]:
    scored = [
        (header_score(label, role), index)
        for index, label in enumerate(labels)
    ]

    return [
        index
        for score, index in sorted(
            scored,
            key=lambda item: (-item[0], item[1]),
        )
        if score > 0
    ][:limit]


def single_column_to_kreis(series: pd.Series) -> pd.Series:
    return series.map(normalize_kreis_id)


def combined_columns_to_kreis(
    land_series: pd.Series,
    rb_series: pd.Series | None,
    kreis_series: pd.Series,
) -> pd.Series:
    land = land_series.map(digits_only)
    kreis = kreis_series.map(digits_only)

    if rb_series is None:
        rb = pd.Series("0", index=land.index)
    else:
        rb = rb_series.map(digits_only)
        rb = rb.where(rb.ne(""), "0")

    valid = land.ne("") & kreis.ne("")

    code = (
        land.str.zfill(2)
        + rb.str.zfill(1)
        + kreis.str.zfill(2)
    )

    return code.where(valid)


class CodeCandidate(NamedTuple):
    name: str
    codes: pd.Series
    overlap_rows: int
    overlap_unique: int


class PopulationCandidate(NamedTuple):
    score: float
    sheet: str
    start_row: int
    header_depth: int
    code_name: str
    population_label: str
    area_label: str
    nuts3_label: str | None
    result: pd.DataFrame
    population_total: float
    area_total: float
    matched_kreis: int


def build_code_candidates(
    data: pd.DataFrame,
    labels: list[str],
    canonical_ids: set[str],
) -> list[CodeCandidate]:
    candidates: list[CodeCandidate] = []

    # A. 尝试所有可能包含完整AGS/ARS/Kreis代码的单列
    preferred_single = top_header_indices(
        labels,
        "single_code",
        limit=10,
    )

    # 即使表头不明显，也扫描全部列，以GISD重合度判断
    scan_indices = preferred_single + [
        index
        for index in range(data.shape[1])
        if index not in preferred_single
    ]

    for index in scan_indices:
        codes = single_column_to_kreis(data.iloc[:, index])
        in_canonical = codes.isin(canonical_ids)
        overlap_unique = int(codes[in_canonical].nunique())

        if overlap_unique >= 100:
            candidates.append(
                CodeCandidate(
                    name=f"单列[{index}] {labels[index]}",
                    codes=codes,
                    overlap_rows=int(in_canonical.sum()),
                    overlap_unique=overlap_unique,
                )
            )

    # B. 尝试Land + RB + Kreis组合
    land_indices = top_header_indices(labels, "land", limit=5)
    rb_indices = top_header_indices(labels, "rb", limit=5)
    kreis_indices = top_header_indices(labels, "kreis", limit=7)

    for land_index in land_indices:
        for kreis_index in kreis_indices:
            for rb_index in [None, *rb_indices]:
                if len(
                    {
                        index
                        for index in [land_index, rb_index, kreis_index]
                        if index is not None
                    }
                ) < (2 if rb_index is None else 3):
                    continue

                codes = combined_columns_to_kreis(
                    data.iloc[:, land_index],
                    (
                        data.iloc[:, rb_index]
                        if rb_index is not None
                        else None
                    ),
                    data.iloc[:, kreis_index],
                )

                in_canonical = codes.isin(canonical_ids)
                overlap_unique = int(codes[in_canonical].nunique())

                if overlap_unique >= 100:
                    rb_name = (
                        labels[rb_index]
                        if rb_index is not None
                        else "固定0"
                    )
                    candidates.append(
                        CodeCandidate(
                            name=(
                                f"组合 Land={labels[land_index]}；"
                                f"RB={rb_name}；"
                                f"Kreis={labels[kreis_index]}"
                            ),
                            codes=codes,
                            overlap_rows=int(in_canonical.sum()),
                            overlap_unique=overlap_unique,
                        )
                    )

    # 去除产生完全相同代码序列的重复候选
    unique: dict[tuple[int, int, str], CodeCandidate] = {}

    for candidate in candidates:
        key = (
            candidate.overlap_unique,
            candidate.overlap_rows,
            "|".join(
                candidate.codes.fillna("").astype(str).head(200)
            ),
        )
        if key not in unique:
            unique[key] = candidate

    return sorted(
        unique.values(),
        key=lambda item: (
            -item.overlap_unique,
            -item.overlap_rows,
            item.name,
        ),
    )[:12]


def closeness_score(
    value: float,
    target: float,
    tolerance_ratio: float,
) -> float:
    if not np.isfinite(value) or value <= 0:
        return -100000.0

    relative_error = abs(value - target) / target
    return max(
        -20000.0,
        10000.0 * (1.0 - relative_error / tolerance_ratio),
    )


def evaluate_population_layout(
    raw: pd.DataFrame,
    sheet: str,
    start_row: int,
    depth: int,
    canonical_ids: set[str],
) -> list[PopulationCandidate]:
    labels = make_header_labels(raw, start_row, depth)
    data = raw.iloc[start_row + depth :].copy()

    if data.empty:
        return []

    code_candidates = build_code_candidates(
        data,
        labels,
        canonical_ids,
    )

    if not code_candidates:
        return []

    population_indices = top_header_indices(
        labels,
        "population",
        limit=8,
    )

    # 面积列有时因多行合并表头而没有被完整标成“Fläche km2”。
    # 因此不能只依赖表头；先取语义候选，再扫描所有具有足够正数值的列。
    semantic_area_indices = top_header_indices(
        labels,
        "area",
        limit=10,
    )

    numeric_cache: dict[int, pd.Series] = {}
    numeric_area_candidates: list[tuple[float, int]] = []

    minimum_positive = max(100, int(len(data) * 0.01))

    for index in range(data.shape[1]):
        numeric = parse_number_series(data.iloc[:, index])
        numeric_cache[index] = numeric

        positive_count = int(numeric.gt(0).sum())
        if positive_count < minimum_positive:
            continue

        label_norm = normalize_text(labels[index])

        # 明确排除姓名、坐标、代码等不可能是面积的列；
        # 人口密度列仍可进入诊断候选，但会受到强烈扣分。
        impossible_tokens = [
            "name",
            "bezeichnung",
            "laengengrad",
            "breitengrad",
            "postleitzahl",
            "schluessel",
            "ars",
            "ags",
        ]
        if any(token in label_norm for token in impossible_tokens):
            continue

        semantic_score = header_score(labels[index], "area")
        numeric_area_candidates.append(
            (
                semantic_score * 1000 + positive_count,
                index,
            )
        )

    numeric_area_candidates.sort(
        key=lambda item: (-item[0], item[1])
    )

    area_indices = semantic_area_indices + [
        index
        for _, index in numeric_area_candidates
        if index not in semantic_area_indices
    ]

    # 工作表列数通常很少；最多测试前25个面积候选即可。
    area_indices = area_indices[:25]

    nuts3_indices = top_header_indices(
        labels,
        "nuts3",
        limit=3,
    )

    if not population_indices or not area_indices:
        return []

    results: list[PopulationCandidate] = []

    # 只测试重合度最高的代码候选，减少计算量
    for code_candidate in code_candidates[:6]:
        for population_index in population_indices:
            population = numeric_cache.get(population_index)
            if population is None:
                population = parse_number_series(
                    data.iloc[:, population_index]
                )
                numeric_cache[population_index] = population

            for area_index in area_indices:
                if area_index == population_index:
                    continue

                area = numeric_cache.get(area_index)
                if area is None:
                    area = parse_number_series(
                        data.iloc[:, area_index]
                    )
                    numeric_cache[area_index] = area

                work = pd.DataFrame(
                    {
                        "KREIS_ID": code_candidate.codes,
                        "POPULATION": population,
                        "AREA_KM2": area,
                    }
                )

                nuts3_label: str | None = None
                if nuts3_indices:
                    nuts3_index = nuts3_indices[0]
                    work["NUTS3_SOURCE"] = data.iloc[
                        :, nuts3_index
                    ].map(
                        lambda value: normalize_nuts_code(
                            value,
                            5,
                        )
                    )
                    nuts3_label = labels[nuts3_index]
                else:
                    work["NUTS3_SOURCE"] = np.nan

                work = work[
                    work["KREIS_ID"].isin(canonical_ids)
                    & work["POPULATION"].gt(0)
                    & work["AREA_KM2"].gt(0)
                ].copy()

                if work.empty:
                    continue

                grouped = (
                    work.groupby("KREIS_ID", as_index=False)
                    .agg(
                        POPULATION_2019=("POPULATION", "sum"),
                        AREA_KM2_2019=("AREA_KM2", "sum"),
                        NUTS3_SOURCE=(
                            "NUTS3_SOURCE",
                            first_nonempty,
                        ),
                    )
                )

                matched = len(grouped)
                population_total = float(
                    grouped["POPULATION_2019"].sum()
                )
                area_total = float(
                    grouped["AREA_KM2_2019"].sum()
                )

                # 德国2019人口约8300万，面积约35.8万平方公里。
                # 此处只作为自动识别的宽松合理性校验。
                score = matched * 1000.0
                score += closeness_score(
                    population_total,
                    target=83_200_000.0,
                    tolerance_ratio=0.18,
                )
                score += closeness_score(
                    area_total,
                    target=357_600.0,
                    tolerance_ratio=0.18,
                )

                # 表头语义加分
                score += header_score(
                    labels[population_index],
                    "population",
                ) * 20
                area_label_norm = normalize_text(
                    labels[area_index]
                )

                score += header_score(
                    labels[area_index],
                    "area",
                ) * 20

                if (
                    "je km2" in area_label_norm
                    or "je km 2" in area_label_norm
                    or "dichte" in area_label_norm
                ):
                    score -= 100000

                score += code_candidate.overlap_unique * 10

                results.append(
                    PopulationCandidate(
                        score=score,
                        sheet=sheet,
                        start_row=start_row,
                        header_depth=depth,
                        code_name=code_candidate.name,
                        population_label=labels[
                            population_index
                        ],
                        area_label=labels[area_index],
                        nuts3_label=nuts3_label,
                        result=grouped,
                        population_total=population_total,
                        area_total=area_total,
                        matched_kreis=matched,
                    )
                )

    return results


def load_population_area_2019(
    gv_file: Path,
    canonical_ids: set[str],
) -> pd.DataFrame:
    print("\n[2/4] 正在处理2019人口和面积……")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xls = pd.ExcelFile(
            gv_file,
            engine="openpyxl",
        )

    preferred_sheets = [
        sheet
        for sheet in xls.sheet_names
        if "gemeinden" in normalize_text(sheet)
    ]
    scan_sheets = preferred_sheets + [
        sheet
        for sheet in xls.sheet_names
        if sheet not in preferred_sheets
    ]

    all_candidates: list[PopulationCandidate] = []

    for sheet in scan_sheets:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = pd.read_excel(
                    gv_file,
                    sheet_name=sheet,
                    header=None,
                    dtype=object,
                    engine="openpyxl",
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[跳过] 无法读取人口工作表{sheet}：{exc}")
            continue

        # 已知文件通常从第4行开始、3行表头，先优先测试。
        layouts = [(3, 3)]

        for start_row in range(min(15, len(raw))):
            for depth in (1, 2, 3, 4):
                if start_row + depth >= len(raw):
                    continue
                if (start_row, depth) not in layouts:
                    layouts.append((start_row, depth))

        sheet_candidates: list[PopulationCandidate] = []

        for start_row, depth in layouts:
            sheet_candidates.extend(
                evaluate_population_layout(
                    raw=raw,
                    sheet=sheet,
                    start_row=start_row,
                    depth=depth,
                    canonical_ids=canonical_ids,
                )
            )

        if sheet_candidates:
            # 每个工作表只保留评分最高的若干项
            all_candidates.extend(
                sorted(
                    sheet_candidates,
                    key=lambda item: item.score,
                    reverse=True,
                )[:10]
            )

        # 已在优先工作表中找到约400个县时，无需扫描其余无关表
        if all_candidates:
            best_so_far = max(
                all_candidates,
                key=lambda item: item.score,
            )
            if (
                sheet in preferred_sheets
                and best_so_far.matched_kreis >= 395
                and 75_000_000
                <= best_so_far.population_total
                <= 90_000_000
                and 325_000
                <= best_so_far.area_total
                <= 390_000
            ):
                break

    if not all_candidates:
        raise RuntimeError(
            "没有从31122019_Auszug_GV.xlsx中识别到"
            "可与GISD县代码匹配的人口面积方案。"
        )

    ranked = sorted(
        all_candidates,
        key=lambda item: item.score,
        reverse=True,
    )

    # 保存候选排名，方便核查
    candidate_report = pd.DataFrame(
        [
            {
                "RANK": rank,
                "SCORE": candidate.score,
                "SHEET": candidate.sheet,
                "HEADER_START_ROW_1_BASED": (
                    candidate.start_row + 1
                ),
                "HEADER_DEPTH": candidate.header_depth,
                "CODE_METHOD": candidate.code_name,
                "POPULATION_COLUMN": (
                    candidate.population_label
                ),
                "AREA_COLUMN": candidate.area_label,
                "NUTS3_COLUMN": candidate.nuts3_label,
                "MATCHED_KREIS": candidate.matched_kreis,
                "POPULATION_TOTAL": (
                    candidate.population_total
                ),
                "AREA_TOTAL_KM2": candidate.area_total,
            }
            for rank, candidate in enumerate(
                ranked[:30],
                start=1,
            )
        ]
    )
    candidate_report.to_csv(
        DIAG_DIR / "人口面积解析候选排名.csv",
        index=False,
        encoding="utf-8-sig",
    )

    valid_ranked = [
        candidate
        for candidate in ranked
        if candidate.matched_kreis >= MIN_POPULATION_MATCH
        and 75_000_000
        <= candidate.population_total
        <= 90_000_000
        and 325_000
        <= candidate.area_total
        <= 390_000
    ]

    if not valid_ranked:
        best = ranked[0]
        raise RuntimeError(
            "没有任何人口面积解析候选同时满足以下条件：\n"
            f"- 匹配Kreis不少于{MIN_POPULATION_MATCH}个；\n"
            "- 德国人口总量为7500万至9000万；\n"
            "- 德国面积总量为32.5万至39万平方公里。\n\n"
            "当前总评分最高候选为：\n"
            f"- 人口字段：{best.population_label}\n"
            f"- 面积字段：{best.area_label}\n"
            f"- 匹配Kreis：{best.matched_kreis}\n"
            f"- 人口总量：{best.population_total:,.0f}\n"
            f"- 面积总量：{best.area_total:,.2f}\n\n"
            "请查看：预处理数据/诊断/人口面积解析候选排名.csv"
        )

    selected = valid_ranked[0]
    result = selected.result.copy()

    result["POPULATION_2019"] = (
        result["POPULATION_2019"]
        .round()
        .astype("Int64")
    )
    result["AREA_KM2_2019"] = pd.to_numeric(
        result["AREA_KM2_2019"],
        errors="coerce",
    )

    print(f"      使用工作表：{selected.sheet}")
    print(
        "      表头："
        f"起始行={selected.start_row + 1}；"
        f"深度={selected.header_depth}"
    )
    print(f"      县代码识别：{selected.code_name}")
    print(
        f"      人口字段：{selected.population_label}"
    )
    print(f"      面积字段：{selected.area_label}")
    print(
        f"      匹配Kreis数量：{selected.matched_kreis}"
    )
    print(
        f"      人口总量：{selected.population_total:,.0f}"
    )
    print(
        f"      面积总量：{selected.area_total:,.2f} km²"
    )

    problems: list[str] = []

    if len(result) < MIN_POPULATION_MATCH:
        problems.append(
            f"仅匹配{len(result)}个县，"
            f"要求至少{MIN_POPULATION_MATCH}个"
        )

    if not (
        75_000_000
        <= selected.population_total
        <= 90_000_000
    ):
        problems.append(
            "人口总量不在7500万至9000万的合理范围"
        )

    if not (
        325_000
        <= selected.area_total
        <= 390_000
    ):
        problems.append(
            "面积总量不在32.5万至39万平方公里的合理范围"
        )

    if problems:
        raise RuntimeError(
            "人口面积解析未通过质量控制：\n- "
            + "\n- ".join(problems)
            + "\n请查看：预处理数据/诊断/"
              "人口面积解析候选排名.csv"
        )

    return result.sort_values("KREIS_ID").reset_index(drop=True)


# ============================================================
# 6. NUTS2 / NUTS3
# ============================================================

STATE_INFO = {
    "01": ("Schleswig-Holstein", "DEF"),
    "02": ("Hamburg", "DE6"),
    "03": ("Niedersachsen", "DE9"),
    "04": ("Bremen", "DE5"),
    "05": ("Nordrhein-Westfalen", "DEA"),
    "06": ("Hessen", "DE7"),
    "07": ("Rheinland-Pfalz", "DEB"),
    "08": ("Baden-Württemberg", "DE1"),
    "09": ("Bayern", "DE2"),
    "10": ("Saarland", "DEC"),
    "11": ("Berlin", "DE3"),
    "12": ("Brandenburg", "DE4"),
    "13": ("Mecklenburg-Vorpommern", "DE8"),
    "14": ("Sachsen", "DED"),
    "15": ("Sachsen-Anhalt", "DEE"),
    "16": ("Thüringen", "DEG"),
}


def read_nuts_shapefile(
    zip_path: Path,
    level: int,
) -> pd.DataFrame:
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "缺少geopandas/pyogrio。\n"
            "请运行：pip install geopandas pyogrio"
        ) from exc

    extract_dir = extract_zip(
        zip_path,
        OUT_DIR / f"_临时解压_NUTS{level}",
    )

    shp_files = sorted(extract_dir.rglob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(
            f"NUTS{level}压缩包内没有.shp文件。"
        )

    gdf = gpd.read_file(shp_files[0])

    id_col = find_alias_column(
        gdf,
        ["NUTS_ID", "nuts_id"],
    )
    level_col = find_alias_column(
        gdf,
        ["LEVL_CODE", "level", "levl_code"],
    )
    country_col = find_alias_column(
        gdf,
        ["CNTR_CODE", "country", "cntr_code"],
    )
    name_col = (
        find_alias_column(gdf, ["NAME_LATN"])
        or find_alias_column(gdf, ["NUTS_NAME"])
        or find_alias_column(gdf, ["NAME"])
    )

    if id_col is None or name_col is None:
        raise RuntimeError(
            f"NUTS{level}缺少代码或名称字段。"
        )

    work = pd.DataFrame(
        {
            "NUTS_CODE": gdf[id_col].map(
                normalize_nuts_code
            ),
            "NUTS_NAME": gdf[name_col].map(clean_text),
        },
        index=gdf.index,
    )

    if country_col is not None:
        country = (
            gdf[country_col]
            .astype(str)
            .str.upper()
        )
        work = work[country.eq("DE")].copy()
    else:
        work = work[
            work["NUTS_CODE"].str.startswith(
                "DE",
                na=False,
            )
        ].copy()

    if level_col is not None:
        level_values = parse_number_series(
            gdf.loc[work.index, level_col]
        )
        work = work[
            level_values.eq(level)
        ].copy()

    return (
        work.drop_duplicates("NUTS_CODE")
        .reset_index(drop=True)
    )


def name_category_and_base(
    value: object,
) -> tuple[str, str, str]:
    full = normalize_text(value)

    full = re.sub(
        r"^lk\s+",
        "landkreis ",
        full,
    )
    full = re.sub(
        r"^sk\s+",
        "kreisfreie stadt ",
        full,
    )

    if any(
        phrase in full
        for phrase in [
            "kreisfreie stadt",
            "stadtkreis",
        ]
    ):
        category = "city"
    elif any(
        phrase in full
        for phrase in [
            "landkreis",
            "kreis",
        ]
    ):
        category = "county"
    else:
        category = ""

    base = full

    for phrase in [
        "kreisfreie stadt",
        "stadtkreis",
        "landkreis",
        "region",
        "regionalverband",
        "staedteregion",
        "landeshauptstadt",
        "universitaetsstadt",
        "hansestadt",
    ]:
        base = base.replace(phrase, " ")

    base = re.sub(r"\bkreis\b", " ", base)
    base = re.sub(r"\bstadt\b", " ", base)
    base = re.sub(r"\s+", " ", base).strip()

    tokens = " ".join(sorted(full.split()))

    return full, base, category + "|" + tokens


def name_similarity(
    source: object,
    target: object,
) -> float:
    s_full, s_base, s_meta = name_category_and_base(source)
    t_full, t_base, t_meta = name_category_and_base(target)

    if not s_full or not t_full:
        return 0.0

    s_category, s_tokens = s_meta.split("|", 1)
    t_category, t_tokens = t_meta.split("|", 1)

    scores = [
        difflib.SequenceMatcher(
            None,
            s_full,
            t_full,
        ).ratio() * 100,
        difflib.SequenceMatcher(
            None,
            s_base,
            t_base,
        ).ratio() * 100,
        difflib.SequenceMatcher(
            None,
            s_tokens,
            t_tokens,
        ).ratio() * 100,
    ]

    score = max(scores)

    if (
        s_category
        and t_category
        and s_category != t_category
    ):
        score -= 22

    return max(0.0, score)


def map_kreis_to_nuts(
    info: pd.DataFrame,
    nuts2: pd.DataFrame,
    nuts3: pd.DataFrame,
) -> pd.DataFrame:
    nuts2_name_map = dict(
        zip(
            nuts2["NUTS_CODE"],
            nuts2["NUTS_NAME"],
        )
    )

    manual = {
        "02000": "DE600",  # Hamburg
        "04011": "DE501",  # Bremen
        "04012": "DE502",  # Bremerhaven
        "11000": "DE300",  # Berlin
    }

    result_rows: list[dict[str, object]] = []

    for state_ags, state_group in info.groupby(
        "STATE_AGS",
        sort=True,
    ):
        state_nuts1 = STATE_INFO.get(
            state_ags,
            ("", ""),
        )[1]

        targets = nuts3[
            nuts3["NUTS_CODE"].str.startswith(
                state_nuts1,
                na=False,
            )
        ].copy()

        source_indices = list(state_group.index)
        target_indices = list(targets.index)

        assigned_sources: set[int] = set()
        assigned_targets: set[int] = set()
        assignments: dict[
            int,
            tuple[str, str, float, str],
        ] = {}

        # 1. 固定城市州映射
        for source_index in source_indices:
            kreis_id = info.at[
                source_index,
                "KREIS_ID",
            ]
            if kreis_id not in manual:
                continue

            code = manual[kreis_id]
            hit = targets[
                targets["NUTS_CODE"].eq(code)
            ]

            if hit.empty:
                continue

            target_index = hit.index[0]
            assignments[source_index] = (
                code,
                hit["NUTS_NAME"].iloc[0],
                100.0,
                "MANUAL",
            )
            assigned_sources.add(source_index)
            assigned_targets.add(target_index)

        # 2. 名称完全一致
        for source_index in source_indices:
            if source_index in assigned_sources:
                continue

            source_name = info.at[
                source_index,
                "KREIS_NAME",
            ]
            source_norm = normalize_text(source_name)

            exact = [
                target_index
                for target_index in target_indices
                if target_index not in assigned_targets
                and normalize_text(
                    targets.at[
                        target_index,
                        "NUTS_NAME",
                    ]
                ) == source_norm
            ]

            if len(exact) == 1:
                target_index = exact[0]
                assignments[source_index] = (
                    targets.at[
                        target_index,
                        "NUTS_CODE",
                    ],
                    targets.at[
                        target_index,
                        "NUTS_NAME",
                    ],
                    100.0,
                    "EXACT_NAME",
                )
                assigned_sources.add(source_index)
                assigned_targets.add(target_index)

        # 3. 对剩余项进行州内一对一贪心匹配
        pairs: list[tuple[float, int, int]] = []

        for source_index in source_indices:
            if source_index in assigned_sources:
                continue

            source_name = info.at[
                source_index,
                "KREIS_NAME",
            ]

            for target_index in target_indices:
                if target_index in assigned_targets:
                    continue

                target_name = targets.at[
                    target_index,
                    "NUTS_NAME",
                ]
                score = name_similarity(
                    source_name,
                    target_name,
                )
                pairs.append(
                    (
                        score,
                        source_index,
                        target_index,
                    )
                )

        pairs.sort(
            key=lambda item: (
                -item[0],
                info.at[item[1], "KREIS_ID"],
                targets.at[item[2], "NUTS_CODE"],
            )
        )

        for score, source_index, target_index in pairs:
            if source_index in assigned_sources:
                continue
            if target_index in assigned_targets:
                continue
            if score < NUTS_MATCH_MIN_SCORE:
                continue

            assignments[source_index] = (
                targets.at[target_index, "NUTS_CODE"],
                targets.at[target_index, "NUTS_NAME"],
                score,
                "FUZZY_ONE_TO_ONE",
            )
            assigned_sources.add(source_index)
            assigned_targets.add(target_index)

        for source_index in source_indices:
            kreis_id = info.at[
                source_index,
                "KREIS_ID",
            ]

            if source_index in assignments:
                (
                    nuts3_code,
                    nuts3_name,
                    match_score,
                    method,
                ) = assignments[source_index]
            else:
                nuts3_code = None
                nuts3_name = None
                match_score = np.nan
                method = "UNMATCHED"

            nuts2_code = (
                nuts3_code[:4]
                if nuts3_code
                else None
            )

            result_rows.append(
                {
                    "KREIS_ID": kreis_id,
                    "NUTS3_CODE": nuts3_code,
                    "NUTS3_NAME": nuts3_name,
                    "NUTS2_CODE": nuts2_code,
                    "NUTS2_NAME": nuts2_name_map.get(
                        nuts2_code
                    ),
                    "NUTS_MATCH_METHOD": method,
                    "NUTS_MATCH_SCORE": match_score,
                }
            )

    return pd.DataFrame(result_rows)


# ============================================================
# 7. GISD排名和五分组
# ============================================================

def rank_zero_one(
    values: pd.Series,
) -> pd.Series:
    output = pd.Series(
        np.nan,
        index=values.index,
        dtype=float,
    )

    valid = values.dropna()
    n = len(valid)

    if n <= 1:
        return output

    ranks = valid.rank(
        method="average",
        ascending=True,
    )

    output.loc[valid.index] = (
        (ranks - 1.0) / (n - 1.0)
    )

    return output


def balanced_quantile_groups(
    frame: pd.DataFrame,
    score_column: str,
    q: int = 5,
    min_units: int = 5,
) -> pd.Series:
    """
    先按GISD得分、再按KREIS_ID稳定排序。
    结果为1到q，1最低剥夺，q最高剥夺。
    """
    output = pd.Series(
        pd.NA,
        index=frame.index,
        dtype="Int64",
    )

    valid = frame[
        frame[score_column].notna()
    ].copy()

    n = len(valid)

    if n < max(q, min_units):
        return output

    valid = valid.sort_values(
        [score_column, "KREIS_ID"],
        kind="mergesort",
    )

    positions = np.arange(n)
    groups = np.floor(
        positions * q / n
    ).astype(int) + 1
    groups = np.clip(groups, 1, q)

    output.loc[valid.index] = groups

    return output


def add_gisd_rankings(
    info: pd.DataFrame,
) -> pd.DataFrame:
    result = info.copy()

    score = "GISD_BUND_SCORE_2019"

    # 德国全国排名和五分组
    result["GISD_RANK_GERMANY_2019"] = rank_zero_one(
        result[score]
    )
    result["GISD_GROUP5_GERMANY_2019"] = (
        balanced_quantile_groups(
            result,
            score_column=score,
            q=5,
            min_units=5,
        )
    )

    # 联邦州内部排名和五分组
    result["GISD_RANK_STATE_2019"] = np.nan
    result["GISD_GROUP5_STATE_2019"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )

    for _, group in result.groupby(
        "STATE_AGS",
        sort=True,
        dropna=False,
    ):
        result.loc[
            group.index,
            "GISD_RANK_STATE_2019",
        ] = rank_zero_one(group[score])

        result.loc[
            group.index,
            "GISD_GROUP5_STATE_2019",
        ] = balanced_quantile_groups(
            group,
            score_column=score,
            q=5,
            min_units=MIN_UNITS_FOR_GROUP5,
        )

    # NUTS2内部排名和五分组
    result["GISD_RANK_NUTS2_2019"] = np.nan
    result["GISD_GROUP5_NUTS2_2019"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )

    for _, group in result.groupby(
        "NUTS2_CODE",
        sort=True,
        dropna=False,
    ):
        result.loc[
            group.index,
            "GISD_RANK_NUTS2_2019",
        ] = rank_zero_one(group[score])

        result.loc[
            group.index,
            "GISD_GROUP5_NUTS2_2019",
        ] = balanced_quantile_groups(
            group,
            score_column=score,
            q=5,
            min_units=MIN_UNITS_FOR_GROUP5,
        )

    return result


# ============================================================
# 8. 构建401县静态主表
# ============================================================

def build_kreis_info(
    gisd: pd.DataFrame,
    population: pd.DataFrame,
    nuts2: pd.DataFrame,
    nuts3: pd.DataFrame,
) -> pd.DataFrame:
    # 关键：以GISD约401县为唯一主表，只做left merge
    info = gisd.merge(
        population,
        on="KREIS_ID",
        how="left",
        validate="one_to_one",
    )

    info["STATE_AGS"] = info["KREIS_ID"].str[:2]
    info["STATE_NAME"] = info["STATE_AGS"].map(
        {
            key: value[0]
            for key, value in STATE_INFO.items()
        }
    )
    info["STATE_NUTS1_CODE"] = info[
        "STATE_AGS"
    ].map(
        {
            key: value[1]
            for key, value in STATE_INFO.items()
        }
    )

    nuts_mapping = map_kreis_to_nuts(
        info,
        nuts2=nuts2,
        nuts3=nuts3,
    )

    info = info.merge(
        nuts_mapping,
        on="KREIS_ID",
        how="left",
        validate="one_to_one",
    )

    info["POP_DENSITY_2019"] = (
        info["POPULATION_2019"]
        / info["AREA_KM2_2019"]
    )
    info["LOG_POP_DENSITY_2019"] = np.log1p(
        info["POP_DENSITY_2019"]
    )

    info = add_gisd_rankings(info)

    required_static = [
        "GISD_BUND_SCORE_2019",
        "POPULATION_2019",
        "AREA_KM2_2019",
        "NUTS2_CODE",
        "NUTS3_CODE",
    ]

    info["STATIC_COMPLETE"] = (
        info[required_static]
        .notna()
        .all(axis=1)
        .astype(int)
    )

    ordered_columns = [
        "KREIS_ID",
        "KREIS_NAME",
        "STATE_AGS",
        "STATE_NAME",
        "STATE_NUTS1_CODE",
        "NUTS2_CODE",
        "NUTS2_NAME",
        "NUTS3_CODE",
        "NUTS3_NAME",
        "POPULATION_2019",
        "AREA_KM2_2019",
        "POP_DENSITY_2019",
        "LOG_POP_DENSITY_2019",
        "GISD_BUND_SCORE_2019",
        "GISD_RANK_GERMANY_2019",
        "GISD_GROUP5_GERMANY_2019",
        "GISD_OFFICIAL_Q5_GERMANY_2019",
        "GISD_OFFICIAL_Q10_GERMANY_2019",
        "GISD_RANK_STATE_2019",
        "GISD_GROUP5_STATE_2019",
        "GISD_RANK_NUTS2_2019",
        "GISD_GROUP5_NUTS2_2019",
        "NUTS_MATCH_METHOD",
        "NUTS_MATCH_SCORE",
        "STATIC_COMPLETE",
    ]

    info = (
        info[ordered_columns]
        .sort_values("KREIS_ID")
        .reset_index(drop=True)
    )

    # 严格质量控制
    problems: list[str] = []

    if len(info) < MIN_GISD_KREIS:
        problems.append(
            f"静态主表只有{len(info)}行"
        )

    population_matched = int(
        info["POPULATION_2019"].notna().sum()
    )
    if population_matched < MIN_POPULATION_MATCH:
        problems.append(
            f"人口仅匹配{population_matched}个县"
        )

    nuts_matched = int(
        info["NUTS3_CODE"].notna().sum()
    )
    if nuts_matched < MIN_NUTS3_MATCH:
        problems.append(
            f"NUTS3仅匹配{nuts_matched}个县"
        )

    complete_count = int(
        info["STATIC_COMPLETE"].sum()
    )
    if complete_count < MIN_STATIC_COMPLETE:
        problems.append(
            f"完整静态县仅{complete_count}个"
        )

    if info["KREIS_ID"].duplicated().any():
        problems.append("静态主表KREIS_ID重复")

    if problems:
        # 先保存失败诊断表，但不输出正式主表
        info.to_csv(
            DIAG_DIR / "失败时静态主表诊断.csv",
            index=False,
            encoding="utf-8-sig",
        )
        raise RuntimeError(
            "静态主表未通过质量控制：\n- "
            + "\n- ".join(problems)
        )

    return info


# ============================================================
# 9. RKI县级日病例
# ============================================================

BERLIN_DISTRICT_IDS = {
    f"110{number:02d}"
    for number in range(1, 13)
}


def standardize_rki_kreis_id(
    value: object,
) -> str | None:
    code = normalize_kreis_id(value)

    if code in BERLIN_DISTRICT_IDS:
        return "11000"

    return code


def load_covid_daily(
    covid_file: Path,
    info: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[4/4] 正在按块汇总RKI县级日病例……")

    header = pd.read_csv(
        covid_file,
        nrows=0,
        encoding="utf-8-sig",
    )
    available_columns = list(header.columns)

    required = [
        "IdLandkreis",
        COVID_DATE_FIELD,
        "AnzahlFall",
    ]

    missing = [
        column
        for column in required
        if column not in available_columns
    ]

    if missing:
        raise KeyError(
            f"RKI CSV缺少字段：{missing}\n"
            f"当前字段：{available_columns}"
        )

    partial_groups: list[pd.DataFrame] = []
    total_rows = 0

    reader = pd.read_csv(
        covid_file,
        usecols=required,
        dtype={"IdLandkreis": str},
        encoding="utf-8-sig",
        chunksize=COVID_CHUNK_SIZE,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(
        reader,
        start=1,
    ):
        total_rows += len(chunk)

        chunk["KREIS_ID"] = chunk[
            "IdLandkreis"
        ].map(standardize_rki_kreis_id)

        chunk["DATE"] = pd.to_datetime(
            chunk[COVID_DATE_FIELD],
            errors="coerce",
        )

        chunk["ANZAHL_FALL"] = pd.to_numeric(
            chunk["AnzahlFall"],
            errors="coerce",
        )

        chunk = chunk[
            chunk["KREIS_ID"].str.fullmatch(
                r"\d{5}",
                na=False,
            )
            & chunk["DATE"].notna()
            & chunk["ANZAHL_FALL"].notna()
        ].copy()

        # 不筛选NeuerFall；负AnzahlFall属于官方修订
        grouped = (
            chunk.groupby(
                ["KREIS_ID", "DATE"],
                as_index=False,
            )["ANZAHL_FALL"]
            .sum()
        )

        partial_groups.append(grouped)

        print(
            f"\r      已读取{total_rows:,}行；"
            f"完成数据块{chunk_number}",
            end="",
            flush=True,
        )

    print()

    if not partial_groups:
        raise RuntimeError(
            "RKI CSV没有得到有效病例记录。"
        )

    daily_all = (
        pd.concat(
            partial_groups,
            ignore_index=True,
        )
        .groupby(
            ["KREIS_ID", "DATE"],
            as_index=False,
        )["ANZAHL_FALL"]
        .sum()
        .rename(
            columns={
                "ANZAHL_FALL": "DAILY_CASES_RAW"
            }
        )
    )

    canonical_ids = set(info["KREIS_ID"])
    unmatched_codes = (
        daily_all.loc[
            ~daily_all["KREIS_ID"].isin(
                canonical_ids
            ),
            ["KREIS_ID"],
        ]
        .drop_duplicates()
        .sort_values("KREIS_ID")
        .reset_index(drop=True)
    )

    daily = daily_all[
        daily_all["KREIS_ID"].isin(
            canonical_ids
        )
    ].copy()

    start_date = (
        pd.Timestamp(COVID_START_DATE)
        if COVID_START_DATE is not None
        else daily["DATE"].min()
    )
    end_date = (
        pd.Timestamp(COVID_END_DATE)
        if COVID_END_DATE is not None
        else daily["DATE"].max()
    )

    daily = daily[
        daily["DATE"].between(
            start_date,
            end_date,
            inclusive="both",
        )
    ].copy()

    if FILL_MISSING_DATES:
        full_index = pd.MultiIndex.from_product(
            [
                sorted(canonical_ids),
                pd.date_range(
                    start_date,
                    end_date,
                    freq="D",
                ),
            ],
            names=["KREIS_ID", "DATE"],
        )

        daily = (
            daily.set_index(
                ["KREIS_ID", "DATE"]
            )
            .reindex(full_index)
            .fillna({"DAILY_CASES_RAW": 0})
            .reset_index()
        )

    daily["DAILY_CASES_RAW"] = pd.to_numeric(
        daily["DAILY_CASES_RAW"],
        errors="coerce",
    ).fillna(0)

    if CLIP_NEGATIVE_DAILY_TO_ZERO:
        daily["DAILY_CASES"] = daily[
            "DAILY_CASES_RAW"
        ].clip(lower=0)
    else:
        daily["DAILY_CASES"] = daily[
            "DAILY_CASES_RAW"
        ]

    merge_columns = [
        "KREIS_ID",
        "STATE_AGS",
        "STATE_NAME",
        "NUTS2_CODE",
        "NUTS2_NAME",
        "POPULATION_2019",
    ]

    daily = daily.merge(
        info[merge_columns],
        on="KREIS_ID",
        how="left",
        validate="many_to_one",
    )

    daily["CASES_PER_100K"] = (
        daily["DAILY_CASES"]
        / daily["POPULATION_2019"]
        * 100_000
    )

    daily["NEGATIVE_CORRECTION_FLAG"] = (
        daily["DAILY_CASES_RAW"] < 0
    ).astype(int)

    ordered_columns = [
        "KREIS_ID",
        "STATE_AGS",
        "STATE_NAME",
        "NUTS2_CODE",
        "NUTS2_NAME",
        "DATE",
        "DAILY_CASES_RAW",
        "DAILY_CASES",
        "CASES_PER_100K",
        "NEGATIVE_CORRECTION_FLAG",
    ]

    daily = (
        daily[ordered_columns]
        .sort_values(["KREIS_ID", "DATE"])
        .reset_index(drop=True)
    )

    return daily, unmatched_codes


# ============================================================
# 10. 输出和诊断
# ============================================================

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
            values[valid],
            weights=weights[valid],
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

    x = values[valid].astype(float)
    w = weights[valid].astype(float)

    mean = np.average(x, weights=w)
    variance = np.average(
        (x - mean) ** 2,
        weights=w,
    )

    return float(np.sqrt(variance))


def build_group_summary(
    info: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for keys, group in info.groupby(
        group_columns,
        dropna=False,
        sort=True,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = {
            column: key
            for column, key in zip(
                group_columns,
                keys,
            )
        }

        row.update(
            {
                "N_KREIS_TOTAL": group[
                    "KREIS_ID"
                ].nunique(),
                "N_KREIS_COMPLETE": int(
                    group["STATIC_COMPLETE"].sum()
                ),
                "POPULATION_2019": group[
                    "POPULATION_2019"
                ].sum(min_count=1),
                "GISD_MEAN_2019": group[
                    "GISD_BUND_SCORE_2019"
                ].mean(),
                "GISD_SD_2019": group[
                    "GISD_BUND_SCORE_2019"
                ].std(ddof=1),
                "GISD_WEIGHTED_MEAN_2019": (
                    weighted_mean(
                        group[
                            "GISD_BUND_SCORE_2019"
                        ],
                        group["POPULATION_2019"],
                    )
                ),
                "GISD_WEIGHTED_SD_2019": (
                    weighted_std(
                        group[
                            "GISD_BUND_SCORE_2019"
                        ],
                        group["POPULATION_2019"],
                    )
                ),
                "LOG_DENSITY_SD_2019": group[
                    "LOG_POP_DENSITY_2019"
                ].std(ddof=1),
                "LOG_DENSITY_WEIGHTED_SD_2019": (
                    weighted_std(
                        group[
                            "LOG_POP_DENSITY_2019"
                        ],
                        group["POPULATION_2019"],
                    )
                ),
            }
        )

        rows.append(row)

    return pd.DataFrame(rows)


def write_outputs(
    files: dict[str, Path],
    info: pd.DataFrame,
    daily: pd.DataFrame,
    unmatched_covid_codes: pd.DataFrame,
) -> None:
    info_path = (
        OUT_DIR
        / "01_GERMANY_KREIS_INFO_2019.csv"
    )
    daily_path = (
        OUT_DIR
        / "02_GERMANY_COVID_DAILY_KREIS.csv"
    )
    nuts2_path = (
        OUT_DIR
        / "03_GERMANY_NUTS2_SUMMARY_2019.csv"
    )
    state_path = (
        OUT_DIR
        / "04_GERMANY_STATE_SUMMARY_2019.csv"
    )

    info.to_csv(
        info_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    daily_to_write = daily.copy()
    daily_to_write["DATE"] = (
        daily_to_write["DATE"]
        .dt.strftime("%Y-%m-%d")
    )
    daily_to_write.to_csv(
        daily_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    nuts2_summary = build_group_summary(
        info,
        ["NUTS2_CODE", "NUTS2_NAME"],
    )
    nuts2_summary.to_csv(
        nuts2_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    state_summary = build_group_summary(
        info,
        ["STATE_AGS", "STATE_NAME"],
    )
    state_summary.to_csv(
        state_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    # 诊断表
    info[
        info["POPULATION_2019"].isna()
    ].to_csv(
        DIAG_DIR / "未匹配_人口面积.csv",
        index=False,
        encoding="utf-8-sig",
    )

    info[
        info["NUTS3_CODE"].isna()
    ].to_csv(
        DIAG_DIR / "未匹配_NUTS3.csv",
        index=False,
        encoding="utf-8-sig",
    )

    info[
        info["NUTS_MATCH_SCORE"].notna()
        & info["NUTS_MATCH_SCORE"].lt(90)
    ].to_csv(
        DIAG_DIR / "需要核查_NUTS名称匹配.csv",
        index=False,
        encoding="utf-8-sig",
    )

    unmatched_covid_codes.to_csv(
        DIAG_DIR / "COVID中不属于2019主表的县代码.csv",
        index=False,
        encoding="utf-8-sig",
    )

    daily[
        daily["DAILY_CASES_RAW"] < 0
    ].to_csv(
        DIAG_DIR / "日病例为负的官方修订记录.csv",
        index=False,
        encoding="utf-8-sig",
    )

    small_states = state_summary[
        state_summary["N_KREIS_TOTAL"]
        < MIN_UNITS_FOR_GROUP5
    ]
    small_states.to_csv(
        DIAG_DIR / "无法划分州内五组的州.csv",
        index=False,
        encoding="utf-8-sig",
    )

    small_nuts2 = nuts2_summary[
        nuts2_summary["N_KREIS_TOTAL"]
        < MIN_UNITS_FOR_GROUP5
    ]
    small_nuts2.to_csv(
        DIAG_DIR / "无法划分NUTS2内五组的区域.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report_lines = [
        "德国COVID-19 × GISD最终版预处理报告",
        "=" * 68,
        "",
        "输入文件：",
        *[
            f"- {key}: {path}"
            for key, path in files.items()
        ],
        "",
        "主要输出：",
        f"- {info_path}",
        f"- {daily_path}",
        f"- {nuts2_path}",
        f"- {state_path}",
        "",
        "静态主表：",
        f"- GISD主表Kreis数：{len(info)}",
        (
            "- 人口匹配数："
            f"{info['POPULATION_2019'].notna().sum()}"
        ),
        (
            "- NUTS3匹配数："
            f"{info['NUTS3_CODE'].notna().sum()}"
        ),
        (
            "- 静态完整Kreis："
            f"{int(info['STATIC_COMPLETE'].sum())}"
        ),
        (
            "- 德国全国GISD排名非空："
            f"{info['GISD_RANK_GERMANY_2019'].notna().sum()}"
        ),
        (
            "- 州内GISD排名非空："
            f"{info['GISD_RANK_STATE_2019'].notna().sum()}"
        ),
        (
            "- 州内GISD五分组非空："
            f"{info['GISD_GROUP5_STATE_2019'].notna().sum()}"
        ),
        (
            "- NUTS2内GISD排名非空："
            f"{info['GISD_RANK_NUTS2_2019'].notna().sum()}"
        ),
        (
            "- NUTS2内GISD五分组非空："
            f"{info['GISD_GROUP5_NUTS2_2019'].notna().sum()}"
        ),
        f"- NUTS2数量：{info['NUTS2_CODE'].nunique()}",
        "",
        "COVID日表：",
        f"- 行数：{len(daily):,}",
        f"- Kreis数量：{daily['KREIS_ID'].nunique()}",
        (
            "- 日期范围："
            f"{daily['DATE'].min().date()} 至 "
            f"{daily['DATE'].max().date()}"
        ),
        (
            "- 原始病例总和："
            f"{daily['DAILY_CASES_RAW'].sum():,.0f}"
        ),
        (
            "- 负修订日数量："
            f"{int((daily['DAILY_CASES_RAW'] < 0).sum())}"
        ),
        (
            "- 未进入2019主表的RKI代码数："
            f"{len(unmatched_covid_codes)}"
        ),
        "",
        "排名方向：",
        "- GISD排名0：社会经济剥夺最低",
        "- GISD排名1：社会经济剥夺最高",
        "- Q1：最低剥夺",
        "- Q5：最高剥夺",
        "",
        "说明：",
        (
            "- 全国和内部异质性比较应优先使用"
            "GISD_BUND_SCORE_2019。"
        ),
        (
            "- 州内五组曲线使用"
            "GISD_GROUP5_STATE_2019。"
        ),
        (
            "- NUTS2内五组曲线使用"
            "GISD_GROUP5_NUTS2_2019。"
        ),
        (
            "- 下层县少于5个的州或NUTS2不强行划分五组。"
        ),
        (
            "- 柏林11001–11012已合并为11000。"
        ),
        (
            f"- COVID日期使用字段：{COVID_DATE_FIELD}"
        ),
    ]

    report_path = DIAG_DIR / "预处理报告.txt"
    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 68)
    print("最终版预处理完成")
    print("=" * 68)
    print(f"县级静态主表：{info_path}")
    print(f"县级日病例表：{daily_path}")
    print(f"NUTS2汇总表：{nuts2_path}")
    print(f"联邦州汇总表：{state_path}")
    print(f"诊断目录：{DIAG_DIR}")
    print()
    print(f"统一Kreis数量：{len(info)}")
    print(
        "人口匹配数量："
        f"{info['POPULATION_2019'].notna().sum()}"
    )
    print(
        "NUTS3匹配数量："
        f"{info['NUTS3_CODE'].notna().sum()}"
    )
    print(
        "静态完整数量："
        f"{int(info['STATIC_COMPLETE'].sum())}"
    )
    print(
        "COVID日期："
        f"{daily['DATE'].min().date()} 至 "
        f"{daily['DATE'].max().date()}"
    )


# ============================================================
# 11. 备份旧版正式输出
# ============================================================

def archive_old_outputs() -> None:
    """
    运行新程序前，将同名旧结果移入带时间戳的备份目录。
    这样如果新程序质量控制失败，不会误把旧的错误主表当成新结果。
    """
    main_output_names = [
        "01_GERMANY_KREIS_INFO_2019.csv",
        "02_GERMANY_COVID_DAILY_KREIS.csv",
        "03_GERMANY_NUTS2_SUMMARY_2019.csv",
        "04_GERMANY_STATE_SUMMARY_2019.csv",
    ]

    existing = [
        OUT_DIR / name
        for name in main_output_names
        if (OUT_DIR / name).exists()
    ]

    if not existing:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = OUT_DIR / "旧版备份" / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    print("\n检测到旧版主表，正在备份：")
    for old_path in existing:
        target = backup_dir / old_path.name
        shutil.move(str(old_path), str(target))
        print(f"- {old_path.name} → {target}")

    print(
        "只有本次程序通过全部质量控制后，"
        "才会重新生成正式主表。"
    )


# ============================================================
# 12. 清理临时文件
# ============================================================

def cleanup_temp_dirs() -> None:
    if not REMOVE_TEMP_DIRS:
        return

    for path in [
        OUT_DIR / "_临时解压_GISD",
        OUT_DIR / "_临时解压_NUTS2",
        OUT_DIR / "_临时解压_NUTS3",
    ]:
        if path.exists():
            shutil.rmtree(
                path,
                ignore_errors=True,
            )


# ============================================================
# 13. 主程序
# ============================================================

def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    DIAG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 68)
    print("德国COVID-19 × GISD最终版统一预处理")
    print("=" * 68)
    print(f"项目目录：{PROJECT_DIR}")
    print(f"原数据目录：{RAW_DIR}")
    print(f"输出目录：{OUT_DIR}")

    archive_old_outputs()

    files = locate_input_files()

    print("\n识别到的输入文件：")
    for key, path in files.items():
        print(f"- {key}: {path.name}")

    try:
        gisd = load_gisd_2019(files["gisd"])

        population = load_population_area_2019(
            files["gv"],
            canonical_ids=set(gisd["KREIS_ID"]),
        )

        print("\n[3/4] 正在处理NUTS2/NUTS3……")
        nuts2 = read_nuts_shapefile(
            files["nuts2"],
            level=2,
        )
        nuts3 = read_nuts_shapefile(
            files["nuts3"],
            level=3,
        )
        print(f"      德国NUTS2数量：{len(nuts2)}")
        print(f"      德国NUTS3数量：{len(nuts3)}")

        info = build_kreis_info(
            gisd=gisd,
            population=population,
            nuts2=nuts2,
            nuts3=nuts3,
        )

        daily, unmatched_covid_codes = (
            load_covid_daily(
                covid_file=files["covid"],
                info=info,
            )
        )

        write_outputs(
            files=files,
            info=info,
            daily=daily,
            unmatched_covid_codes=(
                unmatched_covid_codes
            ),
        )

    finally:
        cleanup_temp_dirs()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(error)
        print(
            "\n程序没有通过质量控制时，"
            "请不要使用旧的主表继续分析。"
        )
        raise
