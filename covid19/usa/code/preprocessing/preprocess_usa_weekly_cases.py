# -*- coding: utf-8 -*-
"""
美国县级 COVID-19 周病例与死亡数据预处理

固定目录结构：

US-realdata/
├─ 原数据/
│  └─ Weekly_United_States_COVID-19_Cases_and_Deaths_by_County_-_ARCHIVED*.csv
│
└─ 预处理数据/
   ├─ preprocess_usa_weekly_cases.py
   ├─ preprocess_usa_population.py
   ├─ preprocess_usa_svi.py
   ├─ preprocess_usa_boundaries.py
   └─ COVID19_US_COUNTY_WEEKLY_preprocessed.csv   ← 本程序生成

直接运行本文件即可。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import sys
from pathlib import Path

import pandas as pd


# ============================================================
# 1. 固定目录结构
# ============================================================

# 当前脚本目录：
# C:\pycharm\US-realdata\预处理数据
SCRIPT_DIR = Path(__file__).resolve().parent

# 项目根目录：
# C:\pycharm\US-realdata
PROJECT_DIR = _COUNTRY_DIR

# 原始数据目录：
# C:\pycharm\US-realdata\原数据
RAW_DIR = _COUNTRY_DIR / "data/raw/weekly"

# 输出目录就是当前脚本所在的“预处理数据”目录
OUTPUT_DIR = _COUNTRY_DIR / "data/preprocessed"

# 原始 COVID-19 文件匹配规则
COVID_FILE_PATTERN = (
    "Weekly_United_States_COVID-19_Cases_and_Deaths_by_County_"
    "-_ARCHIVED*.csv"
)

# 最终输出文件
OUTPUT_FILE = _COUNTRY_DIR / "data/preprocessed/COVID19_US_COUNTY_WEEKLY_preprocessed.csv"


# ============================================================
# 2. 处理选项
# ============================================================

# 是否保留波多黎各
KEEP_PUERTO_RICO = False

# 是否保留 Unallocated / Unassigned / Unknown
KEEP_UNALLOCATED = False

# 负周新增病例或死亡处理方式：
# "nan"  ：clean列中设为空值，推荐
# "zero" ：clean列中设为0
# "keep" ：clean列中保留负值
NEGATIVE_POLICY = "nan"


US_50_STATES_AND_DC = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC",
}


REQUIRED_COLUMNS = {
    "fips_code",
    "county",
    "state",
    "state_fips",
    "date",
    "cumulative_cases",
    "cumulative_deaths",
    "New cases",
    "New deaths",
}


# ============================================================
# 3. 工具函数
# ============================================================

def find_covid_file() -> Path:
    """在“原数据”文件夹中自动查找 COVID-19 CSV。"""

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"没有找到原数据文件夹：\n{RAW_DIR}\n\n"
            "请确认目录结构为：\n"
            "US-realdata/原数据\n"
            "US-realdata/预处理数据/preprocess_usa_weekly_cases.py"
        )

    candidates = [
        path
        for path in RAW_DIR.glob(COVID_FILE_PATTERN)
        if path.is_file()
    ]

    # 文件名存在轻微差异时，使用宽松匹配
    if not candidates:
        candidates = [
            path
            for path in RAW_DIR.glob("*COVID*County*ARCHIVED*.csv")
            if path.is_file()
        ]

    if not candidates:
        raise FileNotFoundError(
            "在原数据文件夹中没有找到 COVID-19 CSV。\n"
            f"查找目录：{RAW_DIR}\n"
            "请确认文件名中包含 COVID、County 和 ARCHIVED。"
        )

    # 多个文件时，使用最近修改的一个
    candidates.sort(
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if len(candidates) > 1:
        print("检测到多个 COVID-19 文件：")
        for path in candidates:
            print(f"  - {path.name}")

        print(f"\n使用最近修改的文件：{candidates[0].name}\n")

    return candidates[0]


def normalize_fips(
    series: pd.Series,
    width: int,
) -> pd.Series:
    """将 FIPS 转为固定宽度字符串。"""

    result = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    return result.str.zfill(width)


def clean_negative(
    series: pd.Series,
    policy: str,
) -> pd.Series:
    """处理负周新增病例或负周新增死亡。"""

    clean = pd.to_numeric(
        series,
        errors="coerce",
    ).astype("Int64")

    if policy == "nan":
        return clean.mask(clean < 0, pd.NA)

    if policy == "zero":
        return clean.clip(lower=0)

    if policy == "keep":
        return clean

    raise ValueError(
        f"NEGATIVE_POLICY={policy!r} 无效，"
        "只能设置为 nan、zero 或 keep。"
    )


# ============================================================
# 4. 主预处理函数
# ============================================================

def preprocess_covid(
    input_file: Path,
) -> pd.DataFrame:

    print("=" * 72)
    print("美国县级 COVID-19 数据预处理")
    print("=" * 72)
    print(f"脚本目录：{SCRIPT_DIR}")
    print(f"项目目录：{PROJECT_DIR}")
    print(f"原数据目录：{RAW_DIR}")
    print(f"输入文件：{input_file.name}")
    print(f"输出文件：{OUTPUT_FILE.name}")
    print()

    # --------------------------------------------------------
    # 4.1 读取文件
    # --------------------------------------------------------
    df = pd.read_csv(
        input_file,
        dtype={
            "fips_code": "string",
            "state_fips": "string",
            "county": "string",
            "state": "string",
            "date": "string",
        },
        low_memory=False,
    )

    original_rows = len(df)

    missing_columns = REQUIRED_COLUMNS.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "原始文件缺少必要字段：\n"
            + "\n".join(
                f"  - {column}"
                for column in sorted(missing_columns)
            )
        )

    # --------------------------------------------------------
    # 4.2 清洗地理字段
    # --------------------------------------------------------
    df["county"] = df["county"].str.strip()
    df["state"] = df["state"].str.strip().str.upper()

    # 县FIPS统一为5位字符串
    df["county_fips"] = normalize_fips(
        df["fips_code"],
        width=5,
    )

    # 州FIPS取县FIPS前两位
    df["state_fips"] = df["county_fips"].str[:2]

    valid_fips = df["county_fips"].str.fullmatch(
        r"\d{5}",
        na=False,
    )

    invalid_fips_count = int((~valid_fips).sum())

    if invalid_fips_count > 0:
        print(
            f"删除无效县FIPS记录："
            f"{invalid_fips_count:,} 行"
        )
        df = df.loc[valid_fips].copy()

    # --------------------------------------------------------
    # 4.3 日期处理
    # --------------------------------------------------------
    df["week_end_date"] = pd.to_datetime(
        df["date"],
        format="%m/%d/%Y",
        errors="coerce",
    )

    unresolved = df["week_end_date"].isna()

    if unresolved.any():
        df.loc[unresolved, "week_end_date"] = pd.to_datetime(
            df.loc[unresolved, "date"],
            errors="coerce",
        )

    invalid_date_count = int(
        df["week_end_date"].isna().sum()
    )

    if invalid_date_count > 0:
        print(
            f"删除无法识别日期记录："
            f"{invalid_date_count:,} 行"
        )
        df = df.loc[
            df["week_end_date"].notna()
        ].copy()

    # --------------------------------------------------------
    # 4.4 限定研究范围
    # --------------------------------------------------------
    if not KEEP_PUERTO_RICO:
        before = len(df)

        df = df.loc[
            df["state"].isin(US_50_STATES_AND_DC)
        ].copy()

        print(
            "删除非美国50州及DC记录："
            f"{before - len(df):,} 行"
        )

    unallocated_mask = (
        df["county"].str.contains(
            r"unallocated|unassigned|unknown",
            case=False,
            regex=True,
            na=False,
        )
        |
        df["county_fips"].str.endswith(
            "000",
            na=False,
        )
    )

    if not KEEP_UNALLOCATED:
        before = len(df)

        df = df.loc[
            ~unallocated_mask
        ].copy()

        print(
            "删除无法分配到具体县的记录："
            f"{before - len(df):,} 行"
        )

    # --------------------------------------------------------
    # 4.5 数值字段处理
    # --------------------------------------------------------
    numeric_columns = [
        "cumulative_cases",
        "cumulative_deaths",
        "New cases",
        "New deaths",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).astype("Int64")

    df = df.rename(
        columns={
            "New cases": "weekly_cases_raw",
            "New deaths": "weekly_deaths_raw",
        }
    )

    # 负值标记
    df["cases_negative_flag"] = (
        df["weekly_cases_raw"]
        .lt(0)
        .fillna(False)
        .astype("int8")
    )

    df["deaths_negative_flag"] = (
        df["weekly_deaths_raw"]
        .lt(0)
        .fillna(False)
        .astype("int8")
    )

    # 清洗列
    df["weekly_cases_clean"] = clean_negative(
        df["weekly_cases_raw"],
        NEGATIVE_POLICY,
    )

    df["weekly_deaths_clean"] = clean_negative(
        df["weekly_deaths_raw"],
        NEGATIVE_POLICY,
    )

    # --------------------------------------------------------
    # 4.6 排序和重复检查
    # --------------------------------------------------------
    df = df.sort_values(
        ["county_fips", "week_end_date"],
        kind="stable",
    ).reset_index(drop=True)

    duplicate_mask = df.duplicated(
        subset=["county_fips", "week_end_date"],
        keep=False,
    )

    duplicate_count = int(duplicate_mask.sum())

    if duplicate_count > 0:
        example = df.loc[
            duplicate_mask,
            [
                "county_fips",
                "state",
                "county",
                "week_end_date",
            ],
        ].head(20)

        raise ValueError(
            f"发现 {duplicate_count:,} 条重复的县—周记录。\n"
            f"{example.to_string(index=False)}"
        )

    # --------------------------------------------------------
    # 4.7 数据质量检查
    # --------------------------------------------------------
    case_diff = (
        df.groupby("county_fips")[
            "cumulative_cases"
        ].diff()
    )

    death_diff = (
        df.groupby("county_fips")[
            "cumulative_deaths"
        ].diff()
    )

    case_mismatch = int(
        (
            case_diff.notna()
            & df["weekly_cases_raw"].notna()
            & case_diff.ne(df["weekly_cases_raw"])
        ).sum()
    )

    death_mismatch = int(
        (
            death_diff.notna()
            & df["weekly_deaths_raw"].notna()
            & death_diff.ne(df["weekly_deaths_raw"])
        ).sum()
    )

    date_gap = (
        df.groupby("county_fips")[
            "week_end_date"
        ]
        .diff()
        .dt.days
    )

    irregular_gap_count = int(
        (
            date_gap.notna()
            & date_gap.ne(7)
        ).sum()
    )

    # --------------------------------------------------------
    # 4.8 最终输出字段
    # --------------------------------------------------------
    output_columns = [
        "county_fips",
        "state_fips",
        "state",
        "county",
        "week_end_date",
        "cumulative_cases",
        "cumulative_deaths",
        "weekly_cases_raw",
        "weekly_deaths_raw",
        "cases_negative_flag",
        "deaths_negative_flag",
        "weekly_cases_clean",
        "weekly_deaths_clean",
    ]

    result = df[output_columns].copy()

    # --------------------------------------------------------
    # 4.9 输出统计报告
    # --------------------------------------------------------
    county_week_counts = (
        result.groupby("county_fips").size()
    )

    print()
    print("-" * 72)
    print("预处理结果")
    print("-" * 72)
    print(
        f"原始记录数："
        f"{original_rows:>20,}"
    )
    print(
        f"输出记录数："
        f"{len(result):>20,}"
    )
    print(
        f"县级行政区数量："
        f"{result['county_fips'].nunique():>16,}"
    )
    print(
        f"州及DC数量："
        f"{result['state'].nunique():>21,}"
    )
    print(
        "时间范围："
        f"{result['week_end_date'].min():>20%Y-%m-%d}"
        " 至 "
        f"{result['week_end_date'].max():%Y-%m-%d}"
    )
    print(
        "每县周数范围："
        f"{county_week_counts.min():>17,}"
        " 至 "
        f"{county_week_counts.max():,}"
    )
    print(
        f"负周病例记录："
        f"{int(result['cases_negative_flag'].sum()):>19,}"
    )
    print(
        f"负周死亡记录："
        f"{int(result['deaths_negative_flag'].sum()):>19,}"
    )
    print(
        f"病例累计差分不一致："
        f"{case_mismatch:>13,}"
    )
    print(
        f"死亡累计差分不一致："
        f"{death_mismatch:>13,}"
    )
    print(
        f"非7天间隔记录："
        f"{irregular_gap_count:>17,}"
    )
    print(
        f"负值处理方式："
        f"{NEGATIVE_POLICY:>20}"
    )
    print("-" * 72)

    return result


# ============================================================
# 5. 主程序
# ============================================================

def main() -> None:
    try:
        input_file = find_covid_file()

        result = preprocess_covid(
            input_file
        )

        result.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
            na_rep="",
        )

        print()
        print("处理完成。")
        print(f"输出文件：{OUTPUT_FILE}")
        print()
        print(
            "以后读取结果时建议使用：\n\n"
            "pd.read_csv(\n"
            "    文件路径,\n"
            "    dtype={\n"
            '        "county_fips": "string",\n'
            '        "state_fips": "string",\n'
            "    }\n"
            ")\n"
        )

    except Exception as error:
        print()
        print("=" * 72)
        print("处理失败")
        print("=" * 72)
        print(error)
        print()
        print(
            "请确认目录结构为：\n\n"
            "US-realdata/\n"
            "├─ 原数据/\n"
            "│  └─ COVID原始CSV\n"
            "└─ 预处理数据/\n"
            "   └─ preprocess_usa_weekly_cases.py"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
