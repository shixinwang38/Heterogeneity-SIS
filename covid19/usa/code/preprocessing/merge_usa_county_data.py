# -*- coding: utf-8 -*-
"""
四类预处理数据的非冗余合并脚本

目录结构：

US-realdata/
├─ 预处理数据/
│  ├─ COUNTY_BOUNDARY_2019_preprocessed.gpkg
│  ├─ COUNTY_POPULATION_2010_2019_preprocessed.csv
│  ├─ COVID19_US_COUNTY_WEEKLY_preprocessed.csv
│  └─ SVI2018_US_COUNTY_preprocessed.csv
│
└─ 合并表/
   └─ merge.py                         ← 本脚本放在这里

生成两个分析表：

1. COUNTY_INFO.csv
   - 每个县一行；
   - 保存县级标识、2019人口、面积、人口密度和关键 SVI 指标；
   - 不保存 geometry，避免冗余；
   - 原 COUNTY_BOUNDARY_2019_preprocessed.gpkg 继续用于地图和邻接分析。

2. COVID_WEEKLY.csv
   - 每个县每周一行；
   - 保存清洗后的周病例、周死亡、累计病例、累计死亡；
   - 计算每10万人周病例率和死亡率；
   - 不重复保存县界、人口和 SVI；
   - 通过 FIPS 与 COUNTY_INFO.gpkg 连接。

直接运行本脚本即可。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


# ============================================================
# 1. 路径
# ============================================================

# 当前脚本位置：US-realdata/合并表/merge.py
SCRIPT_DIR = Path(__file__).resolve().parent

# 项目根目录：US-realdata/
PROJECT_DIR = _COUNTRY_DIR

# 四个预处理结果所在目录
PREPROCESSED_DIR = _COUNTRY_DIR / "data/preprocessed"

BOUNDARY_FILE = (
    _COUNTRY_DIR / "data/boundaries/COUNTY_BOUNDARY_2019_preprocessed.gpkg"
)
POPULATION_FILE = (
    PREPROCESSED_DIR / "COUNTY_POPULATION_2010_2019_preprocessed.csv"
)
SVI_FILE = (
    PREPROCESSED_DIR / "SVI2018_US_COUNTY_preprocessed.csv"
)
COVID_FILE = (
    PREPROCESSED_DIR / "COVID19_US_COUNTY_WEEKLY_preprocessed.csv"
)

# 输出到脚本所在的“合并表”目录
COUNTY_OUTPUT = _COUNTRY_DIR / "data/plot_inputs/COUNTY_INFO.csv"

COVID_OUTPUT = _COUNTRY_DIR / "data/plot_inputs/COVID_WEEKLY.csv"


# ============================================================
# 2. 工具函数
# ============================================================

def clean_fips(series: pd.Series) -> pd.Series:
    """将县 FIPS 统一为五位字符串。"""
    result = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    invalid = result.isna() | ~result.str.fullmatch(
        r"\d{5}",
        na=False,
    )

    if invalid.any():
        examples = result.loc[invalid].head(10).tolist()
        raise ValueError(
            f"发现无效县 FIPS，示例：{examples}"
        )

    return result


def read_csv_with_fips(
    path: Path,
    fips_column: str,
) -> pd.DataFrame:
    """读取 CSV，并将指定 FIPS 字段保持为字符串。"""
    return pd.read_csv(
        path,
        dtype={fips_column: "string"},
        encoding="utf-8-sig",
        low_memory=False,
    )


def require_file(path: Path) -> None:
    """检查输入文件是否存在。"""
    if not path.exists():
        raise FileNotFoundError(
            f"没有找到输入文件：\n{path}"
        )


def require_columns(
    df: pd.DataFrame,
    columns: list[str],
    table_name: str,
) -> None:
    """检查表格是否包含必要字段。"""
    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"{table_name} 缺少必要字段：{missing}"
        )


def check_unique_fips(
    df: pd.DataFrame,
    table_name: str,
) -> None:
    """检查静态县级表中 FIPS 是否唯一。"""
    duplicate = df["FIPS"].duplicated(keep=False)

    if duplicate.any():
        example_columns = [
            column
            for column in ["FIPS", "STATE", "COUNTY"]
            if column in df.columns
        ]

        examples = (
            df.loc[duplicate, example_columns]
            .sort_values("FIPS")
            .head(20)
        )

        raise ValueError(
            f"{table_name} 中 FIPS 不唯一：\n"
            f"{examples.to_string(index=False)}"
        )


def print_fips_difference(
    title: str,
    fips_values: set[str],
    detail_df: pd.DataFrame | None = None,
) -> None:
    """在控制台显示未匹配县，不额外生成冗余报告文件。"""
    print(f"\n{title}：{len(fips_values):,} 个")

    if not fips_values:
        return

    if detail_df is not None:
        detail_columns = [
            column
            for column in [
                "FIPS",
                "state",
                "county",
                "STATE",
                "COUNTY",
            ]
            if column in detail_df.columns
        ]

        examples = (
            detail_df.loc[
                detail_df["FIPS"].isin(fips_values),
                detail_columns,
            ]
            .drop_duplicates()
            .sort_values("FIPS")
            .head(30)
        )

        if not examples.empty:
            print(examples.to_string(index=False))
            return

    print(", ".join(sorted(fips_values)[:30]))


# ============================================================
# 3. 读取和合并县级静态数据
# ============================================================

def build_county_info() -> gpd.GeoDataFrame:
    print("=" * 76)
    print("第一步：生成县级静态属性表 COUNTY_INFO.csv")
    print("=" * 76)

    # --------------------------------------------------------
    # 3.1 县界
    # --------------------------------------------------------
    boundary = gpd.read_file(BOUNDARY_FILE)

    require_columns(
        boundary,
        [
            "FIPS",
            "STATE_FIPS",
            "ST_ABBR",
            "STATE",
            "COUNTY",
            "LAND_AREA_KM2",
            "INTERNAL_LAT",
            "INTERNAL_LON",
        ],
        "县界表",
    )

    boundary["FIPS"] = clean_fips(boundary["FIPS"])
    check_unique_fips(boundary, "县界表")

    # 县界作为全国县级研究的主表
    boundary = boundary[
        [
            "FIPS",
            "STATE_FIPS",
            "ST_ABBR",
            "STATE",
            "COUNTY",
            "LAND_AREA_KM2",
            "INTERNAL_LAT",
            "INTERNAL_LON",
        ]
    ].copy()

    # --------------------------------------------------------
    # 3.2 人口
    # --------------------------------------------------------
    population = read_csv_with_fips(
        POPULATION_FILE,
        fips_column="FIPS",
    )

    require_columns(
        population,
        ["FIPS", "POPESTIMATE2019"],
        "人口表",
    )

    population["FIPS"] = clean_fips(
        population["FIPS"]
    )
    check_unique_fips(population, "人口表")

    population = population[
        ["FIPS", "POPESTIMATE2019"]
    ].rename(
        columns={
            "POPESTIMATE2019": "POPULATION_2019",
        }
    )

    population["POPULATION_2019"] = pd.to_numeric(
        population["POPULATION_2019"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # 3.3 SVI
    # --------------------------------------------------------
    svi = read_csv_with_fips(
        SVI_FILE,
        fips_column="FIPS",
    )

    required_svi_columns = [
        "FIPS",
        "SVI_THEME1",
        "SVI_TOTAL",
        "SVI_z_US_THEME1",
        "SVI_z_STATE_THEME1",
        "SVI_group5_STATE_THEME1",
    ]

    require_columns(
        svi,
        required_svi_columns,
        "SVI表",
    )

    svi["FIPS"] = clean_fips(svi["FIPS"])
    check_unique_fips(svi, "SVI表")

    # 如果表中含50州+DC标记，则只保留这些县
    if "is_50states_dc" in svi.columns:
        flag = svi["is_50states_dc"]

        if flag.dtype == bool:
            svi = svi.loc[flag].copy()
        else:
            normalized_flag = (
                flag.astype("string")
                .str.strip()
                .str.lower()
            )
            svi = svi.loc[
                normalized_flag.isin(
                    ["true", "1", "yes"]
                )
            ].copy()

    svi = svi[
        required_svi_columns
    ].rename(
        columns={
            "SVI_z_US_THEME1": "SVI_Z_US",
            "SVI_z_STATE_THEME1": "SVI_Z_STATE",
            "SVI_group5_STATE_THEME1": "SVI_GROUP5_STATE",
        }
    )

    # GeoPackage 对 pandas categorical 的兼容性不稳定，
    # 因此将分组字段转为普通字符串。
    svi["SVI_GROUP5_STATE"] = (
        svi["SVI_GROUP5_STATE"]
        .astype("string")
    )

    # --------------------------------------------------------
    # 3.4 检查各静态表的县匹配
    # --------------------------------------------------------
    boundary_fips = set(boundary["FIPS"])
    population_fips = set(population["FIPS"])
    svi_fips = set(svi["FIPS"])

    print_fips_difference(
        "人口表中有、县界表中没有的 FIPS",
        population_fips - boundary_fips,
        population,
    )

    print_fips_difference(
        "县界表中有、人口表中没有的 FIPS",
        boundary_fips - population_fips,
        boundary,
    )

    print_fips_difference(
        "SVI表中有、县界表中没有的 FIPS",
        svi_fips - boundary_fips,
        svi,
    )

    print_fips_difference(
        "县界表中有、SVI表中没有的 FIPS",
        boundary_fips - svi_fips,
        boundary,
    )

    # --------------------------------------------------------
    # 3.5 一对一合并
    # --------------------------------------------------------
    county = boundary.merge(
        population,
        on="FIPS",
        how="left",
        validate="one_to_one",
    )

    county = county.merge(
        svi,
        on="FIPS",
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # 3.6 计算人口密度
    # --------------------------------------------------------
    valid_density = (
        county["POPULATION_2019"].notna()
        & county["LAND_AREA_KM2"].notna()
        & county["POPULATION_2019"].gt(0)
        & county["LAND_AREA_KM2"].gt(0)
    )

    county["POP_DENSITY_KM2"] = np.nan

    county.loc[
        valid_density,
        "POP_DENSITY_KM2",
    ] = (
        county.loc[
            valid_density,
            "POPULATION_2019",
        ]
        /
        county.loc[
            valid_density,
            "LAND_AREA_KM2",
        ]
    )

    # 调整字段顺序
    county = county[
        [
            "FIPS",
            "STATE_FIPS",
            "ST_ABBR",
            "STATE",
            "COUNTY",
            "POPULATION_2019",
            "LAND_AREA_KM2",
            "POP_DENSITY_KM2",
            "SVI_THEME1",
            "SVI_TOTAL",
            "SVI_Z_US",
            "SVI_Z_STATE",
            "SVI_GROUP5_STATE",
            "INTERNAL_LAT",
            "INTERNAL_LON",
        ]
    ].copy()

    county = county.sort_values(
        ["STATE_FIPS", "FIPS"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 3.7 最终检查并保存
    # --------------------------------------------------------
    if county["FIPS"].nunique() != len(county):
        raise ValueError(
            "COUNTY_INFO 中 FIPS 不是唯一的。"
        )

    missing_population = int(
        county["POPULATION_2019"].isna().sum()
    )
    missing_svi = int(
        county["SVI_THEME1"].isna().sum()
    )

    # CSV 不保存 geometry。原始县界 GeoPackage 保持独立，
    # 后续绘图或邻接分析时再按 FIPS 连接。
    county_table = pd.DataFrame(
        county.drop(columns="geometry", errors="ignore")
    )

    county_table.to_csv(
        COUNTY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
        na_rep="",
    )

    print("\n县级静态表已生成")
    print("-" * 76)
    print(f"县数量：{len(county_table):,}")
    print(f"人口缺失县：{missing_population:,}")
    print(f"SVI Theme 1 缺失县：{missing_svi:,}")
    print(f"输出：{COUNTY_OUTPUT}")
    print("-" * 76)

    return county


# ============================================================
# 4. 生成县—周疾病表
# ============================================================

def build_covid_weekly(
    county: gpd.GeoDataFrame,
) -> pd.DataFrame:
    print("\n" + "=" * 76)
    print("第二步：生成县—周疾病表 COVID_WEEKLY.csv")
    print("=" * 76)

    covid = read_csv_with_fips(
        COVID_FILE,
        fips_column="county_fips",
    )

    require_columns(
        covid,
        [
            "county_fips",
            "week_end_date",
            "cumulative_cases",
            "cumulative_deaths",
            "weekly_cases_clean",
            "weekly_deaths_clean",
        ],
        "COVID表",
    )

    covid = covid.rename(
        columns={
            "county_fips": "FIPS",
            "week_end_date": "WEEK_END",
            "cumulative_cases": "CUM_CASES",
            "cumulative_deaths": "CUM_DEATHS",
            "weekly_cases_clean": "WEEKLY_CASES",
            "weekly_deaths_clean": "WEEKLY_DEATHS",
        }
    )

    covid["FIPS"] = clean_fips(covid["FIPS"])

    covid["WEEK_END"] = pd.to_datetime(
        covid["WEEK_END"],
        errors="coerce",
    )

    invalid_dates = int(
        covid["WEEK_END"].isna().sum()
    )

    if invalid_dates:
        raise ValueError(
            f"COVID表中有 {invalid_dates:,} 条无效日期。"
        )

    numeric_columns = [
        "CUM_CASES",
        "CUM_DEATHS",
        "WEEKLY_CASES",
        "WEEKLY_DEATHS",
    ]

    for column in numeric_columns:
        covid[column] = pd.to_numeric(
            covid[column],
            errors="coerce",
        )

    duplicate = covid.duplicated(
        subset=["FIPS", "WEEK_END"],
        keep=False,
    )

    if duplicate.any():
        examples = covid.loc[
            duplicate,
            ["FIPS", "WEEK_END"],
        ].head(20)

        raise ValueError(
            "COVID表中存在重复的县—周记录：\n"
            + examples.to_string(index=False)
        )

    # --------------------------------------------------------
    # 4.1 只保留能与2019县界体系对应的县
    # --------------------------------------------------------
    county_index = county[
        ["FIPS", "POPULATION_2019"]
    ].copy()

    county_fips = set(county_index["FIPS"])
    covid_fips = set(covid["FIPS"])

    covid_only_fips = covid_fips - county_fips
    county_only_fips = county_fips - covid_fips

    print_fips_difference(
        "COVID表中有、县级静态表中没有的 FIPS"
        "（这些记录不会进入最终表）",
        covid_only_fips,
        covid,
    )

    print_fips_difference(
        "县级静态表中有、COVID表中没有的 FIPS",
        county_only_fips,
        county,
    )

    # many_to_one：一个县在 COVID 表中对应多个周
    covid = covid.merge(
        county_index,
        on="FIPS",
        how="inner",
        validate="many_to_one",
    )

    # --------------------------------------------------------
    # 4.2 每10万人指标
    # --------------------------------------------------------
    valid_population = (
        covid["POPULATION_2019"].notna()
        & covid["POPULATION_2019"].gt(0)
    )

    covid["CASES_PER_100K"] = np.nan
    covid["DEATHS_PER_100K"] = np.nan

    covid.loc[
        valid_population
        & covid["WEEKLY_CASES"].notna(),
        "CASES_PER_100K",
    ] = (
        covid.loc[
            valid_population
            & covid["WEEKLY_CASES"].notna(),
            "WEEKLY_CASES",
        ]
        /
        covid.loc[
            valid_population
            & covid["WEEKLY_CASES"].notna(),
            "POPULATION_2019",
        ]
        * 100_000.0
    )

    covid.loc[
        valid_population
        & covid["WEEKLY_DEATHS"].notna(),
        "DEATHS_PER_100K",
    ] = (
        covid.loc[
            valid_population
            & covid["WEEKLY_DEATHS"].notna(),
            "WEEKLY_DEATHS",
        ]
        /
        covid.loc[
            valid_population
            & covid["WEEKLY_DEATHS"].notna(),
            "POPULATION_2019",
        ]
        * 100_000.0
    )

    # 人口只用于计算率，不在周表中重复173次
    covid = covid.drop(
        columns=["POPULATION_2019"]
    )

    # 只保留核心字段
    covid = covid[
        [
            "FIPS",
            "WEEK_END",
            "WEEKLY_CASES",
            "WEEKLY_DEATHS",
            "CASES_PER_100K",
            "DEATHS_PER_100K",
            "CUM_CASES",
            "CUM_DEATHS",
        ]
    ].copy()

    covid = covid.sort_values(
        ["FIPS", "WEEK_END"]
    ).reset_index(drop=True)

    covid.to_csv(
        COVID_OUTPUT,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.6f",
        na_rep="",
    )

    county_week_counts = (
        covid.groupby("FIPS").size()
    )

    print("\n县—周疾病表已生成")
    print("-" * 76)
    print(f"总记录数：{len(covid):,}")
    print(f"县数量：{covid['FIPS'].nunique():,}")
    print(
        "时间范围："
        f"{covid['WEEK_END'].min():%Y-%m-%d}"
        " 至 "
        f"{covid['WEEK_END'].max():%Y-%m-%d}"
    )
    print(
        "每县周数范围："
        f"{county_week_counts.min():,}"
        " 至 "
        f"{county_week_counts.max():,}"
    )
    print(
        "周病例率缺失："
        f"{int(covid['CASES_PER_100K'].isna().sum()):,}"
    )
    print(
        "周死亡率缺失："
        f"{int(covid['DEATHS_PER_100K'].isna().sum()):,}"
    )
    print(f"输出：{COVID_OUTPUT}")
    print("-" * 76)

    return covid


# ============================================================
# 5. 主程序
# ============================================================

def main() -> None:
    print("项目目录：", PROJECT_DIR)
    print("预处理数据目录：", PREPROCESSED_DIR)
    print("合并结果目录：", SCRIPT_DIR)
    print()

    for path in [
        BOUNDARY_FILE,
        POPULATION_FILE,
        SVI_FILE,
        COVID_FILE,
    ]:
        require_file(path)

    county = build_county_info()
    build_covid_weekly(county)

    print("\n" + "=" * 76)
    print("全部处理完成")
    print("=" * 76)
    print("生成文件：")
    print(f"1. {COUNTY_OUTPUT.name}")
    print(f"2. {COVID_OUTPUT.name}")
    print()
    print(
        "两个表使用同一个五位县级 FIPS。"
        "需要联合分析时，按 FIPS 连接即可。地图和邻接分析继续读取原县界 GeoPackage。"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        sys.exit(1)
