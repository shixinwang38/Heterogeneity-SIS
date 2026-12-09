# -*- coding: utf-8 -*-
"""
2019 年美国县级边界：单表预处理脚本

建议目录：
US-realdata/
├─ 原数据/
│  ├─ tl_2019_us_county.zip
│  └─ （也可存在解压后的 shp/dbf/shx/prj/cpg）
└─ 预处理数据/
   └─ Boundary.py   ← 本脚本放在这里

唯一输出：
预处理数据/COUNTY_BOUNDARY_2019_preprocessed.gpkg

说明：
- 输出的是一个单文件空间表（GeoPackage），不是多个 Shapefile 配套文件；
- 每一行对应一个县或县级等价地区；
- 仅保留美国 50 州和华盛顿特区，共应为 3142 行；
- 保留 geometry，后续可绘图、建立邻接矩阵和计算空间团簇；
- 当前不与 SVI、人口或 COVID 数据合并。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# 路径设置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR
RAW_DIR = _COUNTRY_DIR / "data/boundaries"

ZIP_FILE = RAW_DIR / "tl_2019_us_county.zip"
SHP_FILE = RAW_DIR / "tl_2019_us_county.shp"

OUTPUT_FILE = _COUNTRY_DIR / "data/boundaries/COUNTY_BOUNDARY_2019_preprocessed.gpkg"
OUTPUT_LAYER = "county_boundary_2019"


# ============================================================
# 州 FIPS 对照表：50 州 + 华盛顿特区
# ============================================================

STATE_INFO = {
    "01": ("AL", "Alabama"),
    "02": ("AK", "Alaska"),
    "04": ("AZ", "Arizona"),
    "05": ("AR", "Arkansas"),
    "06": ("CA", "California"),
    "08": ("CO", "Colorado"),
    "09": ("CT", "Connecticut"),
    "10": ("DE", "Delaware"),
    "11": ("DC", "District of Columbia"),
    "12": ("FL", "Florida"),
    "13": ("GA", "Georgia"),
    "15": ("HI", "Hawaii"),
    "16": ("ID", "Idaho"),
    "17": ("IL", "Illinois"),
    "18": ("IN", "Indiana"),
    "19": ("IA", "Iowa"),
    "20": ("KS", "Kansas"),
    "21": ("KY", "Kentucky"),
    "22": ("LA", "Louisiana"),
    "23": ("ME", "Maine"),
    "24": ("MD", "Maryland"),
    "25": ("MA", "Massachusetts"),
    "26": ("MI", "Michigan"),
    "27": ("MN", "Minnesota"),
    "28": ("MS", "Mississippi"),
    "29": ("MO", "Missouri"),
    "30": ("MT", "Montana"),
    "31": ("NE", "Nebraska"),
    "32": ("NV", "Nevada"),
    "33": ("NH", "New Hampshire"),
    "34": ("NJ", "New Jersey"),
    "35": ("NM", "New Mexico"),
    "36": ("NY", "New York"),
    "37": ("NC", "North Carolina"),
    "38": ("ND", "North Dakota"),
    "39": ("OH", "Ohio"),
    "40": ("OK", "Oklahoma"),
    "41": ("OR", "Oregon"),
    "42": ("PA", "Pennsylvania"),
    "44": ("RI", "Rhode Island"),
    "45": ("SC", "South Carolina"),
    "46": ("SD", "South Dakota"),
    "47": ("TN", "Tennessee"),
    "48": ("TX", "Texas"),
    "49": ("UT", "Utah"),
    "50": ("VT", "Vermont"),
    "51": ("VA", "Virginia"),
    "53": ("WA", "Washington"),
    "54": ("WV", "West Virginia"),
    "55": ("WI", "Wisconsin"),
    "56": ("WY", "Wyoming"),
}


# ============================================================
# 工具函数
# ============================================================

def locate_input() -> str:
    """
    优先直接读取 zip；如果 zip 不存在，则读取解压后的 shp。
    返回 GeoPandas 可读取的路径字符串。
    """
    if ZIP_FILE.exists():
        return f"zip://{ZIP_FILE.resolve()}"

    if SHP_FILE.exists():
        return str(SHP_FILE.resolve())

    # 自动查找相似文件
    zip_candidates = sorted(RAW_DIR.glob("*2019*us*county*.zip"))
    if zip_candidates:
        return f"zip://{zip_candidates[0].resolve()}"

    shp_candidates = sorted(RAW_DIR.glob("*2019*us*county*.shp"))
    if shp_candidates:
        return str(shp_candidates[0].resolve())

    raise FileNotFoundError(
        "没有找到县界文件。\n"
        f"预期压缩包：{ZIP_FILE}\n"
        f"或解压后的 Shapefile：{SHP_FILE}"
    )


def clean_code(series: pd.Series, width: int) -> pd.Series:
    """将州/县/FIPS 编码统一成固定宽度字符串。"""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(width)
    )


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    input_path = locate_input()

    print("=" * 72)
    print("读取 2019 年美国县级边界")
    print(f"输入：{input_path}")
    print("=" * 72)

    gdf = gpd.read_file(input_path)

    required_columns = {
        "STATEFP",
        "COUNTYFP",
        "GEOID",
        "NAME",
        "NAMELSAD",
        "ALAND",
        "AWATER",
        "INTPTLAT",
        "INTPTLON",
        "geometry",
    }

    missing_columns = sorted(required_columns - set(gdf.columns))
    if missing_columns:
        raise KeyError(
            f"县界文件缺少必要字段：{missing_columns}"
        )

    original_rows = len(gdf)

    # --------------------------------------------------------
    # 编码规范化
    # --------------------------------------------------------

    gdf["STATEFP"] = clean_code(gdf["STATEFP"], 2)
    gdf["COUNTYFP"] = clean_code(gdf["COUNTYFP"], 3)
    gdf["GEOID"] = clean_code(gdf["GEOID"], 5)

    # 仅保留美国 50 州和华盛顿特区
    gdf = gdf[
        gdf["STATEFP"].isin(STATE_INFO.keys())
    ].copy()

    # FIPS 一致性检查
    reconstructed_fips = (
        gdf["STATEFP"] + gdf["COUNTYFP"]
    )

    mismatch = reconstructed_fips != gdf["GEOID"]
    if mismatch.any():
        bad = gdf.loc[
            mismatch,
            ["STATEFP", "COUNTYFP", "GEOID", "NAME"],
        ]
        raise ValueError(
            "发现 GEOID 与 STATEFP+COUNTYFP 不一致：\n"
            + bad.to_string(index=False)
        )

    if gdf["GEOID"].duplicated().any():
        bad = gdf.loc[
            gdf["GEOID"].duplicated(keep=False),
            ["GEOID", "STATEFP", "COUNTYFP", "NAME"],
        ]
        raise ValueError(
            "发现重复县级 FIPS：\n"
            + bad.to_string(index=False)
        )

    # --------------------------------------------------------
    # 几何质量检查与修复
    # --------------------------------------------------------

    missing_geometry = gdf.geometry.isna() | gdf.geometry.is_empty
    if missing_geometry.any():
        bad = gdf.loc[
            missing_geometry,
            ["GEOID", "NAME"],
        ]
        raise ValueError(
            "发现空 geometry：\n"
            + bad.to_string(index=False)
        )

    invalid_before = int((~gdf.geometry.is_valid).sum())

    if invalid_before > 0:
        # GeoPandas/Shapely 新版本
        try:
            gdf["geometry"] = gdf.geometry.make_valid()
        except (AttributeError, NotImplementedError):
            # 兼容旧版本的备用方案
            gdf["geometry"] = gdf.geometry.buffer(0)

    invalid_after = int((~gdf.geometry.is_valid).sum())
    if invalid_after > 0:
        bad = gdf.loc[
            ~gdf.geometry.is_valid,
            ["GEOID", "NAME"],
        ]
        raise ValueError(
            "修复后仍有无效 geometry：\n"
            + bad.to_string(index=False)
        )

    # --------------------------------------------------------
    # 添加便于后续使用的字段
    # --------------------------------------------------------

    gdf["ST_ABBR"] = gdf["STATEFP"].map(
        lambda code: STATE_INFO[code][0]
    )
    gdf["STATE"] = gdf["STATEFP"].map(
        lambda code: STATE_INFO[code][1]
    )

    # 原始 ALAND/AWATER 单位为平方米
    gdf["LAND_AREA_KM2"] = (
        pd.to_numeric(gdf["ALAND"], errors="coerce")
        / 1_000_000.0
    )
    gdf["WATER_AREA_KM2"] = (
        pd.to_numeric(gdf["AWATER"], errors="coerce")
        / 1_000_000.0
    )

    gdf["INTPTLAT"] = pd.to_numeric(
        gdf["INTPTLAT"],
        errors="coerce",
    )
    gdf["INTPTLON"] = pd.to_numeric(
        gdf["INTPTLON"],
        errors="coerce",
    )

    # 字段改名与精简
    gdf = gdf.rename(
        columns={
            "GEOID": "FIPS",
            "STATEFP": "STATE_FIPS",
            "COUNTYFP": "COUNTY_FIPS",
            "NAME": "COUNTY_SHORT",
            "NAMELSAD": "COUNTY",
            "INTPTLAT": "INTERNAL_LAT",
            "INTPTLON": "INTERNAL_LON",
        }
    )

    keep_columns = [
        "FIPS",
        "STATE_FIPS",
        "COUNTY_FIPS",
        "ST_ABBR",
        "STATE",
        "COUNTY",
        "COUNTY_SHORT",
        "LAND_AREA_KM2",
        "WATER_AREA_KM2",
        "INTERNAL_LAT",
        "INTERNAL_LON",
        "geometry",
    ]

    gdf = gdf[keep_columns].copy()
    gdf = gdf.sort_values(
        ["STATE_FIPS", "COUNTY_FIPS"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 最终检查
    # --------------------------------------------------------

    if len(gdf) != 3142:
        raise ValueError(
            "50 州+华盛顿特区的县级记录数应为 3142，"
            f"实际得到 {len(gdf)}。"
        )

    if gdf["FIPS"].nunique() != len(gdf):
        raise ValueError("最终输出的 FIPS 不是唯一的。")

    if gdf.crs is None:
        raise ValueError("原始县界文件没有 CRS 信息。")

    # 如果输出已存在，先删除，避免图层冲突
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    gdf.to_file(
        OUTPUT_FILE,
        layer=OUTPUT_LAYER,
        driver="GPKG",
        index=False,
    )

    print("\n县界数据预处理完成")
    print("-" * 72)
    print(f"原始空间记录：{original_rows}")
    print(f"删除海外领地后：{len(gdf)}")
    print(f"唯一 FIPS：{gdf['FIPS'].nunique()}")
    print(f"州/地区数量：{gdf['ST_ABBR'].nunique()}")
    print(f"原始无效 geometry：{invalid_before}")
    print(f"处理后无效 geometry：{invalid_after}")
    print(f"坐标系：{gdf.crs}")
    print(f"唯一输出：{OUTPUT_FILE}")
    print(f"图层名称：{OUTPUT_LAYER}")
    print("-" * 72)
    print("当前未与 SVI、人口或 COVID 数据合并。")
    print("后续合并主键为 FIPS。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        sys.exit(1)
