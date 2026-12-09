# -*- coding: utf-8 -*-
"""
美国州级图 + Virginia/Kentucky 县级图：地图与颜色条分离、Adobe 安全版

功能：
1. 美国州级地图：
   - 颜色表示各州内部县级总体 SVI（SVI_TOTAL）的标准差；
   - 本土 48 州为主图；
   - Alaska 与 Hawaii 作为两个尺寸完全一致的 inset 框；
   - 地图主体与颜色条分别输出；
   - 颜色条范围根据真实数据确定，主刻度按 0.1 自动生成；
   - 地图填色层在 PDF/SVG 中栅格化，边界和文字仍保持矢量，
     用于避免 Adobe Illustrator 打开 PDF 时出现白色缺块。

2. Virginia 县级地图：
   - 颜色表示县级总体 SVI 在 Virginia 内部的 0–1 排名；
   - 地图主体与颜色条分别输出；
   - 使用与美国州级图相同的 YlOrRd 配色。

3. Kentucky 县级地图：
   - 颜色表示县级总体 SVI 在 Kentucky 内部的 0–1 排名；
   - 地图主体与颜色条分别输出；
   - 使用与 Virginia 完全相同的 0–1 色阶和 YlOrRd 配色。

建议放置位置：
C:/pycharm/US-realdata/日数据/热力地图/

目录结构：
日数据/
├─ 日原数据/
│  ├─ COUNTY_BOUNDARY_2019_preprocessed.gpkg
│  └─ COUNTY_INFO.csv
└─ 热力地图/
   └─ 本脚本.py

输出目录：
热力地图/输出_地图与色标分离_Adobe安全版/

主要输出：
├─ 01_美国州级_SVI异质性_仅地图.png/.pdf/.svg
├─ 01_美国州级_SVI异质性_仅色标.png/.pdf/.svg
├─ 01_美国州级_SVI异质性.csv
├─ 02_Virginia县级_SVI排名_仅地图.png/.pdf/.svg
├─ 02_Virginia县级_SVI排名_仅色标.png/.pdf/.svg
├─ 02_Virginia县级_SVI排名.csv
├─ 03_Kentucky县级_SVI排名_仅地图.png/.pdf/.svg
├─ 03_Kentucky县级_SVI排名_仅色标.png/.pdf/.svg
└─ 03_Kentucky县级_SVI排名.csv
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import shapely

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from shapely.ops import unary_union


# ============================================================
# 1. 参数
# ============================================================

SVI_FIELD = "SVI_TOTAL"
VA_STATE = "VA"
KY_STATE = "KY"

# 州级标准差：1=样本标准差；0=总体标准差
STD_DDOF = 1

# 一个州至少需要多少个有效县，才计算标准差
MIN_VALID_COUNTIES = 2

# 两张地图继续使用同一套颜色
MAP_CMAP = "YlOrRd"

SHOW_STATE_ABBR = False
SHOW_STATE_VALUES = False
SHOW_COUNTY_LABELS = False

DPI = 600

# 美国颜色条：按 0.1 自动生成主刻度，不固定刻度数量
US_CBAR_TICK_STEP = 0.1

# 美国颜色条上限向上保留到小数点后两位
US_CBAR_BOUND_DECIMALS = 2

# Virginia 颜色条刻度
VA_CBAR_TICKS = (0.0, 0.5, 1.0)

# Adobe 安全设置：
# True  = 填色层栅格化，边界和文字保持矢量，最不容易出现 PDF 缺块；
# False = 所有内容保持矢量，但 Adobe 解析复杂路径时可能再次出现缺块。
RASTERIZE_FILL_LAYER = True

# 是否同时输出 SVG；Adobe Illustrator 通常也可以直接打开 SVG
OUTPUT_SVG = True

# Alaska 和 Hawaii inset 框：宽和高完全一致
INSET_WIDTH = 0.18
INSET_HEIGHT = 0.18


# ============================================================
# 2. 路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
DAY_DATA_DIR = _COUNTRY_DIR
RAW_DATA_DIR = _COUNTRY_DIR / "data/boundaries"
OUTPUT_DIR = SCRIPT_DIR / "输出_地图与色标分离_Adobe安全版"

BOUNDARY_FILE = RAW_DATA_DIR / "COUNTY_BOUNDARY_2019_preprocessed.gpkg"

COUNTY_INFO_CANDIDATES = [_COUNTRY_DIR / "data/plot_inputs/COUNTY_INFO.csv"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

US_MAP_PNG = OUTPUT_DIR / "01_美国州级_SVI异质性_仅地图.png"
US_MAP_PDF = OUTPUT_DIR / "01_美国州级_SVI异质性_仅地图.pdf"
US_MAP_SVG = OUTPUT_DIR / "01_美国州级_SVI异质性_仅地图.svg"

US_BAR_PNG = OUTPUT_DIR / "01_美国州级_SVI异质性_仅色标.png"
US_BAR_PDF = OUTPUT_DIR / "01_美国州级_SVI异质性_仅色标.pdf"
US_BAR_SVG = OUTPUT_DIR / "01_美国州级_SVI异质性_仅色标.svg"
US_CSV = OUTPUT_DIR / "01_美国州级_SVI异质性.csv"

VA_MAP_PNG = OUTPUT_DIR / "02_Virginia县级_SVI排名_仅地图.png"
VA_MAP_PDF = OUTPUT_DIR / "02_Virginia县级_SVI排名_仅地图.pdf"
VA_MAP_SVG = OUTPUT_DIR / "02_Virginia县级_SVI排名_仅地图.svg"

VA_BAR_PNG = OUTPUT_DIR / "02_Virginia县级_SVI排名_仅色标.png"
VA_BAR_PDF = OUTPUT_DIR / "02_Virginia县级_SVI排名_仅色标.pdf"
VA_BAR_SVG = OUTPUT_DIR / "02_Virginia县级_SVI排名_仅色标.svg"
VA_CSV = OUTPUT_DIR / "02_Virginia县级_SVI排名.csv"

KY_MAP_PNG = OUTPUT_DIR / "03_Kentucky县级_SVI排名_仅地图.png"
KY_MAP_PDF = OUTPUT_DIR / "03_Kentucky县级_SVI排名_仅地图.pdf"
KY_MAP_SVG = OUTPUT_DIR / "03_Kentucky县级_SVI排名_仅地图.svg"

KY_BAR_PNG = OUTPUT_DIR / "03_Kentucky县级_SVI排名_仅色标.png"
KY_BAR_PDF = OUTPUT_DIR / "03_Kentucky县级_SVI排名_仅色标.pdf"
KY_BAR_SVG = OUTPUT_DIR / "03_Kentucky县级_SVI排名_仅色标.svg"
KY_CSV = OUTPUT_DIR / "03_Kentucky县级_SVI排名.csv"


# ============================================================
# 3. 州代码
# ============================================================

STATE_FIPS_TO_ABBR = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA",
    "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
    "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN",
    "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
    "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS",
    "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
    "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT",
    "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
    "56": "WY",
}

US_50_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}

CONUS_48 = US_50_STATES - {"AK", "HI"}

SMALL_NORTHEAST = {
    "CT", "DE", "DC", "MA", "MD", "NH", "NJ", "RI", "VT"
}


# ============================================================
# 4. 基础工具
# ============================================================

def configure_font() -> str:
    font_files = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\calibri.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]

    selected = None
    for font_file in font_files:
        if not font_file.exists():
            continue
        try:
            fm.fontManager.addfont(str(font_file))
            selected = fm.FontProperties(fname=str(font_file)).get_name()
            break
        except Exception:
            continue

    if selected is None:
        preferred = [
            "Arial", "Calibri", "Microsoft YaHei", "SimHei",
            "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans",
        ]
        installed = {item.name for item in fm.fontManager.ttflist}
        selected = next(
            (name for name in preferred if name in installed),
            "DejaVu Sans",
        )

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [selected, "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9

    # 关闭路径简化，减少复杂行政区边界在矢量输出中的异常
    plt.rcParams["path.simplify"] = False

    print(f"绘图字体：{selected}")
    return selected


def locate_county_info_file() -> Path:
    for path in COUNTY_INFO_CANDIDATES:
        if path.exists():
            return path

    attempted = "\n".join(str(path) for path in COUNTY_INFO_CANDIDATES)
    raise FileNotFoundError("没有找到县级信息文件，已尝试：\n" + attempted)


def normalize_columns(df):
    if isinstance(df, gpd.GeoDataFrame):
        result = df.copy()
        geom_name = result.geometry.name
        rename_map = {
            column: str(column).strip().upper()
            for column in result.columns
            if column != geom_name
        }
        result = result.rename(columns=rename_map)
        if result.geometry.name != "geometry":
            result = result.rename_geometry("geometry")
        return result

    result = df.copy()
    result.columns = [str(column).strip().upper() for column in result.columns]
    return result


def find_column(columns, candidates, required=True):
    available = [str(column).upper() for column in columns]
    for candidate in candidates:
        candidate_upper = candidate.upper()
        if candidate_upper in available:
            return candidate_upper

    if required:
        raise KeyError(
            "未找到所需字段。\n"
            f"尝试字段：{candidates}\n"
            f"当前字段：{list(columns)}"
        )
    return None


def clean_fips(series: pd.Series, width: int = 5) -> pd.Series:
    result = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.replace(r"\D", "", regex=True)
    )
    result = result.where(result.str.len().gt(0), pd.NA)
    result = result.str.zfill(width)
    valid = result.str.fullmatch(rf"\d{{{width}}}", na=False)
    return result.where(valid, pd.NA)


def infer_state_abbr(
    df: pd.DataFrame,
    fips_col: Optional[str] = None,
) -> pd.Series:
    if "ST_ABBR" in df.columns:
        result = df["ST_ABBR"].astype("string").str.strip().str.upper()
        return result.where(result.isin(US_50_STATES))

    state_fips_col = find_column(
        df.columns,
        ["STATE_FIPS", "STATEFP", "STATEFP10", "STATEFP20"],
        required=False,
    )

    if state_fips_col is not None:
        state_fips = clean_fips(df[state_fips_col], width=2)
        return state_fips.map(STATE_FIPS_TO_ABBR)

    if fips_col is not None:
        return df[fips_col].str[:2].map(STATE_FIPS_TO_ABBR)

    raise KeyError("无法识别州缩写。")


def state_rank_0_1(series: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=series.index, dtype=float)
    valid = series.dropna()

    if len(valid) == 1:
        result.loc[valid.index] = 0.5
    elif len(valid) >= 2:
        result.loc[valid.index] = (
            valid.rank(method="average") - 1
        ) / (len(valid) - 1)

    return result


def make_valid_geometry(geometry):
    """修复无效几何，优先使用 shapely.make_valid。"""
    if geometry is None or geometry.is_empty:
        return None

    try:
        if hasattr(shapely, "make_valid"):
            geometry = shapely.make_valid(geometry)
        elif not geometry.is_valid:
            geometry = geometry.buffer(0)
    except Exception:
        try:
            geometry = geometry.buffer(0)
        except Exception:
            return None

    if geometry is None or geometry.is_empty:
        return None
    return geometry


def polygon_parts(geometry) -> list:
    """递归提取 Polygon，避免 GeometryCollection 进入 PDF 复合路径。"""
    geometry = make_valid_geometry(geometry)
    if geometry is None:
        return []

    geom_type = geometry.geom_type
    if geom_type == "Polygon":
        return [geometry]
    if geom_type in {"MultiPolygon", "GeometryCollection"}:
        parts = []
        for part in geometry.geoms:
            parts.extend(polygon_parts(part))
        return parts
    return []


def explode_polygon_parts(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """把所有复合面拆成独立 Polygon，同时保留原属性。"""
    records = []
    for _, row in gdf.iterrows():
        for part in polygon_parts(row.geometry):
            record = row.drop(labels=[gdf.geometry.name]).to_dict()
            record["geometry"] = part
            records.append(record)

    if not records:
        return gpd.GeoDataFrame(
            columns=list(gdf.columns),
            geometry="geometry",
            crs=gdf.crs,
        )

    return gpd.GeoDataFrame(records, geometry="geometry", crs=gdf.crs)


def repair_geodataframe(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    output = gdf.copy()
    output["geometry"] = output.geometry.map(make_valid_geometry)
    output = output.loc[
        output.geometry.notna() & ~output.geometry.is_empty
    ].copy()
    return output


def safe_union_geometry(geometries: Iterable):
    valid = []
    for geometry in geometries:
        geometry = make_valid_geometry(geometry)
        if geometry is not None and not geometry.is_empty:
            valid.append(geometry)

    if not valid:
        return None

    try:
        if hasattr(shapely, "union_all"):
            merged = shapely.union_all(valid)
        else:
            merged = unary_union(valid)
    except Exception:
        merged = unary_union(valid)

    return make_valid_geometry(merged)


def safe_dissolve_by(gdf: gpd.GeoDataFrame, by: str) -> gpd.GeoDataFrame:
    records = []
    for key, group in gdf.groupby(by, sort=True):
        merged_geometry = safe_union_geometry(group.geometry.tolist())
        if merged_geometry is None:
            continue
        records.append({by: key, "geometry": merged_geometry})

    output = gpd.GeoDataFrame(records, geometry="geometry", crs=gdf.crs)
    return repair_geodataframe(output)


def safe_attach_columns(
    gdf: gpd.GeoDataFrame,
    table: pd.DataFrame,
    key: str,
    columns,
) -> gpd.GeoDataFrame:
    output = gdf.copy()
    lookup = table.drop_duplicates(key).set_index(key)
    for column in columns:
        output[column] = output[key].map(lookup[column])
    return output


def set_padded_extent(ax, gdf: gpd.GeoDataFrame, padding_ratio: float = 0.06):
    """让 inset 内地图尽量充满框，同时保留少量边距。"""
    if gdf.empty:
        return

    minx, miny, maxx, maxy = gdf.total_bounds
    width = maxx - minx
    height = maxy - miny

    if width <= 0 or height <= 0:
        return

    padx = width * padding_ratio
    pady = height * padding_ratio
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)


def save_figure(
    fig,
    png_path: Path,
    pdf_path: Path,
    svg_path: Optional[Path] = None,
    pad_inches: float = 0.04,
) -> None:
    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor="white",
    )
    fig.savefig(
        pdf_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor="white",
    )

    if OUTPUT_SVG and svg_path is not None:
        fig.savefig(
            svg_path,
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
        )


# ============================================================
# 5. 读取 COUNTY_INFO
# ============================================================

def load_county_info() -> tuple[pd.DataFrame, Path]:
    county_info_file = locate_county_info_file()
    print(f"读取县级信息：{county_info_file}")

    info = pd.read_csv(
        county_info_file,
        dtype=str,
        low_memory=False,
        encoding="utf-8-sig",
    )
    info = normalize_columns(info)

    fips_col = find_column(
        info.columns,
        ["FIPS", "GEOID", "COUNTY_FIPS", "GEOID10", "GEOID20"],
    )

    if SVI_FIELD not in info.columns:
        raise KeyError(
            f"COUNTY_INFO 中没有 {SVI_FIELD}。\n"
            f"当前字段：{list(info.columns)}"
        )

    county_name_col = find_column(
        info.columns,
        ["COUNTY", "COUNTY_NAME", "NAME"],
        required=False,
    )

    info["FIPS_STD"] = clean_fips(info[fips_col], width=5)
    info["ST_ABBR_STD"] = infer_state_abbr(info, fips_col="FIPS_STD")
    info["SVI_TOTAL_VALUE"] = pd.to_numeric(info[SVI_FIELD], errors="coerce")
    info.loc[
        info["SVI_TOTAL_VALUE"] <= -900,
        "SVI_TOTAL_VALUE",
    ] = np.nan

    if county_name_col is None:
        info["COUNTY_NAME_STD"] = info["FIPS_STD"]
    else:
        info["COUNTY_NAME_STD"] = (
            info[county_name_col].astype("string").str.strip()
        )

    info = info.loc[
        info["FIPS_STD"].notna()
        & info["ST_ABBR_STD"].isin(US_50_STATES)
        & info["SVI_TOTAL_VALUE"].notna()
    ].copy()

    info = info.drop_duplicates(subset="FIPS_STD", keep="first")

    info["SVI_TOTAL_RANK_STATE"] = (
        info.groupby("ST_ABBR_STD")["SVI_TOTAL_VALUE"]
        .transform(state_rank_0_1)
    )

    print(f"有效县数量：{len(info)}")
    print(f"有效州数量：{info['ST_ABBR_STD'].nunique()}")
    return info, county_info_file


# ============================================================
# 6. 州级统计
# ============================================================

def calculate_state_statistics(info: pd.DataFrame) -> pd.DataFrame:
    state_stats = (
        info.groupby("ST_ABBR_STD", as_index=False)
        .agg(
            VALID_COUNTIES=("SVI_TOTAL_VALUE", "count"),
            SVI_TOTAL_MEAN=("SVI_TOTAL_VALUE", "mean"),
            SVI_TOTAL_MIN=("SVI_TOTAL_VALUE", "min"),
            SVI_TOTAL_MAX=("SVI_TOTAL_VALUE", "max"),
        )
    )

    state_std = (
        info.groupby("ST_ABBR_STD")["SVI_TOTAL_VALUE"]
        .std(ddof=STD_DDOF)
        .rename("SVI_TOTAL_STD")
        .reset_index()
    )

    state_stats = state_stats.merge(
        state_std,
        on="ST_ABBR_STD",
        how="left",
    )

    state_stats.loc[
        state_stats["VALID_COUNTIES"] < MIN_VALID_COUNTIES,
        "SVI_TOTAL_STD",
    ] = np.nan

    state_stats = (
        state_stats.rename(columns={"ST_ABBR_STD": "ST_ABBR"})
        .sort_values("ST_ABBR")
        .reset_index(drop=True)
    )

    state_stats.to_csv(
        US_CSV,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )
    return state_stats


# ============================================================
# 7. 读取县界并修复几何
# ============================================================

def load_county_boundaries() -> gpd.GeoDataFrame:
    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(f"找不到县界文件：\n{BOUNDARY_FILE}")

    print(f"读取县界：{BOUNDARY_FILE}")
    county_gdf = gpd.read_file(BOUNDARY_FILE)

    if not isinstance(county_gdf, gpd.GeoDataFrame):
        raise TypeError("县界文件读取结果不是 GeoDataFrame。")

    county_gdf = normalize_columns(county_gdf)

    fips_col = find_column(
        county_gdf.columns,
        ["FIPS", "GEOID", "COUNTY_FIPS", "GEOID10", "GEOID20"],
        required=False,
    )
    if fips_col is None:
        raise KeyError("县界文件中没有可识别的县级 FIPS 字段。")

    county_gdf["FIPS_STD"] = clean_fips(county_gdf[fips_col], width=5)
    county_gdf["ST_ABBR"] = infer_state_abbr(
        county_gdf,
        fips_col="FIPS_STD",
    )

    county_gdf = county_gdf.loc[
        county_gdf["FIPS_STD"].notna()
        & county_gdf["ST_ABBR"].isin(US_50_STATES)
        & county_gdf.geometry.notna()
    ].copy()

    invalid_before = int((~county_gdf.geometry.is_valid).sum())
    if invalid_before:
        print(f"投影前修复无效几何：{invalid_before} 个")

    county_gdf = repair_geodataframe(county_gdf)
    county_gdf = county_gdf.to_crs(epsg=5070)
    county_gdf = repair_geodataframe(county_gdf)

    invalid_after = int((~county_gdf.geometry.is_valid).sum())
    print(f"投影后仍无效几何：{invalid_after} 个")
    return county_gdf


# ============================================================
# 8. 生成州界
# ============================================================

def build_state_gdf(
    county_gdf: gpd.GeoDataFrame,
    state_stats: pd.DataFrame,
) -> gpd.GeoDataFrame:
    state_gdf = safe_dissolve_by(
        county_gdf[["ST_ABBR", "geometry"]].copy(),
        by="ST_ABBR",
    )

    state_gdf = safe_attach_columns(
        state_gdf,
        state_stats,
        key="ST_ABBR",
        columns=[
            "VALID_COUNTIES",
            "SVI_TOTAL_MEAN",
            "SVI_TOTAL_MIN",
            "SVI_TOTAL_MAX",
            "SVI_TOTAL_STD",
        ],
    )

    return repair_geodataframe(state_gdf)


# ============================================================
# 9. 通用地图绘制
# ============================================================

def draw_raster_safe_fill(
    ax,
    gdf: gpd.GeoDataFrame,
    value_column: str,
    norm,
    cmap,
    missing_color: str,
) -> None:
    """
    先拆分复合面，再绘制填色。
    填色层可栅格化，避免 Illustrator 把复合路径误判为空洞。
    """
    parts = explode_polygon_parts(gdf)

    missing = parts.loc[parts[value_column].isna()].copy()
    valid = parts.loc[parts[value_column].notna()].copy()

    if not missing.empty:
        missing.plot(
            ax=ax,
            color=missing_color,
            edgecolor="none",
            rasterized=RASTERIZE_FILL_LAYER,
            zorder=1,
        )

    if not valid.empty:
        valid.plot(
            ax=ax,
            column=value_column,
            cmap=cmap,
            norm=norm,
            edgecolor="none",
            rasterized=RASTERIZE_FILL_LAYER,
            zorder=2,
        )


def draw_state_boundaries(ax, gdf: gpd.GeoDataFrame, linewidth: float) -> None:
    """州界单独作为矢量线叠加。"""
    parts = explode_polygon_parts(gdf)
    if not parts.empty:
        parts.boundary.plot(
            ax=ax,
            color="#4D4D4D",
            linewidth=linewidth,
            zorder=3,
        )


def draw_main_us_map(ax, gdf, norm, cmap) -> None:
    draw_raster_safe_fill(
        ax=ax,
        gdf=gdf,
        value_column="SVI_TOTAL_STD",
        norm=norm,
        cmap=cmap,
        missing_color="#F2F2F2",
    )
    draw_state_boundaries(ax, gdf, linewidth=0.60)

    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    if SHOW_STATE_ABBR:
        points = gdf.geometry.representative_point()
        for (_, row), point in zip(gdf.iterrows(), points):
            label = str(row["ST_ABBR"])
            if SHOW_STATE_VALUES and pd.notna(row["SVI_TOTAL_STD"]):
                label = f"{row['ST_ABBR']}\n{row['SVI_TOTAL_STD']:.3f}"

            fontsize = 6.5
            if row["ST_ABBR"] in SMALL_NORTHEAST:
                fontsize = 5.2

            ax.text(
                point.x,
                point.y,
                label,
                ha="center",
                va="center",
                fontsize=fontsize,
                color="black",
                zorder=4,
            )


def draw_inset_map(ax, gdf, title: str, norm, cmap) -> None:
    draw_raster_safe_fill(
        ax=ax,
        gdf=gdf,
        value_column="SVI_TOTAL_STD",
        norm=norm,
        cmap=cmap,
        missing_color="#F2F2F2",
    )
    draw_state_boundaries(ax, gdf, linewidth=0.55)

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    set_padded_extent(ax, gdf, padding_ratio=0.06)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#7A7A7A")

    ax.set_title(title, fontsize=9.5, pad=4)

    if SHOW_STATE_ABBR and not gdf.empty:
        point = gdf.geometry.representative_point().iloc[0]
        ax.text(
            point.x,
            point.y,
            title,
            ha="center",
            va="center",
            fontsize=6.5,
            color="black",
            zorder=4,
        )


# ============================================================
# 10. 美国图颜色范围
# ============================================================

def calculate_us_color_scale(state_gdf: gpd.GeoDataFrame):
    values = state_gdf["SVI_TOTAL_STD"].dropna()
    if values.empty:
        raise RuntimeError("没有可用于美国州级地图的 SVI_TOTAL 标准差。")

    data_vmin = float(values.min())
    data_vmax = float(values.max())

    # 下限向下取到最近的 0.1，例如 0.112 -> 0.1
    vmin = (
        np.floor(data_vmin / US_CBAR_TICK_STEP)
        * US_CBAR_TICK_STEP
    )

    # 上限仅向上保留到小数点后两位，例如 0.314 -> 0.32
    scale_factor = 10 ** US_CBAR_BOUND_DECIMALS
    vmax = np.ceil(data_vmax * scale_factor) / scale_factor

    if np.isclose(vmin, vmax):
        vmax = vmin + US_CBAR_TICK_STEP

    first_tick = (
        np.ceil(vmin / US_CBAR_TICK_STEP - 1e-10)
        * US_CBAR_TICK_STEP
    )
    last_tick = (
        np.floor(vmax / US_CBAR_TICK_STEP + 1e-10)
        * US_CBAR_TICK_STEP
    )

    ticks = np.arange(
        first_tick,
        last_tick + US_CBAR_TICK_STEP * 0.5,
        US_CBAR_TICK_STEP,
    )
    ticks = np.round(ticks, 10)

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(MAP_CMAP)

    print(
        "美国颜色范围："
        f"真实数据 {data_vmin:.4f}–{data_vmax:.4f}；"
        f"绘图范围 {vmin:.2f}–{vmax:.2f}；"
        f"主刻度 {ticks.tolist()}"
    )
    return norm, cmap, ticks


# ============================================================
# 11. 美国州级：仅地图
# ============================================================

def plot_us_map_only(state_gdf, norm, cmap) -> None:
    conus = state_gdf[state_gdf["ST_ABBR"].isin(CONUS_48)].copy()
    alaska = state_gdf[state_gdf["ST_ABBR"] == "AK"].copy()
    hawaii = state_gdf[state_gdf["ST_ABBR"] == "HI"].copy()

    fig = plt.figure(figsize=(13.6, 8.4), facecolor="white")

    # 主图
    ax_main = fig.add_axes([0.045, 0.18, 0.91, 0.72])
    draw_main_us_map(ax_main, conus, norm, cmap)

    # 两个 inset 使用完全相同的宽、高
    ax_ak = fig.add_axes([
        0.065,
        0.055,
        INSET_WIDTH,
        INSET_HEIGHT,
    ])
    draw_inset_map(ax_ak, alaska, "AK", norm, cmap)

    ax_hi = fig.add_axes([
        0.275,
        0.055,
        INSET_WIDTH,
        INSET_HEIGHT,
    ])
    draw_inset_map(ax_hi, hawaii, "HI", norm, cmap)

    fig.suptitle(
        "Within-state SVI heterogeneity",
        fontsize=15,
        y=0.965,
        fontweight="bold",
    )

    save_figure(
        fig,
        US_MAP_PNG,
        US_MAP_PDF,
        US_MAP_SVG,
        pad_inches=0.05,
    )
    plt.close(fig)
    print(f"已输出美国仅地图：{US_MAP_PNG}")


# ============================================================
# 12. 美国州级：仅颜色条
# ============================================================

def plot_us_colorbar_only(norm, cmap, ticks) -> None:
    fig = plt.figure(figsize=(8.0, 1.25), facecolor="white")
    cax = fig.add_axes([0.08, 0.48, 0.84, 0.24])

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("SD of county SVI", fontsize=11, labelpad=5)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{tick:.1f}" for tick in ticks])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(
        axis="x",
        which="major",
        labelsize=9,
        length=3,
        width=0.8,
        direction="out",
        pad=3,
        bottom=True,
        top=False,
        labelbottom=True,
        labeltop=False,
    )
    cbar.outline.set_linewidth(0.8)

    save_figure(
        fig,
        US_BAR_PNG,
        US_BAR_PDF,
        US_BAR_SVG,
        pad_inches=0.03,
    )
    plt.close(fig)
    print(f"已输出美国仅色标：{US_BAR_PNG}")


# ============================================================
# 13. 准备指定州的县级数据
# ============================================================

def prepare_state_county_gdf(
    county_gdf: gpd.GeoDataFrame,
    info: pd.DataFrame,
    state_abbr: str,
    output_csv: Path,
) -> gpd.GeoDataFrame:
    """
    为指定州准备县级 SVI_TOTAL 0—1 州内排名地图数据。

    排名已经在 load_county_info() 中按州分别计算：
    0 = 州内最低 SVI_TOTAL；
    1 = 州内最高 SVI_TOTAL。
    """
    target_info = info.loc[
        info["ST_ABBR_STD"] == state_abbr
    ].copy()

    if target_info.empty:
        raise RuntimeError(
            f"没有找到 {state_abbr} 的有效县级 SVI_TOTAL。"
        )

    target_gdf = county_gdf.loc[
        county_gdf["ST_ABBR"] == state_abbr
    ].copy()

    if target_gdf.empty:
        raise RuntimeError(
            f"县界文件中没有找到 {state_abbr} 的县级几何。"
        )

    target_gdf = safe_attach_columns(
        target_gdf,
        target_info[
            [
                "FIPS_STD",
                "COUNTY_NAME_STD",
                "SVI_TOTAL_VALUE",
                "SVI_TOTAL_RANK_STATE",
            ]
        ],
        key="FIPS_STD",
        columns=[
            "COUNTY_NAME_STD",
            "SVI_TOTAL_VALUE",
            "SVI_TOTAL_RANK_STATE",
        ],
    )

    target_gdf = repair_geodataframe(target_gdf)

    output_table = target_gdf[
        [
            "FIPS_STD",
            "COUNTY_NAME_STD",
            "SVI_TOTAL_VALUE",
            "SVI_TOTAL_RANK_STATE",
        ]
    ].copy()

    output_table.columns = [
        "FIPS",
        "COUNTY",
        "SVI_TOTAL",
        "SVI_TOTAL_RANK_STATE_0_1",
    ]

    output_table.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    print(
        f"{state_abbr} 地图县数：{len(target_gdf)}；"
        f"有有效排名的县数："
        f"{int(target_gdf['SVI_TOTAL_RANK_STATE'].notna().sum())}"
    )
    return target_gdf


# ============================================================
# 14. 指定州：仅地图
# ============================================================

def plot_state_county_map_only(
    target_gdf: gpd.GeoDataFrame,
    state_name: str,
    norm,
    cmap,
    map_png: Path,
    map_pdf: Path,
    map_svg: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 8.4), facecolor="white")

    draw_raster_safe_fill(
        ax=ax,
        gdf=target_gdf,
        value_column="SVI_TOTAL_RANK_STATE",
        norm=norm,
        cmap=cmap,
        missing_color="#F1F1F1",
    )

    county_parts = explode_polygon_parts(target_gdf)
    if not county_parts.empty:
        county_parts.boundary.plot(
            ax=ax,
            color="#5A5A5A",
            linewidth=0.38,
            zorder=3,
        )

    state_outline = safe_union_geometry(target_gdf.geometry.tolist())
    if state_outline is not None:
        outline_parts = polygon_parts(state_outline)
        if outline_parts:
            gpd.GeoSeries(
                outline_parts,
                crs=target_gdf.crs,
            ).boundary.plot(
                ax=ax,
                color="black",
                linewidth=0.90,
                zorder=4,
            )

    if SHOW_COUNTY_LABELS:
        label_points = target_gdf.geometry.representative_point()
        for (_, row), point in zip(target_gdf.iterrows(), label_points):
            if pd.notna(row["SVI_TOTAL_RANK_STATE"]):
                ax.text(
                    point.x,
                    point.y,
                    str(row["COUNTY_NAME_STD"]),
                    ha="center",
                    va="center",
                    fontsize=4.5,
                    zorder=5,
                )

    ax.set_title(
        f"County SVI rank in {state_name}",
        fontsize=14,
        pad=10,
        fontweight="bold",
    )
    ax.set_axis_off()
    ax.set_aspect("equal")
    set_padded_extent(ax, target_gdf, padding_ratio=0.025)
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        bottom=0.02,
        top=0.93,
    )

    save_figure(
        fig,
        map_png,
        map_pdf,
        map_svg,
        pad_inches=0.05,
    )
    plt.close(fig)
    print(f"已输出 {state_name} 仅地图：{map_png}")


# ============================================================
# 15. 指定州：仅颜色条
# ============================================================

def plot_state_county_colorbar_only(
    state_name: str,
    norm,
    cmap,
    bar_png: Path,
    bar_pdf: Path,
    bar_svg: Path,
) -> None:
    fig = plt.figure(figsize=(8.0, 1.25), facecolor="white")
    cax = fig.add_axes([0.08, 0.48, 0.84, 0.24])

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(
        f"Within-{state_name} SVI rank (0–1)",
        fontsize=11,
        labelpad=5,
    )
    cbar.set_ticks(VA_CBAR_TICKS)
    cbar.set_ticklabels(
        [f"{tick:.1f}" for tick in VA_CBAR_TICKS]
    )
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(
        axis="x",
        which="major",
        labelsize=9,
        length=3,
        width=0.8,
        direction="out",
        pad=3,
        bottom=True,
        top=False,
        labelbottom=True,
        labeltop=False,
    )
    cbar.outline.set_linewidth(0.8)

    save_figure(
        fig,
        bar_png,
        bar_pdf,
        bar_svg,
        pad_inches=0.03,
    )
    plt.close(fig)
    print(f"已输出 {state_name} 仅色标：{bar_png}")


def plot_va_outputs(
    county_gdf: gpd.GeoDataFrame,
    info: pd.DataFrame,
    norm,
    cmap,
) -> None:
    va_gdf = prepare_state_county_gdf(
        county_gdf=county_gdf,
        info=info,
        state_abbr=VA_STATE,
        output_csv=VA_CSV,
    )
    plot_state_county_map_only(
        target_gdf=va_gdf,
        state_name="Virginia",
        norm=norm,
        cmap=cmap,
        map_png=VA_MAP_PNG,
        map_pdf=VA_MAP_PDF,
        map_svg=VA_MAP_SVG,
    )
    plot_state_county_colorbar_only(
        state_name="Virginia",
        norm=norm,
        cmap=cmap,
        bar_png=VA_BAR_PNG,
        bar_pdf=VA_BAR_PDF,
        bar_svg=VA_BAR_SVG,
    )


def plot_ky_outputs(
    county_gdf: gpd.GeoDataFrame,
    info: pd.DataFrame,
    norm,
    cmap,
) -> None:
    ky_gdf = prepare_state_county_gdf(
        county_gdf=county_gdf,
        info=info,
        state_abbr=KY_STATE,
        output_csv=KY_CSV,
    )
    plot_state_county_map_only(
        target_gdf=ky_gdf,
        state_name="Kentucky",
        norm=norm,
        cmap=cmap,
        map_png=KY_MAP_PNG,
        map_pdf=KY_MAP_PDF,
        map_svg=KY_MAP_SVG,
    )
    plot_state_county_colorbar_only(
        state_name="Kentucky",
        norm=norm,
        cmap=cmap,
        bar_png=KY_BAR_PNG,
        bar_pdf=KY_BAR_PDF,
        bar_svg=KY_BAR_SVG,
    )


# ============================================================
# 16. 主程序
# ============================================================

def main() -> None:
    configure_font()

    print("=" * 88)
    print("地图与色标分离版：美国州级图 + Virginia/Kentucky 县级图（Adobe 安全输出）")
    print("=" * 88)

    info, county_info_file = load_county_info()
    state_stats = calculate_state_statistics(info)

    county_gdf = load_county_boundaries()
    state_gdf = build_state_gdf(county_gdf, state_stats)

    # 美国图：地图和色标分开输出，但共用完全相同的 norm/cmap
    us_norm, us_cmap, us_ticks = calculate_us_color_scale(state_gdf)
    plot_us_map_only(state_gdf, us_norm, us_cmap)
    plot_us_colorbar_only(us_norm, us_cmap, us_ticks)

    # Virginia 与 Kentucky 县级图共用完全相同的 0—1 norm/cmap，
    # 因而两个州中同一颜色代表相同的州内相对排名。
    county_rank_norm = Normalize(vmin=0.0, vmax=1.0)
    county_rank_cmap = plt.get_cmap(MAP_CMAP)

    plot_va_outputs(
        county_gdf=county_gdf,
        info=info,
        norm=county_rank_norm,
        cmap=county_rank_cmap,
    )

    plot_ky_outputs(
        county_gdf=county_gdf,
        info=info,
        norm=county_rank_norm,
        cmap=county_rank_cmap,
    )

    print("=" * 88)
    print("处理完成")
    print(f"县级信息：{county_info_file}")
    print(f"美国地图：{US_MAP_PNG}")
    print(f"美国色标：{US_BAR_PNG}")
    print(f"Virginia 地图：{VA_MAP_PNG}")
    print(f"Virginia 色标：{VA_BAR_PNG}")
    print(f"Kentucky 地图：{KY_MAP_PNG}")
    print(f"Kentucky 色标：{KY_BAR_PNG}")
    print(f"输出目录：{OUTPUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        raise
