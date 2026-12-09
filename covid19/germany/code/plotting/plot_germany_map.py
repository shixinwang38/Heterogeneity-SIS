# -*- coding: utf-8 -*-
"""
德国 NUTS2 内部县级 GISD 标准差热力图（美俄统一样式）
====================================

放置位置：
    德国/
    ├─ 原数据/
    ├─ 日数据处理/
    ├─ 预处理数据/                         # 若存在
    └─ 热力地图/
       ├─ NUTS_RG_01M_2021_3035_LEVL_2.shp.zip
       └─ 01_德国NUTS2内部县级GISD标准差热力图.py   ← 本代码

默认绘制指标：
    X_GISD_SD
    即每个德国 NUTS2 内部 Kreis 级 GISD 得分的非人口加权样本标准差：
        std(ddof=1)

指标数据读取优先级：
    1. 自动搜索“日数据处理”中的：
       02_NUTS2_十指标与两类X变量.csv
       并直接读取 NUTS2_CODE 和 X_GISD_SD；
    2. 如果没有找到上述表，则读取：
       预处理数据/01_GERMANY_KREIS_INFO_2019.csv
       并按 NUTS2_CODE 重新计算县级 GISD 样本标准差。

输出：
    热力地图/德国NUTS2_GISD标准差热力图_输出/
    ├─ 01_德国NUTS2内部县级GISD标准差热力图.png
    ├─ 01_德国NUTS2内部县级GISD标准差热力图.pdf
    ├─ 02_德国NUTS2地图与指标合并结果.csv
    ├─ 03_地图和指标未匹配诊断.csv
    └─ 04_运行信息.txt

依赖：
    pip install geopandas pandas numpy matplotlib pyogrio shapely

说明：
    - 地图采用 Eurostat/GISCO NUTS 2021、NUTS2、EPSG:3035 边界。
    - PNG 保存为 600 dpi；PDF 为矢量格式。
    - 没有匹配到指标的 NUTS2 显示为浅灰色。
    - 已绕开部分 pandas/GeoPandas 组合下 GeoDataFrame.merge 与 dissolve 的兼容性报错。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import re
import shutil
import zipfile
from pathlib import Path
from typing import Optional, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter
from matplotlib.collections import LineCollection
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
)
from shapely.ops import unary_union


def print_package_versions() -> None:
    """输出关键库版本，便于诊断环境兼容性。"""
    import shapely

    print("关键软件版本：")
    print(f"  pandas     = {pd.__version__}")
    print(f"  geopandas  = {gpd.__version__}")
    print(f"  shapely    = {shapely.__version__}")

    if str(pd.__version__).startswith("3.0.0rc"):
        print(
            "  注意：当前为pandas 3.0候选版。"
            "本脚本已绕开GeoDataFrame.merge()和dissolve()，"
            "但正式研究环境仍建议使用稳定版pandas。"
        )


# ============================================================
# 1. 路径设置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR

# 地图压缩包位于“热力地图”文件夹
MAP_ZIP = (
    _COUNTRY_DIR / "data/boundaries/NUTS_RG_01M_2021_3035_LEVL_2.shp.zip"
)

# 如果希望固定使用某个指标表，可将 None 改为完整路径，例如：
#
# METRIC_FILE_MANUAL = (
#     PROJECT_DIR
#     / "日数据处理"
#     / "德国NUTS2十指标_标准差与全国排名均值_2022年初第一奥密克戎子波"
#     / "02_NUTS2_十指标与两类X变量.csv"
# )
#
METRIC_FILE_MANUAL: Optional[Path] = None

# 如果没有找到NUTS2指标表，则从县级静态信息重新计算
KREIS_INFO_FILE = (
    _COUNTRY_DIR / "data/preprocessed/01_GERMANY_KREIS_INFO_2019.csv"
)

OUTPUT_DIR = (
    SCRIPT_DIR
    / "德国NUTS2_GISD标准差热力图_美俄统一样式_输出"
)
EXTRACT_DIR = OUTPUT_DIR / "_地图解压临时"

# 地图单独输出
OUTPUT_MAP_PNG = (
    OUTPUT_DIR
    / "01_德国NUTS2内部县级GISD标准差_仅地图.png"
)
OUTPUT_MAP_PDF = (
    OUTPUT_DIR
    / "01_德国NUTS2内部县级GISD标准差_仅地图.pdf"
)
OUTPUT_MAP_SVG = (
    OUTPUT_DIR
    / "01_德国NUTS2内部县级GISD标准差_仅地图.svg"
)

# 色标单独输出
OUTPUT_COLORBAR_PNG = (
    OUTPUT_DIR
    / "02_德国NUTS2内部县级GISD标准差_仅色标.png"
)
OUTPUT_COLORBAR_PDF = (
    OUTPUT_DIR
    / "02_德国NUTS2内部县级GISD标准差_仅色标.pdf"
)
OUTPUT_COLORBAR_SVG = (
    OUTPUT_DIR
    / "02_德国NUTS2内部县级GISD标准差_仅色标.svg"
)

OUTPUT_MERGED_CSV = (
    OUTPUT_DIR
    / "03_德国NUTS2地图与指标合并结果.csv"
)
OUTPUT_DIAGNOSTIC_CSV = (
    OUTPUT_DIR
    / "04_地图和指标未匹配诊断.csv"
)
OUTPUT_INFO_TXT = (
    OUTPUT_DIR
    / "05_运行信息.txt"
)


# ============================================================
# 2. 用户可调绘图参数
# ============================================================

# 图题
FIGURE_TITLE = (
    "Within-NUTS2 GISD heterogeneity across Germany"
)

# 颜色条标题
COLORBAR_LABEL = (
    "Within-NUTS2 SD of county-level GISD"
)

# 顺序色带；与美国示例相近
COLOR_MAP = "YlOrRd"

# 无指标区域颜色
MISSING_COLOR = "#F2F2F2"

# 区域内部边界
INTERNAL_EDGE_COLOR = "#5F5F5F"
INTERNAL_EDGE_WIDTH = 0.45

# 德国最外边界
OUTER_EDGE_COLOR = "#303030"
OUTER_EDGE_WIDTH = 0.85

# 是否显示NUTS2代码
DRAW_NUTS2_LABELS = False
LABEL_FONT_SIZE = 6.5
LABEL_COLOR = "#202020"

# 图片尺寸与分辨率
FIGURE_SIZE = (7.2, 8.6)
SAVE_DPI = 600

# 固定颜色范围，与德国散点图X轴范围保持一致
COLOR_MIN: Optional[float] = 0.0
COLOR_MAX: Optional[float] = 0.2

# 色标只显示三个主刻度
COLORBAR_TICKS = [0.0, 0.1, 0.2]

# 是否让颜色上下限采用分位数以减少极端值影响
# 论文主图通常建议 False，完整展示原始范围
USE_QUANTILE_COLOR_LIMITS = False
LOWER_QUANTILE = 0.02
UPPER_QUANTILE = 0.98

# 颜色条数字保留位数
COLORBAR_DECIMALS = 1

# 是否清理地图临时解压目录
DELETE_EXTRACTED_MAP_AFTER_RUN = False


# ============================================================
# 3. 绘图风格
# ============================================================

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


# ============================================================
# 4. 通用函数
# ============================================================

def normalize_nuts2_code(value: object) -> str:
    """统一NUTS2代码格式，例如 DE11、DE21。"""
    if pd.isna(value):
        return ""

    text = str(value).strip().upper()
    text = re.sub(r"\s+", "", text)
    return text


def require_columns(
    frame: pd.DataFrame,
    required: list[str],
    table_name: str,
) -> None:
    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise KeyError(
            f"{table_name} 缺少字段：{missing}\n"
            f"当前字段：{list(frame.columns)}"
        )


def read_csv_robust(path: Path) -> pd.DataFrame:
    """尝试多种常见编码读取CSV。"""
    last_error: Optional[Exception] = None

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "cp1252",
        "latin1",
    ]:
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False,
            )
        except Exception as error:  # noqa: BLE001
            last_error = error

    raise RuntimeError(
        f"无法读取CSV：{path}\n"
        f"最后错误：{last_error}"
    )


# ============================================================
# 5. 读取NUTS2地图
# ============================================================

def extract_map_zip(zip_path: Path) -> Path:
    """
    解压GISCO Shapefile压缩包，并返回.shp文件路径。
    """
    if not zip_path.exists():
        raise FileNotFoundError(
            "未找到德国NUTS2地图压缩包：\n"
            f"{zip_path}\n\n"
            "请确认文件名为：\n"
            "NUTS_RG_01M_2021_3035_LEVL_2.shp.zip"
        )

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with zipfile.ZipFile(
        zip_path,
        mode="r",
    ) as archive:
        archive.extractall(EXTRACT_DIR)

    shapefiles = sorted(
        EXTRACT_DIR.rglob("*.shp")
    )

    if not shapefiles:
        raise FileNotFoundError(
            f"压缩包中没有找到.shp文件：{zip_path}"
        )

    # 优先选择名称中同时含NUTS、LEVL_2的文件
    preferred = [
        path
        for path in shapefiles
        if "NUTS" in path.name.upper()
        and "LEVL_2" in path.name.upper()
    ]

    return (
        preferred[0]
        if preferred
        else shapefiles[0]
    )


def load_germany_nuts2_map(
    shapefile_path: Path,
) -> gpd.GeoDataFrame:
    print("正在读取德国NUTS2地图：")
    print("  ", shapefile_path)

    gdf = gpd.read_file(
        shapefile_path
    )

    require_columns(
        gdf,
        ["NUTS_ID", "geometry"],
        shapefile_path.name,
    )

    # GISCO NUTS文件一般包含CNTR_CODE与LEVL_CODE
    if "CNTR_CODE" in gdf.columns:
        gdf = gdf[
            gdf["CNTR_CODE"]
            .astype(str)
            .str.upper()
            .eq("DE")
        ].copy()
    else:
        gdf = gdf[
            gdf["NUTS_ID"]
            .astype(str)
            .str.upper()
            .str.startswith("DE")
        ].copy()

    if "LEVL_CODE" in gdf.columns:
        level = pd.to_numeric(
            gdf["LEVL_CODE"],
            errors="coerce",
        )
        gdf = gdf[
            level.eq(2)
        ].copy()

    if gdf.empty:
        raise RuntimeError(
            "筛选后没有德国NUTS2地图单元。"
        )

    gdf["NUTS2_CODE"] = (
        gdf["NUTS_ID"]
        .map(normalize_nuts2_code)
    )

    # 修复少量无效几何
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        print(
            f"检测到 {int(invalid.sum())} 个无效几何，正在修复……"
        )
        gdf.loc[
            invalid,
            "geometry",
        ] = gdf.loc[
            invalid,
            "geometry",
        ].buffer(0)

    # 推荐保持EPSG:3035；若缺失则设置
    if gdf.crs is None:
        gdf = gdf.set_crs(
            epsg=3035,
            allow_override=True,
        )
    elif gdf.crs.to_epsg() != 3035:
        gdf = gdf.to_crs(
            epsg=3035
        )

    gdf = (
        gdf.drop_duplicates(
            subset=["NUTS2_CODE"]
        )
        .sort_values("NUTS2_CODE")
        .reset_index(drop=True)
    )

    print(
        f"德国NUTS2地图单元数：{len(gdf)}"
    )

    return gdf


# ============================================================
# 6. 读取或计算X_GISD_SD
# ============================================================

def find_metric_file() -> Optional[Path]:
    """
    自动搜索日数据处理目录中的NUTS2指标表。
    """
    if METRIC_FILE_MANUAL is not None:
        if not METRIC_FILE_MANUAL.exists():
            raise FileNotFoundError(
                "METRIC_FILE_MANUAL 指定的文件不存在：\n"
                f"{METRIC_FILE_MANUAL}"
            )
        return METRIC_FILE_MANUAL

    daily_dir = PROJECT_DIR / "日数据处理"

    if not daily_dir.exists():
        return None

    candidates = list(
        daily_dir.rglob(
            "02_NUTS2_十指标与两类X变量.csv"
        )
    )

    # 兼容其他相近文件名
    if not candidates:
        candidates = [
            path
            for path in daily_dir.rglob("*.csv")
            if "NUTS2" in path.name
            and "指标" in path.name
            and "X" in path.name
        ]

    if not candidates:
        return None

    # 优先选择2022年初第一奥密克戎子波；
    # 若仍有多个，则选择最近修改的文件。
    preferred = [
        path
        for path in candidates
        if "2022年初第一奥密克戎子波"
        in str(path)
    ]

    pool = preferred if preferred else candidates

    selected = max(
        pool,
        key=lambda path: path.stat().st_mtime,
    )

    print("自动找到NUTS2指标表：")
    print("  ", selected)

    if len(candidates) > 1:
        print(
            f"共检测到 {len(candidates)} 个候选表，"
            "当前使用上述文件。"
        )

    return selected


def load_metric_from_nuts2_table(
    metric_file: Path,
) -> pd.DataFrame:
    table = read_csv_robust(
        metric_file
    )

    require_columns(
        table,
        [
            "NUTS2_CODE",
            "X_GISD_SD",
        ],
        metric_file.name,
    )

    keep_columns = [
        "NUTS2_CODE",
        "X_GISD_SD",
    ]

    if "NUTS2_NAME" in table.columns:
        keep_columns.append(
            "NUTS2_NAME"
        )

    metric = table[
        keep_columns
    ].copy()

    metric["NUTS2_CODE"] = (
        metric["NUTS2_CODE"]
        .map(normalize_nuts2_code)
    )
    metric["X_GISD_SD"] = pd.to_numeric(
        metric["X_GISD_SD"],
        errors="coerce",
    )

    metric = (
        metric[
            metric["NUTS2_CODE"].ne("")
        ]
        .sort_values("NUTS2_CODE")
        .drop_duplicates(
            subset=["NUTS2_CODE"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    return metric


def calculate_metric_from_kreis_info(
    kreis_file: Path,
) -> pd.DataFrame:
    """
    从县级静态信息直接计算：
        每个NUTS2内部县级GISD的非人口加权样本标准差。
    """
    if not kreis_file.exists():
        raise FileNotFoundError(
            "未找到可直接使用的NUTS2指标表，"
            "同时也未找到县级静态信息：\n"
            f"{kreis_file}\n\n"
            "请先运行德国NUTS2指标分析程序，生成：\n"
            "02_NUTS2_十指标与两类X变量.csv\n"
            "或者确认预处理数据文件路径。"
        )

    print("未找到现成NUTS2指标表，改为从县级静态信息重新计算：")
    print("  ", kreis_file)

    info = read_csv_robust(
        kreis_file
    )

    require_columns(
        info,
        [
            "NUTS2_CODE",
            "GISD_BUND_SCORE_2019",
        ],
        kreis_file.name,
    )

    info = info.copy()
    info["NUTS2_CODE"] = (
        info["NUTS2_CODE"]
        .map(normalize_nuts2_code)
    )
    info["GISD_BUND_SCORE_2019"] = (
        pd.to_numeric(
            info["GISD_BUND_SCORE_2019"],
            errors="coerce",
        )
    )

    info = info[
        info["NUTS2_CODE"].ne("")
        & info[
            "GISD_BUND_SCORE_2019"
        ].notna()
    ].copy()

    aggregation = {
        "X_GISD_SD": (
            "GISD_BUND_SCORE_2019",
            lambda values: (
                float(
                    pd.Series(values)
                    .dropna()
                    .std(ddof=1)
                )
                if pd.Series(values)
                .dropna()
                .shape[0] >= 2
                else np.nan
            ),
        ),
        "N_KREIS_FOR_GISD_SD": (
            "GISD_BUND_SCORE_2019",
            "count",
        ),
    }

    if "NUTS2_NAME" in info.columns:
        aggregation[
            "NUTS2_NAME"
        ] = (
            "NUTS2_NAME",
            "first",
        )

    metric = (
        info.groupby(
            "NUTS2_CODE",
            as_index=False,
        )
        .agg(**aggregation)
        .sort_values("NUTS2_CODE")
        .reset_index(drop=True)
    )

    return metric


def load_gisd_sd_metric() -> Tuple[pd.DataFrame, str]:
    metric_file = find_metric_file()

    if metric_file is not None:
        return (
            load_metric_from_nuts2_table(
                metric_file
            ),
            str(metric_file),
        )

    return (
        calculate_metric_from_kreis_info(
            KREIS_INFO_FILE
        ),
        str(KREIS_INFO_FILE),
    )


# ============================================================
# 7. 合并地图与指标并输出诊断
# ============================================================

def merge_map_and_metric(
    map_gdf: gpd.GeoDataFrame,
    metric: pd.DataFrame,
) -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """
    将地图属性与指标表按NUTS2_CODE连接。

    这里故意不直接调用 map_gdf.merge()。
    某些 pandas 与 GeoPandas 版本组合会在 GeoDataFrame.merge()
    的 __finalize__ 阶段出现：
        AttributeError: 'types.SimpleNamespace' object has no attribute 'objs'

    因此先将左表明确转换为普通 pandas.DataFrame，
    完成属性连接后，再恢复为 GeoDataFrame。
    """
    geometry_column = map_gdf.geometry.name
    original_crs = map_gdf.crs

    # 强制转成普通DataFrame，绕开GeoDataFrame.merge兼容性问题
    map_table = pd.DataFrame(
        map_gdf.reset_index(drop=True).copy()
    )
    metric_table = pd.DataFrame(
        metric.reset_index(drop=True).copy()
    )

    merged_table = pd.merge(
        map_table,
        metric_table,
        on="NUTS2_CODE",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # 恢复空间数据类型和坐标系
    merged = gpd.GeoDataFrame(
        merged_table,
        geometry=geometry_column,
        crs=original_crs,
    )

    map_codes = set(
        map_gdf["NUTS2_CODE"]
    )
    metric_codes = set(
        metric["NUTS2_CODE"]
    )

    map_only = sorted(
        map_codes - metric_codes
    )
    metric_only = sorted(
        metric_codes - map_codes
    )

    diagnostic_records: list[dict[str, object]] = []

    for code in map_only:
        diagnostic_records.append(
            {
                "TYPE": "仅地图存在",
                "NUTS2_CODE": code,
                "DESCRIPTION": (
                    "地图中存在，但指标表中没有匹配记录"
                ),
            }
        )

    for code in metric_only:
        diagnostic_records.append(
            {
                "TYPE": "仅指标表存在",
                "NUTS2_CODE": code,
                "DESCRIPTION": (
                    "指标表中存在，但地图中没有匹配边界"
                ),
            }
        )

    diagnostic = pd.DataFrame(
        diagnostic_records,
        columns=[
            "TYPE",
            "NUTS2_CODE",
            "DESCRIPTION",
        ],
    )

    matched = int(
        merged["X_GISD_SD"]
        .notna()
        .sum()
    )

    print(
        f"成功匹配并具有GISD标准差的NUTS2："
        f"{matched}/{len(merged)}"
    )

    missing_value_codes = (
        merged.loc[
            merged["X_GISD_SD"].isna(),
            "NUTS2_CODE",
        ]
        .astype(str)
        .tolist()
    )

    if missing_value_codes:
        print(
            "以下NUTS2边界已匹配，但X_GISD_SD为空：",
            ", ".join(missing_value_codes),
        )

    if map_only:
        print(
            "地图中未匹配指标的NUTS2：",
            ", ".join(map_only),
        )

    if metric_only:
        print(
            "指标表中未匹配地图的NUTS2：",
            ", ".join(metric_only),
        )

    return merged, diagnostic


# ============================================================
# 7B. 避开GeoDataFrame.dissolve的外边界绘制
# ============================================================

def _collect_line_segments(
    geometry: object,
) -> list[np.ndarray]:
    """
    将Shapely线几何递归转换为Matplotlib LineCollection所需的坐标段。

    这样不需要调用GeoDataFrame.dissolve()、join()或concat()，
    可绕开 pandas 3.0.0rc0 与 GeoPandas 的兼容性问题。
    """
    segments: list[np.ndarray] = []

    if geometry is None:
        return segments

    if getattr(geometry, "is_empty", True):
        return segments

    if isinstance(geometry, LineString):
        coordinates = np.asarray(
            geometry.coords,
            dtype=float,
        )
        if len(coordinates) >= 2:
            segments.append(coordinates)
        return segments

    if isinstance(geometry, MultiLineString):
        for part in geometry.geoms:
            segments.extend(
                _collect_line_segments(part)
            )
        return segments

    if isinstance(geometry, GeometryCollection):
        for part in geometry.geoms:
            segments.extend(
                _collect_line_segments(part)
            )
        return segments

    # Polygon、MultiPolygon等先取boundary后递归处理
    boundary = getattr(
        geometry,
        "boundary",
        None,
    )
    if boundary is not None and boundary is not geometry:
        segments.extend(
            _collect_line_segments(boundary)
        )

    return segments


def draw_union_outer_boundary(
    ax: plt.Axes,
    geometries: gpd.GeoSeries,
    color: str,
    linewidth: float,
    zorder: int,
) -> None:
    """
    合并全部NUTS2几何并绘制德国最外边界。

    只使用Shapely的unary_union和Matplotlib的LineCollection，
    不调用GeoPandas dissolve()。
    """
    valid_geometries = [
        geometry
        for geometry in geometries
        if (
            geometry is not None
            and not geometry.is_empty
        )
    ]

    if not valid_geometries:
        return

    country_geometry = unary_union(
        valid_geometries
    )

    line_segments = _collect_line_segments(
        country_geometry.boundary
    )

    if not line_segments:
        return

    collection = LineCollection(
        line_segments,
        colors=color,
        linewidths=linewidth,
        zorder=zorder,
    )
    ax.add_collection(collection)


# ============================================================
# 8. 绘制论文热力图
# ============================================================

def determine_color_limits(
    values: pd.Series,
) -> Tuple[float, float]:
    valid = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    if valid.empty:
        raise RuntimeError(
            "X_GISD_SD全部为空，无法绘图。"
        )

    if COLOR_MIN is not None:
        vmin = float(COLOR_MIN)
    elif USE_QUANTILE_COLOR_LIMITS:
        vmin = float(
            valid.quantile(
                LOWER_QUANTILE
            )
        )
    else:
        vmin = float(
            valid.min()
        )

    if COLOR_MAX is not None:
        vmax = float(COLOR_MAX)
    elif USE_QUANTILE_COLOR_LIMITS:
        vmax = float(
            valid.quantile(
                UPPER_QUANTILE
            )
        )
    else:
        vmax = float(
            valid.max()
        )

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise RuntimeError(
            "颜色范围无效。"
        )

    if vmax <= vmin:
        raise RuntimeError(
            f"颜色范围错误：vmin={vmin}, vmax={vmax}"
        )

    return vmin, vmax


def _set_map_extent(
    ax: plt.Axes,
    merged: gpd.GeoDataFrame,
) -> None:
    """按德国边界范围裁切，并保留2.5%的地图外空白。"""
    min_x, min_y, max_x, max_y = merged.total_bounds

    x_margin = (max_x - min_x) * 0.025
    y_margin = (max_y - min_y) * 0.025

    ax.set_xlim(
        min_x - x_margin,
        max_x + x_margin,
    )
    ax.set_ylim(
        min_y - y_margin,
        max_y + y_margin,
    )
    ax.set_axis_off()
    ax.set_aspect("equal")


def draw_map_only(
    merged: gpd.GeoDataFrame,
    norm: Normalize,
    cmap: object,
) -> None:
    """仅输出德国NUTS2热力地图，不包含标题和色标。"""
    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    # 1. 所有区域先填为缺失值灰色，不重复绘制边界
    merged.plot(
        ax=ax,
        color=MISSING_COLOR,
        edgecolor="none",
        linewidth=0,
        zorder=1,
        rasterized=True,
    )

    # 2. 有指标地区覆盖填色，不绘制边界
    valid = merged[
        merged["X_GISD_SD"].notna()
    ].copy()

    valid.plot(
        ax=ax,
        column="X_GISD_SD",
        cmap=cmap,
        norm=norm,
        edgecolor="none",
        linewidth=0,
        zorder=2,
        rasterized=True,
    )

    # 3. NUTS2内部边界只绘制一次
    merged.boundary.plot(
        ax=ax,
        color=INTERNAL_EDGE_COLOR,
        linewidth=INTERNAL_EDGE_WIDTH,
        zorder=3,
    )

    # 4. 德国整体外边界单独加粗
    draw_union_outer_boundary(
        ax=ax,
        geometries=merged.geometry,
        color=OUTER_EDGE_COLOR,
        linewidth=OUTER_EDGE_WIDTH,
        zorder=4,
    )

    # 默认不显示NUTS2代码；需要时可在参数区改为True
    if DRAW_NUTS2_LABELS:
        label_points = merged[
            ["NUTS2_CODE", "geometry"]
        ].copy()

        label_points["label_point"] = (
            label_points.geometry
            .representative_point()
        )

        for row in label_points.itertuples(
            index=False
        ):
            point = row.label_point
            ax.text(
                point.x,
                point.y,
                row.NUTS2_CODE,
                ha="center",
                va="center",
                fontsize=LABEL_FONT_SIZE,
                color=LABEL_COLOR,
                zorder=5,
            )

    _set_map_extent(
        ax=ax,
        merged=merged,
    )

    fig.savefig(
        OUTPUT_MAP_PNG,
        dpi=SAVE_DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        OUTPUT_MAP_PDF,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        OUTPUT_MAP_SVG,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )

    plt.close(fig)


def draw_colorbar_only(
    norm: Normalize,
    cmap: object,
) -> None:
    """单独输出水平颜色条。"""
    fig = plt.figure(
        figsize=(6.8, 1.15)
    )

    colorbar_ax = fig.add_axes(
        [0.08, 0.48, 0.84, 0.22]
    )

    scalar_mappable = ScalarMappable(
        norm=norm,
        cmap=cmap,
    )
    scalar_mappable.set_array([])

    colorbar = fig.colorbar(
        scalar_mappable,
        cax=colorbar_ax,
        orientation="horizontal",
    )

    colorbar.set_ticks(
        COLORBAR_TICKS
    )
    colorbar.set_ticklabels(
        [
            f"{value:.{COLORBAR_DECIMALS}f}"
            for value in COLORBAR_TICKS
        ]
    )
    colorbar.ax.minorticks_off()

    colorbar.set_label(
        COLORBAR_LABEL,
        fontsize=10,
        labelpad=7,
    )
    colorbar.ax.tick_params(
        labelsize=9,
        width=0.7,
        length=3.5,
        direction="out",
    )
    colorbar.outline.set_linewidth(
        0.7
    )

    fig.savefig(
        OUTPUT_COLORBAR_PNG,
        dpi=SAVE_DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    fig.savefig(
        OUTPUT_COLORBAR_PDF,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    fig.savefig(
        OUTPUT_COLORBAR_SVG,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.04,
    )

    plt.close(fig)


def draw_heatmap(
    merged: gpd.GeoDataFrame,
) -> None:
    """
    按美俄统一样式分别输出：
    1. 仅地图；
    2. 仅色标。
    """
    vmin, vmax = determine_color_limits(
        merged["X_GISD_SD"]
    )

    norm = Normalize(
        vmin=vmin,
        vmax=vmax,
        clip=True,
    )
    cmap = plt.get_cmap(
        COLOR_MAP
    )

    draw_map_only(
        merged=merged,
        norm=norm,
        cmap=cmap,
    )
    draw_colorbar_only(
        norm=norm,
        cmap=cmap,
    )

    print("热力图已保存：")
    print("  地图PNG：", OUTPUT_MAP_PNG)
    print("  地图PDF：", OUTPUT_MAP_PDF)
    print("  地图SVG：", OUTPUT_MAP_SVG)
    print("  色标PNG：", OUTPUT_COLORBAR_PNG)
    print("  色标PDF：", OUTPUT_COLORBAR_PDF)
    print("  色标SVG：", OUTPUT_COLORBAR_SVG)


# ============================================================
# 9. 保存表格和运行信息
# ============================================================

def save_outputs(
    merged: gpd.GeoDataFrame,
    diagnostic: pd.DataFrame,
    metric_source: str,
) -> None:
    export_columns = [
        column
        for column in [
            "NUTS2_CODE",
            "NUTS_ID",
            "NAME_LATN",
            "NUTS_NAME",
            "NUTS2_NAME",
            "X_GISD_SD",
            "N_KREIS_FOR_GISD_SD",
        ]
        if column in merged.columns
    ]

    merged[
        export_columns
    ].to_csv(
        OUTPUT_MERGED_CSV,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    diagnostic.to_csv(
        OUTPUT_DIAGNOSTIC_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    valid_values = pd.to_numeric(
        merged["X_GISD_SD"],
        errors="coerce",
    ).dropna()

    info_lines = [
        "德国NUTS2内部县级GISD标准差热力图",
        "=" * 64,
        "",
        f"地图文件：{MAP_ZIP}",
        f"指标来源：{metric_source}",
        f"地图NUTS2数量：{len(merged)}",
        (
            "成功匹配并具有指标的NUTS2数量："
            f"{merged['X_GISD_SD'].notna().sum()}"
        ),
        (
            "X_GISD_SD最小值："
            f"{valid_values.min():.8f}"
            if not valid_values.empty
            else "X_GISD_SD最小值：NA"
        ),
        (
            "X_GISD_SD最大值："
            f"{valid_values.max():.8f}"
            if not valid_values.empty
            else "X_GISD_SD最大值：NA"
        ),
        f"固定颜色范围：{COLOR_MIN:.1f}—{COLOR_MAX:.1f}",
        (
            "固定色标刻度："
            + "、".join(
                f"{value:.1f}"
                for value in COLORBAR_TICKS
            )
        ),
        "",
        "指标定义：",
        (
            "X_GISD_SD为每个NUTS2内部Kreis级"
            "GISD_BUND_SCORE_2019的非人口加权样本标准差，ddof=1。"
        ),
        "",
        "地图来源说明：",
        (
            "Eurostat/GISCO NUTS 2021；"
            "行政边界版权：© EuroGeographics。"
        ),
    ]

    OUTPUT_INFO_TXT.write_text(
        "\n".join(info_lines),
        encoding="utf-8-sig",
    )


# ============================================================
# 10. 主程序
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("德国NUTS2内部县级GISD标准差热力图（美俄统一样式）")
    print("=" * 72)
    print_package_versions()
    print("脚本目录：", SCRIPT_DIR)
    print("项目目录：", PROJECT_DIR)
    print("输出目录：", OUTPUT_DIR)

    # 1. 读取地图
    shapefile = extract_map_zip(
        MAP_ZIP
    )
    map_gdf = load_germany_nuts2_map(
        shapefile
    )

    # 2. 读取或重新计算GISD标准差
    metric, metric_source = (
        load_gisd_sd_metric()
    )

    print(
        f"指标表NUTS2数量："
        f"{metric['NUTS2_CODE'].nunique()}"
    )

    # 3. 合并地图和指标
    merged, diagnostic = (
        merge_map_and_metric(
            map_gdf,
            metric,
        )
    )

    # 4. 绘图
    draw_heatmap(
        merged
    )

    # 5. 保存诊断和合并表
    save_outputs(
        merged=merged,
        diagnostic=diagnostic,
        metric_source=metric_source,
    )

    if DELETE_EXTRACTED_MAP_AFTER_RUN:
        shutil.rmtree(
            EXTRACT_DIR,
            ignore_errors=True,
        )

    print("\n运行完成。")
    print("合并结果：", OUTPUT_MERGED_CSV)
    print("匹配诊断：", OUTPUT_DIAGNOSTIC_CSV)
    print("运行信息：", OUTPUT_INFO_TXT)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(error)
        raise
