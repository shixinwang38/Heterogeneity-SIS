# -*- coding: utf-8 -*-
"""
俄罗斯联邦主体内部RSVI人口加权标准差热力图
============================================================

建议放置位置
------------
C:/pycharm/RUS/日数据/热力地图/
├─ geoBoundaries-RUS-ADM1-all.zip
└─ 02_俄罗斯联邦主体RSVI人口加权标准差热力图.py  ← 本代码

本代码完成三件事
----------------
1. 优先读取由原始俄罗斯市政社会经济ZIP构建得到的市政级RSVI表：
       预处理数据/03_Russia_municipality_RSVI2018_population2019.csv

2. 如果该表不存在，则自动寻找并运行原始RSVI构建代码：
       preprocess_russia_rsvi_diagnostic.py
   或：
       03_构建俄罗斯RSVI2018并合并人口.py

3. 根据每个联邦主体内部市政单元的：
       RSVI_Z_2018
       POPULATION_2019
   重新计算人口加权标准差，并与俄罗斯ADM1边界连接绘图。

地图指标
--------
人口加权均值：
    mean_w = sum(w_i * x_i) / sum(w_i)

人口加权标准差：
    sd_w = sqrt(
        sum(w_i * (x_i - mean_w)^2) / sum(w_i)
    )

其中：
    x_i = 市政单元RSVI_Z_2018
    w_i = 市政单元2019年人口

重要说明
--------
- 地图使用“全部可计算RSVI标准差的主体”，不使用COVID固定78主体筛选。
- 至少需要2个同时具有有效RSVI和正人口权重的市政单元。
- 灰色地区表示：原始市政数据中没有足够信息计算主体内部标准差，
  而不是疫情数据质量未通过。
- 不会用邻近地区均值或全国均值进行人为插补。
- 同时输出人口加权标准差，便于与之前散点图中的RSVI标准差对照。

输出
----
热力地图/
└─ 俄罗斯联邦主体_RSVI人口加权标准差热力图_输出/
   ├─ 01_俄罗斯联邦主体内部RSVI人口加权标准差热力图.png
   ├─ 01_俄罗斯联邦主体内部RSVI人口加权标准差热力图.pdf
   ├─ 02_联邦主体RSVI标准差重新计算结果.csv
   ├─ 03_地图与RSVI标准差合并结果.csv
   ├─ 04_灰色地区与未匹配地区诊断.csv
   ├─ 05_市政数据地区汇总诊断.csv
   └─ 06_运行说明.txt

依赖
----
python -m pip install geopandas pandas numpy matplotlib shapely pyproj pyogrio openpyxl
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import re
import shutil
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter
from pyproj import CRS, Transformer
from shapely.geometry import GeometryCollection, LineString, MultiLineString
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union


# ============================================================
# 1. 路径设置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR

MAP_ZIP = (
    _COUNTRY_DIR / "data/boundaries/geoBoundaries-RUS-ADM1-all.zip"
)

OUTPUT_DIR = (
    SCRIPT_DIR
    / "俄罗斯联邦主体_RSVI人口加权标准差热力图_简洁版_固定色标输出"
)
EXTRACT_DIR = (
    OUTPUT_DIR
    / "_地图解压临时"
)

OUTPUT_MAP_PNG = (
    OUTPUT_DIR
    / "01_俄罗斯联邦主体_RSVI异质性_仅地图.png"
)
OUTPUT_MAP_PDF = (
    OUTPUT_DIR
    / "01_俄罗斯联邦主体_RSVI异质性_仅地图.pdf"
)
OUTPUT_MAP_SVG = (
    OUTPUT_DIR
    / "01_俄罗斯联邦主体_RSVI异质性_仅地图.svg"
)

OUTPUT_COLORBAR_PNG = (
    OUTPUT_DIR
    / "02_俄罗斯联邦主体_RSVI异质性_仅色标.png"
)
OUTPUT_COLORBAR_PDF = (
    OUTPUT_DIR
    / "02_俄罗斯联邦主体_RSVI异质性_仅色标.pdf"
)
OUTPUT_COLORBAR_SVG = (
    OUTPUT_DIR
    / "02_俄罗斯联邦主体_RSVI异质性_仅色标.svg"
)

OUTPUT_REGION_SD = (
    OUTPUT_DIR
    / "03_联邦主体RSVI标准差重新计算结果.csv"
)
OUTPUT_MAP_MERGED = (
    OUTPUT_DIR
    / "04_地图与RSVI标准差合并结果.csv"
)
OUTPUT_DIAGNOSTIC = (
    OUTPUT_DIR
    / "05_灰色地区与未匹配地区诊断.csv"
)
OUTPUT_MUNICIPAL_DIAGNOSTIC = (
    OUTPUT_DIR
    / "06_市政数据地区汇总诊断.csv"
)
OUTPUT_INFO = (
    OUTPUT_DIR
    / "07_运行说明.txt"
)

# 手动指定市政级RSVI表。None表示自动搜索。
MUNICIPAL_RSVI_FILE_MANUAL: Optional[Path] = _COUNTRY_DIR / "data/preprocessed/03_Russia_municipality_RSVI2018_population2019.csv"

# 手动指定原始RSVI构建代码。None表示自动搜索。
RSVI_BUILD_SCRIPT_MANUAL: Optional[Path] = _COUNTRY_DIR / "code/preprocessing/preprocess_russia_rsvi_exact.py"

# 市政级RSVI表的常见相对路径
MUNICIPAL_RSVI_RELATIVE_PATHS = [
    Path("预处理数据")
    / "03_Russia_municipality_RSVI2018_population2019.csv",

    Path("可用数据")
    / "03_Russia_municipality_RSVI2018_population2019.csv",
]

# 当市政级RSVI表不存在时，是否自动运行原始构建代码
AUTO_RUN_RSVI_BUILD_SCRIPT = True


# ============================================================
# 2. 标准差计算和绘图参数
# ============================================================

# 至少需要多少个有效市政单元才能计算主体内部标准差
MIN_VALID_MUNICIPALITIES = 2

# 是否要求VALID_RSVI=1
REQUIRE_VALID_RSVI_FLAG = True

# 地图着色变量
MAP_VALUE_COLUMN = "RSVI_POP_WEIGHTED_SD_2018"

FIGURE_TITLE = (
    "Within-subject RSVI heterogeneity across Russia"
)

COLORBAR_LABEL = (
    "Population-weighted SD of municipality RSVI"
)

COLOR_MAP = "YlOrRd"
MISSING_COLOR = "#F2F2F2"

INTERNAL_EDGE_COLOR = "#4D4D4D"
INTERNAL_EDGE_WIDTH = 0.38
OUTER_EDGE_COLOR = "#303030"
OUTER_EDGE_WIDTH = 0.90

# 地图主体和颜色条分别输出
MAP_FIGURE_SIZE = (14.2, 7.0)
COLORBAR_FIGURE_SIZE = (8.0, 1.25)

SAVE_DPI = 600
COLORBAR_DECIMALS = 3
COLORBAR_MAJOR_TICK_COUNT = 3

# 固定色标范围与三个主刻度
FIXED_COLORBAR_TICKS = [0.3, 0.9, 1.5]
FIXED_COLORBAR_VMIN = 0.3
FIXED_COLORBAR_VMAX = 1.5

RASTERIZE_FILL_LAYER = True
OUTPUT_SVG = True

# None表示使用实际最小值和最大值
COLOR_MIN: Optional[float] = None
COLOR_MAX: Optional[float] = None

# 是否用分位数限制颜色范围
USE_QUANTILE_COLOR_LIMITS = False
LOWER_QUANTILE = 0.02
UPPER_QUANTILE = 0.98

# 是否绘制主体名称。俄罗斯主体名称较长，论文图通常建议False。
DRAW_REGION_LABELS = False
LABEL_FONT_SIZE = 5.0

# 俄罗斯全国等积投影
RUSSIA_PROJECTED_CRS = (
    "+proj=laea +lat_0=60 +lon_0=100 "
    "+datum=WGS84 +units=m +no_defs +type=crs"
)

DELETE_EXTRACTED_MAP_AFTER_RUN = False


# ============================================================
# 3. 字段候选
# ============================================================

REGION_COLUMN_CANDIDATES = [
    "REGION",
    "region",
    "Region",
    "region_name",
    "federal_subject",
    "subject",
    "联邦主体",
    "地区",
]

MUNICIPALITY_COLUMN_CANDIDATES = [
    "MUNICIPALITY_RU",
    "MUNICIPALITY",
    "municipality",
    "municipality_name",
    "市政单元",
]

RSVI_COLUMN_CANDIDATES = [
    "RSVI_Z_2018",
    "RSVI",
    "rsvi",
    "RSVI_TOTAL",
]

POPULATION_COLUMN_CANDIDATES = [
    "POPULATION_2019",
    "population_2019",
    "POPULATION",
    "population",
    "POP",
]

VALID_COLUMN_CANDIDATES = [
    "VALID_RSVI",
    "valid_rsvi",
]

MATCH_KEY_COLUMN_CANDIDATES = [
    "MATCH_KEY",
    "TERRITORY_CODE",
    "OKTMO8",
    "OKTMO",
    "municipality_code",
]

MAP_NAME_COLUMN_CANDIDATES = [
    "shapeName",
    "SHAPENAME",
    "NAME_1",
    "name_1",
    "NAME",
    "name",
]


# ============================================================
# 4. 名称统一
# ============================================================

RAW_NAME_ALIASES: Dict[str, str] = {
    # 地图与统计表常见差异
    "kaliningrad": "kaliningrad oblast",

    "khanty mansiysk autonomous okrug ugra":
        "khanty mansi autonomous okrug",
    "khanty mansi autonomous okrug yugra":
        "khanty mansi autonomous okrug",
    "khanty mansi autonomous okrug":
        "khanty mansi autonomous okrug",

    "north ossetia alania":
        "republic of north ossetia alania",
    "republic of north ossetia alania":
        "republic of north ossetia alania",

    "tuva": "republic of tuva",
    "tyva": "republic of tuva",
    "republic of tyva": "republic of tuva",
    "tuva republic": "republic of tuva",
    "tyva republic": "republic of tuva",

    "sakha": "republic of sakha yakutia",
    "sakha republic": "republic of sakha yakutia",
    "sakha yakutia": "republic of sakha yakutia",
    "sakha republic yakutia": "republic of sakha yakutia",
    "republic of sakha": "republic of sakha yakutia",
    "republic of sakha yakutia": "republic of sakha yakutia",
    "yakutia": "republic of sakha yakutia",

    # 联邦城市
    "moscow city": "moscow",
    "city of moscow": "moscow",
    "moskva": "moscow",
    "st petersburg": "saint petersburg",
    "st. petersburg": "saint petersburg",
    "saint-petersburg": "saint petersburg",
    "city of saint petersburg": "saint petersburg",

    # Altai
    "altay krai": "altai krai",
    "altayskiy kray": "altai krai",
    "altay republic": "altai republic",
    "republic of altay": "altai republic",
    "republic of altai": "altai republic",

    # 北高加索
    "kabardino balkaria": "kabardino balkarian republic",
    "republic of kabardino balkaria":
        "kabardino balkarian republic",
    "karachay cherkessia": "karachay cherkess republic",
    "karachayevo cherkessia": "karachay cherkess republic",
    "chechnya": "chechen republic",
    "republic of chechnya": "chechen republic",

    # 自治区
    "yamal nenets autonomous okrug":
        "yamalo nenets autonomous okrug",
    "yamalo nenets autonomous okrug":
        "yamalo nenets autonomous okrug",
    "nenetsia": "nenets autonomous okrug",
    "nenets autonomous district": "nenets autonomous okrug",
    "chukotka ao": "chukotka autonomous okrug",
    "chukotka autonomous district":
        "chukotka autonomous okrug",
    "jewish ao": "jewish autonomous oblast",
    "jewish autonomous region": "jewish autonomous oblast",

    # 共和国简称
    "adygea": "republic of adygea",
    "bashkortostan": "republic of bashkortostan",
    "buryatia": "republic of buryatia",
    "dagestan": "republic of dagestan",
    "ingushetia": "republic of ingushetia",
    "kalmykia": "republic of kalmykia",
    "karelia": "republic of karelia",
    "komi": "komi republic",
    "mari el": "mari el republic",
    "mordovia": "republic of mordovia",
    "tatarstan": "republic of tatarstan",
    "udmurtia": "udmurt republic",
    "khakassia": "republic of khakassia",
    "chuvashia": "chuvash republic",

    # Krai / region变体
    "perm region": "perm krai",
    "perm territory": "perm krai",
    "zabaikalsky krai": "zabaykalsky krai",
    "transbaikal krai": "zabaykalsky krai",
    "kamchatka region": "kamchatka krai",
    "krasnoyarsk territory": "krasnoyarsk krai",
    "khabarovsk territory": "khabarovsk krai",
    "primorsky territory": "primorsky krai",
    "stavropol territory": "stavropol krai",
    "krasnodar territory": "krasnodar krai",

    # 常见oblast转写
    "chelyabinskaya oblast": "chelyabinsk oblast",
    "kaliningradskaya oblast": "kaliningrad oblast",
    "moskovskaya oblast": "moscow oblast",
    "nizhegorodskaya oblast": "nizhny novgorod oblast",
    "orlovskaya oblast": "oryol oblast",
    "yaroslavskaya oblast": "yaroslavl oblast",
}


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""

    text = unicodedata.normalize(
        "NFKC",
        str(value),
    ).strip().lower()

    # 修复地图属性表可能存在的破折号乱码
    text = (
        text
        .replace("â", "-")
        .replace("â", "-")
        .replace("â€“", "-")
        .replace("â€”", "-")
    )

    text = text.replace("ё", "е")
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    text = re.sub(
        r"[\.,;:()\[\]{}'\"/\\]",
        " ",
        text,
    )
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()

    return text


NAME_ALIASES = {
    normalize_name(key): normalize_name(value)
    for key, value in RAW_NAME_ALIASES.items()
}


def canonical_region_name(value: object) -> str:
    key = normalize_name(value)

    for _ in range(5):
        new_key = NAME_ALIASES.get(
            key,
            key,
        )
        if new_key == key:
            break
        key = new_key

    return key


# ============================================================
# 5. 通用工具
# ============================================================

def compact_column_name(value: object) -> str:
    return re.sub(
        r"[^a-z0-9一-龥]+",
        "",
        str(value).lower(),
    )


def find_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    label: str,
    required: bool = True,
) -> Optional[str]:
    direct = {
        str(column).strip(): column
        for column in frame.columns
    }
    lower = {
        str(column).strip().lower(): column
        for column in frame.columns
    }
    compact = {
        compact_column_name(column): column
        for column in frame.columns
    }

    for candidate in candidates:
        if candidate in direct:
            return direct[candidate]

        if candidate.lower() in lower:
            return lower[candidate.lower()]

        candidate_compact = compact_column_name(
            candidate
        )
        if candidate_compact in compact:
            return compact[candidate_compact]

    if not required:
        return None

    raise KeyError(
        f"无法识别{label}字段。\n"
        f"尝试过：{list(candidates)}\n"
        f"当前字段：{list(frame.columns)}"
    )


def to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(
            series,
            errors="coerce",
        )

    cleaned = (
        series.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.replace(
            r"[^0-9eE+\-.]",
            "",
            regex=True,
        )
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce",
    )


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"未找到文件：{path}"
        )

    if path.suffix.lower() in {
        ".xlsx",
        ".xls",
    }:
        return pd.read_excel(
            path,
            engine="openpyxl",
        )

    last_error: Optional[Exception] = None

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "cp1251",
        "latin1",
    ]:
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False,
            )
        except Exception as error:
            last_error = error

    raise RuntimeError(
        f"无法读取：{path}\n"
        f"最后错误：{last_error}"
    )


# ============================================================
# 6. 寻找或生成市政级RSVI原始计算表
# ============================================================

def candidate_roots() -> list[Path]:
    roots: list[Path] = []

    current = SCRIPT_DIR

    for _ in range(5):
        if current not in roots:
            roots.append(current)

        if current.parent == current:
            break

        current = current.parent

    return roots


ROOT_CANDIDATES = candidate_roots()


def find_municipal_rsvi_file() -> Optional[Path]:
    if MUNICIPAL_RSVI_FILE_MANUAL is not None:
        if not MUNICIPAL_RSVI_FILE_MANUAL.exists():
            raise FileNotFoundError(
                "MUNICIPAL_RSVI_FILE_MANUAL指定的文件不存在：\n"
                f"{MUNICIPAL_RSVI_FILE_MANUAL}"
            )
        return MUNICIPAL_RSVI_FILE_MANUAL

    # 先按常见相对路径检查
    for root in ROOT_CANDIDATES:
        for relative_path in MUNICIPAL_RSVI_RELATIVE_PATHS:
            candidate = root / relative_path
            if candidate.exists():
                return candidate

    # 再递归搜索
    hits: list[Path] = []

    for root in ROOT_CANDIDATES:
        try:
            hits.extend(
                path
                for path in root.rglob(
                    "03_Russia_municipality_RSVI2018_population2019.csv"
                )
                if path.is_file()
                and OUTPUT_DIR not in path.parents
            )
        except (PermissionError, OSError):
            continue

    if not hits:
        return None

    return max(
        hits,
        key=lambda path: (
            int("预处理数据" in str(path)),
            path.stat().st_mtime,
        ),
    )


def find_rsvi_build_script() -> Optional[Path]:
    if RSVI_BUILD_SCRIPT_MANUAL is not None:
        if not RSVI_BUILD_SCRIPT_MANUAL.exists():
            raise FileNotFoundError(
                "RSVI_BUILD_SCRIPT_MANUAL指定的文件不存在：\n"
                f"{RSVI_BUILD_SCRIPT_MANUAL}"
            )
        return RSVI_BUILD_SCRIPT_MANUAL

    preferred_names = [
        "preprocess_russia_rsvi_diagnostic.py",
        "03_构建俄罗斯RSVI2018并合并人口.py",
    ]

    hits: list[Path] = []

    for root in ROOT_CANDIDATES:
        for name in preferred_names:
            try:
                hits.extend(
                    path
                    for path in root.rglob(name)
                    if path.is_file()
                )
            except (PermissionError, OSError):
                continue

    if not hits:
        return None

    def score(path: Path) -> tuple[int, int, float]:
        return (
            int("字段诊断修正版" in path.name),
            int(path.parent.name == "原数据"),
            path.stat().st_mtime,
        )

    return max(
        hits,
        key=score,
    )


def ensure_municipal_rsvi_file() -> Tuple[Path, Optional[Path]]:
    municipal_file = find_municipal_rsvi_file()

    if municipal_file is not None:
        print("找到市政级RSVI表：")
        print("  ", municipal_file)
        return municipal_file, None

    if not AUTO_RUN_RSVI_BUILD_SCRIPT:
        raise FileNotFoundError(
            "未找到市政级RSVI表，且AUTO_RUN_RSVI_BUILD_SCRIPT=False。"
        )

    build_script = find_rsvi_build_script()

    if build_script is None:
        raise FileNotFoundError(
            "未找到市政级RSVI表，也未找到原始RSVI构建代码。\n\n"
            "需要以下任一项：\n"
            "1. 预处理数据/03_Russia_municipality_RSVI2018_population2019.csv\n"
            "2. preprocess_russia_rsvi_diagnostic.py\n"
            "3. 03_构建俄罗斯RSVI2018并合并人口.py"
        )

    print("市政级RSVI表不存在，开始运行原始RSVI构建代码：")
    print("  ", build_script)

    completed = subprocess.run(
        [
            sys.executable,
            str(build_script),
        ],
        cwd=str(build_script.parent),
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "原始RSVI构建代码运行失败，"
            f"返回代码：{completed.returncode}"
        )

    municipal_file = find_municipal_rsvi_file()

    if municipal_file is None:
        raise FileNotFoundError(
            "原始RSVI构建代码运行完成，但仍未找到：\n"
            "03_Russia_municipality_RSVI2018_population2019.csv"
        )

    print("原始RSVI构建完成，生成市政级RSVI表：")
    print("  ", municipal_file)

    return municipal_file, build_script


# ============================================================
# 7. 从市政级原始计算表重新计算主体方差
# ============================================================

def weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    weight_sum = float(
        np.sum(weights)
    )

    if (
        len(values) == 0
        or weight_sum <= 0
    ):
        return np.nan

    return float(
        np.sum(
            values * weights
        )
        / weight_sum
    )


def weighted_population_variance(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    """
    人口权重视为总体权重，分母使用sum(weights)。
    """
    if len(values) < 2:
        return np.nan

    weight_sum = float(
        np.sum(weights)
    )

    if weight_sum <= 0:
        return np.nan

    mean_value = weighted_mean(
        values,
        weights,
    )

    if not np.isfinite(mean_value):
        return np.nan

    return float(
        np.sum(
            weights
            * np.square(
                values - mean_value
            )
        )
        / weight_sum
    )


def calculate_region_sd(
    municipal_file: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    从市政单元RSVI与人口权重重新计算每个联邦主体的
    人口加权均值、人口加权方差和人口加权标准差。

    地图最终使用：
        RSVI_POP_WEIGHTED_SD_2018
    """
    raw = read_table(
        municipal_file
    )

    region_column = find_column(
        raw,
        REGION_COLUMN_CANDIDATES,
        "联邦主体名称",
    )
    municipality_column = find_column(
        raw,
        MUNICIPALITY_COLUMN_CANDIDATES,
        "市政单元名称",
        required=False,
    )
    rsvi_column = find_column(
        raw,
        RSVI_COLUMN_CANDIDATES,
        "市政单元RSVI",
    )
    population_column = find_column(
        raw,
        POPULATION_COLUMN_CANDIDATES,
        "市政单元2019年人口",
    )
    valid_column = find_column(
        raw,
        VALID_COLUMN_CANDIDATES,
        "VALID_RSVI",
        required=False,
    )
    match_key_column = find_column(
        raw,
        MATCH_KEY_COLUMN_CANDIDATES,
        "市政单元代码",
        required=False,
    )

    data = pd.DataFrame(
        {
            "REGION_ORIGINAL":
            raw[region_column]
            .astype(str)
            .str.strip(),

            "MUNICIPALITY":
            (
                raw[municipality_column]
                .astype(str)
                .str.strip()
                if municipality_column is not None
                else ""
            ),

            "RSVI_Z_2018":
            to_numeric(
                raw[rsvi_column]
            ),

            "POPULATION_2019":
            to_numeric(
                raw[population_column]
            ),
        }
    )

    if valid_column is not None:
        data["VALID_RSVI_FLAG"] = (
            to_numeric(
                raw[valid_column]
            )
        )
    else:
        data["VALID_RSVI_FLAG"] = np.nan

    if match_key_column is not None:
        data["MUNICIPALITY_KEY"] = (
            raw[match_key_column]
            .astype(str)
            .str.strip()
        )
    else:
        data["MUNICIPALITY_KEY"] = (
            data["MUNICIPALITY"]
        )

    data["JOIN_KEY"] = (
        data["REGION_ORIGINAL"]
        .map(canonical_region_name)
    )

    data["HAS_RSVI"] = (
        data["RSVI_Z_2018"]
        .notna()
    )
    data["HAS_POSITIVE_POPULATION"] = (
        data["POPULATION_2019"]
        .gt(0)
    )

    if (
        REQUIRE_VALID_RSVI_FLAG
        and valid_column is not None
    ):
        data["PASS_VALID_FLAG"] = (
            data["VALID_RSVI_FLAG"]
            .eq(1)
        )
    else:
        data["PASS_VALID_FLAG"] = True

    data["VALID_FOR_WEIGHTED_SD"] = (
        data["JOIN_KEY"].ne("")
        & data["HAS_RSVI"]
        & data["HAS_POSITIVE_POPULATION"]
        & data["PASS_VALID_FLAG"]
    )

    summary_records: list[dict[str, object]] = []

    for join_key, group in data.groupby(
        "JOIN_KEY",
        dropna=False,
        sort=True,
    ):
        if not join_key:
            continue

        region_names = (
            group["REGION_ORIGINAL"]
            .dropna()
            .astype(str)
        )

        region_name = (
            region_names.mode().iloc[0]
            if not region_names.empty
            else join_key
        )

        valid = group[
            group[
                "VALID_FOR_WEIGHTED_SD"
            ]
        ].copy()

        values = (
            valid["RSVI_Z_2018"]
            .to_numpy(dtype=float)
        )
        weights = (
            valid["POPULATION_2019"]
            .to_numpy(dtype=float)
        )

        weighted_mean_value = weighted_mean(
            values,
            weights,
        )

        weighted_variance_value = (
            weighted_population_variance(
                values,
                weights,
            )
        )

        weighted_sd_value = (
            float(
                np.sqrt(
                    weighted_variance_value
                )
            )
            if np.isfinite(
                weighted_variance_value
            )
            else np.nan
        )

        unweighted_sample_variance = (
            float(
                valid["RSVI_Z_2018"]
                .var(ddof=1)
            )
            if len(valid) >= 2
            else np.nan
        )

        total_population_positive = (
            group.loc[
                group[
                    "POPULATION_2019"
                ].gt(0),
                "POPULATION_2019",
            ].sum()
        )
        valid_population = (
            valid[
                "POPULATION_2019"
            ].sum()
        )

        population_coverage = (
            float(
                valid_population
                / total_population_positive
            )
            if total_population_positive > 0
            else np.nan
        )

        n_total = int(
            group[
                "MUNICIPALITY_KEY"
            ].nunique()
        )
        n_with_rsvi = int(
            group.loc[
                group["HAS_RSVI"],
                "MUNICIPALITY_KEY",
            ].nunique()
        )
        n_with_positive_population = int(
            group.loc[
                group[
                    "HAS_POSITIVE_POPULATION"
                ],
                "MUNICIPALITY_KEY",
            ].nunique()
        )
        n_valid = int(
            valid[
                "MUNICIPALITY_KEY"
            ].nunique()
        )

        can_calculate = (
            n_valid
            >= MIN_VALID_MUNICIPALITIES
            and np.isfinite(
                weighted_variance_value
            )
        )

        reasons: list[str] = []

        if n_total == 0:
            reasons.append(
                "没有市政单元记录"
            )
        if n_with_rsvi < MIN_VALID_MUNICIPALITIES:
            reasons.append(
                f"有效RSVI市政单元不足{MIN_VALID_MUNICIPALITIES}个"
            )
        if (
            n_with_positive_population
            < MIN_VALID_MUNICIPALITIES
        ):
            reasons.append(
                f"正人口市政单元不足{MIN_VALID_MUNICIPALITIES}个"
            )
        if n_valid < MIN_VALID_MUNICIPALITIES:
            reasons.append(
                f"RSVI与人口同时有效的市政单元不足"
                f"{MIN_VALID_MUNICIPALITIES}个"
            )
        if valid_population <= 0:
            reasons.append(
                "有效人口权重总和<=0"
            )

        summary_records.append(
            {
                "REGION": region_name,
                "JOIN_KEY": join_key,

                "N_MUNICIPALITIES_TOTAL": n_total,
                "N_MUNICIPALITIES_WITH_RSVI": n_with_rsvi,
                "N_MUNICIPALITIES_WITH_POSITIVE_POPULATION":
                    n_with_positive_population,
                "N_MUNICIPALITIES_VALID_FOR_SD":
                    n_valid,

                "VALID_MUNICIPAL_POPULATION_SUM":
                    valid_population,
                "TOTAL_POSITIVE_MUNICIPAL_POPULATION_SUM":
                    total_population_positive,
                "VALID_MUNICIPAL_POPULATION_COVERAGE":
                    population_coverage,

                "RSVI_POP_WEIGHTED_MEAN_2018":
                    weighted_mean_value,
                "RSVI_POP_WEIGHTED_VARIANCE_2018":
                    (
                        weighted_variance_value
                        if can_calculate
                        else np.nan
                    ),
                "RSVI_POP_WEIGHTED_SD_2018":
                    (
                        weighted_sd_value
                        if can_calculate
                        else np.nan
                    ),
                "RSVI_UNWEIGHTED_SAMPLE_VARIANCE_2018":
                    unweighted_sample_variance,

                "CAN_CALCULATE_WEIGHTED_SD":
                    int(can_calculate),
                "SD_MISSING_REASON":
                    (
                        ""
                        if can_calculate
                        else "; ".join(
                            dict.fromkeys(
                                reasons
                            )
                        )
                    ),
            }
        )

    region_summary = (
        pd.DataFrame(
            summary_records
        )
        .sort_values(
            "REGION"
        )
        .reset_index(drop=True)
    )

    municipal_diagnostic = (
        data.groupby(
            [
                "REGION_ORIGINAL",
                "JOIN_KEY",
            ],
            dropna=False,
        )
        .agg(
            N_ROWS=(
                "MUNICIPALITY_KEY",
                "size",
            ),
            N_UNIQUE_MUNICIPALITIES=(
                "MUNICIPALITY_KEY",
                "nunique",
            ),
            N_WITH_RSVI=(
                "HAS_RSVI",
                "sum",
            ),
            N_WITH_POSITIVE_POPULATION=(
                "HAS_POSITIVE_POPULATION",
                "sum",
            ),
            N_VALID_FOR_WEIGHTED_SD=(
                "VALID_FOR_WEIGHTED_SD",
                "sum",
            ),
            POPULATION_VALID_SUM=(
                "POPULATION_2019",
                lambda values:
                values[
                    values.gt(0)
                ].sum(),
            ),
        )
        .reset_index()
        .sort_values(
            "REGION_ORIGINAL"
        )
        .reset_index(drop=True)
    )

    print("市政级RSVI表字段：")
    print("  地区字段：", region_column)
    print("  市政字段：", municipality_column)
    print("  RSVI字段：", rsvi_column)
    print("  人口字段：", population_column)
    print("  有效标记字段：", valid_column)
    print("  市政代码字段：", match_key_column)

    print(
        "市政表包含的主体数量：",
        region_summary["JOIN_KEY"].nunique(),
    )
    print(
        "可计算人口加权标准差的主体数量：",
        int(
            region_summary[
                "CAN_CALCULATE_WEIGHTED_SD"
            ].sum()
        ),
    )

    return region_summary, municipal_diagnostic


# ============================================================
# 8. 地图读取和俄罗斯投影
# ============================================================

def extract_map_archive(
    archive_path: Path,
) -> Path:
    if not archive_path.exists():
        raise FileNotFoundError(
            "未找到俄罗斯ADM1地图压缩包：\n"
            f"{archive_path}"
        )

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with zipfile.ZipFile(
        archive_path,
        mode="r",
    ) as archive:
        archive.extractall(
            EXTRACT_DIR
        )

    supported_files: list[Path] = []

    for pattern in [
        "*.shp",
        "*.geojson",
        "*.json",
        "*.gpkg",
    ]:
        supported_files.extend(
            EXTRACT_DIR.rglob(
                pattern
            )
        )

    if not supported_files:
        raise FileNotFoundError(
            "地图压缩包中没有找到可读取的空间文件。"
        )

    def priority(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        score = 0

        if "rus" in name:
            score += 5
        if "adm1" in name:
            score += 5
        if "simplified" in name:
            score -= 4
        if path.suffix.lower() == ".shp":
            score += 3
        elif path.suffix.lower() == ".geojson":
            score += 2

        return (
            score,
            path.stat().st_size,
            path.name,
        )

    return max(
        supported_files,
        key=priority,
    )


def shift_negative_longitudes(
    geometry: object,
) -> object:
    if geometry is None:
        return geometry

    def shift_coordinates(
        x: object,
        y: object,
        z: object = None,
    ) -> tuple:
        x_array = np.asarray(
            x,
            dtype=float,
        )

        shifted_x = np.where(
            x_array < 0.0,
            x_array + 360.0,
            x_array,
        )

        if z is None:
            return shifted_x, y

        return shifted_x, y, z

    return shapely_transform(
        shift_coordinates,
        geometry,
    )


def project_russia_geometry(
    map_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    target_crs = CRS.from_user_input(
        RUSSIA_PROJECTED_CRS
    )

    if map_gdf.crs is None:
        map_gdf = map_gdf.set_crs(
            epsg=4326,
            allow_override=True,
        )

    source_crs = CRS.from_user_input(
        map_gdf.crs
    )

    if source_crs.is_geographic:
        shifted_geometries = [
            shift_negative_longitudes(
                geometry
            )
            for geometry in map_gdf.geometry
        ]

        source_over = CRS.from_proj4(
            "+proj=longlat +datum=WGS84 +over +type=crs"
        )

        try:
            transformer = Transformer.from_crs(
                source_over,
                target_crs,
                always_xy=True,
                force_over=True,
            )
        except TypeError:
            transformer = Transformer.from_crs(
                source_over,
                target_crs,
                always_xy=True,
            )

        projected_geometries = [
            shapely_transform(
                transformer.transform,
                geometry,
            )
            if (
                geometry is not None
                and not geometry.is_empty
            )
            else geometry
            for geometry in shifted_geometries
        ]

        return gpd.GeoDataFrame(
            pd.DataFrame(
                map_gdf.drop(
                    columns=[
                        map_gdf.geometry.name
                    ]
                )
            ),
            geometry=projected_geometries,
            crs=target_crs,
        )

    return map_gdf.to_crs(
        target_crs
    )


def load_map(
    map_path: Path,
) -> Tuple[gpd.GeoDataFrame, str]:
    print("正在读取俄罗斯ADM1地图：")
    print("  ", map_path)

    raw = gpd.read_file(
        map_path
    )

    map_name_column = find_column(
        raw,
        MAP_NAME_COLUMN_CANDIDATES,
        "地图地区名称",
    )

    raw = raw[
        raw.geometry.notna()
    ].copy()

    raw["MAP_REGION_NAME"] = (
        raw[map_name_column]
        .astype(str)
        .str.strip()
    )
    raw["JOIN_KEY"] = (
        raw["MAP_REGION_NAME"]
        .map(canonical_region_name)
    )

    # 修复无效几何
    fixed_geometries = []

    for geometry in raw.geometry:
        if (
            geometry is not None
            and not geometry.is_empty
            and not geometry.is_valid
        ):
            fixed_geometries.append(
                geometry.buffer(0)
            )
        else:
            fixed_geometries.append(
                geometry
            )

    raw = gpd.GeoDataFrame(
        pd.DataFrame(
            raw.drop(
                columns=[
                    raw.geometry.name
                ]
            )
        ),
        geometry=fixed_geometries,
        crs=raw.crs,
    )

    # 不使用dissolve，避免pandas 3兼容性问题
    records: list[dict[str, object]] = []

    for join_key, group in raw.groupby(
        "JOIN_KEY",
        sort=True,
        dropna=False,
    ):
        geometries = [
            geometry
            for geometry in group.geometry
            if (
                geometry is not None
                and not geometry.is_empty
            )
        ]

        if not geometries:
            continue

        records.append(
            {
                "JOIN_KEY": join_key,
                "MAP_REGION_NAME":
                    group[
                        "MAP_REGION_NAME"
                    ].iloc[0],
                "geometry":
                    unary_union(
                        geometries
                    ),
            }
        )

    map_gdf = gpd.GeoDataFrame(
        pd.DataFrame(
            records
        ),
        geometry="geometry",
        crs=raw.crs,
    )

    map_gdf = project_russia_geometry(
        map_gdf
    )

    print(
        "俄罗斯ADM1地图单元数量：",
        len(map_gdf),
    )

    return map_gdf, str(map_name_column)


# ============================================================
# 9. 地图与方差连接
# ============================================================

def merge_map_and_sd(
    map_gdf: gpd.GeoDataFrame,
    region_sd: pd.DataFrame,
) -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
    geometry_column = (
        map_gdf.geometry.name
    )
    original_crs = map_gdf.crs

    map_table = pd.DataFrame(
        map_gdf.reset_index(
            drop=True
        ).copy()
    )
    metric_table = pd.DataFrame(
        region_sd.reset_index(
            drop=True
        ).copy()
    )

    merged_table = pd.merge(
        map_table,
        metric_table,
        on="JOIN_KEY",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    merged = gpd.GeoDataFrame(
        merged_table,
        geometry=geometry_column,
        crs=original_crs,
    )

    map_keys = set(
        map_gdf["JOIN_KEY"]
    )
    metric_keys = set(
        region_sd["JOIN_KEY"]
    )

    diagnostic_records: list[
        dict[str, object]
    ] = []

    for _, row in merged.iterrows():
        value = row.get(
            MAP_VALUE_COLUMN,
            np.nan,
        )

        if pd.notna(value):
            continue

        if row["JOIN_KEY"] not in metric_keys:
            reason = (
                "地图主体在市政级RSVI表中没有匹配记录"
            )
            diagnostic_type = (
                "地图有、RSVI市政表无"
            )
        else:
            reason = str(
                row.get(
                    "SD_MISSING_REASON",
                    "",
                )
            ).strip()

            if not reason:
                reason = (
                    "主体存在，但人口加权标准差为空"
                )

            diagnostic_type = (
                "主体存在但标准差不可计算"
            )

        diagnostic_records.append(
            {
                "TYPE": diagnostic_type,
                "MAP_REGION_NAME":
                    row.get(
                        "MAP_REGION_NAME",
                        "",
                    ),
                "REGION":
                    row.get(
                        "REGION",
                        "",
                    ),
                "JOIN_KEY":
                    row.get(
                        "JOIN_KEY",
                        "",
                    ),
                "REASON": reason,
                "N_MUNICIPALITIES_TOTAL":
                    row.get(
                        "N_MUNICIPALITIES_TOTAL",
                        np.nan,
                    ),
                "N_MUNICIPALITIES_VALID_FOR_SD":
                    row.get(
                        "N_MUNICIPALITIES_VALID_FOR_SD",
                        np.nan,
                    ),
            }
        )

    # 指标表存在但地图没有
    region_name_lookup = (
        region_sd.set_index(
            "JOIN_KEY"
        )["REGION"].to_dict()
    )

    for key in sorted(
        metric_keys - map_keys
    ):
        diagnostic_records.append(
            {
                "TYPE": "RSVI市政表有、地图无",
                "MAP_REGION_NAME": "",
                "REGION":
                    region_name_lookup.get(
                        key,
                        "",
                    ),
                "JOIN_KEY": key,
                "REASON":
                    "统计数据中存在该主体，但当前geoBoundaries ADM1地图没有对应边界",
                "N_MUNICIPALITIES_TOTAL":
                    region_sd.loc[
                        region_sd[
                            "JOIN_KEY"
                        ].eq(key),
                        "N_MUNICIPALITIES_TOTAL",
                    ].iloc[0],
                "N_MUNICIPALITIES_VALID_FOR_SD":
                    region_sd.loc[
                        region_sd[
                            "JOIN_KEY"
                        ].eq(key),
                        "N_MUNICIPALITIES_VALID_FOR_SD",
                    ].iloc[0],
            }
        )

    diagnostic = pd.DataFrame(
        diagnostic_records
    )

    matched = int(
        merged[
            MAP_VALUE_COLUMN
        ].notna().sum()
    )

    print(
        "成功匹配并具有RSVI人口加权标准差的地图主体："
        f"{matched}/{len(merged)}"
    )

    return merged, diagnostic


# ============================================================
# 10. 外边界绘制
# ============================================================

def collect_line_segments(
    geometry: object,
) -> list[np.ndarray]:
    segments: list[np.ndarray] = []

    if geometry is None:
        return segments

    if getattr(
        geometry,
        "is_empty",
        True,
    ):
        return segments

    if isinstance(
        geometry,
        LineString,
    ):
        coordinates = np.asarray(
            geometry.coords,
            dtype=float,
        )

        if len(coordinates) >= 2:
            segments.append(
                coordinates
            )

        return segments

    if isinstance(
        geometry,
        MultiLineString,
    ):
        for part in geometry.geoms:
            segments.extend(
                collect_line_segments(
                    part
                )
            )
        return segments

    if isinstance(
        geometry,
        GeometryCollection,
    ):
        for part in geometry.geoms:
            segments.extend(
                collect_line_segments(
                    part
                )
            )
        return segments

    boundary = getattr(
        geometry,
        "boundary",
        None,
    )

    if (
        boundary is not None
        and boundary is not geometry
    ):
        segments.extend(
            collect_line_segments(
                boundary
            )
        )

    return segments


def draw_outer_boundary(
    ax: plt.Axes,
    geometries: Iterable[object],
) -> None:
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

    line_segments = collect_line_segments(
        country_geometry.boundary
    )

    if not line_segments:
        return

    ax.add_collection(
        LineCollection(
            line_segments,
            colors=OUTER_EDGE_COLOR,
            linewidths=OUTER_EDGE_WIDTH,
            zorder=4,
        )
    )


# ============================================================
# 11. 绘图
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
            "所有主体的RSVI标准差均为空，无法绘图。"
        )

    if COLOR_MIN is not None:
        vmin = float(
            COLOR_MIN
        )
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
        vmax = float(
            COLOR_MAX
        )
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

    if (
        not np.isfinite(vmin)
        or not np.isfinite(vmax)
    ):
        raise RuntimeError(
            f"颜色范围无效：vmin={vmin}, vmax={vmax}"
        )

    if vmax <= vmin:
        delta = (
            abs(vmin) * 0.05
            if vmin != 0
            else 1.0
        )
        vmin -= delta
        vmax += delta

    return vmin, vmax


def build_color_scale(
    values: pd.Series,
) -> Tuple[
    Normalize,
    object,
    np.ndarray,
]:
    """
    使用固定色标范围和固定三个主刻度：
        0.3, 0.9, 1.5

    这样可与前面美国热力图的简洁色标风格保持一致。
    即使真实数据范围略小于或略大于该范围，
    仍统一按固定色标输出，便于跨图比较。
    """
    raw_vmin, raw_vmax = determine_color_limits(
        values
    )

    vmin = float(
        FIXED_COLORBAR_VMIN
    )
    vmax = float(
        FIXED_COLORBAR_VMAX
    )
    ticks = np.asarray(
        FIXED_COLORBAR_TICKS,
        dtype=float,
    )

    norm = Normalize(
        vmin=vmin,
        vmax=vmax,
        clip=True,
    )
    cmap = plt.get_cmap(
        COLOR_MAP
    )

    print(
        "俄罗斯地图颜色范围："
        f"真实数据 {raw_vmin:.6f}–{raw_vmax:.6f}；"
        f"固定绘图范围 {vmin:.3f}–{vmax:.3f}；"
        f"固定主刻度 "
        f"{[round(float(value), COLORBAR_DECIMALS) for value in ticks]}"
    )

    return norm, cmap, ticks


def save_simple_figure(
    fig: plt.Figure,
    png_path: Path,
    pdf_path: Path,
    svg_path: Optional[Path] = None,
    pad_inches: float = 0.04,
) -> None:
    fig.savefig(
        png_path,
        dpi=SAVE_DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=pad_inches,
    )
    fig.savefig(
        pdf_path,
        dpi=SAVE_DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=pad_inches,
    )

    if (
        OUTPUT_SVG
        and svg_path is not None
    ):
        fig.savefig(
            svg_path,
            dpi=SAVE_DPI,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=pad_inches,
        )


def draw_map_only(
    merged: gpd.GeoDataFrame,
    norm: Normalize,
    cmap: object,
) -> None:
    """
    只输出俄罗斯地图主体：
    - 不把色标嵌入地图；
    - 不保留下方长说明；
    - 填色层和边界层分开绘制；
    - 整体样式与美国地图保持一致。
    """
    plot_data = merged.copy()

    fig, ax = plt.subplots(
        figsize=MAP_FIGURE_SIZE,
        facecolor="white",
    )

    missing = plot_data.loc[
        plot_data[MAP_VALUE_COLUMN].isna()
    ].copy()
    valid = plot_data.loc[
        plot_data[MAP_VALUE_COLUMN].notna()
    ].copy()

    if not missing.empty:
        missing.plot(
            ax=ax,
            color=MISSING_COLOR,
            edgecolor="none",
            rasterized=RASTERIZE_FILL_LAYER,
            zorder=1,
        )

    if not valid.empty:
        valid.plot(
            ax=ax,
            column=MAP_VALUE_COLUMN,
            cmap=cmap,
            norm=norm,
            edgecolor="none",
            rasterized=RASTERIZE_FILL_LAYER,
            zorder=2,
        )

    plot_data.boundary.plot(
        ax=ax,
        color=INTERNAL_EDGE_COLOR,
        linewidth=INTERNAL_EDGE_WIDTH,
        zorder=3,
    )

    draw_outer_boundary(
        ax=ax,
        geometries=plot_data.geometry,
    )

    if DRAW_REGION_LABELS:
        points = (
            valid.geometry
            .representative_point()
        )

        for name, point in zip(
            valid["MAP_REGION_NAME"],
            points,
        ):
            label = str(name)

            if len(label) > 18:
                label = label[:17] + "…"

            ax.text(
                point.x,
                point.y,
                label,
                ha="center",
                va="center",
                fontsize=LABEL_FONT_SIZE,
                color="black",
                zorder=5,
            )

    ax.set_title(
        FIGURE_TITLE,
        fontsize=15.0,
        fontweight="bold",
        pad=10,
    )
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    min_x, min_y, max_x, max_y = (
        plot_data.total_bounds
    )

    x_margin = (
        max_x - min_x
    ) * 0.018
    y_margin = (
        max_y - min_y
    ) * 0.030

    ax.set_xlim(
        min_x - x_margin,
        max_x + x_margin,
    )
    ax.set_ylim(
        min_y - y_margin,
        max_y + y_margin,
    )

    save_simple_figure(
        fig=fig,
        png_path=OUTPUT_MAP_PNG,
        pdf_path=OUTPUT_MAP_PDF,
        svg_path=OUTPUT_MAP_SVG,
        pad_inches=0.05,
    )
    plt.close(fig)

    print("俄罗斯地图主体已保存：")
    print("  PNG：", OUTPUT_MAP_PNG)
    print("  PDF：", OUTPUT_MAP_PDF)

    if OUTPUT_SVG:
        print("  SVG：", OUTPUT_MAP_SVG)


def draw_colorbar_only(
    norm: Normalize,
    cmap: object,
    ticks: np.ndarray,
) -> None:
    """
    单独输出水平色标，只保留3个主刻度。
    """
    fig = plt.figure(
        figsize=COLORBAR_FIGURE_SIZE,
        facecolor="white",
    )
    cax = fig.add_axes([
        0.08,
        0.48,
        0.84,
        0.24,
    ])

    scalar_mappable = ScalarMappable(
        norm=norm,
        cmap=cmap,
    )
    scalar_mappable.set_array([])

    colorbar = fig.colorbar(
        scalar_mappable,
        cax=cax,
        orientation="horizontal",
    )

    colorbar.set_label(
        COLORBAR_LABEL,
        fontsize=11,
        labelpad=5,
    )
    colorbar.set_ticks(
        ticks
    )
    colorbar.set_ticklabels([
        f"{float(value):.{COLORBAR_DECIMALS}f}"
        for value in ticks
    ])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(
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
    colorbar.outline.set_linewidth(
        0.8
    )

    save_simple_figure(
        fig=fig,
        png_path=OUTPUT_COLORBAR_PNG,
        pdf_path=OUTPUT_COLORBAR_PDF,
        svg_path=OUTPUT_COLORBAR_SVG,
        pad_inches=0.03,
    )
    plt.close(fig)

    print("俄罗斯色标已保存：")
    print("  PNG：", OUTPUT_COLORBAR_PNG)
    print("  PDF：", OUTPUT_COLORBAR_PDF)

    if OUTPUT_SVG:
        print("  SVG：", OUTPUT_COLORBAR_SVG)


def draw_heatmap(
    merged: gpd.GeoDataFrame,
) -> None:
    """
    将原来的一张“地图+下方色标”拆成两部分：
    1. 仅地图；
    2. 仅色标。
    """
    norm, cmap, ticks = build_color_scale(
        merged[MAP_VALUE_COLUMN]
    )

    draw_map_only(
        merged=merged,
        norm=norm,
        cmap=cmap,
    )
    draw_colorbar_only(
        norm=norm,
        cmap=cmap,
        ticks=ticks,
    )


# ============================================================
# 12. 保存结果
# ============================================================

def save_outputs(
    region_sd: pd.DataFrame,
    municipal_diagnostic: pd.DataFrame,
    merged: gpd.GeoDataFrame,
    diagnostic: pd.DataFrame,
    municipal_file: Path,
    build_script: Optional[Path],
    map_path: Path,
    map_name_column: str,
) -> None:
    region_sd.to_csv(
        OUTPUT_REGION_SD,
        index=False,
        encoding="utf-8-sig",
        float_format="%.10f",
    )

    export_columns = [
        column
        for column in [
            "MAP_REGION_NAME",
            "REGION",
            "JOIN_KEY",
            "N_MUNICIPALITIES_TOTAL",
            "N_MUNICIPALITIES_VALID_FOR_SD",
            "VALID_MUNICIPAL_POPULATION_COVERAGE",
            "RSVI_POP_WEIGHTED_MEAN_2018",
            "RSVI_POP_WEIGHTED_VARIANCE_2018",
            "RSVI_POP_WEIGHTED_SD_2018",
            "CAN_CALCULATE_WEIGHTED_SD",
            "SD_MISSING_REASON",
        ]
        if column in merged.columns
    ]

    merged[
        export_columns
    ].to_csv(
        OUTPUT_MAP_MERGED,
        index=False,
        encoding="utf-8-sig",
        float_format="%.10f",
    )

    diagnostic.to_csv(
        OUTPUT_DIAGNOSTIC,
        index=False,
        encoding="utf-8-sig",
    )

    municipal_diagnostic.to_csv(
        OUTPUT_MUNICIPAL_DIAGNOSTIC,
        index=False,
        encoding="utf-8-sig",
        float_format="%.10f",
    )

    valid = region_sd[
        "RSVI_POP_WEIGHTED_SD_2018"
    ].dropna()

    gray_map_count = int(
        merged[
            MAP_VALUE_COLUMN
        ].isna().sum()
    )

    info_lines = [
        "俄罗斯联邦主体内部RSVI人口加权标准差热力图",
        "=" * 74,
        "",
        f"脚本目录：{SCRIPT_DIR}",
        f"项目目录：{PROJECT_DIR}",
        f"市政级RSVI输入表：{municipal_file}",
        (
            f"本次自动运行的RSVI构建代码：{build_script}"
            if build_script is not None
            else "本次未重新运行RSVI构建代码，直接读取已有市政级RSVI表。"
        ),
        f"地图文件：{map_path}",
        f"地图名称字段：{map_name_column}",
        "",
        "标准差定义：",
        (
            "RSVI_POP_WEIGHTED_SD_2018 = sqrt("
            "sum(pop_i * (RSVI_i - weighted_mean)^2) / sum(pop_i))"
        ),
        "",
        f"最低有效市政单元数：{MIN_VALID_MUNICIPALITIES}",
        f"市政表中的主体数：{len(region_sd)}",
        (
            "可计算人口加权标准差的主体数："
            f"{region_sd['CAN_CALCULATE_WEIGHTED_SD'].sum()}"
        ),
        f"地图ADM1单元数：{len(merged)}",
        (
            "地图中成功着色主体数："
            f"{merged[MAP_VALUE_COLUMN].notna().sum()}"
        ),
        f"地图中灰色主体数：{gray_map_count}",
        (
            f"标准差最小值：{valid.min():.10f}"
            if not valid.empty
            else "标准差最小值：NA"
        ),
        (
            f"标准差最大值：{valid.max():.10f}"
            if not valid.empty
            else "标准差最大值：NA"
        ),
        "",
        "注意：",
        "- 本地图不使用COVID固定78主体筛选。",
        "- 有RSVI标准差的主体均应着色，即使其疫情数据未通过质量筛选。",
        "- 灰色只表示市政级RSVI或人口资料不足，或地图名称仍未匹配。",
        "- Moscow与Moscow Oblast必须分开。",
        "- Saint Petersburg与Leningrad Oblast必须分开。",
        "- Republic of Crimea若存在于统计表但地图边界不存在，会记录在诊断表中。",
    ]

    OUTPUT_INFO.write_text(
        "\n".join(
            info_lines
        ),
        encoding="utf-8-sig",
    )


# ============================================================
# 13. 主程序
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "俄罗斯联邦主体内部RSVI人口加权标准差热力图"
    )
    print("=" * 78)
    print("脚本目录：", SCRIPT_DIR)
    print("项目目录：", PROJECT_DIR)
    print("地图压缩包：", MAP_ZIP)

    # 1. 获取市政级RSVI表；缺失时由原始构建代码生成
    (
        municipal_file,
        build_script,
    ) = ensure_municipal_rsvi_file()

    # 2. 从每个市政单元重新计算主体内部标准差
    (
        region_sd,
        municipal_diagnostic,
    ) = calculate_region_sd(
        municipal_file
    )

    # 3. 读取地图
    map_path = extract_map_archive(
        MAP_ZIP
    )
    map_gdf, map_name_column = (
        load_map(
            map_path
        )
    )

    # 4. 连接地图和重新计算的标准差
    merged, diagnostic = (
        merge_map_and_sd(
            map_gdf,
            region_sd,
        )
    )

    # 5. 绘图
    draw_heatmap(
        merged
    )

    # 6. 保存结果和诊断
    save_outputs(
        region_sd=region_sd,
        municipal_diagnostic=(
            municipal_diagnostic
        ),
        merged=merged,
        diagnostic=diagnostic,
        municipal_file=municipal_file,
        build_script=build_script,
        map_path=map_path,
        map_name_column=map_name_column,
    )

    if DELETE_EXTRACTED_MAP_AFTER_RUN:
        shutil.rmtree(
            EXTRACT_DIR,
            ignore_errors=True,
        )

    print("\n运行完成。")
    print(
        "重新计算的主体标准差表：",
        OUTPUT_REGION_SD,
    )
    print(
        "地图与标准差合并表：",
        OUTPUT_MAP_MERGED,
    )
    print(
        "灰色地区诊断：",
        OUTPUT_DIAGNOSTIC,
    )
    print(
        "市政数据地区汇总诊断：",
        OUTPUT_MUNICIPAL_DIAGNOSTIC,
    )
    print(
        "运行说明：",
        OUTPUT_INFO,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(error)
        raise
