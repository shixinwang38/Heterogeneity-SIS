# -*- coding: utf-8 -*-
"""
SVI标准差8图 + SVI均值4图整合输出（方案A，更保险版）
=======================================================

本版增加以下保护：
1. 自动定位原始脚本：在整个US-realdata项目内递归搜索，并支持手动指定完整路径。
2. 自动定位“日原数据”中的 COUNTY_INFO.csv 和 NYT 县级疫情文件。
3. 强制使用总体社会脆弱性指标 SVI_TOTAL。
4. 原始四个脚本的中间输出重定向到本程序目录，不覆盖旧结果。
5. 县级疫情异质性部分恢复“统一州名单”筛选流程。
6. 运行前检查12张图所需字段、有效州数量和重复州。
7. 自动输出源脚本、数据路径、图标题与文件名清单。

输出方案：
- SVI标准差：8张单图 + 2个2×2总图；X轴主刻度固定0.1、0.2、0.3。
- SVI均值：4张单图 + 1个2×2总图；X轴自动生成3个主刻度。
- Y轴每图自动生成3个主刻度，主刻度之间保留小刻度线；刻度值不变，仅在最外侧主刻度之外增加3%空白；自动步长增加3和4，避免27左右的间隔直接跳到50。
- X、Y轴均留空白，刻度向内，去掉网格。
- PNG与PDF同时输出。
- 配色：播种=绿色、暴发=橙色、峰值=红色、峰后=深红色。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import importlib.util
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FixedFormatter

try:
    from scipy import stats
except Exception:
    stats = None


# ============================================================
# 0. 路径与输出目录
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "整合散点图_SVI标准差8图_SVI均值4图_12图Y轴参数可调_去标签_拟合线增强版"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STD_DIR = OUTPUT_DIR / "01_SVI标准差_8图"
STD_DIR.mkdir(exist_ok=True)
STD_SINGLE_DIR = STD_DIR / "03_单独图"
STD_SINGLE_DIR.mkdir(exist_ok=True)

MEAN_DIR = OUTPUT_DIR / "02_SVI均值_4图"
MEAN_DIR.mkdir(exist_ok=True)
MEAN_SINGLE_DIR = MEAN_DIR / "02_单独图"
MEAN_SINGLE_DIR.mkdir(exist_ok=True)

CSV_DIR = OUTPUT_DIR / "00_运行检查与中间指标"
CSV_DIR.mkdir(exist_ok=True)


# ============================================================
# 1. 更保险的脚本与数据定位
# ============================================================

SOURCE_PATHS: Dict[str, Path] = {}
DATA_PATHS: Dict[str, object] = {}

# Y轴上下额外留白比例
Y_AXIS_OUTER_MARGIN_FRACTION = 0.03

# ------------------------------------------------------------
# 可选：手动指定5个依赖脚本的完整路径
# ------------------------------------------------------------
# 正常情况下保持 None，程序会在整个 US-realdata 项目内递归搜索。
# 若你的文件放置特别特殊，可直接写完整路径，例如：
#
# MANUAL_SOURCE_FILES = {
#     "shared": Path(r"C:\\pycharm\\US-realdata\\日数据\\数据处理\\svi_unified_state_cohort(7).py"),
#     "mod01": None,
#     "mod02": None,
#     "mod03": None,
#     "mod04": None,
# }
MANUAL_SOURCE_FILES: Dict[str, Optional[Path]] = {
    "shared": _COUNTRY_DIR / "code/analysis/svi_unified_state_cohort.py",
    "mod01": _COUNTRY_DIR / "code/analysis/calculate_usa_stage_rates.py",
    "mod02": _COUNTRY_DIR / "code/analysis/calculate_usa_county_heterogeneity.py",
    "mod03": _COUNTRY_DIR / "code/analysis/calculate_usa_onset_delay.py",
    "mod04": _COUNTRY_DIR / "code/analysis/calculate_usa_seed_peak.py",
}


def detect_project_root() -> Path:
    """
    从当前脚本目录向上寻找名为 US-realdata 的项目根目录。

    例如当前脚本位于：
        C:/pycharm/US-realdata/日数据/绘图版

    则返回：
        C:/pycharm/US-realdata
    """
    current = BASE_DIR.resolve()

    for candidate in [current, *current.parents]:
        if candidate.name.lower() == "us-realdata":
            return candidate

    # 没有找到固定项目名时，回退到脚本目录的上两级。
    if len(BASE_DIR.parents) >= 2:
        return BASE_DIR.parents[1].resolve()

    return BASE_DIR.parent.resolve()


PROJECT_ROOT = _COUNTRY_DIR


SOURCE_SPECS = {
    "shared": {
        "alias": "svi_unified_state_cohort",
        "preferred_names": [
            "svi_unified_state_cohort.py",
            "svi_unified_state_cohort(7).py",
            "svi_unified_state_cohort(6).py",
            "svi_unified_state_cohort(5).py",
        ],
        "patterns": ["svi_unified_state_cohort*.py"],
        "required": [
            "UnifiedScreeningConfig",
            "build_unified_state_cohort",
            "save_unified_state_cohort",
        ],
    },
    "mod01": {
        "alias": "mod01_bc",
        "preferred_names": [
            "calculate_usa_stage_rates.py",
            "01_BC双图版_州名单统一_BC窗口0到27天(8).py",
            "01_BC双图版_州名单统一_BC窗口0到27天(7).py",
        ],
        "patterns": [
            "01_BC双图版_州名单统一_BC窗口0到27天*.py",
            "01_BC双图版_州名单统一*.py",
        ],
        "required": [
            "load_county_info",
            "load_daily_cases",
            "prepare_county_day_panel",
            "build_state_metrics",
            "EARLY_METRIC_COL",
            "LATE_METRIC_COL",
            "PEAK_SEARCH_START",
            "PEAK_SEARCH_END",
            "MIN_COUNTIES",
        ],
    },
    "mod02": {
        "alias": "mod02_heterogeneity",
        "preferred_names": [
            "calculate_usa_county_heterogeneity.py",
            "02_县级疫情异质性版_州名单统一(9).py",
            "02_县级疫情异质性版_州名单统一(8).py",
        ],
        "patterns": ["02_县级疫情异质性版_州名单统一*.py"],
        "required": [
            "load_county_info",
            "load_daily_cases",
            "build_county_day_panel",
            "build_state_daily",
            "detect_state_waves",
            "build_county_metrics",
            "build_state_heterogeneity_metrics",
            "PEAK_SEARCH_START",
            "PEAK_SEARCH_END",
            "MIN_COUNTIES",
        ],
    },
    "mod03": {
        "alias": "mod03_seed_corrected",
        "preferred_names": [
            "calculate_usa_onset_delay.py",
            "03_播种校正双图版_州名单统一(9).py",
            "03_播种校正双图版_州名单统一(8).py",
        ],
        "patterns": ["03_播种校正双图版_州名单统一*.py"],
        "required": [
            "load_county_info",
            "load_daily_cases",
            "prepare_county_day_panel",
            "build_state_tables",
            "build_state_metrics",
            "PEAK_SEARCH_START",
            "PEAK_SEARCH_END",
            "MIN_COUNTIES",
        ],
    },
    "mod04": {
        "alias": "mod04_seed_peak",
        "preferred_names": [
            "calculate_usa_seed_peak.py",
            "04_州级播种峰值版_州名单统一_不筛选峰后终点(8).py",
            "04_州级播种峰值版_州名单统一_不筛选峰后终点(7).py",
        ],
        "patterns": [
            "04_州级播种峰值版_州名单统一_不筛选峰后终点*.py",
        ],
        "required": [
            "load_county_info",
            "load_daily_cases",
            "prepare_county_day_panel",
            "build_state_tables",
            "build_state_metrics",
            "PEAK_SEARCH_START",
            "PEAK_SEARCH_END",
            "MIN_COUNTIES",
        ],
    },
}


def candidate_roots() -> List[Path]:
    """
    返回优先级较高的常用目录。

    注意：这只是快速搜索目录。
    如果这里没有找到，后面还会递归搜索整个 PROJECT_ROOT。
    """
    roots: List[Path] = []

    def add(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return

        if resolved.exists() and resolved not in roots:
            roots.append(resolved)

    add(BASE_DIR)
    add(BASE_DIR.parent)
    add(PROJECT_ROOT)

    common_relative_dirs = [
        "日数据",
        "日数据/绘图版",
        "日数据/50州日处理",
        "日数据/数据处理",
        "日数据/处理代码",
        "50州日处理",
        "数据处理",
        "预处理数据",
        "全国数据",
    ]

    for relative in common_relative_dirs:
        add(PROJECT_ROOT / relative)

    return roots


def is_safe_source_candidate(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".py":
        return False

    resolved = path.resolve()

    if resolved == Path(__file__).resolve():
        return False

    blocked_terms = [
        "整合散点图",
        "更保险版",
        "递归搜索修正版",
        "__pycache__",
        ".venv",
        "venv",
        "site-packages",
        ".git",
    ]

    return not any(
        term in str(resolved)
        for term in blocked_terms
    )


def source_version_score(path: Path) -> Tuple[int, int, float]:
    same_dir = int(
        path.parent.resolve()
        == BASE_DIR.resolve()
    )
    in_process_dir = int(
        "50州日处理" in path.parts
    )

    match = re.search(
        r"\((\d+)\)(?=\.py$)",
        path.name,
    )
    version = int(match.group(1)) if match else 0

    try:
        modified = path.stat().st_mtime
    except OSError:
        modified = 0.0

    return (
        same_dir * 100
        + in_process_dir * 30
        + version,
        version,
        modified,
    )


def collect_candidates(
    patterns: Sequence[str],
) -> List[Path]:
    """
    分两步搜索：

    1. 在常用目录中快速 glob；
    2. 若有需要，在整个 US-realdata 项目根目录下递归 rglob。

    因此依赖脚本放在“日数据/数据处理”“日数据/其他文件夹”
    等任意子目录中，也可以被发现。
    """
    found: Dict[str, Path] = {}

    # 第一步：常用目录快速搜索
    for root in candidate_roots():
        for pattern in patterns:
            try:
                iterator = root.glob(pattern)
            except OSError:
                continue

            for path in iterator:
                if is_safe_source_candidate(path):
                    found[str(path.resolve())] = path.resolve()

    # 第二步：递归搜索整个项目根目录
    if PROJECT_ROOT.exists():
        for pattern in patterns:
            try:
                iterator = PROJECT_ROOT.rglob(pattern)
            except OSError:
                continue

            for path in iterator:
                if is_safe_source_candidate(path):
                    found[str(path.resolve())] = path.resolve()

    return list(found.values())


def resolve_source_script(key: str) -> Path:
    spec = SOURCE_SPECS[key]

    # --------------------------------------------------------
    # 0. 用户手动指定的完整路径优先级最高
    # --------------------------------------------------------
    manual_path = MANUAL_SOURCE_FILES.get(key)

    if manual_path is not None:
        manual_path = Path(manual_path).expanduser()

        if not manual_path.exists():
            raise FileNotFoundError(
                f"手动指定的源脚本不存在：{key}\n"
                f"{manual_path}"
            )

        if not is_safe_source_candidate(manual_path):
            raise ValueError(
                f"手动指定的文件不是可用Python脚本：{manual_path}"
            )

        return manual_path.resolve()

    # --------------------------------------------------------
    # 1. 先在常用目录查精确文件名
    # --------------------------------------------------------
    for root in candidate_roots():
        for filename in spec["preferred_names"]:
            candidate = root / filename

            if is_safe_source_candidate(candidate):
                return candidate.resolve()

    # --------------------------------------------------------
    # 2. 再在整个项目中递归查精确文件名
    # --------------------------------------------------------
    for filename in spec["preferred_names"]:
        try:
            iterator = PROJECT_ROOT.rglob(filename)
        except OSError:
            iterator = []

        exact_candidates = [
            path.resolve()
            for path in iterator
            if is_safe_source_candidate(path)
        ]

        if exact_candidates:
            exact_candidates.sort(
                key=source_version_score,
                reverse=True,
            )
            return exact_candidates[0]

    # --------------------------------------------------------
    # 3. 最后按通配符递归查找
    # --------------------------------------------------------
    candidates = collect_candidates(
        spec["patterns"]
    )

    if not candidates:
        raise FileNotFoundError(
            f"无法找到源脚本：{key}\n"
            f"项目根目录：{PROJECT_ROOT}\n"
            f"尝试文件名：{spec['preferred_names']}\n"
            f"尝试模式：{spec['patterns']}\n"
            f"已递归搜索整个项目目录。\n\n"
            "解决办法之一：\n"
            "1. 将该脚本复制到当前绘图版文件夹；或\n"
            "2. 在代码顶部 MANUAL_SOURCE_FILES 中填写其完整路径。"
        )

    candidates.sort(
        key=source_version_score,
        reverse=True,
    )

    selected = candidates[0]

    print(
        f"自动找到依赖脚本 {key}：{selected}"
    )

    return selected


def load_module(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        alias,
        str(path),
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"无法建立模块加载器：{path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module

    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise RuntimeError(
            f"加载源脚本失败：{path}\n"
            f"原始错误："
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return module


def validate_module(key: str, module) -> None:
    required = SOURCE_SPECS[key]["required"]

    missing = [
        name
        for name in required
        if not hasattr(module, name)
    ]

    if missing:
        raise AttributeError(
            f"源脚本版本不兼容："
            f"{SOURCE_PATHS[key]}\n"
            f"缺少以下函数或参数："
            f"{missing}"
        )


def load_project_modules():
    modules: Dict[str, object] = {}

    for key in (
        "shared",
        "mod01",
        "mod02",
        "mod03",
        "mod04",
    ):
        path = resolve_source_script(key)
        SOURCE_PATHS[key] = path

        alias = SOURCE_SPECS[key]["alias"]
        module = load_module(
            alias,
            path,
        )
        validate_module(
            key,
            module,
        )
        modules[key] = module

    return modules


def find_data_file(
    filename: str,
) -> Optional[Path]:
    """
    优先在“日原数据”中查找；若没有，再递归搜索整个项目。
    """
    candidates: List[Path] = []

    # 常用路径优先
    preferred_paths = [
        PROJECT_ROOT / "日数据" / "日原数据" / filename,
        PROJECT_ROOT / "日原数据" / filename,
        BASE_DIR.parent / "日原数据" / filename,
        BASE_DIR / filename,
    ]

    for candidate in preferred_paths:
        if candidate.exists() and candidate.is_file():
            candidates.append(candidate.resolve())

    # 整个项目递归搜索
    try:
        iterator = PROJECT_ROOT.rglob(filename)
    except OSError:
        iterator = []

    for path in iterator:
        if not path.is_file():
            continue

        blocked_terms = [
            "整合散点图",
            "__pycache__",
            ".venv",
            "venv",
            "site-packages",
        ]

        if any(
            term in str(path)
            for term in blocked_terms
        ):
            continue

        candidates.append(path.resolve())

    if not candidates:
        return None

    def score(path: Path) -> Tuple[int, int, float]:
        in_daily_raw = int(
            path.parent.name == "日原数据"
            and "日数据" in path.parts
        )
        in_raw = int(
            path.parent.name == "日原数据"
        )

        try:
            modified = path.stat().st_mtime
        except OSError:
            modified = 0.0

        return (
            in_daily_raw,
            in_raw,
            modified,
        )

    unique_candidates = list(
        {
            str(path): path
            for path in candidates
        }.values()
    )

    unique_candidates.sort(
        key=score,
        reverse=True,
    )

    selected = unique_candidates[0]

    print(
        f"自动找到数据文件 {filename}：{selected}"
    )

    return selected


def resolve_data_files() -> Dict[str, object]:
    county_info = find_data_file(
        "COUNTY_INFO.csv"
    )

    if county_info is None:
        raise FileNotFoundError(
            "没有找到 COUNTY_INFO.csv。\n"
            "推荐位置："
            "日数据/日原数据/COUNTY_INFO.csv"
        )

    header = pd.read_csv(
        county_info,
        nrows=2,
        encoding="utf-8-sig",
    )

    if "SVI_TOTAL" not in header.columns:
        raise KeyError(
            f"{county_info} 中不存在 "
            "SVI_TOTAL。\n"
            "本代码固定使用总体SVI，"
            "不使用SVI_THEME1。"
        )

    all_covid = find_data_file(
        "us-counties.csv"
    )

    yearly_files: List[Path] = []

    for year in range(2020, 2024):
        path = find_data_file(
            f"us-counties-{year}.csv"
        )
        if path is not None:
            yearly_files.append(path)

    if (
        all_covid is None
        and not yearly_files
    ):
        raise FileNotFoundError(
            "没有找到 us-counties.csv，"
            "也没有找到"
            " us-counties-2020.csv—"
            "us-counties-2023.csv。"
        )

    result = {
        "RAW_DIR": county_info.parent,
        "COUNTY_INFO_FILE": county_info,
        "ALL_COVID_FILE": all_covid,
        "YEARLY_COVID_FILES": yearly_files,
    }

    DATA_PATHS.update(result)
    return result


def redirect_module_paths(
    modules: Dict[str, object],
    data_paths: Dict[str, object],
) -> None:
    raw_dir = Path(
        data_paths["RAW_DIR"]
    )
    county_info = Path(
        data_paths["COUNTY_INFO_FILE"]
    )
    all_covid = data_paths[
        "ALL_COVID_FILE"
    ]
    yearly_files = list(
        data_paths[
            "YEARLY_COVID_FILES"
        ]
    )

    for key in (
        "mod01",
        "mod02",
        "mod03",
        "mod04",
    ):
        module = modules[key]

        if hasattr(
            module,
            "FORCE_SVI_COLUMN",
        ):
            module.FORCE_SVI_COLUMN = (
                "SVI_TOTAL"
            )

        if hasattr(module, "RAW_DIR"):
            module.RAW_DIR = raw_dir

        if hasattr(
            module,
            "COUNTY_INFO_FILE",
        ):
            module.COUNTY_INFO_FILE = (
                county_info
            )

        if hasattr(
            module,
            "ALL_COVID_FILE",
        ):
            module.ALL_COVID_FILE = (
                Path(all_covid)
                if all_covid is not None
                else raw_dir
                / "__不存在的_us-counties.csv"
            )

        if hasattr(
            module,
            "YEARLY_COVID_FILES",
        ):
            module.YEARLY_COVID_FILES = (
                yearly_files
            )

        if hasattr(
            module,
            "COVID_FILE_CANDIDATES",
        ):
            candidates: List[Path] = []

            if all_covid is not None:
                candidates.append(
                    Path(all_covid)
                )

            candidates.extend(
                yearly_files
            )
            module.COVID_FILE_CANDIDATES = (
                candidates
            )

        old_output_dir = getattr(
            module,
            "OUTPUT_DIR",
            None,
        )
        new_output_dir = (
            CSV_DIR / f"源模块_{key}"
        )
        new_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if isinstance(
            old_output_dir,
            Path,
        ):
            old_output_dir = (
                old_output_dir.resolve()
            )

            for (
                attr_name,
                attr_value,
            ) in list(
                vars(module).items()
            ):
                if not isinstance(
                    attr_value,
                    Path,
                ):
                    continue

                try:
                    resolved_value = (
                        attr_value.resolve()
                    )
                except OSError:
                    continue

                if (
                    resolved_value
                    == old_output_dir
                    or old_output_dir
                    in resolved_value.parents
                ):
                    relative = (
                        Path("../../../../Users/29774/Downloads")
                        if resolved_value
                        == old_output_dir
                        else resolved_value.relative_to(
                            old_output_dir
                        )
                    )

                    setattr(
                        module,
                        attr_name,
                        (
                            new_output_dir
                            if relative
                            == Path("../../../../Users/29774/Downloads")
                            else new_output_dir
                            / relative
                        ),
                    )

        module.OUTPUT_DIR = (
            new_output_dir
        )


def write_run_manifest() -> None:
    lines = [
        "整合代码实际使用的源脚本与数据",
        "=" * 76,
        "",
        "源脚本：",
    ]

    for key in (
        "shared",
        "mod01",
        "mod02",
        "mod03",
        "mod04",
    ):
        lines.append(
            f"{key}: "
            f"{SOURCE_PATHS.get(key, '未解析')}"
        )

    lines.extend([
        "",
        "原始数据：",
        (
            "COUNTY_INFO.csv: "
            f"{DATA_PATHS.get('COUNTY_INFO_FILE', '未解析')}"
        ),
        (
            "us-counties.csv: "
            f"{DATA_PATHS.get('ALL_COVID_FILE', '未使用')}"
        ),
        "分年份疫情文件：",
    ])

    yearly = DATA_PATHS.get(
        "YEARLY_COVID_FILES",
        [],
    )

    if yearly:
        lines.extend(
            f"- {path}"
            for path in yearly
        )
    else:
        lines.append("- 未使用")

    (
        OUTPUT_DIR
        / "00_运行文件与图名清单.txt"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


# ============================================================
# 2. Matplotlib 风格
# ============================================================
def configure_matplotlib() -> None:
    mpl.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    mpl.rcParams["axes.unicode_minus"] = False
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["savefig.bbox"] = "tight"


# ============================================================
# 3. 配色
# ============================================================
COLOR_SEED = "#2CA25F"         # 绿色
COLOR_SEED_LINE = "#238B45"

COLOR_OUTBREAK = "#F2A900"     # 橙黄
COLOR_OUTBREAK_LINE = "#D98B00"

COLOR_PEAK = "#D73027"         # 红色
COLOR_PEAK_LINE = "#B2182B"

COLOR_POST_PEAK = "#A50F15"    # 深红
COLOR_POST_PEAK_LINE = "#7F0000"

ANNOTATION_COLOR = "#3E4A59"
POINT_EDGE_COLOR = "black"
CI_ALPHA = 0.18

# 均值图X轴固定主刻度：
# 刻度仅用于显示，不会裁掉0.2以下或0.8以上的数据点。
MEAN_X_MAJOR_TICKS = [0.2, 0.5, 0.8]
MEAN_X_MINOR_TICKS = [0.35, 0.65]

# 均值图X轴实际显示范围在数据/最外侧主刻度之外再留3%空白。
AXIS_OUTER_MARGIN_FRACTION = 0.03

# ============================================================
# 12张图的Y轴手动控制参数
# ============================================================
# 只需修改这里即可控制每张图：
#   "ylim": (Y轴下限, Y轴上限)
#   "major": [主刻度1, 主刻度2, 主刻度3]
#
# 小刻度线会自动放在相邻主刻度的中点。
# 若某张图希望恢复自动Y轴，将对应值改为 None，例如：
#   "01_A_SVI标准差_州级暴发日减播种代理日": None,

Y_AXIS_SETTINGS = {
    # --------------------------------------------------------
    # 第一组：SVI标准差——过程与病例负担（4图）
    # --------------------------------------------------------
    "01_A_SVI标准差_州级暴发日减播种代理日": {
        "ylim": (-4, 26),
        "major": [-4, 11.0, 26.0],
    },
    "02_B_SVI标准差_县级峰值病例率变异系数": {
        "ylim": (0.0, 1.0),
        "major": [0.0, 0.5, 1.0],
    },
    "03_C_SVI标准差_县级播种后0至27天平均病例率": {
        "ylim": (-20.0, 80.0),
        "major": [-20.0, 30.0, 80.0],
    },
    "04_D_SVI标准差_县级峰值后0至27天平均病例率": {
        "ylim": (0.0, 150.0),
        "major": [0.0, 75.0, 150.0],
    },

    # --------------------------------------------------------
    # 第二组：SVI标准差——播种与暴发时间（4图）
    # --------------------------------------------------------
    "05_A_SVI标准差_州级播种代理日": {
        "ylim": (0.0, 40),
        "major": [0.0, 20, 40],
    },
    "06_B_SVI标准差_县级播种日期标准差": {
        "ylim": (0.0, 40),
        "major": [0.0, 20, 40],
    },
    "07_C_SVI标准差_州级日历暴发日": {
        "ylim": (0.0, 60),
        "major": [0.0, 30, 60],
    },
    "08_D_SVI标准差_县级暴发日期标准差": {
        "ylim": (-4, 26),
        "major": [-4, 11.0, 26.0],
    },

    # --------------------------------------------------------
    # 第三组：SVI均值——过程与病例负担（4图）
    # --------------------------------------------------------
    "01_A_SVI均值_州级暴发日减播种代理日": {
        "ylim": (-4, 26),
        "major": [-4, 11.0, 26.0],
    },
    "02_B_SVI均值_播种至峰值早期对数增长率": {
        "ylim": (0.0, 0.5),
        "major": [0.0, 0.25, 0.5],
    },
    "03_C_SVI均值_播种附近病例率波动": {
        "ylim": (-1, 7.0),
        "major": [-1, 3.0, 7.0],
    },
    "04_D_SVI均值_峰值后21至42天相对病例水平": {
        "ylim": (-0.5, 2.5),
        "major": [-0.5, 1, 2.5],
    },
}


# ============================================================
# 4. 工具函数
# ============================================================
def safe_correlation(x: np.ndarray, y: np.ndarray, method: str) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xx = np.asarray(x[mask], dtype=float)
    yy = np.asarray(y[mask], dtype=float)

    if len(xx) < 3 or np.unique(xx).size < 2 or np.unique(yy).size < 2:
        return np.nan, np.nan

    if stats is not None:
        if method == "pearson":
            return stats.pearsonr(xx, yy)
        if method == "spearman":
            return stats.spearmanr(xx, yy)

    # 回退方案
    if method == "pearson":
        r = np.corrcoef(xx, yy)[0, 1]
        return float(r), np.nan

    rx = pd.Series(xx).rank().to_numpy(dtype=float)
    ry = pd.Series(yy).rank().to_numpy(dtype=float)
    r = np.corrcoef(rx, ry)[0, 1]
    return float(r), np.nan


def fmt_num(value: float, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def compute_date_std_days(values: Sequence[pd.Timestamp]) -> float:
    dates = pd.to_datetime(pd.Series(values), errors="coerce").dropna()
    if len(dates) < 2:
        return np.nan
    ordinal = (dates - pd.Timestamp("2021-06-15")).dt.days.to_numpy(dtype=float)
    if len(ordinal) < 2:
        return np.nan
    return float(np.std(ordinal, ddof=1))


def merge_midpoints(major_ticks: Sequence[float]) -> List[float]:
    ticks = [float(v) for v in major_ticks]
    return [(ticks[i] + ticks[i + 1]) / 2.0 for i in range(len(ticks) - 1)]


def choose_nice_step(raw_step: float) -> float:
    if raw_step <= 0 or not np.isfinite(raw_step):
        return 1.0
    exponent = math.floor(math.log10(raw_step))
    base = raw_step / (10 ** exponent)
    # 增加3和4，使自动刻度在约27这类间隔时优先选择30，
    # 避免直接跳到50，从而减少无意义的大面积空白。
    candidates = [
        1.0,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        10.0,
    ]
    for c in candidates:
        if base <= c:
            return c * (10 ** exponent)
    return 10.0 * (10 ** exponent)


def build_nice_ticks(values: np.ndarray, n_major: int, pad_frac: float = 0.06) -> Tuple[Tuple[float, float], List[float], List[float]]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        return (0.0, 1.0), [0.0, 0.33, 0.67, 1.0][:n_major], []

    vmin = float(arr.min())
    vmax = float(arr.max())

    if math.isclose(vmin, vmax):
        base = abs(vmin) if vmin != 0 else 1.0
        vmin -= 0.1 * base
        vmax += 0.1 * base

    span = vmax - vmin
    pad = span * pad_frac
    display_min = vmin - pad
    display_max = vmax + pad

    raw_step = (display_max - display_min) / max(n_major - 1, 1)
    step = choose_nice_step(raw_step)

    axis_min = math.floor(display_min / step) * step
    axis_max = axis_min + step * (n_major - 1)

    if axis_max < display_max:
        axis_max = math.ceil(display_max / step) * step
        axis_min = axis_max - step * (n_major - 1)

    major_ticks = [axis_min + i * step for i in range(n_major)]
    minor_ticks = merge_midpoints(major_ticks)
    return (axis_min, axis_max), major_ticks, minor_ticks


# ============================================================
# 5. 指标计算
# ============================================================
def compute_bc_metrics(mod01, shared) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[1/4] 计算 B/C 指标（县级播种后与峰值后平均病例率）...")
    county_info, _ = mod01.load_county_info()
    daily_cases = mod01.load_daily_cases()
    panel, valid_info = mod01.prepare_county_day_panel(county_info, daily_cases)

    config = shared.UnifiedScreeningConfig(
        peak_search_start=mod01.PEAK_SEARCH_START,
        peak_search_end=mod01.PEAK_SEARCH_END,
        min_stage_counties=mod01.MIN_COUNTIES,
        seed_min_increase_daily=mod01.SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=mod01.SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=mod01.SEED_CONSECUTIVE_DAYS,
        early_start_day=mod01.EARLY_START_DAY,
        early_end_day=mod01.EARLY_END_DAY,
        late_start_day_after_peak=mod01.LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=mod01.LATE_END_DAY_AFTER_PEAK,
    )
    cohort = shared.build_unified_state_cohort(
        panel=panel,
        valid_info=valid_info,
        rate_column="CASE_RATE_MA7",
        config=config,
    )

    county_metrics = cohort.stage_county.rename(
        columns={
            "COMMON_EARLY_MEAN_RATE": mod01.EARLY_METRIC_COL,
            "COMMON_LATE_MEAN_RATE": mod01.LATE_METRIC_COL,
        }
    ).copy()

    state_metrics = mod01.build_state_metrics(cohort.valid_info, county_metrics).copy()
    state_metrics.to_csv(CSV_DIR / "01_BC州级指标.csv", index=False, encoding="utf-8-sig")
    county_metrics.to_csv(CSV_DIR / "01_BC县级阶段指标.csv", index=False, encoding="utf-8-sig")

    # 县级播种日期标准差
    seed_state_base = (
        cohort.valid_info.groupby("STATE", as_index=False)
        .agg(
            N_VALID_COUNTIES=("FIPS", "nunique"),
            SVI_MEAN=("SVI", "mean"),
            SVI_STD=("SVI", lambda s: s.std(ddof=1)),
        )
    )

    seed_records: List[Dict[str, object]] = []
    for state, group in county_metrics.groupby("STATE"):
        seed_std = compute_date_std_days(group["SEED_PROXY_DATE"])
        seed_records.append(
            {
                "STATE": state,
                "N_SEED_COUNTIES": int(group["FIPS"].nunique()),
                "COUNTY_SEED_DATE_STD_DAYS": seed_std,
            }
        )

    seed_std_metrics = seed_state_base.merge(
        pd.DataFrame(seed_records),
        on="STATE",
        how="inner",
    ).dropna(subset=["COUNTY_SEED_DATE_STD_DAYS"])

    seed_std_metrics = seed_std_metrics.sort_values("SVI_STD").reset_index(drop=True)
    seed_std_metrics.to_csv(CSV_DIR / "01_县级播种日期标准差_州级汇总.csv", index=False, encoding="utf-8-sig")

    return state_metrics, seed_std_metrics


def compute_timing_metrics(mod03, shared) -> pd.DataFrame:
    print("\n[2/4] 计算播种校正暴发时间指标...")
    county_info, _ = mod03.load_county_info()
    daily_cases = mod03.load_daily_cases()
    panel, valid_info = mod03.prepare_county_day_panel(county_info, daily_cases)

    config = shared.UnifiedScreeningConfig(
        peak_search_start=mod03.PEAK_SEARCH_START,
        peak_search_end=mod03.PEAK_SEARCH_END,
        min_stage_counties=mod03.MIN_COUNTIES,
        seed_min_increase_daily=mod03.SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=mod03.SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=mod03.SEED_CONSECUTIVE_DAYS,
        early_start_day=mod03.COMMON_EARLY_START_DAY,
        early_end_day=mod03.COMMON_EARLY_END_DAY,
        late_start_day_after_peak=mod03.COMMON_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=mod03.COMMON_LATE_END_DAY_AFTER_PEAK,
    )
    cohort = shared.build_unified_state_cohort(
        panel=panel,
        valid_info=valid_info,
        rate_column="CASE_RATE_MA7",
        config=config,
    )

    state_svi, state_daily = mod03.build_state_tables(cohort.valid_panel, cohort.valid_info)
    metrics = mod03.build_state_metrics(state_svi, state_daily).copy()
    metrics.to_csv(CSV_DIR / "02_州级播种校正暴发指标.csv", index=False, encoding="utf-8-sig")
    return metrics


def compute_seedpeak_metrics(mod04, shared) -> pd.DataFrame:
    print("\n[3/4] 计算州级播种代理日指标...")
    county_info, _ = mod04.load_county_info()
    daily_cases, _ = mod04.load_daily_cases()
    panel, valid_info = mod04.prepare_county_day_panel(county_info, daily_cases)

    config = shared.UnifiedScreeningConfig(
        peak_search_start=mod04.PEAK_SEARCH_START,
        peak_search_end=mod04.PEAK_SEARCH_END,
        min_stage_counties=mod04.MIN_COUNTIES,
        seed_min_increase_daily=mod04.BC_SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=mod04.BC_SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=mod04.BC_SEED_CONSECUTIVE_DAYS,
        early_start_day=mod04.BC_EARLY_START_DAY,
        early_end_day=mod04.BC_EARLY_END_DAY,
        late_start_day_after_peak=mod04.BC_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=mod04.BC_LATE_END_DAY_AFTER_PEAK,
    )
    cohort = shared.build_unified_state_cohort(
        panel=panel,
        valid_info=valid_info,
        rate_column="COUNTY_RATE_MA7",
        config=config,
    )

    state_svi, state_daily = mod04.build_state_tables(
        panel=cohort.valid_panel,
        info_valid=cohort.valid_info,
        common_state_summary=cohort.state_summary,
    )
    metrics = mod04.build_state_metrics(state_svi, state_daily).copy()
    metrics.to_csv(CSV_DIR / "03_州级播种峰值指标.csv", index=False, encoding="utf-8-sig")
    return metrics


def compute_heterogeneity_metrics(
    mod02,
    shared,
) -> pd.DataFrame:
    """
    与02原程序主流程保持一致：
    先由共同阶段完整县确定共同州；
    再在共同州内全部基础有效县上
    提取县级疫情异质性指标。
    """
    print(
        "\n[4/4] 计算县级疫情异质性指标"
        "（统一州名单）..."
    )

    county_info, _ = (
        mod02.load_county_info()
    )
    daily_cases, _ = (
        mod02.load_daily_cases()
    )

    panel, valid_info = (
        mod02.build_county_day_panel(
            county_info,
            daily_cases,
        )
    )

    config = shared.UnifiedScreeningConfig(
        peak_search_start=(
            mod02.PEAK_SEARCH_START
        ),
        peak_search_end=(
            mod02.PEAK_SEARCH_END
        ),
        min_stage_counties=(
            mod02.MIN_COUNTIES
        ),
        seed_min_increase_daily=(
            mod02.COMMON_SEED_MIN_INCREASE_DAILY
        ),
        seed_fraction_of_amplitude=(
            mod02.COMMON_SEED_FRACTION_OF_AMPLITUDE
        ),
        seed_consecutive_days=(
            mod02.COMMON_SEED_CONSECUTIVE_DAYS
        ),
        early_start_day=(
            mod02.COMMON_EARLY_START_DAY
        ),
        early_end_day=(
            mod02.COMMON_EARLY_END_DAY
        ),
        late_start_day_after_peak=(
            mod02.COMMON_LATE_START_DAY_AFTER_PEAK
        ),
        late_end_day_after_peak=(
            mod02.COMMON_LATE_END_DAY_AFTER_PEAK
        ),
    )

    cohort = (
        shared.build_unified_state_cohort(
            panel=panel,
            valid_info=valid_info,
            rate_column="COUNTY_RATE_MA7",
            config=config,
        )
    )

    common_panel = cohort.valid_panel
    common_info = cohort.valid_info

    state_daily = mod02.build_state_daily(
        common_panel,
        common_info,
    )
    state_waves = mod02.detect_state_waves(
        state_daily,
        common_info,
    )
    county_metrics = (
        mod02.build_county_metrics(
            common_panel,
            state_waves,
        )
    )
    metrics = (
        mod02.build_state_heterogeneity_metrics(
            common_info,
            county_metrics,
            state_waves,
        )
        .copy()
    )

    metrics.to_csv(
        CSV_DIR
        / "04_县级疫情异质性州级汇总.csv",
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    cohort.state_summary.to_csv(
        CSV_DIR
        / "04_县级异质性共同州名单.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    return metrics


# ============================================================
# 6. 绘图规格
# ============================================================
@dataclass
class PlotSpec:
    letter: str
    data: pd.DataFrame
    x_col: str
    y_col: str
    title: str
    x_label: str
    y_label: str
    point_color: str
    line_color: str
    out_base: Path
    legend_loc: str = "best"


# ============================================================
# 7. 绘图核心
# ============================================================
def style_x_axis(
    ax: plt.Axes,
    x: np.ndarray,
    mode: str,
) -> None:
    finite = np.asarray(
        x,
        dtype=float,
    )
    finite = finite[
        np.isfinite(finite)
    ]

    if mode == "std":
        # 标准差图保持原规则不变
        majors = [0.1, 0.2, 0.3]
        minors = [0.15, 0.25]

        if len(finite) == 0:
            xmin, xmax = 0.08, 0.32
        else:
            xmin = min(
                float(finite.min()),
                0.1,
            )
            xmax = max(
                float(finite.max()),
                0.3,
            )
            span = (
                xmax - xmin
                if xmax > xmin
                else 0.2
            )
            pad = span * 0.08
            xmin -= pad
            xmax += pad

        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(
            FixedLocator(majors)
        )
        ax.xaxis.set_major_formatter(
            FixedFormatter([
                f"{value:.1f}"
                for value in majors
            ])
        )
        ax.xaxis.set_minor_locator(
            FixedLocator(minors)
        )

    else:
        # 均值图固定显示0.2、0.5、0.8三个主刻度
        majors = list(
            MEAN_X_MAJOR_TICKS
        )
        minors = list(
            MEAN_X_MINOR_TICKS
        )

        tick_min = float(
            majors[0]
        )
        tick_max = float(
            majors[-1]
        )
        tick_span = (
            tick_max - tick_min
        )
        outer_margin = (
            tick_span
            * AXIS_OUTER_MARGIN_FRACTION
        )

        # 即使个别州的SVI均值小于0.2或大于0.8，
        # 也会扩大坐标轴范围完整保留这些点。
        data_min = (
            float(finite.min())
            if len(finite)
            else tick_min
        )
        data_max = (
            float(finite.max())
            if len(finite)
            else tick_max
        )

        display_min = (
            min(tick_min, data_min)
            - outer_margin
        )
        display_max = (
            max(tick_max, data_max)
            + outer_margin
        )

        ax.set_xlim(
            display_min,
            display_max,
        )
        ax.xaxis.set_major_locator(
            FixedLocator(majors)
        )
        ax.xaxis.set_major_formatter(
            FixedFormatter([
                f"{value:.1f}"
                for value in majors
            ])
        )
        ax.xaxis.set_minor_locator(
            FixedLocator(minors)
        )

    ax.tick_params(
        axis="x",
        which="major",
        direction="in",
        length=5,
        width=0.9,
    )
    ax.tick_params(
        axis="x",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
    )


def style_y_axis(
    ax: plt.Axes,
    y: np.ndarray,
    spec_name: Optional[str] = None,
) -> None:
    """
    优先读取代码顶部 Y_AXIS_SETTINGS 中的手动设置。

    每张图可独立控制：
    - Y轴范围 ylim；
    - 三个主刻度 major；
    - 小刻度自动取相邻主刻度中点。

    若该图对应设置为 None 或不存在，则回退为自动Y轴。
    """
    manual_setting = Y_AXIS_SETTINGS.get(spec_name)

    if manual_setting is not None:
        ylim = tuple(
            float(value)
            for value in manual_setting["ylim"]
        )
        majors = [
            float(value)
            for value in manual_setting["major"]
        ]

        if len(ylim) != 2 or ylim[1] <= ylim[0]:
            raise ValueError(
                f"Y_AXIS_SETTINGS 中 {spec_name} 的 ylim 必须为"
                " (下限, 上限)，且上限大于下限。"
            )

        if len(majors) < 2:
            raise ValueError(
                f"Y_AXIS_SETTINGS 中 {spec_name} 的 major"
                " 至少需要两个主刻度。"
            )

        if majors != sorted(majors):
            raise ValueError(
                f"Y_AXIS_SETTINGS 中 {spec_name} 的 major"
                " 必须按从小到大排列。"
            )

        if majors[0] < ylim[0] or majors[-1] > ylim[1]:
            raise ValueError(
                f"Y_AXIS_SETTINGS 中 {spec_name} 的主刻度"
                " 必须位于 ylim 范围内。"
            )

        minors = merge_midpoints(majors)

        y_span = ylim[1] - ylim[0]
        y_margin = y_span * Y_AXIS_OUTER_MARGIN_FRACTION

        ax.set_ylim(
            ylim[0] - y_margin,
            ylim[1] + y_margin
        )
        ax.yaxis.set_major_locator(
            FixedLocator(majors)
        )
        ax.yaxis.set_major_formatter(
            FixedFormatter([
                fmt_num(
                    value,
                    (
                        3
                        if abs(value) < 1
                        else 2
                        if abs(value) < 10
                        else 1
                        if abs(value) < 100
                        else 0
                    ),
                )
                for value in majors
            ])
        )
        ax.yaxis.set_minor_locator(
            FixedLocator(minors)
        )

    else:
        # 未手动设置时，回退为自动生成3个主刻度
        finite = np.asarray(
            y,
            dtype=float,
        )
        finite = finite[
            np.isfinite(finite)
        ]

        (
            _,
            majors,
            minors,
        ) = build_nice_ticks(
            finite,
            n_major=3,
            pad_frac=0.08,
        )

        tick_min = float(majors[0])
        tick_max = float(majors[-1])
        tick_span = tick_max - tick_min

        if tick_span <= 0:
            tick_span = 1.0

        outer_margin = (
            tick_span
            * AXIS_OUTER_MARGIN_FRACTION
        )

        data_min = (
            float(finite.min())
            if len(finite)
            else tick_min
        )
        data_max = (
            float(finite.max())
            if len(finite)
            else tick_max
        )

        display_min = (
            min(tick_min, data_min)
            - outer_margin
        )
        display_max = (
            max(tick_max, data_max)
            + outer_margin
        )

        ax.set_ylim(
            display_min,
            display_max,
        )
        ax.yaxis.set_major_locator(
            FixedLocator(majors)
        )
        ax.yaxis.set_major_formatter(
            FixedFormatter([
                fmt_num(
                    value,
                    (
                        3
                        if abs(value) < 1
                        else 2
                        if abs(value) < 10
                        else 1
                        if abs(value) < 100
                        else 0
                    ),
                )
                for value in majors
            ])
        )
        ax.yaxis.set_minor_locator(
            FixedLocator(minors)
        )

    ax.tick_params(
        axis="y",
        which="major",
        direction="in",
        length=5,
        width=0.9,
    )
    ax.tick_params(
        axis="y",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
    )


def regression_and_ci(x: np.ndarray, y: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if len(x) < 3 or np.unique(x).size < 2:
        return None, None, None, None

    slope, intercept = np.polyfit(x, y, 1)
    xx = np.linspace(float(x.min()), float(x.max()), 240)
    yy = intercept + slope * xx

    residual = y - (intercept + slope * x)
    if len(x) <= 2:
        return xx, yy, None, None

    sxx = np.sum((x - x.mean()) ** 2)
    if sxx <= 0:
        return xx, yy, None, None

    residual_std = np.sqrt(np.sum(residual ** 2) / (len(x) - 2))
    se = residual_std * np.sqrt(1.0 / len(x) + ((xx - x.mean()) ** 2) / sxx)
    critical = stats.t.ppf(0.975, len(x) - 2) if stats is not None else 1.96
    lower = yy - critical * se
    upper = yy + critical * se
    return xx, yy, lower, upper


def draw_scatter_panel(ax: plt.Axes, spec: PlotSpec, x_mode: str) -> None:
    pair = spec.data[["STATE", spec.x_col, spec.y_col]].dropna().copy()
    pair = pair.sort_values(spec.x_col).reset_index(drop=True)

    x = pair[spec.x_col].to_numpy(dtype=float)
    y = pair[spec.y_col].to_numpy(dtype=float)

    ax.scatter(
        x,
        y,
        s=180,
        c=spec.point_color,
        alpha=0.95,
        edgecolors=POINT_EDGE_COLOR,
        linewidths=0.8,
        zorder=3,
    )


    xx, yy, lower, upper = regression_and_ci(x, y)
    legend_handles: List[object] = []
    if xx is not None and yy is not None:
        ax.plot(xx, yy, "--", color=spec.line_color, linewidth=3.2, zorder=2)
        legend_handles.append(Line2D([0], [0], linestyle="--", color=spec.line_color, linewidth=2.6, label="线性拟合"))
        if lower is not None and upper is not None:
            ax.fill_between(xx, lower, upper, color=spec.point_color, alpha=CI_ALPHA, zorder=1)
            legend_handles.append(Patch(facecolor=spec.point_color, edgecolor="none", alpha=CI_ALPHA, label="95%置信区间"))

    pearson_r, pearson_p = safe_correlation(x, y, "pearson")
    spearman_r, spearman_p = safe_correlation(x, y, "spearman")
    ax.text(
        0.02,
        0.98,
        f"N = {len(pair)}\n"
        f"Pearson r = {fmt_num(pearson_r)}, p = {fmt_num(pearson_p)}\n"
        f"Spearman ρ = {fmt_num(spearman_r)}, p = {fmt_num(spearman_p)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.90,
        },
        zorder=5,
    )

    ax.set_title(f"({spec.letter}) {spec.title}", fontsize=12)
    ax.set_xlabel(spec.x_label, fontsize=10.5)
    ax.set_ylabel(spec.y_label, fontsize=10.5)

    style_x_axis(ax, x, mode=x_mode)
    style_y_axis(
        ax,
        y,
        spec_name=spec.out_base.name,
    )

    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
    if legend_handles:
        ax.legend(handles=legend_handles, loc=spec.legend_loc, fontsize=8, frameon=True)


# ============================================================
# 8. 保存单图与总图
# ============================================================
def save_single_plot(spec: PlotSpec, x_mode: str, figsize: Tuple[float, float] = (7.0, 5.4)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    draw_scatter_panel(ax, spec, x_mode=x_mode)
    fig.tight_layout()
    png_path = spec.out_base.with_suffix(".png")
    pdf_path = spec.out_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)


def save_group_figure(
    specs: Sequence[PlotSpec],
    x_mode: str,
    suptitle: str,
    out_base: Path,
    figsize: Tuple[float, float] = (12.6, 9.6),
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for ax, spec in zip(axes.ravel(), specs):
        draw_scatter_panel(ax, spec, x_mode=x_mode)

    fig.suptitle(suptitle, fontsize=15, y=0.985)
    fig.tight_layout(rect=[0.02, 0.02, 0.99, 0.965])
    fig.savefig(out_base.with_suffix(".png"), dpi=600)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


# ============================================================
# 9. 构造绘图清单
# ============================================================
def build_plot_specs(mod01, bc_metrics, seed_date_std_metrics, timing_metrics, seedpeak_metrics, hetero_metrics):
    early_col = mod01.EARLY_METRIC_COL
    late_col = mod01.LATE_METRIC_COL

    std_x_label = "州内县级SVI标准差"
    mean_x_label = "州内县级SVI均值"

    std_group1 = [
        PlotSpec(
            letter="A",
            data=timing_metrics,
            x_col="SVI_STD",
            y_col="OUTBREAK_DELAY_FROM_SEED_DAYS",
            title="州内县级SVI标准差与州级暴发日－播种代理日间隔",
            x_label=std_x_label,
            y_label="州级暴发日－播种代理日（天）",
            point_color=COLOR_OUTBREAK,
            line_color=COLOR_OUTBREAK_LINE,
            out_base=STD_SINGLE_DIR / "01_A_SVI标准差_州级暴发日减播种代理日",
            legend_loc="upper right",
        ),
        PlotSpec(
            letter="B",
            data=hetero_metrics,
            x_col="SVI_STD",
            y_col="COUNTY_PEAK_RATE_CV",
            title="州内县级SVI标准差与县级峰值病例率变异系数",
            x_label=std_x_label,
            y_label="县级峰值病例率变异系数",
            point_color=COLOR_PEAK,
            line_color=COLOR_PEAK_LINE,
            out_base=STD_SINGLE_DIR / "02_B_SVI标准差_县级峰值病例率变异系数",
            legend_loc="lower right",
        ),
        PlotSpec(
            letter="C",
            data=bc_metrics,
            x_col="SVI_STD",
            y_col=early_col,
            title="州内县级SVI标准差与县级播种后0—27天平均病例率",
            x_label=std_x_label,
            y_label="县级播种后0—27天平均病例率（每10万人每日）",
            point_color=COLOR_SEED,
            line_color=COLOR_SEED_LINE,
            out_base=STD_SINGLE_DIR / "03_C_SVI标准差_县级播种后0至27天平均病例率",
            legend_loc="upper right",
        ),
        PlotSpec(
            letter="D",
            data=bc_metrics,
            x_col="SVI_STD",
            y_col=late_col,
            title="州内县级SVI标准差与县级峰值后0—27天平均病例率",
            x_label=std_x_label,
            y_label="县级峰值后0—27天平均病例率（每10万人每日）",
            point_color=COLOR_POST_PEAK,
            line_color=COLOR_POST_PEAK_LINE,
            out_base=STD_SINGLE_DIR / "04_D_SVI标准差_县级峰值后0至27天平均病例率",
            legend_loc="upper right",
        ),
    ]

    std_group2 = [
        PlotSpec(
            letter="A",
            data=seedpeak_metrics,
            x_col="SVI_STD",
            y_col="SEED_DAY_FROM_2021_06_15",
            title="州内县级SVI标准差与州级播种代理日",
            x_label=std_x_label,
            y_label="州级播种代理日（距2021-06-15的天数）",
            point_color=COLOR_SEED,
            line_color=COLOR_SEED_LINE,
            out_base=STD_SINGLE_DIR / "05_A_SVI标准差_州级播种代理日",
            legend_loc="lower right",
        ),
        PlotSpec(
            letter="B",
            data=seed_date_std_metrics,
            x_col="SVI_STD",
            y_col="COUNTY_SEED_DATE_STD_DAYS",
            title="州内县级SVI标准差与县级播种日期标准差",
            x_label=std_x_label,
            y_label="县级播种日期标准差（天）",
            point_color=COLOR_SEED,
            line_color=COLOR_SEED_LINE,
            out_base=STD_SINGLE_DIR / "06_B_SVI标准差_县级播种日期标准差",
            legend_loc="upper right",
        ),
        PlotSpec(
            letter="C",
            data=timing_metrics,
            x_col="SVI_STD",
            y_col="OUTBREAK_DAY_FROM_2021_06_15",
            title="州内县级SVI标准差与州级日历暴发日",
            x_label=std_x_label,
            y_label="暴发日距2021-06-15的天数",
            point_color=COLOR_OUTBREAK,
            line_color=COLOR_OUTBREAK_LINE,
            out_base=STD_SINGLE_DIR / "07_C_SVI标准差_州级日历暴发日",
            legend_loc="upper right",
        ),
        PlotSpec(
            letter="D",
            data=hetero_metrics,
            x_col="SVI_STD",
            y_col="COUNTY_ONSET_STD_DAYS",
            title="州内县级SVI标准差与县级暴发日期标准差",
            x_label=std_x_label,
            y_label="县级暴发日期标准差（天）",
            point_color=COLOR_OUTBREAK,
            line_color=COLOR_OUTBREAK_LINE,
            out_base=STD_SINGLE_DIR / "08_D_SVI标准差_县级暴发日期标准差",
            legend_loc="upper right",
        ),
    ]

    mean_group = [
        PlotSpec(
            letter="A",
            data=timing_metrics,
            x_col="SVI_MEAN",
            y_col="OUTBREAK_DELAY_FROM_SEED_DAYS",
            title="州内县级SVI均值与州级暴发日－播种代理日间隔",
            x_label=mean_x_label,
            y_label="州级暴发日－播种代理日（天）",
            point_color=COLOR_OUTBREAK,
            line_color=COLOR_OUTBREAK_LINE,
            out_base=MEAN_SINGLE_DIR / "01_A_SVI均值_州级暴发日减播种代理日",
            legend_loc="upper right",
        ),
        PlotSpec(
            letter="B",
            data=seedpeak_metrics,
            x_col="SVI_MEAN",
            y_col="EARLY_LOG_GROWTH_RATE_PER_WEEK",
            title="州内县级SVI均值与播种至峰值早期对数增长率",
            x_label=mean_x_label,
            y_label="播种至峰值早期对数增长率（每周）",
            point_color=COLOR_PEAK,
            line_color=COLOR_PEAK_LINE,
            out_base=MEAN_SINGLE_DIR / "02_B_SVI均值_播种至峰值早期对数增长率",
            legend_loc="upper right",
        ),
        PlotSpec(
            letter="C",
            data=seedpeak_metrics,
            x_col="SVI_MEAN",
            y_col="SEED_FLUCTUATION_STD",
            title="州内县级SVI均值与播种附近病例率波动",
            x_label=mean_x_label,
            y_label="播种附近病例率波动",
            point_color=COLOR_SEED,
            line_color=COLOR_SEED_LINE,
            out_base=MEAN_SINGLE_DIR / "03_C_SVI均值_播种附近病例率波动",
            legend_loc="lower right",
        ),
        PlotSpec(
            letter="D",
            data=seedpeak_metrics,
            x_col="SVI_MEAN",
            y_col="POST_PEAK_RELATIVE_LEVEL",
            title="州内县级SVI均值与峰值后21—42天相对病例水平",
            x_label=mean_x_label,
            y_label="峰值后21—42天相对病例水平",
            point_color=COLOR_POST_PEAK,
            line_color=COLOR_POST_PEAK_LINE,
            out_base=MEAN_SINGLE_DIR / "04_D_SVI均值_峰值后21至42天相对病例水平",
            legend_loc="upper right",
        ),
    ]

    return std_group1, std_group2, mean_group



# ============================================================
# 10. 运行前检查与图名清单
# ============================================================

def validate_plot_specs(
    specs: Sequence[PlotSpec],
) -> None:
    errors: List[str] = []

    for spec in specs:
        required = {
            "STATE",
            spec.x_col,
            spec.y_col,
        }
        missing = (
            required
            - set(spec.data.columns)
        )

        if missing:
            errors.append(
                f"{spec.out_base.name}: "
                f"缺少字段 "
                f"{sorted(missing)}"
            )
            continue

        pair = spec.data[
            [
                "STATE",
                spec.x_col,
                spec.y_col,
            ]
        ].dropna()

        if len(pair) < 3:
            errors.append(
                f"{spec.out_base.name}: "
                f"有效州只有{len(pair)}个"
            )

        if pair["STATE"].duplicated().any():
            duplicated = (
                pair.loc[
                    pair["STATE"]
                    .duplicated(
                        keep=False
                    ),
                    "STATE",
                ]
                .astype(str)
                .unique()
                .tolist()
            )

            errors.append(
                f"{spec.out_base.name}: "
                f"州重复 {duplicated}"
            )

    if errors:
        raise RuntimeError(
            "12张图运行前检查失败：\n- "
            + "\n- ".join(errors)
        )


def write_title_filename_manifest(
    std_group1: Sequence[PlotSpec],
    std_group2: Sequence[PlotSpec],
    mean_group: Sequence[PlotSpec],
) -> None:
    lines = [
        "12张图标题与输出文件名检查表",
        "=" * 88,
        "",
        "术语统一：",
        "- 全部使用“暴发”，不混用“爆发”。",
        "- 全部使用“播种代理日”。",
        "- C图为县级播种后0—27天平均病例率。",
        "- D图为县级峰值后0—27天平均病例率。",
        "",
        "一、SVI标准差第一组",
        (
            "2×2总图："
            f"{STD_DIR / '01_标准差_过程与病例负担_2x2总图.png'}"
        ),
    ]

    for spec in std_group1:
        lines.extend([
            f"{spec.letter}. 标题："
            f"{spec.title}",
            f"   PNG："
            f"{spec.out_base.with_suffix('.png')}",
            f"   PDF："
            f"{spec.out_base.with_suffix('.pdf')}",
        ])

    lines.extend([
        "",
        "二、SVI标准差第二组",
        (
            "2×2总图："
            f"{STD_DIR / '02_标准差_播种与暴发时间_2x2总图.png'}"
        ),
    ])

    for spec in std_group2:
        lines.extend([
            f"{spec.letter}. 标题："
            f"{spec.title}",
            f"   PNG："
            f"{spec.out_base.with_suffix('.png')}",
            f"   PDF："
            f"{spec.out_base.with_suffix('.pdf')}",
        ])

    lines.extend([
        "",
        "三、SVI均值组",
        (
            "2×2总图："
            f"{MEAN_DIR / '01_均值_过程与病例负担_2x2总图.png'}"
        ),
    ])

    for spec in mean_group:
        lines.extend([
            f"{spec.letter}. 标题："
            f"{spec.title}",
            f"   PNG："
            f"{spec.out_base.with_suffix('.png')}",
            f"   PDF："
            f"{spec.out_base.with_suffix('.pdf')}",
        ])

    (
        OUTPUT_DIR
        / "01_十二图标题与输出文件名检查表.txt"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8-sig",
    )


# ============================================================
# 10. 主程序
# ============================================================
def main() -> None:
    configure_matplotlib()

    print("=" * 88)
    print("SVI标准差8图 + SVI均值4图整合输出（方案A，更保险版）")
    print("=" * 88)
    print(f"脚本目录：{BASE_DIR}")
    print(f"输出目录：{OUTPUT_DIR}")

    modules = load_project_modules()
    data_paths = resolve_data_files()
    redirect_module_paths(
        modules,
        data_paths,
    )
    write_run_manifest()

    shared = modules["shared"]
    mod01 = modules["mod01"]
    mod02 = modules["mod02"]
    mod03 = modules["mod03"]
    mod04 = modules["mod04"]

    print("\n已解析源脚本：")
    for key, path in SOURCE_PATHS.items():
        print(f"  {key}: {path}")

    print("\n已解析数据：")
    print(
        "  COUNTY_INFO: "
        f"{DATA_PATHS['COUNTY_INFO_FILE']}"
    )
    print(
        "  us-counties: "
        f"{DATA_PATHS.get('ALL_COVID_FILE')}"
    )

    bc_metrics, seed_date_std_metrics = compute_bc_metrics(mod01, shared)
    timing_metrics = compute_timing_metrics(mod03, shared)
    seedpeak_metrics = compute_seedpeak_metrics(mod04, shared)
    hetero_metrics = compute_heterogeneity_metrics(
        mod02,
        shared,
    )

    std_group1, std_group2, mean_group = build_plot_specs(
        mod01=mod01,
        bc_metrics=bc_metrics,
        seed_date_std_metrics=seed_date_std_metrics,
        timing_metrics=timing_metrics,
        seedpeak_metrics=seedpeak_metrics,
        hetero_metrics=hetero_metrics,
    )

    all_specs = (
        list(std_group1)
        + list(std_group2)
        + list(mean_group)
    )
    validate_plot_specs(all_specs)
    write_title_filename_manifest(
        std_group1,
        std_group2,
        mean_group,
    )

    print("\n开始保存标准差单图...")
    for spec in std_group1 + std_group2:
        save_single_plot(spec, x_mode="std")
        print(f"  已保存：{spec.out_base.name}")

    print("开始保存标准差总图...")
    save_group_figure(
        specs=std_group1,
        x_mode="std",
        suptitle="州内县级SVI标准差与2021年夏秋COVID-19过程及病例负担",
        out_base=STD_DIR / "01_标准差_过程与病例负担_2x2总图",
    )
    save_group_figure(
        specs=std_group2,
        x_mode="std",
        suptitle="州内县级SVI标准差与2021年夏秋COVID-19播种及暴发时间",
        out_base=STD_DIR / "02_标准差_播种与暴发时间_2x2总图",
    )

    print("\n开始保存均值单图...")
    for spec in mean_group:
        save_single_plot(spec, x_mode="mean")
        print(f"  已保存：{spec.out_base.name}")

    print("开始保存均值总图...")
    save_group_figure(
        specs=mean_group,
        x_mode="mean",
        suptitle="美国州整体SVI水平与2021年夏秋COVID-19播种—峰值指标",
        out_base=MEAN_DIR / "01_均值_过程与病例负担_2x2总图",
    )

    readme_lines = [
        "SVI标准差8图 + SVI均值4图整合输出（方案A，更保险版）",
        "=" * 72,
        f"输出目录：{OUTPUT_DIR}",
        "",
        "标准差图（8张）：",
        "- 第一组总图：播种后暴发延迟 / 峰值病例率变异系数 / 播种后0–27天平均病例率 / 峰值后0–27天平均病例率",
        "- 第二组总图：州级播种代理日 / 县级播种日期标准差 / 日历暴发时间 / 县级暴发日期标准差",
        "",
        "均值图（4张）：",
        "- 暴发日－播种代理日 / 播种至峰值早期对数增长率 / 播种附近病例率波动 / 峰值后21–42天相对病例水平",
        "",
        "统一作图规则：",
        "- 标准差图 X 轴主刻度固定 0.1、0.2、0.3",
        "- 均值图 X 轴固定主刻度为 0.2、0.5、0.8；超出范围的数据点仍完整保留",
        "- 12张图的Y轴范围和3个主刻度均可在代码顶部Y_AXIS_SETTINGS中独立修改；小刻度自动生成",
        "- 主/次刻度线向内，去掉背景网格线，X/Y两轴留有空白",
        "- 配色：播种=绿色，暴发=橙色，峰值=红色，峰后=深红色",
        "",
        "运行检查和中间结果位于 00_运行检查与中间指标 文件夹。",
    ]
    (OUTPUT_DIR / "02_README_整合输出说明.txt").write_text("\n".join(readme_lines), encoding="utf-8")

    print("\n全部完成。")
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            "\n程序运行失败：",
            file=sys.stderr,
        )
        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
