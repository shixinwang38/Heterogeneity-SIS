# -*- coding: utf-8 -*-
"""
俄罗斯 2022 年初 COVID-19 疫情波 × RSVI
精选 2×2 图：从原始数据直接重新计算时间窗口

本脚本不会读取已经算好的 seed_auc_0_27 或 post_peak_rel_0_14。
每次运行都会：

1. 读取原始联邦主体日病例数据；
2. 读取联邦主体 RSVI 与人口数据；
3. 重新构建每个主体的 7 日移动平均病例率；
4. 重新识别播种代理日、爆发日和峰值日；
5. 按0—27天窗口重新计算播种后平均病例率和峰后相对病例水平；
6. 在A—D四图中固定标注同一组4—8个共识极端主体；
7. 输出 1 张 2×2 组合图和 4 张独立图，均保存 PNG、PDF。

使用要求：
    本脚本可放在“数据图”或“数据处理-1”目录中；
    程序会在RUS项目目录及其子目录自动寻找原综合分析脚本：
    03_俄罗斯2022年初疫情波_RSVI均值五分组_主体等权综合分析*.py

原综合分析脚本默认读取：
    项目根目录/可用数据/01_Russia_COVID19_daily.csv
    项目根目录/可用数据/03_Russia_federal_subject_RSVI2018_population2019.*

说明：
    本脚本会跨文件夹寻找并动态调用原综合分析脚本中的
    数据读取、质量筛选和波形识别函数，
    但绘图指标 B、C 会根据本脚本设置的时间窗口重新从日病例率序列计算。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import importlib.util
import math
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

try:
    from scipy.stats import pearsonr, spearmanr, t as student_t
except ImportError as exc:
    raise ImportError(
        "缺少 scipy。请在当前 Python 环境中运行：pip install scipy"
    ) from exc

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. 用户只需优先修改这里
# ============================================================

# 图 B：播种日后 START—END 天的累计病例率 AUC
B_WINDOW_START = 0
B_WINDOW_END = 27

# 图 C：峰值日后 START—END 天的平均病例率 / 峰值病例率
C_WINDOW_START = 0
C_WINDOW_END = 27

# 0—27 表示包含第 0 天和第 27 天，共 28 天。
# 时间窗口必须满足 START <= END。

# 是否要求四个子图使用完全相同的主体样本
# True：只保留 B、C 自定义窗口均完整的主体，四图 N 相同
# False：每个子图分别删除该指标缺失的主体，四图 N 可能不同
REQUIRE_SAME_SAMPLE_ALL_PANELS = True

# 组合图总标题
COMBINED_MAIN_TITLE = (
    "俄罗斯联邦主体RSVI异质性与2022年初COVID-19疫情波精选指标"
)

# 四个子图标题
# 当前显示顺序重新编号为 A、B、C、D：
# A 暴发日－播种代理日
# B 峰值病例率
# C 播种后0—27天平均病例率
# D 峰值后0—27天相对病例水平
TITLE_A = "RSVI标准差与暴发日－播种代理日间隔"
TITLE_B = "RSVI标准差与峰值病例率"
TITLE_C = (
    f"RSVI标准差与播种后"
    f"{B_WINDOW_START}—{B_WINDOW_END}天平均病例率"
)
TITLE_D = (
    f"RSVI标准差与峰值后"
    f"{C_WINDOW_START}—{C_WINDOW_END}天相对病例水平"
)

# 横轴标题
COMMON_XLABEL = "主体内部RSVI人口加权标准差"

# 输出参数
SAVE_PNG_DPI = 500
SAVE_PDF = True

# 标签模式：
# "none"      = 不显示标签；
# "all"       = 显示全部标签；
# "consensus" = A—D四图共用同一组“共识极端点”标签（推荐）。
ANNOTATE_MODE = "consensus"

# 共识极端点数量自动限制在4—8个之间。
ANNOTATE_MIN_POINTS = 4
ANNOTATE_MAX_POINTS = 8

# 某主体在单个面板中的极端程度进入前25%，
# 视为该面板中的“偏极端点”。
CONSENSUS_PANEL_PERCENTILE_THRESHOLD = 0.75

# 优先选择至少在3个面板中都偏极端的主体；
# 若不足4个，再按四图综合得分补足到4个。
CONSENSUS_MIN_EXTREME_PANELS = 3

COMBINED_FIGSIZE = (13.2, 9.2)
SINGLE_FIGSIZE = (7.2, 5.6)

# ------------------------------------------------------------
# 散点图细节：与德国代码统一
# ------------------------------------------------------------
POINT_SIZE = 180
POINT_ALPHA = 0.90
POINT_EDGE_WIDTH = 1.0
REGRESSION_LINEWIDTH = 3.2
CI_ALPHA = 0.18
EXTEND_CI_TO_X_AXIS_LIMITS = True


# ============================================================
# 2. 路径
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

# 原综合分析脚本文件名。
ORIGINAL_SCRIPT_GLOB = (
    "03_俄罗斯2022年初疫情波_RSVI均值五分组_主体等权综合分析*.py"
)

# 手动指定原综合分析脚本。
# 通常保持None即可；程序会从当前目录、项目根目录及其子目录自动搜索。
# 例如：
# ORIGINAL_SCRIPT_MANUAL = Path(
#     r"C:/pycharm/RUS/数据处理-1/"
#     r"analyze_russia_wave.py"
# )
ORIGINAL_SCRIPT_MANUAL = _COUNTRY_DIR / "code/analysis/analyze_russia_wave.py"

# 从当前脚本目录向上最多检查多少级目录。
# 当前脚本位于 C:/pycharm/RUS/数据图 时，
# 会自动把 C:/pycharm/RUS 作为主要搜索根目录。
ORIGINAL_SCRIPT_SEARCH_PARENT_LEVELS = 3

WINDOW_TAG = (
    f"B_{B_WINDOW_START}_{B_WINDOW_END}"
    f"__C_{C_WINDOW_START}_{C_WINDOW_END}"
)

OUTPUT_DIR = (
    SCRIPT_DIR
    / f"05_俄罗斯RSVI异质性_四图共识极端固定标签_{WINDOW_TAG}_输出"
)
COMBINED_DIR = OUTPUT_DIR / "组合图"
SINGLE_DIR = OUTPUT_DIR / "单图"
TABLE_DIR = OUTPUT_DIR / "数据表"


# ============================================================
# 3. 绘图风格
# ============================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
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
# 4. 四个面板配置
# ============================================================
PANELS: Sequence[Dict[str, str]] = [
    # A：暴发日－播种代理日
    {
        "panel": "A",
        "x": "rsvi_sd",
        "y": "seed_to_outbreak_days",
        "title": TITLE_A,
        "xlabel": COMMON_XLABEL,
        "ylabel": "暴发日－播种代理日（天）",
        "file_stem": "A_RSVI标准差_暴发日减播种代理日",
        "point_color": "#F2A900",
        "line_color": "#D98B00",
    },

    # B：峰值病例率
    # 美国图使用县级峰值病例率变异系数，但当前俄罗斯主体级数据
    # 无法直接构造同口径的主体内部县级CV，因此保留峰值病例率。
    {
        "panel": "B",
        "x": "rsvi_sd",
        "y": "peak_rate",
        "title": TITLE_B,
        "xlabel": COMMON_XLABEL,
        "ylabel": "峰值病例率（例/10万人/日）",
        "file_stem": "B_RSVI标准差_峰值病例率",
        "point_color": "#D73027",
        "line_color": "#B2182B",
    },

    # C：播种后0—27天平均病例率
    {
        "panel": "C",
        "x": "rsvi_sd",
        "y": "custom_seed_mean_rate",
        "title": TITLE_C,
        "xlabel": COMMON_XLABEL,
        "ylabel": (
            f"播种后{B_WINDOW_START}—{B_WINDOW_END}天"
            f"平均病例率（例/10万人/日）"
        ),
        "file_stem": (
            f"C_RSVI标准差_播种后"
            f"{B_WINDOW_START}至{B_WINDOW_END}天平均病例率"
        ),
        "point_color": "#2CA25F",
        "line_color": "#238B45",
    },

    # D：峰值后0—27天相对病例水平
    # 恢复原指标：峰后窗口平均病例率 / 峰值病例率
    {
        "panel": "D",
        "x": "rsvi_sd",
        "y": "custom_post_peak_rel",
        "title": TITLE_D,
        "xlabel": COMMON_XLABEL,
        "ylabel": (
            f"峰值后{C_WINDOW_START}—{C_WINDOW_END}天"
            f"平均病例率／峰值病例率"
        ),
        "file_stem": (
            f"D_RSVI标准差_峰值后"
            f"{C_WINDOW_START}至{C_WINDOW_END}天相对病例水平"
        ),
        "point_color": "#A50F15",
        "line_color": "#7F0000",
    },
]


# ============================================================
# 5. 读取原综合脚本
# ============================================================
def find_original_script() -> Path:
    """
    自动寻找原综合分析脚本。

    搜索顺序：
    1. ORIGINAL_SCRIPT_MANUAL手动指定路径；
    2. 当前脚本所在目录；
    3. 当前目录的各级父目录；
    4. 上述目录下的子文件夹，例如“数据处理-1”。

    因此本脚本可以放在“数据图”目录，
    原综合分析脚本可以继续放在“数据处理-1”目录。
    """
    current_file = Path(__file__).resolve()

    # 1. 手动指定
    if ORIGINAL_SCRIPT_MANUAL is not None:
        manual_path = Path(
            ORIGINAL_SCRIPT_MANUAL
        ).expanduser().resolve()

        if not manual_path.exists():
            raise FileNotFoundError(
                "ORIGINAL_SCRIPT_MANUAL指定的文件不存在：\n"
                f"  {manual_path}"
            )

        if manual_path == current_file:
            raise ValueError(
                "ORIGINAL_SCRIPT_MANUAL不能指向当前绘图脚本本身。"
            )

        print("使用手动指定的原综合分析脚本：")
        print("  ", manual_path)
        return manual_path

    # 2. 构建候选搜索根目录
    search_roots = []
    current = SCRIPT_DIR.resolve()

    for _ in range(
        ORIGINAL_SCRIPT_SEARCH_PARENT_LEVELS + 1
    ):
        if current not in search_roots:
            search_roots.append(current)

        if current.parent == current:
            break

        current = current.parent

    candidates = []

    for root in search_roots:
        # 先搜索根目录本身
        try:
            candidates.extend(
                path.resolve()
                for path in root.glob(
                    ORIGINAL_SCRIPT_GLOB
                )
                if path.is_file()
            )
        except (PermissionError, OSError):
            pass

        # 再递归搜索根目录下所有子文件夹
        try:
            candidates.extend(
                path.resolve()
                for path in root.rglob(
                    ORIGINAL_SCRIPT_GLOB
                )
                if path.is_file()
            )
        except (PermissionError, OSError):
            pass

    # 去重，并排除当前代码和输出目录中的副本
    unique_candidates = []

    for path in candidates:
        if path == current_file:
            continue

        if "输出" in path.parts:
            continue

        if path not in unique_candidates:
            unique_candidates.append(path)

    if not unique_candidates:
        checked = "\n".join(
            f"  - {root}"
            for root in search_roots
        )

        raise FileNotFoundError(
            "未找到原综合分析脚本：\n"
            f"  {ORIGINAL_SCRIPT_GLOB}\n\n"
            "已经跨文件夹搜索以下目录及其子目录：\n"
            f"{checked}\n\n"
            "处理方法：\n"
            "1. 确认原综合分析脚本仍在RUS项目目录中；或\n"
            "2. 在代码顶部通过ORIGINAL_SCRIPT_MANUAL指定完整路径。"
        )

    def candidate_score(
        path: Path,
    ) -> tuple:
        parent_text = str(
            path.parent
        ).lower()
        name_text = path.name.lower()

        return (
            # 优先选择“数据处理-1”目录
            int("数据处理-1" in str(path.parent)),
            int("数据处理" in str(path.parent)),
            # 优先标准文件名，不选择带括号复制后缀的版本
            int("(" not in path.stem and ")" not in path.stem),
            # 优先非“修正版”等派生名称
            int("修正版" not in name_text),
            # 最后按修改时间选择较新的文件
            path.stat().st_mtime,
        )

    selected = max(
        unique_candidates,
        key=candidate_score,
    )

    print("自动找到原综合分析脚本：")
    print("  ", selected)

    if len(unique_candidates) > 1:
        print(
            f"共找到{len(unique_candidates)}个候选文件，"
            "已优先选择数据处理目录中的标准版本。"
        )

    return selected


def load_original_module(path: Path) -> ModuleType:
    module_name = "russia_rsvi_original_analysis"

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载原综合分析脚本：{path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def validate_original_module(module: ModuleType) -> None:
    required_functions = [
        "find_rsvi_file",
        "load_rsvi_info",
        "load_covid_daily",
        "build_subject_series",
        "calculate_all_metrics",
        "build_fixed_sample",
    ]

    missing = [
        name for name in required_functions
        if not hasattr(module, name)
    ]

    if missing:
        raise AttributeError(
            "原综合分析脚本缺少以下函数：\n"
            + "\n".join(f"  - {name}" for name in missing)
        )

    if not hasattr(module, "COVID_FILE"):
        raise AttributeError("原综合分析脚本中未定义 COVID_FILE。")


# ============================================================
# 6. 从原始数据重新构建病例率和疫情波
# ============================================================
def rebuild_from_raw_data(
    core: ModuleType,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    rsvi_file = core.find_rsvi_file()

    print("读取原始病例数据：", core.COVID_FILE)
    print("读取原始RSVI数据：", rsvi_file)

    info, rsvi_fields = core.load_rsvi_info(rsvi_file)
    covid, covid_fields, is_cumulative, negative_count = (
        core.load_covid_daily(core.COVID_FILE)
    )

    panel, quality, match_diag = core.build_subject_series(covid, info)
    if panel.empty:
        raise RuntimeError(
            "没有构建出有效联邦主体时间序列，请检查原始数据和字段。"
        )

    metrics = core.calculate_all_metrics(panel)
    fixed, metrics_all = core.build_fixed_sample(metrics)

    # 保存基础诊断，便于核查
    quality.to_csv(
        TABLE_DIR / "基础数据质量与排除原因.csv",
        index=False,
        encoding="utf-8-sig",
    )
    match_diag.to_csv(
        TABLE_DIR / "地区名称未匹配诊断.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics_all.to_csv(
        TABLE_DIR / "重新识别的全部主体疫情波指标.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata = {
        "original_script": str(find_original_script()),
        "covid_file": str(core.COVID_FILE),
        "rsvi_file": str(rsvi_file),
        "covid_is_cumulative": is_cumulative,
        "negative_daily_values_clipped": negative_count,
        "base_panel_subjects": panel["region_key"].nunique(),
        "wave_valid_subjects": int(metrics_all["wave_valid"].sum()),
        "original_fixed_sample_n": len(fixed),
        "covid_region_field": covid_fields.get("region"),
        "covid_date_field": covid_fields.get("date"),
        "covid_cases_field": covid_fields.get("cases"),
        "rsvi_region_field": rsvi_fields.get("region"),
        "rsvi_mean_field": rsvi_fields.get("rsvi_mean"),
        "rsvi_sd_field": rsvi_fields.get("rsvi_sd"),
    }

    return panel, fixed, metadata


# ============================================================
# 7. 根据自定义天数重新计算 B、C 指标
# ============================================================
def validate_windows() -> None:
    if B_WINDOW_START > B_WINDOW_END:
        raise ValueError(
            "图B时间窗口错误：B_WINDOW_START 必须小于或等于 B_WINDOW_END。"
        )

    if C_WINDOW_START > C_WINDOW_END:
        raise ValueError(
            "图C时间窗口错误：C_WINDOW_START 必须小于或等于 C_WINDOW_END。"
        )


def get_complete_window(
    series: pd.Series,
    anchor: pd.Timestamp,
    start_offset: int,
    end_offset: int,
) -> pd.Series | None:
    expected_dates = pd.date_range(
        anchor + pd.Timedelta(days=start_offset),
        anchor + pd.Timedelta(days=end_offset),
        freq="D",
    )

    values = series.reindex(expected_dates)

    if values.isna().any():
        return None

    return values.astype(float)


def calculate_custom_metrics(
    panel: pd.DataFrame,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    result = fixed.copy()

    # 与美国标准差图尽量统一的指标
    result["custom_seed_mean_rate"] = np.nan
    result["custom_post_peak_mean_rate"] = np.nan

    # 同时保留原俄罗斯代码指标，便于结果核查
    result["custom_seed_auc"] = np.nan
    result["custom_post_peak_rel"] = np.nan

    result["custom_b_window_complete"] = False
    result["custom_c_window_complete"] = False

    panel_groups = {
        key: (
            sub.sort_values("date")
            .set_index("date")["rate_ma7"]
            .astype(float)
        )
        for key, sub in panel.groupby(
            "region_key",
            sort=False,
        )
    }

    for idx, row in result.iterrows():
        region_key = row["region_key"]

        if region_key not in panel_groups:
            continue

        series = panel_groups[region_key]

        seed_date = pd.to_datetime(
            row.get("seed_date"),
            errors="coerce",
        )
        peak_date = pd.to_datetime(
            row.get("peak_date"),
            errors="coerce",
        )
        peak_rate = pd.to_numeric(
            pd.Series([row.get("peak_rate")]),
            errors="coerce",
        ).iloc[0]

        # 图B：播种后0—27天平均病例率
        if pd.notna(seed_date):
            b_values = get_complete_window(
                series,
                pd.Timestamp(seed_date),
                B_WINDOW_START,
                B_WINDOW_END,
            )

            if b_values is not None:
                result.at[
                    idx,
                    "custom_seed_mean_rate",
                ] = float(b_values.mean())

                # 保留原来的累计病例率AUC
                result.at[
                    idx,
                    "custom_seed_auc",
                ] = float(b_values.sum())

                result.at[
                    idx,
                    "custom_b_window_complete",
                ] = True

        # 图C：峰值后0—27天平均病例率
        if pd.notna(peak_date):
            c_values = get_complete_window(
                series,
                pd.Timestamp(peak_date),
                C_WINDOW_START,
                C_WINDOW_END,
            )

            if c_values is not None:
                c_mean = float(c_values.mean())

                result.at[
                    idx,
                    "custom_post_peak_mean_rate",
                ] = c_mean

                # 峰值有效时，同时保留原来的相对病例水平
                if pd.notna(peak_rate) and peak_rate > 0:
                    result.at[
                        idx,
                        "custom_post_peak_rel",
                    ] = float(
                        c_mean / peak_rate
                    )

                result.at[
                    idx,
                    "custom_c_window_complete",
                ] = True

    if REQUIRE_SAME_SAMPLE_ALL_PANELS:
        result = result[
            result["custom_b_window_complete"]
            & result["custom_c_window_complete"]
        ].copy()

    result = result.reset_index(drop=True)
    return result


# ============================================================
# 8. 相关、拟合与标注
# ============================================================
def safe_correlations(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, float, float, float]:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, np.nan, np.nan

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_rho, spearman_p = spearmanr(x, y)

    return (
        float(pearson_r),
        float(pearson_p),
        float(spearman_rho),
        float(spearman_p),
    )


def format_p(value: float) -> str:
    if not np.isfinite(value):
        return "= NA"
    return "< 0.001" if value < 0.001 else f"= {value:.3f}"


def linear_fit_with_ci(
    x: np.ndarray,
    y: np.ndarray,
    x_display_min: Optional[float] = None,
    x_display_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    一元线性拟合及95%置信区间。

    当EXTEND_CI_TO_X_AXIS_LIMITS=True时，拟合线与置信区间
    延伸到完整X轴左右边界，与德国散点图保持一致。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 2 or np.unique(x).size < 2:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty

    slope, intercept = np.polyfit(x, y, 1)

    x_min = float(np.min(x))
    x_max = float(np.max(x))

    if EXTEND_CI_TO_X_AXIS_LIMITS:
        if x_display_min is not None and np.isfinite(x_display_min):
            x_min = float(x_display_min)
        if x_display_max is not None and np.isfinite(x_display_max):
            x_max = float(x_display_max)

    if x_max <= x_min:
        x_min = float(np.min(x))
        x_max = float(np.max(x))

    x_line = np.linspace(x_min, x_max, 300)
    y_fit = intercept + slope * x_line

    n = len(x)
    if n <= 2:
        nan_array = np.full_like(y_fit, np.nan, dtype=float)
        return x_line, y_fit, nan_array, nan_array

    residual = y - (intercept + slope * x)
    residual_se = math.sqrt(np.sum(residual ** 2) / (n - 2))

    x_mean = float(np.mean(x))
    sxx = float(np.sum((x - x_mean) ** 2))

    if sxx <= 0:
        nan_array = np.full_like(y_fit, np.nan, dtype=float)
        return x_line, y_fit, nan_array, nan_array

    t_critical = float(student_t.ppf(0.975, df=n - 2))
    margin = (
        t_critical
        * residual_se
        * np.sqrt(1.0 / n + (x_line - x_mean) ** 2 / sxx)
    )

    return x_line, y_fit, y_fit - margin, y_fit + margin


def _absolute_zscore(
    values: np.ndarray,
) -> np.ndarray:
    """返回绝对Z分数；变量无变异时返回0。"""
    array = np.asarray(
        values,
        dtype=float,
    )

    std = float(
        np.nanstd(
            array,
            ddof=0,
        )
    )

    if (
        not np.isfinite(std)
        or std <= 0
    ):
        return np.zeros(
            len(array),
            dtype=float,
        )

    mean = float(
        np.nanmean(array)
    )

    return np.abs(
        (array - mean) / std
    )


def calculate_panel_extreme_scores(
    work: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> np.ndarray:
    """
    计算一个面板内每个主体的极端程度。

    综合三部分：
    - X轴极端程度：20%；
    - Y轴极端程度：45%；
    - 相对回归线的残差极端程度：35%。

    之后转换为0—1百分位，数值越接近1越极端。
    """
    x = work[
        x_col
    ].to_numpy(
        dtype=float
    )
    y = work[
        y_col
    ].to_numpy(
        dtype=float
    )

    zx = _absolute_zscore(x)
    zy = _absolute_zscore(y)

    if (
        len(work) >= 3
        and np.nanstd(x) > 0
        and np.nanstd(y) > 0
    ):
        slope, intercept = np.polyfit(
            x,
            y,
            1,
        )
        residual = (
            y
            - (
                intercept
                + slope * x
            )
        )
        zr = _absolute_zscore(
            residual
        )
    else:
        zr = np.zeros(
            len(work),
            dtype=float,
        )

    raw_score = (
        0.20 * zx
        + 0.45 * zy
        + 0.35 * zr
    )

    return (
        pd.Series(
            raw_score,
            index=work.index,
        )
        .rank(
            method="average",
            pct=True,
        )
        .to_numpy(
            dtype=float
        )
    )


def select_consensus_annotation_regions(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    在绘图前一次性确定A—D四图共同使用的标签名单。

    选择原则：
    1. 每个面板独立计算主体的极端程度百分位；
    2. 统计该主体在多少个面板进入极端程度前25%；
    3. 优先选择至少在3个面板都偏极端的主体；
    4. 标签数量自动限制在4—8个；
    5. 若满足条件者不足4个，按四图综合得分补足。

    因此四个面板以及四张单图始终使用同一组标签，
    同时这些主体尽量在多个面板中都处于偏极端位置。
    """
    base_columns = [
        "region",
    ]

    if "label" in data.columns:
        base_columns.append(
            "label"
        )

    score_table = (
        data[
            base_columns
        ]
        .drop_duplicates(
            "region"
        )
        .copy()
    )

    if "label" not in score_table.columns:
        score_table[
            "label"
        ] = score_table[
            "region"
        ].astype(str)

    score_table[
        "region"
    ] = score_table[
        "region"
    ].astype(str)

    panel_score_columns: List[str] = []

    for cfg in PANELS:
        x_col = cfg["x"]
        y_col = cfg["y"]
        panel_letter = cfg[
            "panel"
        ]
        score_column = (
            f"PANEL_{panel_letter}_"
            "EXTREME_PERCENTILE"
        )

        columns = [
            "region",
            x_col,
            y_col,
        ]

        panel_work = (
            data[
                columns
            ]
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna()
            .copy()
        )

        panel_work[
            "region"
        ] = panel_work[
            "region"
        ].astype(str)

        if panel_work.empty:
            panel_score = pd.DataFrame(
                columns=[
                    "region",
                    score_column,
                ]
            )
        else:
            panel_work[
                score_column
            ] = (
                calculate_panel_extreme_scores(
                    panel_work,
                    x_col,
                    y_col,
                )
            )

            panel_score = (
                panel_work[
                    [
                        "region",
                        score_column,
                    ]
                ]
                .drop_duplicates(
                    "region"
                )
            )

        score_table = (
            score_table.merge(
                panel_score,
                on="region",
                how="left",
                validate="one_to_one",
            )
        )
        panel_score_columns.append(
            score_column
        )

    score_values = score_table[
        panel_score_columns
    ]

    score_table[
        "AVAILABLE_PANEL_COUNT"
    ] = score_values.notna().sum(
        axis=1
    )

    score_table[
        "EXTREME_PANEL_COUNT"
    ] = (
        score_values
        .ge(
            CONSENSUS_PANEL_PERCENTILE_THRESHOLD
        )
        .sum(axis=1)
    )

    score_table[
        "MEAN_EXTREME_PERCENTILE"
    ] = score_values.mean(
        axis=1,
        skipna=True,
    )

    score_table[
        "MIN_EXTREME_PERCENTILE"
    ] = score_values.min(
        axis=1,
        skipna=True,
    )

    # 平均百分位反映总体极端程度；
    # 最低百分位确保所选点不是只在一个面板中极端。
    score_table[
        "CONSENSUS_EXTREME_SCORE"
    ] = (
        0.65
        * score_table[
            "MEAN_EXTREME_PERCENTILE"
        ]
        + 0.35
        * score_table[
            "MIN_EXTREME_PERCENTILE"
        ]
    )

    # 优先要求四个面板都有有效值。
    complete = score_table[
        score_table[
            "AVAILABLE_PANEL_COUNT"
        ].eq(
            len(PANELS)
        )
    ].copy()

    if len(complete) >= ANNOTATE_MIN_POINTS:
        candidates = complete
    else:
        candidates = score_table[
            score_table[
                "AVAILABLE_PANEL_COUNT"
            ].gt(0)
        ].copy()

    candidates = (
        candidates.sort_values(
            [
                "EXTREME_PANEL_COUNT",
                "CONSENSUS_EXTREME_SCORE",
                "MEAN_EXTREME_PERCENTILE",
                "region",
            ],
            ascending=[
                False,
                False,
                False,
                True,
            ],
            kind="mergesort",
        )
        .reset_index(
            drop=True
        )
    )

    if ANNOTATE_MODE == "none":
        return candidates.iloc[
            0:0
        ].copy()

    if ANNOTATE_MODE == "all":
        selected = candidates.copy()
    elif ANNOTATE_MODE == "consensus":
        strong = candidates[
            candidates[
                "EXTREME_PANEL_COUNT"
            ].ge(
                CONSENSUS_MIN_EXTREME_PANELS
            )
        ].copy()

        if len(strong) >= ANNOTATE_MIN_POINTS:
            selected_count = min(
                len(strong),
                ANNOTATE_MAX_POINTS,
            )
            selected = strong.head(
                selected_count
            ).copy()
        else:
            selected_count = min(
                max(
                    ANNOTATE_MIN_POINTS,
                    len(strong),
                ),
                ANNOTATE_MAX_POINTS,
                len(candidates),
            )
            selected = candidates.head(
                selected_count
            ).copy()
    else:
        raise ValueError(
            "ANNOTATE_MODE只能是"
            "'none'、'all'或'consensus'。"
        )

    selected[
        "ANNOTATION_RANK"
    ] = np.arange(
        1,
        len(selected) + 1,
    )

    return selected


# ============================================================
# 9. 坐标轴工具
# ============================================================

X_MAJOR_TICKS = [0.3, 0.9, 1.5]
X_MINOR_TICKS = [0.6, 1.2]

# X轴左右、Y轴上下均保留3%外侧空白。
AXIS_OUTER_MARGIN_FRACTION = 0.03

# Y轴固定为3个主刻度；相邻主刻度中间自动加入1个次刻度。
Y_MAJOR_TICK_COUNT = 3

# ------------------------------------------------------------
# A—D四图的Y轴手动控制
# ------------------------------------------------------------
# None：按照实际数据自动生成3个主刻度。
# 手动设置示例：
# "A": {
#     "ylim": (0.0, 30.0),
#     "major": [0.0, 15.0, 30.0],
# },
#
# ylim控制Y轴基础范围，major必须恰好填写3个主刻度；
# 实际图面会在ylim上下额外保留3%空白。
Y_AXIS_SETTINGS = {
    "A": {
        "ylim": (-5, 25.0),
        "major": [-5, 10.0, 25.0],
    },
    "B": {
        "ylim": (-400, 1200.0),
        "major": [-400, 400, 1200.0],
    },
    "C": {
        "ylim": (-400, 800.0),
        "major": [-400, 200, 800.0],
    },
    "D": {
        "ylim": (0.2, 1.0),
        "major": [0.2, 0.6, 1.0],
    },
}


def choose_nice_step(raw_step: float) -> float:
    if (
        not np.isfinite(raw_step)
        or raw_step <= 0
    ):
        return 1.0

    exponent = math.floor(
        math.log10(raw_step)
    )
    base = raw_step / (10 ** exponent)

    candidates = [
        1.0,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        10.0,
    ]

    for candidate in candidates:
        if base <= candidate:
            return candidate * (10 ** exponent)

    return 10.0 * (10 ** exponent)


def build_y_ticks(
    values: np.ndarray,
) -> Tuple[List[float], List[float]]:
    """根据实际数据自动生成3个整洁的Y轴主刻度和中点次刻度。"""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]

    if len(finite) == 0:
        majors = [0.0, 0.5, 1.0]
        minors = [0.25, 0.75]
        return majors, minors

    data_min = float(finite.min())
    data_max = float(finite.max())

    if math.isclose(data_min, data_max):
        base = abs(data_min) if data_min != 0 else 1.0
        data_min -= 0.1 * base
        data_max += 0.1 * base

    raw_step = (
        data_max - data_min
    ) / max(Y_MAJOR_TICK_COUNT - 1, 1)
    step = choose_nice_step(raw_step)

    tick_min = math.floor(data_min / step) * step
    tick_max = tick_min + step * (Y_MAJOR_TICK_COUNT - 1)

    if tick_max < data_max:
        tick_max = math.ceil(data_max / step) * step
        tick_min = tick_max - step * (Y_MAJOR_TICK_COUNT - 1)

    majors = [
        tick_min + i * step
        for i in range(Y_MAJOR_TICK_COUNT)
    ]
    minors = [
        (majors[i] + majors[i + 1]) / 2.0
        for i in range(len(majors) - 1)
    ]

    return majors, minors


def format_axis_tick(value: float) -> str:
    abs_value = abs(value)

    if abs_value < 1:
        return f"{value:.2f}"

    if abs_value < 10:
        return f"{value:.1f}"

    if abs_value < 100:
        return f"{value:.0f}"

    return f"{value:.0f}"


def style_scatter_axes(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    panel_letter: str,
) -> None:
    """
    俄罗斯A—D散点图坐标轴：
    - X轴固定3个主刻度，并在完整数据/刻度范围左右保留3%空白；
    - Y轴固定3个主刻度，可由Y_AXIS_SETTINGS逐图手动设置；
    - 相邻主刻度中间设置1个次刻度；
    - 四周边框保留、刻度朝内、无网格。
    """
    x_finite = np.asarray(x, dtype=float)
    x_finite = x_finite[np.isfinite(x_finite)]

    x_tick_min = float(X_MAJOR_TICKS[0])
    x_tick_max = float(X_MAJOR_TICKS[-1])
    x_data_min = float(x_finite.min()) if len(x_finite) else x_tick_min
    x_data_max = float(x_finite.max()) if len(x_finite) else x_tick_max

    x_min = min(x_tick_min, x_data_min)
    x_max = max(x_tick_max, x_data_max)
    x_span = x_max - x_min
    if x_span <= 0:
        x_span = max(x_tick_max - x_tick_min, 1.0)

    x_pad = x_span * AXIS_OUTER_MARGIN_FRACTION

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.xaxis.set_major_locator(FixedLocator(X_MAJOR_TICKS))
    ax.xaxis.set_major_formatter(
        FixedFormatter([f"{value:.1f}" for value in X_MAJOR_TICKS])
    )
    ax.xaxis.set_minor_locator(FixedLocator(X_MINOR_TICKS))

    y_finite = np.asarray(y, dtype=float)
    y_finite = y_finite[np.isfinite(y_finite)]

    manual_setting = Y_AXIS_SETTINGS.get(panel_letter)

    if manual_setting is not None:
        if "ylim" not in manual_setting or "major" not in manual_setting:
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]必须同时包含'ylim'和'major'。"
            )

        y_limits = tuple(float(value) for value in manual_setting["ylim"])
        y_major_ticks = [float(value) for value in manual_setting["major"]]

        if len(y_limits) != 2 or y_limits[1] <= y_limits[0]:
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]['ylim']必须为(下限, 上限)。"
            )
        if len(y_major_ticks) != Y_MAJOR_TICK_COUNT:
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]['major']必须恰好包含"
                f"{Y_MAJOR_TICK_COUNT}个主刻度。"
            )
        if y_major_ticks != sorted(y_major_ticks):
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]['major']必须从小到大排列。"
            )
        if y_major_ticks[0] < y_limits[0] or y_major_ticks[-1] > y_limits[1]:
            raise ValueError(
                f"Y_AXIS_SETTINGS[{panel_letter!r}]的主刻度必须位于ylim范围内。"
            )

        y_minor_ticks = [
            (y_major_ticks[i] + y_major_ticks[i + 1]) / 2.0
            for i in range(len(y_major_ticks) - 1)
        ]

        y_span = y_limits[1] - y_limits[0]
        y_pad = y_span * AXIS_OUTER_MARGIN_FRACTION
        display_y_min = y_limits[0] - y_pad
        display_y_max = y_limits[1] + y_pad

    else:
        y_major_ticks, y_minor_ticks = build_y_ticks(y_finite)

        y_tick_min = float(y_major_ticks[0])
        y_tick_max = float(y_major_ticks[-1])
        y_tick_span = y_tick_max - y_tick_min
        if y_tick_span <= 0:
            y_tick_span = 1.0

        y_pad = y_tick_span * AXIS_OUTER_MARGIN_FRACTION
        y_data_min = float(y_finite.min()) if len(y_finite) else y_tick_min
        y_data_max = float(y_finite.max()) if len(y_finite) else y_tick_max

        display_y_min = min(y_tick_min, y_data_min) - y_pad
        display_y_max = max(y_tick_max, y_data_max) + y_pad

    ax.set_ylim(display_y_min, display_y_max)
    ax.yaxis.set_major_locator(FixedLocator(y_major_ticks))
    ax.yaxis.set_major_formatter(
        FixedFormatter([format_axis_tick(value) for value in y_major_ticks])
    )
    ax.yaxis.set_minor_locator(FixedLocator(y_minor_ticks))

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=5,
        width=0.9,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.8,
    )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)

    ax.grid(False)


# ============================================================
# 10. 绘图
# ============================================================
def draw_scatter_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    cfg: Dict[str, str],
    annotation_regions: set[str],
) -> Dict[str, object]:
    x_col = cfg["x"]
    y_col = cfg["y"]
    panel_letter = cfg["panel"]

    columns = ["region", x_col, y_col]
    if "label" in data.columns:
        columns.insert(1, "label")

    work = (
        data[columns]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .copy()
    )

    if "label" not in work.columns:
        work["label"] = work["region"].astype(str)

    x = work[x_col].to_numpy(dtype=float)
    y = work[y_col].to_numpy(dtype=float)

    pearson_r, pearson_p, spearman_rho, spearman_p = (
        safe_correlations(x, y)
    )

    point_color = cfg["point_color"]
    line_color = cfg["line_color"]

    # 散点大小固定为180。
    ax.scatter(
        x,
        y,
        s=POINT_SIZE,
        color=point_color,
        alpha=POINT_ALPHA,
        edgecolors="black",
        linewidths=POINT_EDGE_WIDTH,
        zorder=3,
    )

    ax.set_title(f"({panel_letter}) {cfg['title']}")
    ax.set_xlabel(cfg["xlabel"])
    ax.set_ylabel(cfg["ylabel"])

    # 先确定完整坐标轴，再让拟合线和置信区间延伸到X轴边界。
    style_scatter_axes(
        ax=ax,
        x=x,
        y=y,
        panel_letter=panel_letter,
    )

    if len(work) >= 3 and np.nanstd(x) > 0:
        x_display_min, x_display_max = ax.get_xlim()
        xs, fitted, ci_low, ci_high = linear_fit_with_ci(
            x,
            y,
            x_display_min=x_display_min,
            x_display_max=x_display_max,
        )

        if len(xs):
            ax.plot(
                xs,
                fitted,
                color=line_color,
                linestyle="--",
                linewidth=REGRESSION_LINEWIDTH,
                label="线性拟合",
                zorder=2,
            )

            if np.isfinite(ci_low).any():
                ax.fill_between(
                    xs,
                    ci_low,
                    ci_high,
                    color=point_color,
                    alpha=CI_ALPHA,
                    label="95%置信区间",
                    zorder=1,
                )

    # A—D四个面板使用同一组预先选定的共识极端点标签。
    annotation_rows = work[
        work["region"]
        .astype(str)
        .isin(annotation_regions)
    ].copy()

    for _, row in annotation_rows.iterrows():
        text = str(row["label"])
        if len(text) > 14:
            text = str(row["region"])[:14]

        ax.annotate(
            text,
            (row[x_col], row[y_col]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=15,
            alpha=0.90,
        )

    stats_text = (
        f"N = {len(work)}\n"
        f"Pearson r = {pearson_r:.3f}, p {format_p(pearson_p)}\n"
        f"Spearman ρ = {spearman_rho:.3f}, p {format_p(spearman_p)}"
    )

    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "white",
            "alpha": 0.88,
            "edgecolor": "0.72",
        },
        zorder=5,
    )

    if len(y) > 0 and np.nanmin(y) < 0 < np.nanmax(y):
        ax.axhline(
            0,
            linewidth=0.7,
            linestyle=":",
            alpha=0.65,
            zorder=0,
        )

    if len(work) >= 3 and np.nanstd(x) > 0:
        ax.legend(loc="best", frameon=True, fontsize=7.8)

    return {
        "panel": panel_letter,
        "title": cfg["title"],
        "x": x_col,
        "y": y_col,
        "N": len(work),
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
    }


def save_figure(
    fig: plt.Figure,
    folder: Path,
    stem: str,
) -> None:
    fig.savefig(
        folder / f"{stem}.png",
        dpi=SAVE_PNG_DPI,
        facecolor="white",
    )

    if SAVE_PDF:
        fig.savefig(
            folder / f"{stem}.pdf",
            facecolor="white",
        )

    plt.close(fig)


def plot_combined(
    data: pd.DataFrame,
    annotation_regions: set[str],
) -> List[Dict[str, object]]:
    fig, axes = plt.subplots(2, 2, figsize=COMBINED_FIGSIZE)
    statistics: List[Dict[str, object]] = []

    for ax, cfg in zip(axes.ravel(), PANELS):
        statistics.append(
            draw_scatter_panel(
                ax,
                data,
                cfg,
                annotation_regions,
            )
        )

    fig.suptitle(
        COMBINED_MAIN_TITLE,
        fontsize=14,
        y=0.995,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.975],
        h_pad=2.1,
        w_pad=1.7,
    )

    save_figure(
        fig,
        COMBINED_DIR,
        f"01_RSVI异质性_ABCD_共识极端固定标签_2×2组合图_{WINDOW_TAG}",
    )

    return statistics


def plot_single_panels(
    data: pd.DataFrame,
    annotation_regions: set[str],
) -> None:
    for cfg in PANELS:
        fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
        draw_scatter_panel(
            ax,
            data,
            cfg,
            annotation_regions,
        )
        fig.tight_layout()
        save_figure(
            fig,
            SINGLE_DIR,
            (
                f"{cfg['file_stem']}"
                "_共识极端固定标签"
            ),
        )


# ============================================================
# 10. 主程序
# ============================================================
def main() -> None:
    validate_windows()

    for folder in [OUTPUT_DIR, COMBINED_DIR, SINGLE_DIR, TABLE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("俄罗斯 RSVI 异质性精选四图：美国标准差图样式")
    print(f"图B窗口：{B_WINDOW_START}—{B_WINDOW_END}天")
    print(f"图C窗口：{C_WINDOW_START}—{C_WINDOW_END}天")
    print("输出目录：", OUTPUT_DIR)
    print("=" * 78)

    original_script = find_original_script()
    print("调用原综合分析脚本：", original_script.name)

    core = load_original_module(original_script)
    validate_original_module(core)

    panel, fixed, metadata = rebuild_from_raw_data(core)
    custom = calculate_custom_metrics(panel, fixed)

    if custom.empty:
        raise RuntimeError(
            "自定义窗口筛选后没有可绘图主体。"
            "请缩短时间窗口或检查原始数据日期范围。"
        )

    annotation_table = (
        select_consensus_annotation_regions(
            custom
        )
    )
    annotation_regions = set(
        annotation_table[
            "region"
        ].astype(str)
    )

    statistics = plot_combined(
        custom,
        annotation_regions,
    )
    plot_single_panels(
        custom,
        annotation_regions,
    )

    annotation_table.to_csv(
        TABLE_DIR
        / (
            "共识极端固定标签名单_"
            f"{WINDOW_TAG}.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    custom.to_csv(
        TABLE_DIR / f"自定义窗口主体指标_{WINDOW_TAG}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(statistics).to_csv(
        TABLE_DIR / f"四图相关系数汇总_{WINDOW_TAG}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata.update({
        "b_window_start": B_WINDOW_START,
        "b_window_end": B_WINDOW_END,
        "b_window_days": B_WINDOW_END - B_WINDOW_START + 1,
        "c_window_start": C_WINDOW_START,
        "c_window_end": C_WINDOW_END,
        "c_window_days": C_WINDOW_END - C_WINDOW_START + 1,
        "require_same_sample_all_panels": REQUIRE_SAME_SAMPLE_ALL_PANELS,
        "final_plot_sample_n": len(custom),
        "annotation_mode": ANNOTATE_MODE,
        "annotation_min_points": ANNOTATE_MIN_POINTS,
        "annotation_max_points": ANNOTATE_MAX_POINTS,
        "annotation_selected_n": len(annotation_table),
        "consensus_panel_percentile_threshold": (
            CONSENSUS_PANEL_PERCENTILE_THRESHOLD
        ),
        "consensus_min_extreme_panels": (
            CONSENSUS_MIN_EXTREME_PANELS
        ),
    })

    pd.DataFrame([metadata]).to_csv(
        TABLE_DIR / f"运行参数_{WINDOW_TAG}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n运行完成。")
    print(f"原固定核心样本数：{len(fixed)}")
    print(f"最终绘图样本数：{len(custom)}")
    print("已生成：")
    print("  1张 2×2 组合图：PNG + PDF")
    print("  4张独立图：每张 PNG + PDF")
    print("  自定义窗口主体指标表")
    print("  四图相关系数汇总表")
    print("  共识极端固定标签名单")
    print("  运行参数表")
    print(
        "固定标签数量："
        f"{len(annotation_table)}"
    )
    if not annotation_table.empty:
        print(
            "固定标签主体："
            + "、".join(
                annotation_table[
                    "label"
                ].astype(str)
            )
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print("\n程序运行失败：")
        print(exc)
        raise
