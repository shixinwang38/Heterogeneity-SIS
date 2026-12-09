# -*- coding: utf-8 -*-
"""
2018 年美国县级 SVI：单表预处理脚本

目录结构：
US-realdata/
├─ 原数据/
│  └─ SVI_2018_US_county.csv
└─ 预处理数据/
   └─ preprocess_usa_svi.py   ← 本脚本放在这里

输出：
预处理数据/SVI2018_US_COUNTY_preprocessed.csv

说明：
- 只生成一个全国县级基础表；
- 同时计算全国标准化值和各州内部标准化值；
- 后续研究任意州时按 ST_ABBR 筛选；
- 当前不计算 R_i，后续再根据 μ 和 σ_R 批量生成：
      R_i = μ + σ_R * SVI_z_state
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


from pathlib import Path
import sys
import numpy as np
import pandas as pd


# ============================================================
# 路径设置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR
RAW_DIR = _COUNTRY_DIR / "data/raw/svi"

INPUT_FILE = RAW_DIR / "SVI_2018_US_county.csv"
OUTPUT_FILE = _COUNTRY_DIR / "data/preprocessed/SVI2018_US_COUNTY_preprocessed.csv"


# ============================================================
# 参数设置
# ============================================================

# 主要异质性指标：社会经济主题
PRIMARY_SVI_RAW = "RPL_THEME1"

# 需要保留的原始字段；原文件中不存在的可选字段会自动跳过
KEEP_COLUMNS = [
    # 地区标识
    "FIPS",
    "STATE",
    "ST_ABBR",
    "COUNTY",
    "LOCATION",

    # 面积和人口
    "AREA_SQMI",
    "E_TOTPOP",

    # 四类主题及总体 SVI
    "RPL_THEME1",
    "RPL_THEME2",
    "RPL_THEME3",
    "RPL_THEME4",
    "RPL_THEMES",

    # 后续可能使用的控制变量
    "EP_POV",
    "EP_UNEMP",
    "EP_PCI",
    "EP_NOHSDP",
    "EP_AGE65",
    "EP_AGE17",
    "EP_DISABL",
    "EP_SNGPNT",
    "EP_MINRTY",
    "EP_LIMENG",
    "EP_MUNIT",
    "EP_MOBILE",
    "EP_CROWD",
    "EP_NOVEH",
    "EP_GROUPQ",

    # 官方质量标记
    "F_THEME1",
    "F_THEME2",
    "F_THEME3",
    "F_THEME4",
    "F_TOTAL",
]

TEXT_COLUMNS = {
    "FIPS",
    "STATE",
    "ST_ABBR",
    "COUNTY",
    "LOCATION",
}

# 50 州 + 华盛顿特区；便于后续排除领地
US_50_STATES_DC = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC",
}


# ============================================================
# 工具函数
# ============================================================

def read_csv_safely(path: Path) -> pd.DataFrame:
    """依次尝试常见编码读取 CSV。"""
    errors: list[str] = []

    for encoding in ("utf-8-sig", "utf-8", "latin1"):
        try:
            return pd.read_csv(
                path,
                dtype={"FIPS": "string"},
                encoding=encoding,
                low_memory=False,
            )
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        "无法读取 CSV。尝试过的编码：\n" + "\n".join(errors),
    )


def clean_fips(series: pd.Series) -> pd.Series:
    """将 FIPS 统一为五位字符串。"""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    invalid = cleaned.isna() | ~cleaned.str.fullmatch(r"\d{5}", na=False)
    if invalid.any():
        bad = cleaned.loc[invalid].head(10).tolist()
        raise ValueError(f"发现无效 FIPS，示例：{bad}")

    return cleaned


def zscore(series: pd.Series) -> pd.Series:
    """使用总体标准差 ddof=0 计算 z-score，缺失值保持缺失。"""
    x = pd.to_numeric(series, errors="coerce")
    result = pd.Series(np.nan, index=series.index, dtype=float)

    valid = x.notna()
    if valid.sum() < 2:
        return result

    mean_value = x.loc[valid].mean()
    std_value = x.loc[valid].std(ddof=0)

    if not np.isfinite(std_value) or std_value <= 0:
        return result

    result.loc[valid] = (x.loc[valid] - mean_value) / std_value
    return result


def within_group_percentile(series: pd.Series) -> pd.Series:
    """计算组内百分位，范围为 (0, 1]。"""
    x = pd.to_numeric(series, errors="coerce")
    result = pd.Series(np.nan, index=series.index, dtype=float)

    valid = x.notna()
    if valid.any():
        result.loc[valid] = x.loc[valid].rank(method="average", pct=True)

    return result


def percentile_to_quintile(series: pd.Series) -> pd.Series:
    """将百分位转换为 Q1—Q5，Q5 表示最高脆弱性。"""
    return pd.cut(
        series,
        bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
        include_lowest=True,
    )


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    if not INPUT_FILE.exists():
        candidates = sorted(RAW_DIR.glob("*SVI*2018*county*.csv"))
        candidate_text = "\n".join(str(p) for p in candidates) or "未找到相似文件"

        raise FileNotFoundError(
            f"没有找到输入文件：\n{INPUT_FILE}\n\n"
            f"原数据目录中的相似文件：\n{candidate_text}"
        )

    print("=" * 72)
    print("读取 SVI 原始数据")
    print(f"输入文件：{INPUT_FILE}")
    print("=" * 72)

    raw = read_csv_safely(INPUT_FILE)
    raw.columns = raw.columns.astype(str).str.strip()

    required = {
        "FIPS",
        "STATE",
        "ST_ABBR",
        "COUNTY",
        "RPL_THEME1",
        "RPL_THEMES",
    }
    missing_required = sorted(required - set(raw.columns))
    if missing_required:
        raise KeyError(f"原始 SVI 文件缺少必要字段：{missing_required}")

    # 只提取当前和后续分析可能用到的字段
    existing_columns = [c for c in KEEP_COLUMNS if c in raw.columns]
    df = raw[existing_columns].copy()

    # 清理文字字段
    for column in TEXT_COLUMNS.intersection(df.columns):
        df[column] = df[column].astype("string").str.strip()

    df["ST_ABBR"] = df["ST_ABBR"].str.upper()
    df["FIPS"] = clean_fips(df["FIPS"])
    df["STATE_FIPS"] = df["FIPS"].str[:2]

    # 数值字段转换；-999 / -999.0 均视为缺失
    numeric_columns = [c for c in df.columns if c not in TEXT_COLUMNS]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df[numeric_columns] = df[numeric_columns].replace(
        [-999, -999.0],
        np.nan,
    )

    # FIPS 唯一性检查
    duplicate_mask = df["FIPS"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_rows = df.loc[
            duplicate_mask,
            ["FIPS", "STATE", "COUNTY"],
        ].sort_values("FIPS")
        raise ValueError(
            "发现重复 FIPS：\n"
            + duplicate_rows.to_string(index=False)
        )

    # SVI 排名范围检查
    rank_columns = [
        c for c in [
            "RPL_THEME1",
            "RPL_THEME2",
            "RPL_THEME3",
            "RPL_THEME4",
            "RPL_THEMES",
        ]
        if c in df.columns
    ]

    for column in rank_columns:
        invalid = df[column].notna() & ~df[column].between(0, 1)
        if invalid.any():
            bad_rows = df.loc[
                invalid,
                ["FIPS", "STATE", "COUNTY", column],
            ]
            raise ValueError(
                f"{column} 中存在不在 [0,1] 范围内的值：\n"
                + bad_rows.to_string(index=False)
            )

    # 便于后续只保留 50 州 + DC
    df["is_50states_dc"] = df["ST_ABBR"].isin(US_50_STATES_DC)

    # 字段重命名，便于后续理解
    df = df.rename(
        columns={
            "RPL_THEME1": "SVI_THEME1",
            "RPL_THEME2": "SVI_THEME2",
            "RPL_THEME3": "SVI_THEME3",
            "RPL_THEME4": "SVI_THEME4",
            "RPL_THEMES": "SVI_TOTAL",
        }
    )

    # 缺失与可用性标记
    df["SVI_THEME1_missing"] = df["SVI_THEME1"].isna()
    df["SVI_TOTAL_missing"] = df["SVI_TOTAL"].isna()
    df["eligible_for_Ri"] = df["SVI_THEME1"].notna()

    # 全国标准化：以后做全国县级研究时使用
    df["SVI_z_US_THEME1"] = zscore(df["SVI_THEME1"])
    df["SVI_z_US_TOTAL"] = zscore(df["SVI_TOTAL"])

    # 州内标准化：以后做任意单州研究时直接筛选 ST_ABBR 使用
    df["SVI_z_STATE_THEME1"] = (
        df.groupby("ST_ABBR", group_keys=False)["SVI_THEME1"]
        .transform(zscore)
    )
    df["SVI_z_STATE_TOTAL"] = (
        df.groupby("ST_ABBR", group_keys=False)["SVI_TOTAL"]
        .transform(zscore)
    )

    # 州内百分位和五分位组，主要用于真实数据分组绘图
    df["SVI_pct_STATE_THEME1"] = (
        df.groupby("ST_ABBR", group_keys=False)["SVI_THEME1"]
        .transform(within_group_percentile)
    )
    df["SVI_group5_STATE_THEME1"] = percentile_to_quintile(
        df["SVI_pct_STATE_THEME1"]
    )

    df["SVI_pct_STATE_TOTAL"] = (
        df.groupby("ST_ABBR", group_keys=False)["SVI_TOTAL"]
        .transform(within_group_percentile)
    )
    df["SVI_group5_STATE_TOTAL"] = percentile_to_quintile(
        df["SVI_pct_STATE_TOTAL"]
    )

    # 排序后保存
    df = df.sort_values(["STATE_FIPS", "FIPS"]).reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # 控制台质量报告，不额外生成文件
    theme1_valid = df["SVI_THEME1"].notna()

    print("\n处理完成")
    print("-" * 72)
    print(f"输出文件：{OUTPUT_FILE}")
    print(f"总行数：{len(df)}")
    print(f"唯一 FIPS 数：{df['FIPS'].nunique()}")
    print(f"州/地区数量：{df['ST_ABBR'].nunique()}")
    print(f"50州+DC县级记录：{int(df['is_50states_dc'].sum())}")
    print(f"Theme 1 有效县数：{int(theme1_valid.sum())}")
    print(f"Theme 1 缺失县数：{int((~theme1_valid).sum())}")
    print(
        "全国 Theme 1 z-score："
        f"mean={df['SVI_z_US_THEME1'].mean():.10f}, "
        f"std={df['SVI_z_US_THEME1'].std(ddof=0):.10f}"
    )

    # 随机显示一个州内标准化检查
    available_states = sorted(
        df.loc[df["is_50states_dc"], "ST_ABBR"].dropna().unique()
    )
    example_state = "NC" if "NC" in available_states else available_states[0]
    example = df.loc[
        (df["ST_ABBR"] == example_state)
        & df["SVI_z_STATE_THEME1"].notna()
    ]

    print(
        f"{example_state} 州内 Theme 1 z-score："
        f"mean={example['SVI_z_STATE_THEME1'].mean():.10f}, "
        f"std={example['SVI_z_STATE_THEME1'].std(ddof=0):.10f}"
    )
    print("-" * 72)
    print("当前未计算 R_i。")
    print(
        "后续单州模型可使用："
        "R_i = μ + σ_R × SVI_z_STATE_THEME1"
    )
    print(
        "后续全国模型可使用："
        "R_i = μ + σ_R × SVI_z_US_THEME1"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        sys.exit(1)
