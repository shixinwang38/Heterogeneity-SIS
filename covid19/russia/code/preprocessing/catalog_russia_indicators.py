# -*- coding: utf-8 -*-
"""
生成俄罗斯市政统计第31类和第32类指标目录。

用途：
1. 不完整读取几GB数据；
2. 只读取每个CSV前几十行；
3. 输出每个指标文件对应的 indicator_code、indicator_name、unit；
4. 为后续精确选择 RSVI 指标提供依据。
"""

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


from pathlib import Path
from io import BytesIO
import csv
import re
import zipfile

import pandas as pd


# ============================================================
# 1. 自动定位项目目录
# ============================================================
def find_project_root() -> Path:
    candidates = [
        Path(__file__).resolve().parent,
        Path.cwd(),
    ]

    checked = []
    for start in candidates:
        current = start
        for _ in range(8):
            checked.append(current)
            if (
                (current / "原数据").is_dir()
                and (current / "预处理数据").is_dir()
            ):
                return current
            if current.parent == current:
                break
            current = current.parent

    raise FileNotFoundError(
        "无法自动定位项目目录。\n"
        "要求某一级目录同时包含“原数据”和“预处理数据”。\n"
        f"已检查：\n" + "\n".join(map(str, checked[:12]))
    )


ROOT = find_project_root()
RAW_DIR = _COUNTRY_DIR / "data/raw"
OUT_DIR = _COUNTRY_DIR / "data/preprocessed"

SECTIONS = [31, 32]
SAMPLE_BYTES = 256 * 1024
NROWS = 50

CATALOG_OUTPUT = OUT_DIR / "03_第31_32类指标目录.csv"
CANDIDATE_OUTPUT = OUT_DIR / "03_第31_32类RSVI候选指标目录.csv"


# ============================================================
# 2. 工具函数
# ============================================================
def normalize(value) -> str:
    text = "" if pd.isna(value) else str(value)
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_section_zip(section: int) -> Path:
    matches = sorted(
        RAW_DIR.glob(f"data_section{section}_*.zip")
    )
    if not matches:
        matches = sorted(
            RAW_DIR.rglob(f"data_section{section}_*.zip")
        )

    if not matches:
        raise FileNotFoundError(
            f"未找到第{section}类ZIP：data_section{section}_*.zip"
        )

    return matches[0]


def read_preview(archive: zipfile.ZipFile, info: zipfile.ZipInfo):
    with archive.open(info) as source:
        sample = source.read(SAMPLE_BYTES)

    encodings = ["utf-8-sig", "utf-8", "cp1251"]
    separators = [";", ",", "\t"]

    last_error = None
    for encoding in encodings:
        for sep in separators:
            try:
                frame = pd.read_csv(
                    BytesIO(sample),
                    sep=sep,
                    encoding=encoding,
                    dtype=str,
                    nrows=NROWS,
                    low_memory=False,
                )
                if len(frame.columns) >= 5:
                    return frame, encoding, sep
            except Exception as exc:
                last_error = exc

    raise RuntimeError(f"无法识别CSV：{last_error}")


def first_nonempty(frame: pd.DataFrame, column: str) -> str:
    if column not in frame.columns:
        return ""

    values = (
        frame[column]
        .dropna()
        .astype(str)
        .str.strip()
    )
    values = values[
        ~values.str.lower().isin(["", "nan", "none", "null"])
    ]
    return "" if values.empty else values.iloc[0]


def sample_unique(frame: pd.DataFrame, column: str, limit=10) -> str:
    if column not in frame.columns:
        return ""

    values = (
        frame[column]
        .dropna()
        .astype(str)
        .str.strip()
    )
    values = values[
        ~values.str.lower().isin(["", "nan", "none", "null"])
    ]
    return " | ".join(values.drop_duplicates().head(limit))


def candidate_group(section: int, text: str) -> str:
    value = normalize(text)

    if section == 31:
        groups = []
        if re.search(
            r"старш|пожил|пенсион|65 лет|"
            r"выше трудоспособ|старше трудоспособ",
            value,
        ):
            groups.append("老年人口")
        if re.search(
            r"младш|дет|0.?15|0.?17|"
            r"моложе трудоспособ",
            value,
        ):
            groups.append("儿童人口")
        if re.search(
            r"трудоспособ|возраст|возрастн",
            value,
        ):
            groups.append("年龄结构")
        if re.search(
            r"численност.*населен|население",
            value,
        ):
            groups.append("人口总量")
        return "；".join(dict.fromkeys(groups))

    if section == 32:
        groups = []
        if re.search(
            r"заработн.*плат|оплат.*труд|"
            r"начисленн.*заработ",
            value,
        ):
            groups.append("工资")
        if re.search(r"безработ", value):
            groups.append("失业")
        if re.search(
            r"занят|работник|среднесписоч|"
            r"экономически актив",
            value,
        ):
            groups.append("就业")
        return "；".join(dict.fromkeys(groups))

    return ""


# ============================================================
# 3. 扫描目录
# ============================================================
records = []

for section in SECTIONS:
    zip_path = find_section_zip(section)
    print(f"\n扫描第{section}类：{zip_path.name}")

    with zipfile.ZipFile(zip_path) as archive:
        members = [
            info for info in archive.infolist()
            if (
                not info.is_dir()
                and info.filename.lower().endswith(".csv")
            )
        ]

        print(f"CSV数量：{len(members)}")

        for index, info in enumerate(members, start=1):
            try:
                preview, encoding, separator = read_preview(
                    archive,
                    info,
                )

                indicator_code = first_nonempty(
                    preview,
                    "indicator_code",
                )
                indicator_name = first_nonempty(
                    preview,
                    "indicator_name",
                )
                indicator_unit = first_nonempty(
                    preview,
                    "indicator_unit",
                )
                indicator_section = first_nonempty(
                    preview,
                    "indicator_section",
                )
                years = sample_unique(
                    preview,
                    "year",
                    limit=12,
                )

                combined = " ".join(
                    [
                        indicator_name,
                        indicator_code,
                        Path(info.filename).stem,
                    ]
                )

                records.append(
                    {
                        "SECTION": section,
                        "FILE_NAME": info.filename,
                        "INDICATOR_CODE": indicator_code,
                        "INDICATOR_NAME": indicator_name,
                        "INDICATOR_UNIT": indicator_unit,
                        "INDICATOR_SECTION": indicator_section,
                        "YEARS_IN_PREVIEW": years,
                        "UNCOMPRESSED_MB": round(
                            info.file_size / 1024**2,
                            3,
                        ),
                        "COMPRESSED_MB": round(
                            info.compress_size / 1024**2,
                            3,
                        ),
                        "ENCODING": encoding,
                        "SEPARATOR": repr(separator),
                        "RSVI_CANDIDATE_GROUP": candidate_group(
                            section,
                            combined,
                        ),
                        "ERROR": "",
                    }
                )

            except Exception as exc:
                records.append(
                    {
                        "SECTION": section,
                        "FILE_NAME": info.filename,
                        "INDICATOR_CODE": "",
                        "INDICATOR_NAME": "",
                        "INDICATOR_UNIT": "",
                        "INDICATOR_SECTION": "",
                        "YEARS_IN_PREVIEW": "",
                        "UNCOMPRESSED_MB": round(
                            info.file_size / 1024**2,
                            3,
                        ),
                        "COMPRESSED_MB": round(
                            info.compress_size / 1024**2,
                            3,
                        ),
                        "ENCODING": "",
                        "SEPARATOR": "",
                        "RSVI_CANDIDATE_GROUP": "",
                        "ERROR": f"{type(exc).__name__}: {exc}",
                    }
                )

            if index % 50 == 0 or index == len(members):
                print(
                    f"  已检查 {index}/{len(members)}"
                )


# ============================================================
# 4. 保存
# ============================================================
catalog = pd.DataFrame(records)

catalog = catalog.sort_values(
    ["SECTION", "INDICATOR_NAME", "INDICATOR_CODE"],
    na_position="last",
)

catalog.to_csv(
    CATALOG_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

candidates = catalog[
    catalog["RSVI_CANDIDATE_GROUP"].astype(str).str.strip().ne("")
].copy()

candidates.to_csv(
    CANDIDATE_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

print("\n目录提取完成")
print(f"全部指标目录：{CATALOG_OUTPUT}")
print(f"RSVI候选目录：{CANDIDATE_OUTPUT}")
print(f"全部指标数：{len(catalog)}")
print(f"候选指标数：{len(candidates)}")
