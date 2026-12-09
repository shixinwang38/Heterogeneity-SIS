# -*- coding: utf-8 -*-
"""
美国县级人口估计表：单表预处理脚本

目录结构：
US-realdata/
├─ 原数据/
│  └─ co-est2019-alldata.csv
└─ 预处理数据/
   └─ Population.py   ← 本脚本放在这里

输出：
预处理数据/COUNTY_POPULATION_2010_2019_preprocessed.csv

处理内容：
1. 只保留县级记录（SUMLEV=050），删除州级汇总行（SUMLEV=040）
2. 构造统一的五位县级 FIPS
3. 检查 FIPS 重复、人口缺失和非正人口
4. 保留 2010—2019 年人口估计，以及重点使用的 2018、2019 人口
5. 计算 2018—2019 年人口变化量和变化率
6. 只生成一个全国县级预处理表
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import csv
import sys
from pathlib import Path


# ============================================================
# 路径
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = _COUNTRY_DIR
RAW_DIR = _COUNTRY_DIR / "data/raw/population"

DEFAULT_INPUT = RAW_DIR / "co-est2019-alldata.csv"
OUTPUT_FILE = _COUNTRY_DIR / "data/preprocessed/COUNTY_POPULATION_2010_2019_preprocessed.csv"


# ============================================================
# 保留字段
# ============================================================

POPULATION_YEARS = list(range(2010, 2020))

SOURCE_COLUMNS = [
    "SUMLEV",
    "REGION",
    "DIVISION",
    "STATE",
    "COUNTY",
    "STNAME",
    "CTYNAME",
    "CENSUS2010POP",
    "ESTIMATESBASE2010",
    *[f"POPESTIMATE{year}" for year in POPULATION_YEARS],
]


# ============================================================
# 工具函数
# ============================================================

def find_input_file() -> Path:
    """优先读取标准文件名，否则自动查找相似文件。"""
    if DEFAULT_INPUT.exists():
        return DEFAULT_INPUT

    candidates = sorted(RAW_DIR.glob("co-est2019-alldata*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"没有找到人口原始文件。\n"
            f"预期位置：{DEFAULT_INPUT}\n"
            f"也没有找到：{RAW_DIR / 'co-est2019-alldata*.csv'}"
        )

    if len(candidates) > 1:
        print("发现多个相似文件，将使用第一个：")
        for file in candidates:
            print(f"  - {file}")

    return candidates[0]


def open_csv_with_encoding(path: Path):
    """
    该 Census 文件常含特殊字符，优先使用 latin1。
    返回可读取的文件对象和编码名称。
    """
    encodings = ("latin1", "cp1252", "utf-8-sig", "utf-8")

    for encoding in encodings:
        try:
            handle = path.open("r", encoding=encoding, newline="")
            # 试读少量内容确认编码可用
            handle.read(4096)
            handle.seek(0)
            return handle, encoding
        except UnicodeDecodeError:
            try:
                handle.close()
            except Exception:
                pass

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        "无法使用 latin1、cp1252、utf-8-sig 或 utf-8 读取文件。",
    )


def clean_code(value: str, width: int, field_name: str) -> str:
    """清理州或县代码并补足位数。"""
    text = (value or "").strip()

    # 处理 Excel 可能造成的 1.0、001.0
    if text.endswith(".0"):
        text = text[:-2]

    if not text.isdigit():
        raise ValueError(f"{field_name} 不是有效数字代码：{value!r}")

    return text.zfill(width)


def parse_integer(value: str, field_name: str, fips: str) -> int:
    """将人口字段转换为整数。"""
    text = (value or "").strip().replace(",", "")

    if text == "":
        raise ValueError(f"县 {fips} 的 {field_name} 缺失。")

    try:
        number = int(float(text))
    except ValueError as exc:
        raise ValueError(
            f"县 {fips} 的 {field_name} 不是有效数字：{value!r}"
        ) from exc

    return number


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    input_file = find_input_file()
    file_handle, encoding = open_csv_with_encoding(input_file)

    print("=" * 72)
    print("读取美国县级人口估计原始表")
    print(f"输入文件：{input_file}")
    print(f"读取编码：{encoding}")
    print("=" * 72)

    try:
        reader = csv.DictReader(file_handle)

        if reader.fieldnames is None:
            raise ValueError("CSV 没有表头。")

        missing_columns = [
            column
            for column in SOURCE_COLUMNS
            if column not in reader.fieldnames
        ]

        if missing_columns:
            raise KeyError(
                f"人口原始表缺少必要字段：{missing_columns}"
            )

        output_rows: list[dict[str, object]] = []
        seen_fips: set[str] = set()

        raw_row_count = 0
        state_summary_count = 0
        county_count = 0

        for row in reader:
            raw_row_count += 1

            sumlev = (row.get("SUMLEV") or "").strip().zfill(3)

            # 040 = 州级汇总；不进入县级预处理表
            if sumlev == "040":
                state_summary_count += 1
                continue

            # 050 = 县或县级等价地区
            if sumlev != "050":
                continue

            state_fips = clean_code(
                row.get("STATE", ""),
                width=2,
                field_name="STATE",
            )
            county_fips = clean_code(
                row.get("COUNTY", ""),
                width=3,
                field_name="COUNTY",
            )
            fips = state_fips + county_fips

            if fips in seen_fips:
                raise ValueError(f"发现重复县级 FIPS：{fips}")
            seen_fips.add(fips)

            population_values = {
                f"POPESTIMATE{year}": parse_integer(
                    row.get(f"POPESTIMATE{year}", ""),
                    f"POPESTIMATE{year}",
                    fips,
                )
                for year in POPULATION_YEARS
            }

            pop2018 = population_values["POPESTIMATE2018"]
            pop2019 = population_values["POPESTIMATE2019"]

            if pop2018 <= 0 or pop2019 <= 0:
                raise ValueError(
                    f"县 {fips} 出现非正人口："
                    f"2018={pop2018}, 2019={pop2019}"
                )

            pop_change = pop2019 - pop2018
            pop_change_rate = pop_change / pop2018

            output_row: dict[str, object] = {
                "FIPS": fips,
                "STATE_FIPS": state_fips,
                "COUNTY_FIPS": county_fips,
                "STATE": (row.get("STNAME") or "").strip(),
                "COUNTY": (row.get("CTYNAME") or "").strip(),
                "REGION": (row.get("REGION") or "").strip(),
                "DIVISION": (row.get("DIVISION") or "").strip(),
                "CENSUS2010POP": parse_integer(
                    row.get("CENSUS2010POP", ""),
                    "CENSUS2010POP",
                    fips,
                ),
                "ESTIMATESBASE2010": parse_integer(
                    row.get("ESTIMATESBASE2010", ""),
                    "ESTIMATESBASE2010",
                    fips,
                ),
                **population_values,
                "POP_CHANGE_2018_2019": pop_change,
                "POP_CHANGE_RATE_2018_2019": pop_change_rate,
            }

            output_rows.append(output_row)
            county_count += 1

    finally:
        file_handle.close()

    # 按 FIPS 排序
    output_rows.sort(key=lambda item: str(item["FIPS"]))

    output_columns = [
        "FIPS",
        "STATE_FIPS",
        "COUNTY_FIPS",
        "STATE",
        "COUNTY",
        "REGION",
        "DIVISION",
        "CENSUS2010POP",
        "ESTIMATESBASE2010",
        *[f"POPESTIMATE{year}" for year in POPULATION_YEARS],
        "POP_CHANGE_2018_2019",
        "POP_CHANGE_RATE_2018_2019",
    ]

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_handle:
        writer = csv.DictWriter(
            output_handle,
            fieldnames=output_columns,
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n人口数据预处理完成")
    print("-" * 72)
    print(f"原始总行数：{raw_row_count}")
    print(f"删除的州级汇总行：{state_summary_count}")
    print(f"保留的县级记录：{county_count}")
    print(f"唯一县级 FIPS：{len(seen_fips)}")
    print(f"输出文件：{OUTPUT_FILE}")
    print("-" * 72)
    print("当前未与 SVI、COVID 或县界合并。")
    print("后续主分析人口分母使用：POPESTIMATE2019")
    print("稳健性检验人口分母使用：POPESTIMATE2018")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        sys.exit(1)
