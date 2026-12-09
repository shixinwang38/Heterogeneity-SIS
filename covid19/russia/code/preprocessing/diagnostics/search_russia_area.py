# -*- coding: utf-8 -*-
"""
在“原数据”目录中递归搜索市政单元面积相关字段/指标。

推荐放置位置：
    原数据/
    ├─ 00_搜索市政面积参数.py
    ├─ 人口/
    ├─ data_section*.zip
    └─ ...

直接运行后会自动扫描脚本所在的“原数据”目录，并生成：
    市政面积参数搜索结果/
    ├─ 01_市政面积关键词命中明细.csv
    ├─ 02_疑似面积字段汇总.csv
    ├─ 03_扫描文件状态.csv
    └─ 04_搜索结论与说明.txt

重点搜索：
    1. Rosstat 市政土地总面积指标代码：8006001
    2. 俄文面积关键词：
       Общая площадь земель муниципального образования
       площадь, территория, гектар, кв. км 等
    3. 英文字段：
       AREA, LAND_AREA, AREA_KM2, AREA_HA, MUNICIPAL_AREA 等

支持：
    CSV/TXT/JSON/XML/HTML
    XLSX/XLSM
    XLS（安装 xlrd 后可完整读取；否则使用二进制文本兜底搜索）
    DOCX
    DOC（二进制文本兜底搜索）
    ZIP（不需要手动解压，可直接扫描压缩包内部文件）

依赖：
    pip install pandas openpyxl
可选（读取旧版 .xls）：
    pip install xlrd
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


# ============================================================
# 1. 路径与扫描参数
# ============================================================
BASE_DIR = _COUNTRY_DIR / "data/raw"
OUTPUT_DIR = BASE_DIR / "市政面积参数搜索结果"

# 表格最多检查多少行；面积字段通常在表头或指标说明中，没必要把超大数据全读完
MAX_TABLE_ROWS = 500
MAX_TABLE_COLS = 120

# 普通文本最多读取多少字节。指标目录一般不大；大文件只读前后部分。
MAX_TEXT_BYTES = 40 * 1024 * 1024

# 压缩包内单个成员最大扫描大小，防止误读超大文件
MAX_ZIP_MEMBER_BYTES = 80 * 1024 * 1024

# 是否把弱关键词“area / территория”等也作为命中。
# True：召回率更高，但可能有少量误报。
INCLUDE_WEAK_KEYWORDS = True

# 排除程序自身的输出目录
EXCLUDED_DIR_NAMES = {
    OUTPUT_DIR.name,
    "__pycache__",
    ".git",
    ".idea",
    "_缓存",
}


# ============================================================
# 2. 关键词
# ============================================================
# Rosstat 市政单元土地总面积常见指标代码
INDICATOR_CODES = [
    "8006001",
]

# 强关键词：命中后高度疑似为面积指标或字段
STRONG_KEYWORDS = [
    "общая площадь земель муниципального образования",
    "площадь земель муниципального образования",
    "общая площадь территории",
    "площадь территории",
    "площадь муниципального образования",
    "муниципальная площадь",
    "земельная площадь",
    "территория муниципального образования",
    "area_km2",
    "area_ha",
    "land_area_km2",
    "land_area_ha",
    "municipal_area",
    "municipality_area",
    "total_land_area",
    "territory_area",
    "surface_area",
    "square_kilomet",
    "square kilometer",
    "square kilometre",
    "площадь, га",
    "площадь (га",
    "гектар",
    "кв. км",
    "кв.км",
    "квадратн",
    "平方千米",
    "平方公里",
    "公顷",
    "市政面积",
    "土地面积",
]

# 典型字段名，单独匹配整词
FIELD_PATTERNS = [
    r"\barea\b",
    r"\bland[_\s-]*area\b",
    r"\barea[_\s-]*(?:km2|km²|ha)\b",
    r"\bmunicipal(?:ity)?[_\s-]*area\b",
    r"\bterritory[_\s-]*area\b",
    r"\bплощадь\b",
    r"\bтерритория\b",
    r"\bга\b",
]

# 弱关键词：用于发现可能的指标目录或字段说明
WEAK_KEYWORDS = [
    "area",
    "land area",
    "territory",
    "площадь",
    "территория",
    "земель",
    "гектар",
    "hectare",
    "km2",
    "km²",
    "га",
]

# 与市政层级相关的上下文词。面积词与这些词同时出现时，可信度更高。
MUNICIPAL_CONTEXT = [
    "municip",
    "municipality",
    "municipal",
    "муницип",
    "городской округ",
    "муниципальный округ",
    "муниципальный район",
    "поселение",
    "октмо",
    "市政",
]

# 文件扩展名
TEXT_EXTS = {
    ".csv", ".txt", ".tsv", ".json", ".xml", ".html", ".htm",
    ".ini", ".cfg", ".log", ".md", ".yaml", ".yml",
}
EXCEL_EXTS = {".xlsx", ".xlsm", ".xltx", ".xltm", ".xls"}
DOC_EXTS = {".docx", ".doc"}
ARCHIVE_EXTS = {".zip"}


# ============================================================
# 3. 数据结构
# ============================================================
@dataclass
class Hit:
    outer_file: str
    inner_file: str
    file_type: str
    sheet: str
    row: str
    column: str
    keyword: str
    confidence: str
    context: str


@dataclass
class ScanStatus:
    outer_file: str
    inner_file: str
    file_type: str
    status: str
    message: str


HITS: list[Hit] = []
STATUSES: list[ScanStatus] = []


# ============================================================
# 4. 通用工具
# ============================================================
def norm_text(value: object) -> str:
    """转为便于关键词搜索的规范文本。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value)
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clip_context(text: str, keyword: str, radius: int = 90) -> str:
    """截取关键词前后上下文。"""
    low = text.casefold()
    key = keyword.casefold()
    idx = low.find(key)
    if idx < 0:
        return text[: 2 * radius]
    start = max(0, idx - radius)
    end = min(len(text), idx + len(keyword) + radius)
    return text[start:end]


def has_municipal_context(text: str) -> bool:
    low = text.casefold()
    return any(k.casefold() in low for k in MUNICIPAL_CONTEXT)


def detect_keywords(text: str) -> list[tuple[str, str]]:
    """
    返回 [(关键词, 置信度)]。
    置信度：
      极高：命中指标代码8006001
      高：命中强关键词
      中：整词字段名，且具有市政上下文
      低：弱面积词
    """
    if not text:
        return []

    low = text.casefold()
    found: list[tuple[str, str]] = []

    for code in INDICATOR_CODES:
        if code in low:
            found.append((code, "极高"))

    for kw in STRONG_KEYWORDS:
        if kw.casefold() in low:
            found.append((kw, "高"))

    municipal = has_municipal_context(text)
    for pattern in FIELD_PATTERNS:
        match = re.search(pattern, low, flags=re.IGNORECASE)
        if match:
            confidence = "中" if municipal else "较低"
            found.append((match.group(0), confidence))

    if INCLUDE_WEAK_KEYWORDS:
        for kw in WEAK_KEYWORDS:
            if kw.casefold() in low:
                confidence = "中" if municipal else "低"
                found.append((kw, confidence))

    # 去重：同一关键词保留最高置信度
    rank = {"极高": 5, "高": 4, "中": 3, "较低": 2, "低": 1}
    best: dict[str, str] = {}
    for kw, conf in found:
        k = kw.casefold()
        if k not in best or rank[conf] > rank[best[k]]:
            best[k] = conf

    return [(k, best[k]) for k in best]


def add_hits(
    text: str,
    *,
    outer_file: Path | str,
    inner_file: str = "",
    file_type: str = "",
    sheet: str = "",
    row: str = "",
    column: str = "",
) -> None:
    """检查一段文本并记录关键词命中。"""
    clean = norm_text(text)
    if not clean:
        return

    for keyword, confidence in detect_keywords(clean):
        HITS.append(
            Hit(
                outer_file=str(outer_file),
                inner_file=inner_file,
                file_type=file_type,
                sheet=sheet,
                row=row,
                column=column,
                keyword=keyword,
                confidence=confidence,
                context=clip_context(clean, keyword),
            )
        )


def add_status(
    outer_file: Path | str,
    inner_file: str,
    file_type: str,
    status: str,
    message: str,
) -> None:
    STATUSES.append(
        ScanStatus(
            outer_file=str(outer_file),
            inner_file=inner_file,
            file_type=file_type,
            status=status,
            message=message,
        )
    )


def decode_bytes(data: bytes) -> tuple[str, str]:
    """尝试俄罗斯数据常见编码。"""
    encodings = [
        "utf-8-sig",
        "utf-8",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1251",
        "cp866",
        "gb18030",
        "latin1",
    ]
    for enc in encodings:
        try:
            text = data.decode(enc)
            # 排除明显错误解码
            if text and text.count("\ufffd") / max(len(text), 1) < 0.01:
                return text, enc
        except Exception:
            continue
    return data.decode("latin1", errors="ignore"), "latin1-ignore"


def sample_large_bytes(data: bytes) -> bytes:
    """超大文本取头部和尾部，避免占用过多内存。"""
    if len(data) <= MAX_TEXT_BYTES:
        return data
    half = MAX_TEXT_BYTES // 2
    return data[:half] + b"\n...[MIDDLE OMITTED]...\n" + data[-half:]


def binary_strings(data: bytes, min_len: int = 4) -> str:
    """
    从旧DOC/XLS等二进制文件中提取可打印ASCII和UTF-16LE字符串。
    这是兜底搜索，不替代标准读取。
    """
    ascii_chunks = re.findall(rb"[\x20-\x7E]{%d,}" % min_len, data)
    utf16_chunks = re.findall(
        rb"(?:[\x20-\x7E\xC0-\xFF]\x00){%d,}" % min_len,
        data,
    )

    parts: list[str] = []
    for chunk in ascii_chunks[:50000]:
        parts.append(chunk.decode("latin1", errors="ignore"))
    for chunk in utf16_chunks[:50000]:
        try:
            parts.append(chunk.decode("utf-16-le", errors="ignore"))
        except Exception:
            pass
    return "\n".join(parts)


def should_skip(path: Path) -> bool:
    return any(part in EXCLUDED_DIR_NAMES for part in path.parts)


# ============================================================
# 5. 文本、CSV、JSON扫描
# ============================================================
def scan_text_bytes(
    data: bytes,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str = "text",
) -> None:
    sampled = sample_large_bytes(data)
    text, encoding = decode_bytes(sampled)

    # 逐行记录，定位更清楚
    for i, line in enumerate(text.splitlines(), start=1):
        add_hits(
            line,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=file_type,
            row=str(i),
        )

    add_status(
        outer_file,
        inner_file,
        file_type,
        "成功",
        f"按 {encoding} 解码并扫描；读取字节={len(sampled):,}",
    )


def scan_text_file(path: Path) -> None:
    try:
        scan_text_bytes(
            path.read_bytes(),
            outer_file=path,
            file_type=path.suffix.lower().lstrip(".") or "text",
        )
    except Exception as exc:
        add_status(path, "", path.suffix, "失败", repr(exc))


# ============================================================
# 6. DataFrame扫描
# ============================================================
def scan_dataframe(
    df: pd.DataFrame,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str,
    sheet: str = "",
) -> None:
    if df is None:
        return

    df = df.iloc[:MAX_TABLE_ROWS, :MAX_TABLE_COLS].copy()

    # 1. 表头最重要
    for col in df.columns:
        add_hits(
            col,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=file_type,
            sheet=sheet,
            row="HEADER",
            column=str(col),
        )

    # 2. 单元格
    for row_idx, row in df.iterrows():
        for col in df.columns:
            value = row[col]
            text = norm_text(value)
            if not text:
                continue
            add_hits(
                text,
                outer_file=outer_file,
                inner_file=inner_file,
                file_type=file_type,
                sheet=sheet,
                row=str(row_idx),
                column=str(col),
            )


def read_csv_bytes(data: bytes) -> tuple[pd.DataFrame, str]:
    """尝试多编码、多分隔符读取CSV/TXT。"""
    encodings = ["utf-8-sig", "utf-8", "cp1251", "utf-16", "gb18030", "latin1"]
    errors: list[str] = []

    for enc in encodings:
        try:
            text = data.decode(enc)
        except Exception as exc:
            errors.append(f"{enc}:decode:{exc}")
            continue

        # 优先自动推断分隔符
        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=None,
                engine="python",
                nrows=MAX_TABLE_ROWS,
                dtype=str,
                on_bad_lines="skip",
            )
            return df, enc
        except Exception as exc:
            errors.append(f"{enc}:auto:{exc}")

        # 再尝试常见分隔符
        for sep in [",", ";", "\t", "|"]:
            try:
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=sep,
                    nrows=MAX_TABLE_ROWS,
                    dtype=str,
                    on_bad_lines="skip",
                )
                if df.shape[1] > 1:
                    return df, enc
            except Exception as exc:
                errors.append(f"{enc}:{repr(sep)}:{exc}")

    raise ValueError("CSV读取失败；" + " | ".join(errors[-8:]))


def scan_csv_bytes(
    data: bytes,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str = "csv",
) -> None:
    try:
        df, enc = read_csv_bytes(sample_large_bytes(data))
        scan_dataframe(
            df,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=file_type,
        )
        add_status(
            outer_file,
            inner_file,
            file_type,
            "成功",
            f"表格读取成功；编码={enc}；扫描形状={df.shape}",
        )
    except Exception as exc:
        # 即使结构化读取失败，也做纯文本扫描
        add_status(outer_file, inner_file, file_type, "部分成功", f"表格读取失败，改为文本扫描：{exc}")
        scan_text_bytes(
            data,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=f"{file_type}-text-fallback",
        )


# ============================================================
# 7. Excel扫描
# ============================================================
def scan_xlsx_bytes(
    data: bytes,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str = "xlsx",
) -> None:
    try:
        book = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
        for sheet in book.sheet_names:
            try:
                df = pd.read_excel(
                    book,
                    sheet_name=sheet,
                    header=None,
                    nrows=MAX_TABLE_ROWS,
                    dtype=str,
                )
                scan_dataframe(
                    df,
                    outer_file=outer_file,
                    inner_file=inner_file,
                    file_type=file_type,
                    sheet=str(sheet),
                )
            except Exception as exc:
                add_status(
                    outer_file,
                    inner_file,
                    file_type,
                    "部分失败",
                    f"工作表 {sheet!r} 读取失败：{exc}",
                )

        # XLSX内部XML中可能有代码/元数据未进入单元格，补充扫描
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                if name.endswith(".xml") and any(
                    token in name for token in ("sharedStrings", "workbook", "sheet")
                ):
                    try:
                        raw = zf.read(name)
                        scan_text_bytes(
                            raw,
                            outer_file=outer_file,
                            inner_file=f"{inner_file}::{name}" if inner_file else name,
                            file_type=f"{file_type}-xml",
                        )
                    except Exception:
                        pass

        add_status(
            outer_file,
            inner_file,
            file_type,
            "成功",
            f"Excel读取成功；工作表数={len(book.sheet_names)}",
        )
    except Exception as exc:
        add_status(outer_file, inner_file, file_type, "失败", f"XLSX读取失败：{exc}")
        # 二进制文本兜底
        text = binary_strings(data)
        add_hits(
            text,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=f"{file_type}-binary-fallback",
        )


def scan_xls_bytes(
    data: bytes,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str = "xls",
) -> None:
    try:
        # 旧版xls需要xlrd
        book = pd.ExcelFile(io.BytesIO(data), engine="xlrd")
        for sheet in book.sheet_names:
            df = pd.read_excel(
                book,
                sheet_name=sheet,
                header=None,
                nrows=MAX_TABLE_ROWS,
                dtype=str,
            )
            scan_dataframe(
                df,
                outer_file=outer_file,
                inner_file=inner_file,
                file_type=file_type,
                sheet=str(sheet),
            )
        add_status(
            outer_file,
            inner_file,
            file_type,
            "成功",
            f"旧版XLS读取成功；工作表数={len(book.sheet_names)}",
        )
    except ImportError:
        text = binary_strings(data)
        add_hits(
            text,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=f"{file_type}-binary-fallback",
        )
        add_status(
            outer_file,
            inner_file,
            file_type,
            "部分成功",
            "未安装xlrd，已使用二进制文本兜底搜索。建议运行：pip install xlrd",
        )
    except Exception as exc:
        text = binary_strings(data)
        add_hits(
            text,
            outer_file=outer_file,
            inner_file=inner_file,
            file_type=f"{file_type}-binary-fallback",
        )
        add_status(
            outer_file,
            inner_file,
            file_type,
            "部分成功",
            f"XLS结构化读取失败，已使用二进制文本兜底：{exc}",
        )


def scan_excel_file(path: Path) -> None:
    try:
        data = path.read_bytes()
        if path.suffix.lower() == ".xls":
            scan_xls_bytes(data, outer_file=path)
        else:
            scan_xlsx_bytes(data, outer_file=path)
    except Exception as exc:
        add_status(path, "", path.suffix, "失败", repr(exc))


# ============================================================
# 8. Word扫描
# ============================================================
def scan_docx_bytes(
    data: bytes,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str = "docx",
) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml_names = [
                name
                for name in zf.namelist()
                if name.startswith("word/") and name.endswith(".xml")
            ]
            for name in xml_names:
                raw = zf.read(name)
                text, _ = decode_bytes(raw)
                # 去标签，提高上下文可读性
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text)
                add_hits(
                    text,
                    outer_file=outer_file,
                    inner_file=f"{inner_file}::{name}" if inner_file else name,
                    file_type=file_type,
                )
        add_status(
            outer_file,
            inner_file,
            file_type,
            "成功",
            f"DOCX XML扫描成功；XML数={len(xml_names)}",
        )
    except Exception as exc:
        add_status(outer_file, inner_file, file_type, "失败", repr(exc))


def scan_doc_bytes(
    data: bytes,
    *,
    outer_file: Path,
    inner_file: str = "",
    file_type: str = "doc",
) -> None:
    text = binary_strings(data)
    add_hits(
        text,
        outer_file=outer_file,
        inner_file=inner_file,
        file_type=f"{file_type}-binary",
    )
    add_status(
        outer_file,
        inner_file,
        file_type,
        "部分成功",
        "旧版DOC使用二进制字符串提取搜索；若正文为复杂二进制结构，可能存在漏检。",
    )


def scan_doc_file(path: Path) -> None:
    try:
        data = path.read_bytes()
        if path.suffix.lower() == ".docx":
            scan_docx_bytes(data, outer_file=path)
        else:
            scan_doc_bytes(data, outer_file=path)
    except Exception as exc:
        add_status(path, "", path.suffix, "失败", repr(exc))


# ============================================================
# 9. ZIP扫描
# ============================================================
def scan_member_bytes(
    data: bytes,
    member_name: str,
    *,
    outer_file: Path,
) -> None:
    ext = Path(member_name).suffix.lower()

    # 先扫描成员文件名本身
    add_hits(
        member_name,
        outer_file=outer_file,
        inner_file=member_name,
        file_type="zip-member-name",
    )

    if ext in {".csv", ".tsv"}:
        scan_csv_bytes(
            data,
            outer_file=outer_file,
            inner_file=member_name,
            file_type=f"zip-{ext.lstrip('.')}",
        )
    elif ext in TEXT_EXTS:
        scan_text_bytes(
            data,
            outer_file=outer_file,
            inner_file=member_name,
            file_type=f"zip-{ext.lstrip('.')}",
        )
    elif ext in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        scan_xlsx_bytes(
            data,
            outer_file=outer_file,
            inner_file=member_name,
            file_type=f"zip-{ext.lstrip('.')}",
        )
    elif ext == ".xls":
        scan_xls_bytes(
            data,
            outer_file=outer_file,
            inner_file=member_name,
            file_type="zip-xls",
        )
    elif ext == ".docx":
        scan_docx_bytes(
            data,
            outer_file=outer_file,
            inner_file=member_name,
            file_type="zip-docx",
        )
    elif ext == ".doc":
        scan_doc_bytes(
            data,
            outer_file=outer_file,
            inner_file=member_name,
            file_type="zip-doc",
        )
    elif ext == ".zip":
        # 支持一层嵌套ZIP
        scan_nested_zip_bytes(data, outer_file=outer_file, prefix=member_name)
    else:
        # 对未知小文件做轻量二进制字符串扫描
        if len(data) <= 10 * 1024 * 1024:
            text = binary_strings(data)
            add_hits(
                text,
                outer_file=outer_file,
                inner_file=member_name,
                file_type="zip-unknown-binary",
            )


def scan_nested_zip_bytes(data: bytes, *, outer_file: Path, prefix: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                nested_name = f"{prefix}::{info.filename}"
                add_hits(
                    nested_name,
                    outer_file=outer_file,
                    inner_file=nested_name,
                    file_type="nested-zip-member-name",
                )
                if info.file_size > MAX_ZIP_MEMBER_BYTES:
                    add_status(
                        outer_file,
                        nested_name,
                        "nested-zip",
                        "跳过",
                        f"成员过大：{info.file_size:,} bytes",
                    )
                    continue
                member_data = zf.read(info)
                scan_member_bytes(member_data, nested_name, outer_file=outer_file)
    except Exception as exc:
        add_status(outer_file, prefix, "nested-zip", "失败", repr(exc))


def scan_zip_file(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            for info in infos:
                if info.is_dir():
                    continue

                add_hits(
                    info.filename,
                    outer_file=path,
                    inner_file=info.filename,
                    file_type="zip-member-name",
                )

                if info.file_size > MAX_ZIP_MEMBER_BYTES:
                    add_status(
                        path,
                        info.filename,
                        "zip",
                        "跳过",
                        f"成员过大：{info.file_size:,} bytes",
                    )
                    continue

                try:
                    data = zf.read(info)
                    scan_member_bytes(data, info.filename, outer_file=path)
                except Exception as exc:
                    add_status(path, info.filename, "zip", "失败", repr(exc))

        add_status(path, "", "zip", "成功", f"压缩包成员数={len(infos)}")
    except Exception as exc:
        add_status(path, "", "zip", "失败", repr(exc))


# ============================================================
# 10. 单文件分派
# ============================================================
def scan_file(path: Path) -> None:
    ext = path.suffix.lower()

    # 文件名本身可能出现指标说明
    add_hits(
        path.name,
        outer_file=path,
        file_type="filename",
    )

    if ext in ARCHIVE_EXTS:
        scan_zip_file(path)
    elif ext in EXCEL_EXTS:
        scan_excel_file(path)
    elif ext in DOC_EXTS:
        scan_doc_file(path)
    elif ext in {".csv", ".tsv"}:
        try:
            scan_csv_bytes(
                path.read_bytes(),
                outer_file=path,
                file_type=ext.lstrip("."),
            )
        except Exception as exc:
            add_status(path, "", ext, "失败", repr(exc))
    elif ext in TEXT_EXTS:
        scan_text_file(path)
    else:
        # 未知小文件：只做文件名和二进制字符串搜索
        try:
            if path.stat().st_size <= 10 * 1024 * 1024:
                data = path.read_bytes()
                text = binary_strings(data)
                add_hits(
                    text,
                    outer_file=path,
                    file_type=f"{ext.lstrip('.')}-binary",
                )
                add_status(path, "", ext or "unknown", "部分成功", "未知格式，已做二进制字符串搜索")
            else:
                add_status(path, "", ext or "unknown", "跳过", "未知格式且文件较大")
        except Exception as exc:
            add_status(path, "", ext or "unknown", "失败", repr(exc))


# ============================================================
# 11. 输出报告
# ============================================================
def confidence_rank(value: str) -> int:
    return {"极高": 5, "高": 4, "中": 3, "较低": 2, "低": 1}.get(value, 0)


def write_outputs(scanned_files: list[Path]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 去除完全重复命中
    unique_hits: dict[tuple, Hit] = {}
    for h in HITS:
        key = (
            h.outer_file,
            h.inner_file,
            h.file_type,
            h.sheet,
            h.row,
            h.column,
            h.keyword,
            h.context,
        )
        old = unique_hits.get(key)
        if old is None or confidence_rank(h.confidence) > confidence_rank(old.confidence):
            unique_hits[key] = h

    hits = sorted(
        unique_hits.values(),
        key=lambda h: (
            -confidence_rank(h.confidence),
            h.outer_file,
            h.inner_file,
            h.sheet,
            h.row,
            h.column,
        ),
    )

    hit_columns = list(Hit.__dataclass_fields__.keys())
    hit_df = pd.DataFrame([asdict(h) for h in hits], columns=hit_columns)
    hit_path = OUTPUT_DIR / "01_市政面积关键词命中明细.csv"
    hit_df.to_csv(hit_path, index=False, encoding="utf-8-sig")

    # 疑似字段汇总：按文件/内部文件/工作表/列聚合
    if not hit_df.empty:
        grouped_rows = []
        group_cols = ["outer_file", "inner_file", "file_type", "sheet", "column"]
        for keys, group in hit_df.groupby(group_cols, dropna=False):
            conf = max(group["confidence"], key=confidence_rank)
            grouped_rows.append(
                {
                    "outer_file": keys[0],
                    "inner_file": keys[1],
                    "file_type": keys[2],
                    "sheet": keys[3],
                    "column": keys[4],
                    "最高置信度": conf,
                    "命中次数": len(group),
                    "命中关键词": " | ".join(sorted(set(group["keyword"].astype(str)))),
                    "示例上下文": " || ".join(group["context"].astype(str).head(3)),
                }
            )
        field_df = pd.DataFrame(grouped_rows)
        field_df["_rank"] = field_df["最高置信度"].map(confidence_rank)
        field_df = field_df.sort_values(
            ["_rank", "命中次数"],
            ascending=[False, False],
        ).drop(columns="_rank")
    else:
        field_df = pd.DataFrame(
            columns=[
                "outer_file", "inner_file", "file_type", "sheet", "column",
                "最高置信度", "命中次数", "命中关键词", "示例上下文",
            ]
        )

    field_path = OUTPUT_DIR / "02_疑似面积字段汇总.csv"
    field_df.to_csv(field_path, index=False, encoding="utf-8-sig")

    status_columns = list(ScanStatus.__dataclass_fields__.keys())
    status_df = pd.DataFrame([asdict(s) for s in STATUSES], columns=status_columns)
    status_path = OUTPUT_DIR / "03_扫描文件状态.csv"
    status_df.to_csv(status_path, index=False, encoding="utf-8-sig")

    # 自动判断
    code_hits = [h for h in hits if h.keyword == "8006001"]
    high_hits = [h for h in hits if h.confidence in {"极高", "高"}]
    medium_hits = [h for h in hits if h.confidence == "中"]

    outer_hit_count = len(set(h.outer_file for h in hits))
    archive_hit_count = len(set(h.outer_file for h in hits if h.inner_file))

    if code_hits:
        conclusion = (
            "【高度可能已经包含市政面积指标】\n"
            "发现 Rosstat 指标代码 8006001。请优先打开命中明细中对应的文件、压缩包成员、"
            "工作表和字段，核对年份是否为2019、单位是否为公顷，以及市政层级是否与人口表一致。"
        )
    elif high_hits:
        conclusion = (
            "【可能已经包含市政面积字段】\n"
            "虽然未发现指标代码8006001，但发现了高置信度面积关键词。"
            "请检查“02_疑似面积字段汇总.csv”中排名靠前的文件和字段。"
        )
    elif medium_hits:
        conclusion = (
            "【存在若干疑似字段，但证据不足】\n"
            "只发现中等置信度关键词。可能是面积说明、行政区面积或其他面积字段，"
            "需要人工核对是否为市政单元2019年土地总面积。"
        )
    else:
        conclusion = (
            "【当前原数据中未发现明确市政面积参数】\n"
            "没有发现指标代码8006001，也没有发现高/中置信度面积字段。"
            "建议从Rosstat市政指标数据库补充下载2019年市政单元土地总面积。"
        )

    confidence_counts = Counter(h.confidence for h in hits)

    report = f"""市政面积参数搜索报告
============================================================

扫描根目录：
{BASE_DIR}

扫描文件总数：
{len(scanned_files)}

出现关键词的外层文件数：
{outer_hit_count}

出现关键词的压缩包数：
{archive_hit_count}

去重后命中总数：
{len(hits)}

置信度统计：
{json.dumps(dict(confidence_counts), ensure_ascii=False, indent=2)}

自动判断：
{conclusion}

重点判断标准
------------------------------------------------------------
1. 最可信证据：指标代码 8006001。
2. 高可信证据：
   - Общая площадь земель муниципального образования
   - Площадь территории
   - AREA_KM2 / AREA_HA / LAND_AREA / MUNICIPAL_AREA
3. 找到面积字段后仍必须确认：
   - 年份是否为2019；
   - 单位是否为公顷、平方千米或平方米；
   - 每行是否为市政单元，而不是联邦主体总面积；
   - 市政层级是否与现有市政人口表一一对应；
   - 是否存在OKTMO或其他官方唯一代码；
   - 是否混入上下级重叠行政单元。

输出文件
------------------------------------------------------------
01_市政面积关键词命中明细.csv
    每一次命中的详细位置和上下文。

02_疑似面积字段汇总.csv
    按文件、压缩包成员、工作表和列汇总，建议优先查看。

03_扫描文件状态.csv
    各文件是否成功读取。旧版XLS若提示未安装xlrd，请执行：
    pip install xlrd

结果解释
------------------------------------------------------------
- 命中“8006001”并不自动证明数据可直接使用，仍需核对年份、单位和层级。
- 仅命中“area/площадь”可能是其他面积指标，不能直接认定为市政土地面积。
- 如果结果只来自旧版DOC/XLS的二进制兜底扫描，建议安装xlrd后重新运行。
"""

    report_path = OUTPUT_DIR / "04_搜索结论与说明.txt"
    report_path.write_text(report, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("扫描完成")
    print("=" * 72)
    print(f"扫描根目录：{BASE_DIR}")
    print(f"扫描文件数：{len(scanned_files)}")
    print(f"关键词命中：{len(hits)}")
    print(f"输出目录：{OUTPUT_DIR}")
    print()
    print(conclusion)
    print()
    print("请优先查看：")
    print(f"  {field_path.name}")
    print(f"  {hit_path.name}")
    print("=" * 72)


# ============================================================
# 12. 主程序
# ============================================================
def main() -> None:
    print("=" * 72)
    print("开始搜索市政面积参数")
    print("=" * 72)
    print(f"扫描目录：{BASE_DIR}")
    print("重点指标代码：8006001")
    print("支持直接扫描ZIP内部文件，无需提前解压。")
    print()

    files = [
        p
        for p in BASE_DIR.rglob("*")
        if p.is_file()
        and p.resolve() != Path(__file__).resolve()
        and not should_skip(p)
    ]

    if not files:
        print("未找到可扫描文件。请把本程序放在“原数据”目录后运行。")
        sys.exit(1)

    for idx, path in enumerate(files, start=1):
        rel = path.relative_to(BASE_DIR)
        print(f"[{idx:>4}/{len(files)}] {rel}")
        try:
            scan_file(path)
        except Exception as exc:
            add_status(path, "", path.suffix, "失败", f"未捕获异常：{exc}")

    write_outputs(files)


if __name__ == "__main__":
    main()
