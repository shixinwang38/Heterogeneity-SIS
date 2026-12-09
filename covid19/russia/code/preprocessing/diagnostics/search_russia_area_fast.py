# -*- coding: utf-8 -*-
"""
快速搜索“原数据”中是否存在俄罗斯市政单元面积指标。

放置位置：
    原数据/00_快速搜索市政面积参数.py

运行：
    python 00_快速搜索市政面积参数.py

特点：
1. 默认只搜索最关键的指标代码 8006001 和高可信面积短语；
2. 不再逐个读取Excel全部单元格；
3. XLSX/DOCX直接搜索内部XML；
4. ZIP只扫描文件名及小型文本成员；
5. XLS/DOC只做二进制关键词搜索；
6. 多线程并行，速度通常比完整版快很多。

输出：
    原数据/市政面积快速搜索结果/
        01_快速命中结果.csv
        02_扫描状态.csv
        03_快速搜索结论.txt
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import csv
import io
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


# ============================================================
# 1. 参数
# ============================================================
BASE_DIR = _COUNTRY_DIR / "data/raw"
OUTPUT_DIR = BASE_DIR / "市政面积快速搜索结果"

# exact：最快，只查指标代码和高可信短语
# broad：增加“площадь / area / гектар”等宽泛词，召回率更高但误报更多
SEARCH_MODE = "exact"

# 并行线程数
MAX_WORKERS = min(12, max(4, (os.cpu_count() or 4) * 2))

# 普通文件只读取头部和尾部，不读取全部
HEAD_BYTES = 2 * 1024 * 1024
TAIL_BYTES = 512 * 1024

# ZIP内部成员最大读取量
MAX_ZIP_MEMBER_SIZE = 12 * 1024 * 1024

# 是否扫描嵌套ZIP，关闭最快
SCAN_NESTED_ZIP = False

EXCLUDED_DIRS = {
    OUTPUT_DIR.name,
    "__pycache__",
    ".git",
    ".idea",
    "_缓存",
}


# ============================================================
# 2. 关键词
# ============================================================
EXACT_KEYWORDS = [
    "8006001",
    "общая площадь земель муниципального образования",
    "площадь земель муниципального образования",
    "общая площадь территории",
    "площадь муниципального образования",
    "municipal_area",
    "municipality_area",
    "land_area_km2",
    "land_area_ha",
    "area_km2",
    "area_ha",
]

BROAD_KEYWORDS = EXACT_KEYWORDS + [
    "площадь",
    "территория",
    "гектар",
    "кв. км",
    "кв.км",
    "area",
    "land area",
    "hectare",
    "km2",
    "km²",
    "市政面积",
    "土地面积",
    "公顷",
    "平方千米",
]

KEYWORDS = EXACT_KEYWORDS if SEARCH_MODE == "exact" else BROAD_KEYWORDS

TEXT_EXTS = {
    ".csv", ".txt", ".tsv", ".json", ".xml", ".html", ".htm",
    ".md", ".log", ".ini", ".cfg", ".yaml", ".yml",
}
ZIP_BASED_EXTS = {".zip", ".xlsx", ".xlsm", ".docx"}
BINARY_EXTS = {".xls", ".doc"}


# ============================================================
# 3. 数据结构
# ============================================================
@dataclass
class Hit:
    outer_file: str
    inner_file: str
    source_type: str
    keyword: str
    context: str


@dataclass
class Status:
    file: str
    status: str
    message: str


# ============================================================
# 4. 基础函数
# ============================================================
def should_skip(path: Path) -> bool:
    return any(part in EXCLUDED_DIRS for part in path.parts)


def read_head_tail(path: Path) -> bytes:
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(HEAD_BYTES)
        if size > HEAD_BYTES + TAIL_BYTES:
            f.seek(max(0, size - TAIL_BYTES))
            tail = f.read(TAIL_BYTES)
            return head + b"\n...[MIDDLE OMITTED]...\n" + tail
        return head


def decode_candidates(data: bytes) -> list[str]:
    texts = []
    for enc in ("utf-8-sig", "utf-8", "utf-16", "utf-16-le", "cp1251", "cp866", "latin1"):
        try:
            text = data.decode(enc, errors="ignore")
            if text:
                texts.append(text)
        except Exception:
            pass
    return texts


def find_hits_in_text(
    text: str,
    *,
    outer_file: str,
    inner_file: str = "",
    source_type: str = "",
) -> list[Hit]:
    low = text.casefold()
    hits = []
    seen = set()

    for kw in KEYWORDS:
        key = kw.casefold()
        start = 0
        while True:
            idx = low.find(key, start)
            if idx < 0:
                break

            left = max(0, idx - 100)
            right = min(len(text), idx + len(kw) + 140)
            context = re.sub(r"\s+", " ", text[left:right]).strip()

            dedup = (outer_file, inner_file, kw, context)
            if dedup not in seen:
                seen.add(dedup)
                hits.append(
                    Hit(
                        outer_file=outer_file,
                        inner_file=inner_file,
                        source_type=source_type,
                        keyword=kw,
                        context=context,
                    )
                )

            # 一个文件同一关键词最多保留10处，避免输出过大
            same_kw_count = sum(1 for h in hits if h.keyword == kw)
            if same_kw_count >= 10:
                break

            start = idx + max(1, len(key))

    return hits


def find_hits_in_bytes(
    data: bytes,
    *,
    outer_file: str,
    inner_file: str = "",
    source_type: str = "",
) -> list[Hit]:
    all_hits = []
    seen = set()

    # 文本解码搜索
    for text in decode_candidates(data):
        for h in find_hits_in_text(
            text,
            outer_file=outer_file,
            inner_file=inner_file,
            source_type=source_type,
        ):
            key = (h.outer_file, h.inner_file, h.keyword, h.context)
            if key not in seen:
                seen.add(key)
                all_hits.append(h)

    # 直接搜索关键词的多种字节编码，尤其适合旧XLS/DOC
    for kw in KEYWORDS:
        for enc in ("utf-8", "utf-16-le", "cp1251", "latin1"):
            try:
                pattern = kw.encode(enc, errors="ignore")
            except Exception:
                continue
            if not pattern:
                continue
            idx = data.lower().find(pattern.lower())
            if idx >= 0:
                context_bytes = data[max(0, idx - 120): idx + len(pattern) + 180]
                context = decode_candidates(context_bytes)
                context_text = re.sub(r"\s+", " ", context[0] if context else repr(context_bytes)).strip()
                h = Hit(
                    outer_file=outer_file,
                    inner_file=inner_file,
                    source_type=source_type,
                    keyword=kw,
                    context=context_text,
                )
                key = (h.outer_file, h.inner_file, h.keyword, h.context)
                if key not in seen:
                    seen.add(key)
                    all_hits.append(h)

    return all_hits


# ============================================================
# 5. 各类文件快速扫描
# ============================================================
def scan_plain_file(path: Path) -> tuple[list[Hit], Status]:
    try:
        data = read_head_tail(path)
        hits = find_hits_in_bytes(
            data,
            outer_file=str(path),
            source_type=path.suffix.lower().lstrip(".") or "plain",
        )
        return hits, Status(str(path), "成功", f"快速读取 {len(data):,} bytes")
    except Exception as exc:
        return [], Status(str(path), "失败", repr(exc))


def scan_binary_file(path: Path) -> tuple[list[Hit], Status]:
    try:
        data = read_head_tail(path)
        hits = find_hits_in_bytes(
            data,
            outer_file=str(path),
            source_type=f"{path.suffix.lower().lstrip('.')}-binary",
        )
        return hits, Status(str(path), "成功", f"二进制快速搜索 {len(data):,} bytes")
    except Exception as exc:
        return [], Status(str(path), "失败", repr(exc))


def relevant_zip_member(name: str) -> bool:
    ext = Path(name).suffix.lower()

    # 文件名本身带面积关键词时一定读取
    low_name = name.casefold()
    if any(kw.casefold() in low_name for kw in KEYWORDS):
        return True

    # 只读取文本、元数据和Office XML
    if ext in TEXT_EXTS:
        return True

    # XLSX/DOCX内部最值得读的XML
    if ext == ".xml":
        return True

    return False


def scan_zip_bytes(
    data: bytes,
    *,
    outer_file: str,
    prefix: str = "",
) -> list[Hit]:
    hits = []

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue

            member_name = f"{prefix}{info.filename}"

            # 先搜成员文件名
            hits.extend(
                find_hits_in_text(
                    member_name,
                    outer_file=outer_file,
                    inner_file=member_name,
                    source_type="zip-member-name",
                )
            )

            if info.file_size > MAX_ZIP_MEMBER_SIZE:
                continue

            if not relevant_zip_member(info.filename):
                if SCAN_NESTED_ZIP and info.filename.lower().endswith(".zip"):
                    try:
                        nested = zf.read(info)
                        hits.extend(
                            scan_zip_bytes(
                                nested,
                                outer_file=outer_file,
                                prefix=member_name + "::",
                            )
                        )
                    except Exception:
                        pass
                continue

            try:
                with zf.open(info) as f:
                    member_data = f.read(min(info.file_size, HEAD_BYTES))
                hits.extend(
                    find_hits_in_bytes(
                        member_data,
                        outer_file=outer_file,
                        inner_file=member_name,
                        source_type="zip-member-content",
                    )
                )
            except Exception:
                pass

    return hits


def scan_zip_based_file(path: Path) -> tuple[list[Hit], Status]:
    try:
        # ZIP/XLSX/DOCX直接扫描内部文件，不用pandas/openpyxl
        with path.open("rb") as f:
            data = f.read()

        hits = scan_zip_bytes(data, outer_file=str(path))
        return hits, Status(str(path), "成功", f"ZIP结构快速扫描，文件大小 {len(data):,} bytes")
    except zipfile.BadZipFile:
        # 扩展名可能不标准，退回二进制搜索
        return scan_binary_file(path)
    except Exception as exc:
        return [], Status(str(path), "失败", repr(exc))


def scan_one(path: Path) -> tuple[list[Hit], Status]:
    ext = path.suffix.lower()

    # 文件名也搜索
    name_hits = find_hits_in_text(
        path.name,
        outer_file=str(path),
        source_type="filename",
    )

    if ext in ZIP_BASED_EXTS:
        hits, status = scan_zip_based_file(path)
    elif ext in BINARY_EXTS:
        hits, status = scan_binary_file(path)
    elif ext in TEXT_EXTS:
        hits, status = scan_plain_file(path)
    else:
        # 未知格式只查文件名；小文件再做二进制快速搜索
        try:
            if path.stat().st_size <= 5 * 1024 * 1024:
                hits, status = scan_binary_file(path)
            else:
                hits, status = [], Status(str(path), "跳过", "未知格式且较大，仅检查文件名")
        except Exception as exc:
            hits, status = [], Status(str(path), "失败", repr(exc))

    return name_hits + hits, status


# ============================================================
# 6. 输出
# ============================================================
def main() -> None:
    print("=" * 72)
    print("快速搜索市政面积参数")
    print("=" * 72)
    print(f"目录：{BASE_DIR}")
    print(f"模式：{SEARCH_MODE}")
    print(f"线程：{MAX_WORKERS}")
    print()

    files = [
        p for p in BASE_DIR.rglob("*")
        if p.is_file()
        and p.resolve() != Path(__file__).resolve()
        and not should_skip(p)
    ]

    if not files:
        print("没有找到可扫描文件。")
        return

    all_hits: list[Hit] = []
    statuses: list[Status] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {pool.submit(scan_one, p): p for p in files}

        finished = 0
        for future in as_completed(future_map):
            path = future_map[future]
            finished += 1
            try:
                hits, status = future.result()
                all_hits.extend(hits)
                statuses.append(status)
            except Exception as exc:
                statuses.append(Status(str(path), "失败", repr(exc)))

            if finished % 20 == 0 or finished == len(files):
                print(f"进度：{finished}/{len(files)}")

    # 去重
    unique = {}
    for h in all_hits:
        key = (h.outer_file, h.inner_file, h.source_type, h.keyword, h.context)
        unique[key] = h
    all_hits = list(unique.values())

    # 优先显示指标代码
    all_hits.sort(
        key=lambda h: (
            0 if h.keyword == "8006001" else 1,
            h.outer_file,
            h.inner_file,
            h.keyword,
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    hit_csv = OUTPUT_DIR / "01_快速命中结果.csv"
    with hit_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(Hit.__dataclass_fields__.keys()))
        writer.writeheader()
        for h in all_hits:
            writer.writerow(asdict(h))

    status_csv = OUTPUT_DIR / "02_扫描状态.csv"
    with status_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(Status.__dataclass_fields__.keys()))
        writer.writeheader()
        for s in statuses:
            writer.writerow(asdict(s))

    code_hits = [h for h in all_hits if h.keyword == "8006001"]
    strong_hits = [
        h for h in all_hits
        if h.keyword in EXACT_KEYWORDS and h.keyword != "8006001"
    ]

    if code_hits:
        conclusion = (
            "发现指标代码8006001：原数据中高度可能已经包含市政单元土地面积。"
            "请打开01_快速命中结果.csv，核对对应文件、年份、单位和行政层级。"
        )
    elif strong_hits:
        conclusion = (
            "未发现8006001，但发现高可信面积字段或短语。"
            "请检查01_快速命中结果.csv中的文件和上下文。"
        )
    else:
        conclusion = (
            "快速模式未发现明确市政面积指标。"
            "可将脚本顶部 SEARCH_MODE 改为 'broad' 后再运行一次；"
            "若仍无结果，再考虑从Rosstat补充下载。"
        )

    report = OUTPUT_DIR / "03_快速搜索结论.txt"
    report.write_text(
        f"""快速搜索结论
============================================================
扫描目录：{BASE_DIR}
搜索模式：{SEARCH_MODE}
扫描文件数：{len(files)}
总命中数：{len(all_hits)}
8006001命中数：{len(code_hits)}
高可信短语命中数：{len(strong_hits)}

{conclusion}

使用建议
------------------------------------------------------------
1. 第一次保持 SEARCH_MODE = "exact"，速度最快。
2. 没有结果时，再改成 SEARCH_MODE = "broad"。
3. broad模式中的“area/площадь”可能产生误报，需要人工核对。
4. 本程序默认不扫描嵌套ZIP；如确有嵌套压缩包，可把：
   SCAN_NESTED_ZIP = True
5. 本程序不逐行读取Excel，因此非常快；但极少数只存在于旧XLS深层单元格、
   且未出现在文件头尾的关键词可能漏检。此时只对可疑XLS单独用完整版扫描。
""",
        encoding="utf-8-sig",
    )

    print()
    print("=" * 72)
    print("搜索完成")
    print("=" * 72)
    print(conclusion)
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"命中结果：{hit_csv.name}")


if __name__ == "__main__":
    main()
