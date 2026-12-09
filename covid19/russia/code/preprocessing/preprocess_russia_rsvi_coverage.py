from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


from io import BytesIO
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
import zipfile

import numpy as np
import pandas as pd


# ============================================================
# 1. 路径和参数
# ============================================================
HERE = Path(__file__).resolve().parent


def find_project_dir(start: Path) -> Path:
    """
    自动向上查找项目目录。
    项目目录必须同时包含：
        原数据/
        预处理数据/
    因此代码放在“日数据”或“预处理数据”中都可以运行。
    """
    candidates = [start, *start.parents]

    for folder in candidates:
        if (
            (folder / "原数据").is_dir()
            and (folder / "预处理数据").is_dir()
        ):
            return folder

    checked = "\n".join(str(folder) for folder in candidates[:6])
    raise FileNotFoundError(
        "无法自动定位项目目录。\n"
        "要求某一级目录同时包含‘原数据’和‘预处理数据’两个文件夹。\n"
        f"已检查：\n{checked}"
    )


BASE_DIR = _COUNTRY_DIR
RAW_DIR = _COUNTRY_DIR / "data/raw"
OUT_DIR = _COUNTRY_DIR / "data/preprocessed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"项目目录：{BASE_DIR}")
print(f"原数据目录：{RAW_DIR}")
print(f"输出目录：{OUT_DIR}")
CACHE_DIR = OUT_DIR / "_缓存"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_YEAR = 2018

# 单个候选指标至少覆盖多少比例的市政单位
MIN_INDICATOR_COVERAGE = 0.50

# 每个市政单位至少有多少个主题，才计算最终RSVI
MIN_THEMES = 3

# 联邦主体至少有多少个有效市政单位，进入主分析
MIN_MUNICIPALITIES_PER_REGION = 10

# 有效市政单位人口覆盖率最低要求
MIN_POPULATION_COVERAGE = 0.70

# 首次运行后会保存缓存。原始ZIP变化时改为False重新提取。
USE_CACHE = True

SECTIONS = [6, 8, 12, 31, 32, 33, 34]

# 第31、32类按指标拆成大量CSV。根据指标目录精确读取2018年文件，
# 不再扫描其余数百个无关文件。
EXACT_LARGE_MEMBERS = {
    31: {
        "data_Y48112014_parts/"
        "data_Y48112014_year2018_112_v20250918.csv",
    },
    32: {
        "data_Y48423007_parts/"
        "data_Y48423007_year2018_112_v20250918.csv",
        "data_Y48423005_parts/"
        "data_Y48423005_year2018_112_v20250918.csv",
    },
}

EXACT_LARGE_CODES = {
    31: {"Y48112014"},
    32: {"Y48423007", "Y48423005"},
}

MUNI_POP_FILE = OUT_DIR / "02_Russia_municipality_population2019.csv"
REGION_POP_FILE = OUT_DIR / "02_Russia_federal_subject_population2019.csv"

CACHE_FILE = CACHE_DIR / "Russia_RSVI_candidates_2018.csv.gz"
MUNICIPAL_OUTPUT = OUT_DIR / "03_Russia_municipality_RSVI2018_population2019.csv"
REGION_OUTPUT = OUT_DIR / "03_Russia_federal_subject_RSVI2018_population2019.csv"
SELECTION_OUTPUT = OUT_DIR / "03_RSVI指标选择与覆盖率.csv"
UNMATCHED_OUTPUT = OUT_DIR / "03_RSVI未匹配市政单位.csv"
ZIP_DIAGNOSTIC_OUTPUT = OUT_DIR / "03_ZIP字段诊断.txt"
EXACT_MEMBER_OUTPUT = OUT_DIR / "03_精确读取指标文件.txt"


# ============================================================
# 2. 文本、数字和代码处理
# ============================================================
def norm(value) -> str:
    text = "" if pd.isna(value) else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[^0-9a-zа-я%]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string")
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.replace(r"[^0-9eE+\-.]", "", regex=True),
        errors="coerce",
    )


def clean_oktmo(value) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\.0$", "", str(value).strip())
    return re.sub(r"\D", "", text)


def oktmo8(value) -> str:
    """
    统一为8位OKTMO。

    pandas读取纯数字代码时可能丢失开头的0：
        1601402 -> 01601402
    """
    digits = clean_oktmo(value)
    if not digits:
        return ""
    if len(digits) < 8:
        digits = digits.zfill(8)
    return digits[:8]


def clean_municipality_name(value) -> str:
    text = norm(value)
    # 去掉常见行政类型词，只保留名称核心，供缺少OKTMO时备用匹配
    text = re.sub(
        r"\b("
        r"муниципальный район|муниципального района|городской округ|"
        r"муниципальный округ|внутригородская территория|"
        r"внутригородское муниципальное образование|город|г"
        r")\b",
        " ",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# 3. 自动识别CSV字段
# ============================================================
ALIASES = {
    "INDICATOR_CODE": [
        "indicator_code", "код показателя", "indicator code",
    ],
    "REGION_RU": [
        "регион", "субъект рф", "субъект", "наименование субъекта",
        "region", "region name", "region_name", "subject",
    ],
    "MUNICIPALITY_RU": [
        "мо", "муниципальное образование", "наименование мо",
        "название мо", "наименование муниципального образования",
        "municipality", "municipality name", "municipality_name",
        "mun name", "mun_name", "mo name", "mo_name",
    ],
    "OKTMO": [
        "октмо", "код октмо", "код муниципального образования",
        "oktmo", "oktmo code", "oktmo_code",
    ],
    "MUNICIPALITY_TYPE_RU": [
        "тип мо", "вид мо", "тип муниципального образования",
        "municipality type", "municipality_type", "mun type", "mun_type",
    ],
    "YEAR": [
        "год", "год наблюдения", "год данных", "year",
        "observation year", "observation_year", "data year", "data_year",
    ],
    "PERIOD": ["период", "период наблюдения", "period"],
    "INDICATOR_RU": [
        "показатель", "наименование показателя", "название показателя",
        "indicator", "indicator name", "indicator_name",
    ],
    "UNIT_RU": [
        "единица измерения", "ед изм", "единицы измерения",
        "unit", "unit name", "unit_name",
    ],
    "VALUE": [
        "значение", "значение показателя", "числовое значение",
        "value", "indicator value", "indicator_value",
    ],
}


def choose_column(columns, aliases):
    best = None
    best_score = -1
    for column in columns:
        nc = norm(column)
        for alias in aliases:
            na = norm(alias)
            if nc == na:
                score = 100
            elif nc.startswith(na) or nc.endswith(na):
                score = 80
            elif na in nc:
                score = 50
            else:
                score = -1
            if score > best_score:
                best = column
                best_score = score
    return best


def detect_schema(columns):
    return {
        key: choose_column(columns, aliases)
        for key, aliases in ALIASES.items()
    }


def detect_csv(stream):
    attempts = [
        ("utf-8-sig", ";"),
        ("utf-8", ";"),
        ("cp1251", ";"),
        ("utf-8-sig", ","),
        ("utf-8-sig", "\t"),
    ]
    last_error = None

    for encoding, separator in attempts:
        try:
            stream.seek(0)
            preview = pd.read_csv(
                stream,
                sep=separator,
                encoding=encoding,
                dtype=str,
                nrows=80,
                low_memory=False,
            )
            if len(preview.columns) >= 4:
                return preview, encoding, separator
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"无法识别CSV格式：{last_error}")



DIAGNOSTIC_LINES = []


def log_diagnostic(message):
    message = str(message)
    DIAGNOSTIC_LINES.append(message)
    print(message)


def save_diagnostic():
    ZIP_DIAGNOSTIC_OUTPUT.write_text(
        "\n".join(DIAGNOSTIC_LINES),
        encoding="utf-8",
    )


def extract_year(series):
    """兼容2018、2018年、2018.0等写法。"""
    extracted = (
        series.astype("string")
        .str.extract(r"((?:19|20)\d{2})", expand=False)
    )
    return pd.to_numeric(extracted, errors="coerce")


# ============================================================
# 4. 仅提取可能用于RSVI或控制变量的指标
# ============================================================
SECTION_PATTERNS = {
    6: r"площад|территор",
    8: (
        r"водопровод|водоснаб|канализац|водоотвед|"
        r"отоплен|газоснаб|сетев.*газ|благоустро"
    ),
    12: r"субсид|социальн.*поддерж|льгот|получател|семь|граждан",
    31: (
        r"старше трудоспособ|моложе трудоспособ|65 лет|"
        r"пожил|дети.*0.*15|дети.*0.*17"
    ),
    32: (
        r"заработн.*плат|безработ|занят|"
        r"численност.*работник|среднесписоч"
    ),
    33: (
        r"врач|медицинск.*персонал|больничн.*коек|"
        r"койк|амбулатор|поликлиник|медицинск.*организац"
    ),
    34: (
        r"общеобразователь|школ|дошколь|"
        r"детск.*сад|образовательн.*организац"
    ),
}



ADMIN_ATTRIBUTE_KEYS = {
    "indicator_section_code",
    "indicator_section",
    "region_id",
    "mun_level",
    "mun_district",
    "mun_type_oktmo",
    "oktmo_stable",
    "oktmo_history",
    "oktmo_year_from",
    "oktmo_year_to",
}


def clean_variable_attributes(value) -> str:
    """
    VARIABLE_KEY只能保留真正的指标分类维度。

    删除地区、市政单位、OKTMO历史等身份字段，否则每个市政单位
    都会被误认为一个独立变量，覆盖率就会变成1/2385。
    """
    if pd.isna(value):
        return ""

    kept = []
    for part in str(value).split(";"):
        part = part.strip()
        if not part:
            continue

        if "=" not in part:
            kept.append(part)
            continue

        key, val = part.split("=", 1)
        key_norm = norm(key).replace(" ", "_")

        if key_norm in ADMIN_ATTRIBUTE_KEYS:
            continue

        if re.search(
            r"region|регион|municip|муницип|oktmo|октмо|"
            r"district|район|history|истори|year_from|year_to",
            key_norm,
        ):
            continue

        kept.append(f"{key.strip()}={val.strip()}")

    return ";".join(kept)


def is_total_attribute(value) -> bool:
    text = norm(value)
    if text == "":
        return True

    values = []
    for part in str(value).split(";"):
        if "=" in part:
            values.append(norm(part.split("=", 1)[1]))
        else:
            values.append(norm(part))

    total_words = (
        "всего",
        "итого",
        "total",
        "all",
        "все виды",
        "по всем",
    )

    return bool(values) and all(
        value == ""
        or any(word in value for word in total_words)
        for value in values
    )


def prefer_direct_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """
    同一上一级市政单位既有本级总计又有下属乡镇数据时，
    优先使用本级总计，避免重复相加。
    """
    if rows.empty or "MATCH_METHOD" not in rows.columns:
        return rows

    direct_methods = {"EXACT", "NAME"}
    has_direct = (
        rows["MATCH_METHOD"]
        .isin(direct_methods)
        .groupby(rows["MATCH_KEY"])
        .transform("any")
    )

    return rows[
        ~has_direct
        | rows["MATCH_METHOD"].isin(direct_methods)
    ].copy()


def aggregate_selected_rows(
    rows: pd.DataFrame,
    aggregation: str,
) -> pd.DataFrame:
    """
    聚合到2019上一级市政单位。

    direct数据：该市政单位本级总计，取中位数防止重复；
    parent数据：由下属乡镇汇总，计数类求和，水平类取中位数。
    """
    rows = prefer_direct_rows(rows)

    if aggregation not in {"sum", "median"}:
        raise ValueError(f"未知聚合方式：{aggregation}")

    if aggregation == "sum":
        values = (
            rows.groupby("MATCH_KEY", as_index=False)["VALUE"]
            .sum(min_count=1)
        )
    else:
        values = (
            rows.groupby("MATCH_KEY", as_index=False)["VALUE"]
            .median()
        )

    return values


def attributes_text(data, core_columns):
    skip = r"источник|ссылк|обновлен|комментар|примечан|period|период"
    extra_columns = [
        col for col in data.columns
        if col not in core_columns and not re.search(skip, norm(col))
    ]

    result = pd.Series("", index=data.index, dtype="string")
    for col in extra_columns:
        values = data[col].astype("string").fillna("").str.strip()
        valid = values.ne("") & ~values.str.lower().isin(["nan", "none", "null"])
        addition = norm(col) + "=" + values

        first = valid & result.eq("")
        later = valid & result.ne("")

        result.loc[first] = addition.loc[first]
        result.loc[later] = result.loc[later] + ";" + addition.loc[later]

    return result


def standardize_chunk(chunk, schema, section, member_name):
    year_column = schema["YEAR"] or schema.get("PERIOD")
    has_location = bool(
        schema["OKTMO"] or schema["MUNICIPALITY_RU"]
    )

    if not year_column or not schema["VALUE"] or not has_location:
        return pd.DataFrame()

    year = extract_year(chunk[year_column])
    data = chunk.loc[year.eq(TARGET_YEAR)].copy()
    if data.empty:
        return data

    indicator_col = schema["INDICATOR_RU"]
    if indicator_col:
        indicators = data[indicator_col].astype("string")
    else:
        indicators = pd.Series(
            Path(member_name).stem,
            index=data.index,
            dtype="string",
        )

    code_col = schema.get("INDICATOR_CODE")
    if code_col:
        indicator_codes = (
            data[code_col].astype("string").fillna("").str.strip()
        )
    else:
        guessed_code = re.search(r"Y\d+", member_name)
        indicator_codes = pd.Series(
            guessed_code.group(0) if guessed_code else "",
            index=data.index,
            dtype="string",
        )

    core_columns = [col for col in schema.values() if col]
    attrs_preview = attributes_text(data, core_columns)

    exact_code_mask = indicator_codes.isin(
        EXACT_LARGE_CODES.get(section, set())
    )

    if section in EXACT_LARGE_CODES:
        data = data[exact_code_mask].copy()
    else:
        searchable_text = (
            indicators.fillna("").astype("string")
            + " "
            + attrs_preview.astype("string")
            + " "
            + Path(member_name).stem
        ).map(norm)

        data = data[
            searchable_text.str.contains(
                SECTION_PATTERNS[section],
                regex=True,
                na=False,
            )
        ].copy()

    if data.empty:
        return data

    indicators = indicators.loc[data.index]
    indicator_codes = indicator_codes.loc[data.index]

    result = pd.DataFrame(
        {
            "SECTION": section,
            "INDICATOR_CODE": indicator_codes,
            "YEAR": TARGET_YEAR,
            "REGION_RU": (
                data[schema["REGION_RU"]].astype("string").str.strip()
                if schema["REGION_RU"] else ""
            ),
            "MUNICIPALITY_RU": (
                data[schema["MUNICIPALITY_RU"]]
                .astype("string")
                .str.strip()
                if schema["MUNICIPALITY_RU"] else ""
            ),
            "OKTMO": (
                data[schema["OKTMO"]].astype("string").map(clean_oktmo)
                if schema["OKTMO"] else ""
            ),
            "MUNICIPALITY_TYPE_RU": (
                data[schema["MUNICIPALITY_TYPE_RU"]]
                .astype("string")
                .str.strip()
                if schema["MUNICIPALITY_TYPE_RU"] else ""
            ),
            "INDICATOR_RU": indicators.astype("string").str.strip(),
            "UNIT_RU": (
                data[schema["UNIT_RU"]].astype("string").str.strip()
                if schema["UNIT_RU"] else ""
            ),
            "VALUE": parse_number(data[schema["VALUE"]]),
            "ATTRIBUTES": attributes_text(data, core_columns),
        }
    )

    result["OKTMO8"] = result["OKTMO"].map(oktmo8)
    result["MUNICIPALITY_NAME_KEY"] = (
        result["MUNICIPALITY_RU"].map(clean_municipality_name)
    )

    return result[result["VALUE"].notna()].copy()


def detect_member_csv(archive, info):
    """同一ZIP成员分别打开两次：一次预览，一次分块读取。"""
    attempts = [
        ("utf-8-sig", ";"),
        ("utf-8", ";"),
        ("cp1251", ";"),
        ("utf-8-sig", ","),
        ("utf-8-sig", "\t"),
    ]
    last_error = None

    for encoding, separator in attempts:
        try:
            with archive.open(info) as stream:
                preview = pd.read_csv(
                    stream,
                    sep=separator,
                    encoding=encoding,
                    dtype=str,
                    nrows=80,
                    low_memory=False,
                )
            if len(preview.columns) >= 4:
                return preview, encoding, separator
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"无法识别CSV格式：{last_error}"
    )


def process_zip_member(
    archive,
    info,
    section,
    write_state,
):
    preview, encoding, separator = detect_member_csv(
        archive,
        info,
    )
    schema = detect_schema(preview.columns)

    year_column = schema["YEAR"] or schema.get("PERIOD")
    years_sample = []
    if year_column:
        years_sample = (
            extract_year(preview[year_column])
            .dropna()
            .astype(int)
            .drop_duplicates()
            .tolist()[:10]
        )

    log_diagnostic(
        f"[第{section}类字段] 文件={info.filename}\n"
        f"  编码={encoding!r}, 分隔符={separator!r}\n"
        f"  原始字段={list(preview.columns)}\n"
        f"  自动识别={schema}\n"
        f"  年份示例={years_sample}"
    )

    with archive.open(info) as stream:
        reader = pd.read_csv(
            stream,
            sep=separator,
            encoding=encoding,
            dtype=str,
            chunksize=120000,
            low_memory=False,
        )

        for chunk in reader:
            standardized = standardize_chunk(
                chunk,
                schema,
                section,
                info.filename,
            )
            if standardized.empty:
                continue

            standardized.to_csv(
                CACHE_FILE,
                mode="a" if write_state[0] else "w",
                header=not write_state[0],
                index=False,
                encoding="utf-8",
                compression="gzip",
            )
            write_state[0] = True


def process_zip(zip_path, section, write_state):
    print(f"处理第{section}类：{zip_path.name}")

    with zipfile.ZipFile(zip_path) as archive:
        members = [
            x for x in archive.infolist()
            if not x.is_dir()
        ]
        csv_members = [
            x for x in members
            if x.filename.lower().endswith(".csv")
        ]

        if section in EXACT_LARGE_MEMBERS:
            exact_names = EXACT_LARGE_MEMBERS[section]
            selected = [
                info for info in csv_members
                if info.filename in exact_names
            ]

            missing = exact_names - {
                info.filename for info in selected
            }
            if missing:
                raise FileNotFoundError(
                    f"第{section}类ZIP缺少指定文件：\n"
                    + "\n".join(sorted(missing))
                )

            csv_members = selected

        member_lines = [
            f"第{section}类\t{info.filename}\t"
            f"{info.file_size / 1024**2:.3f} MB"
            for info in csv_members
        ]
        with EXACT_MEMBER_OUTPUT.open(
            "a",
            encoding="utf-8",
        ) as output:
            for line in member_lines:
                output.write(line + "\n")

        print(
            f"  本类完整读取CSV数量：{len(csv_members)}"
        )

        for index, info in enumerate(
            csv_members,
            start=1,
        ):
            print(
                f"  读取 {index}/{len(csv_members)}："
                f"{info.filename}"
            )
            try:
                process_zip_member(
                    archive,
                    info,
                    section,
                    write_state,
                )
            except Exception as exc:
                log_diagnostic(
                    f"  跳过 {info.filename}："
                    f"{type(exc).__name__}: {exc}"
                )



def find_section_zip(section):
    matches = sorted(
        RAW_DIR.glob(f"data_section{section}_*.zip")
    )
    if not matches:
        raise FileNotFoundError(
            f"未找到第{section}类ZIP：{RAW_DIR}"
        )
    return matches[0]


# ============================================================
# 5. 提取候选数据
# ============================================================
if not MUNI_POP_FILE.exists() or not REGION_POP_FILE.exists():
    raise FileNotFoundError(
        "未找到代码2生成的人口表，请先运行：\n"
        "02_清洗俄罗斯2019人口.py"
    )

if not (USE_CACHE and CACHE_FILE.exists()):
    CACHE_FILE.unlink(missing_ok=True)
    EXACT_MEMBER_OUTPUT.unlink(missing_ok=True)
    state = [False]

    for section in SECTIONS:
        process_zip(
            find_section_zip(section),
            section,
            state,
        )
        save_diagnostic()

    if not state[0]:
        save_diagnostic()
        raise RuntimeError(
            "没有提取到任何2018年候选数据。\n"
            f"请打开字段诊断文件：{ZIP_DIAGNOSTIC_OUTPUT}\n"
            "该文件会列出真实CSV字段、自动识别结果和年份示例。"
        )
else:
    print(f"使用已有缓存：{CACHE_FILE}")

print("读取2018年候选指标……")
print("本版会直接使用已有缓存并修正变量分组、OKTMO前导0和上下级汇总。")
candidate = pd.read_csv(
    CACHE_FILE,
    dtype={
        "OKTMO": "string",
        "OKTMO8": "string",
        "INDICATOR_CODE": "string",
    },
    low_memory=False,
)

for col in [
    "INDICATOR_CODE",
    "REGION_RU",
    "MUNICIPALITY_RU",
    "MUNICIPALITY_TYPE_RU",
    "INDICATOR_RU",
    "UNIT_RU",
    "ATTRIBUTES",
]:
    candidate[col] = (
        candidate[col].astype("string").fillna("").str.strip()
    )

candidate["VALUE"] = pd.to_numeric(
    candidate["VALUE"],
    errors="coerce",
)

# 保留原始属性供检查，变量选择只使用清洗后的真实分类维度。
candidate["ATTRIBUTES_RAW"] = candidate["ATTRIBUTES"]
candidate["ATTRIBUTES"] = (
    candidate["ATTRIBUTES"].map(clean_variable_attributes)
)

candidate["OKTMO8"] = (
    candidate["OKTMO8"].astype("string").fillna("").map(oktmo8)
)
candidate = candidate[candidate["VALUE"].notna()].copy()


# ============================================================
# 6. 读取2019人口，并匹配市政单位
# ============================================================
municipal_pop = pd.read_csv(
    MUNI_POP_FILE,
    dtype={"OKTMO8": "string", "TERRITORY_CODE": "string"},
)
region_pop = pd.read_csv(REGION_POP_FILE)

municipal_pop["OKTMO8"] = (
    municipal_pop["OKTMO8"].astype("string").map(oktmo8)
)
municipal_pop["MUNICIPALITY_NAME_KEY"] = (
    municipal_pop["MUNICIPALITY_RU"]
    .map(clean_municipality_name)
)

valid_codes = set(
    municipal_pop.loc[
        municipal_pop["OKTMO8"].str.len().eq(8),
        "OKTMO8",
    ]
)

# 首选8位OKTMO完全匹配
candidate["MATCH_KEY"] = np.where(
    candidate["OKTMO8"].isin(valid_codes),
    candidate["OKTMO8"],
    "",
)
candidate["MATCH_METHOD"] = np.where(
    candidate["MATCH_KEY"].ne(""),
    "EXACT",
    "",
)

# 下一级乡镇代码映射到上一级市政区：
# 01601402 -> 前5位01601 -> 01601000
prefix_table = municipal_pop[
    ["OKTMO8"]
].copy()
prefix_table["PREFIX5"] = (
    prefix_table["OKTMO8"].str[:5]
)

prefix_counts = (
    prefix_table.groupby("PREFIX5")["OKTMO8"]
    .nunique()
)
unique_prefixes = set(
    prefix_counts[prefix_counts.eq(1)].index
)
prefix_lookup = (
    prefix_table[
        prefix_table["PREFIX5"].isin(unique_prefixes)
    ]
    .drop_duplicates("PREFIX5")
    .set_index("PREFIX5")["OKTMO8"]
    .to_dict()
)

missing_code = candidate["MATCH_KEY"].eq("")
parent_match = (
    candidate.loc[missing_code, "OKTMO8"]
    .str[:5]
    .map(prefix_lookup)
    .fillna("")
)
valid_parent = parent_match.isin(valid_codes)

parent_index = parent_match.index[valid_parent]
candidate.loc[parent_index, "MATCH_KEY"] = (
    parent_match.loc[parent_index]
)
candidate.loc[parent_index, "MATCH_METHOD"] = "PARENT"

# 最后使用全国唯一的市政名称备用匹配。
name_counts = (
    municipal_pop.groupby(
        "MUNICIPALITY_NAME_KEY"
    )["OKTMO8"]
    .nunique()
)
unique_names = set(
    name_counts[name_counts.eq(1)].index
)

name_lookup = (
    municipal_pop[
        municipal_pop["MUNICIPALITY_NAME_KEY"].isin(
            unique_names
        )
    ]
    .drop_duplicates("MUNICIPALITY_NAME_KEY")
    .set_index("MUNICIPALITY_NAME_KEY")["OKTMO8"]
    .to_dict()
)

candidate["NAME_JOIN_KEY"] = (
    candidate["MUNICIPALITY_NAME_KEY"]
)

missing_code = candidate["MATCH_KEY"].eq("")
name_match = (
    candidate.loc[missing_code, "NAME_JOIN_KEY"]
    .map(name_lookup)
    .fillna("")
)
valid_name = name_match.isin(valid_codes)

name_index = name_match.index[valid_name]
candidate.loc[name_index, "MATCH_KEY"] = (
    name_match.loc[name_index]
)
candidate.loc[name_index, "MATCH_METHOD"] = "NAME"


unmatched = candidate[candidate["MATCH_KEY"].eq("")][
    [
        "SECTION",
        "INDICATOR_CODE",
        "REGION_RU",
        "MUNICIPALITY_RU",
        "OKTMO",
        "OKTMO8",
        "MUNICIPALITY_NAME_KEY",
        "INDICATOR_RU",
    ]
].drop_duplicates()

unmatched.to_csv(
    UNMATCHED_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

candidate = candidate[
    candidate["MATCH_KEY"].isin(valid_codes)
].copy()

base = municipal_pop.rename(
    columns={"OKTMO8": "MATCH_KEY"}
).copy()

if len(base) < 500:
    raise RuntimeError(
        f"人口表只有{len(base)}个上一级市政单位，可能提取错误。"
    )


# ============================================================
# 7. 指标选择规则
# direction:
#   1  = 原值越高，脆弱性越高
#  -1  = 原值越高，保护性越强
# per_capita:
#   True且原单位不是比例时，转为每万人
# ============================================================
RULES = [
    (
        "SOCIAL_SUPPORT", "SOCIOECONOMIC", 12,
        r"получател.*субсид|семь.*субсид|граждан.*льгот|социальн.*поддерж",
        r"объем|сумм|руб",
        1, True,
    ),
    (
        "WATER", "INFRASTRUCTURE", 8,
        r"водопровод|централизован.*водоснаб",
        r"авари|протяженн|потер|нужд",
        -1, True,
    ),
    (
        "SEWER", "INFRASTRUCTURE", 8,
        r"канализац|водоотвед",
        r"авари|протяженн|сточн",
        -1, True,
    ),
    (
        "HEATING", "INFRASTRUCTURE", 8,
        r"отоплен",
        r"котельн|авари|протяженн",
        -1, True,
    ),
    (
        "GAS", "INFRASTRUCTURE", 8,
        r"газоснаб|сетев.*газ",
        r"протяженн|потреблен",
        -1, True,
    ),
    (
        "DOCTORS", "HEALTH", 33,
        r"численност.*врач|врачей",
        r"посещен|ваканс",
        -1, True,
    ),
    (
        "MEDICAL_STAFF", "HEALTH", 33,
        r"средн.*медицинск.*персонал|медицинск.*персонал",
        r"врач",
        -1, True,
    ),
    (
        "BEDS", "HEALTH", 33,
        r"больничн.*коек|число.*коек|койк",
        r"дней|оборот",
        -1, True,
    ),
    (
        "OUTPATIENT", "HEALTH", 33,
        r"амбулатор|поликлиник|мощност.*посещен",
        r"фактическ.*посещ",
        -1, True,
    ),
    (
        "SCHOOLS", "EDUCATION", 34,
        r"общеобразовательн.*организац|число.*школ",
        r"учащ|выпуск|учител",
        -1, True,
    ),
    (
        "PRESCHOOL", "EDUCATION", 34,
        r"дошкольн.*организац|детск.*сад",
        r"воспитан|очеред",
        -1, True,
    ),
]


def unit_is_rate(unit_text):
    text = norm(unit_text)
    return bool(
        re.search(
            r"%|процент|доля|на 1000|на 10 000|на 10000|"
            r"на душу|на одного|руб.*чел",
            text,
        )
    )


def robust_z(series):
    values = pd.to_numeric(series, errors="coerce")
    q01, q99 = values.quantile([0.01, 0.99])
    values = values.clip(q01, q99)

    median = values.median()
    mad = (values - median).abs().median()

    if pd.notna(mad) and mad > 0:
        return (values - median) / (1.4826 * mad)

    standard_deviation = values.std(ddof=1)
    if pd.notna(standard_deviation) and standard_deviation > 0:
        return (values - values.mean()) / standard_deviation

    return values * np.nan


def select_best_variable(rows, include_pattern, exclude_pattern):
    text = (
        rows["INDICATOR_RU"]
        + " "
        + rows["ATTRIBUTES"]
        + " "
        + rows["UNIT_RU"]
    ).map(norm)

    selected = rows[
        text.str.contains(include_pattern, regex=True, na=False)
    ].copy()

    if exclude_pattern:
        selected = selected[
            ~text.loc[selected.index].str.contains(
                exclude_pattern,
                regex=True,
                na=False,
            )
        ]

    if selected.empty:
        return None, None

    selected["VARIABLE_KEY"] = (
        selected["INDICATOR_RU"]
        + "||"
        + selected["UNIT_RU"]
        + "||"
        + selected["ATTRIBUTES"]
    )

    ranking = (
        selected.groupby("VARIABLE_KEY", as_index=False)
        .agg(
            N_MUNICIPALITIES=("MATCH_KEY", "nunique"),
            INDICATOR_RU=("INDICATOR_RU", "first"),
            UNIT_RU=("UNIT_RU", "first"),
            ATTRIBUTES=("ATTRIBUTES", "first"),
        )
    )

    ranking["COVERAGE"] = (
        ranking["N_MUNICIPALITIES"]
        / base["MATCH_KEY"].nunique()
    )

    ranking["TOTAL_BONUS"] = (
        ranking["ATTRIBUTES"]
        .apply(lambda value: 0.25 if is_total_attribute(value) else 0)
    )

    ranking["RATE_BONUS"] = (
        ranking["UNIT_RU"]
        .apply(lambda x: 0.02 if unit_is_rate(x) else 0)
    )

    ranking["SCORE"] = (
        ranking["COVERAGE"]
        + ranking["TOTAL_BONUS"]
        + ranking["RATE_BONUS"]
    )

    best = ranking.sort_values(
        ["SCORE", "N_MUNICIPALITIES"],
        ascending=False,
    ).iloc[0]

    return (
        selected[
            selected["VARIABLE_KEY"].eq(best["VARIABLE_KEY"])
        ].copy(),
        best,
    )


# ============================================================
# 8. 构建各概念、主题和最终RSVI
# ============================================================
result = base.copy()
selection_records = []
theme_concepts = {}


def add_code_concept(
    concept,
    theme,
    indicator_code,
    direction,
    per_capita,
    aggregation,
):
    global result
    rows = candidate[
        candidate["INDICATOR_CODE"].eq(
            indicator_code
        )
    ].copy()

    selected, information = select_best_variable(
        rows,
        include_pattern=r".+",
        exclude_pattern="",
    )

    if (
        selected is None
        or information["COVERAGE"]
        < MIN_INDICATOR_COVERAGE
    ):
        selection_records.append(
            {
                "CONCEPT": concept,
                "THEME": theme,
                "INDICATOR_CODE": indicator_code,
                "SELECTED": 0,
                "COVERAGE": (
                    0
                    if information is None
                    else information["COVERAGE"]
                ),
            }
        )
        return

    vector = aggregate_selected_rows(
        selected,
        aggregation=aggregation,
    )

    vector = result[
        ["MATCH_KEY", "POPULATION_2019"]
    ].merge(
        vector,
        on="MATCH_KEY",
        how="left",
    )

    values = vector["VALUE"].copy()
    unit = str(information["UNIT_RU"])
    transform = "原单位"

    if per_capita and not unit_is_rate(unit):
        values = (
            values
            / vector["POPULATION_2019"]
            * 10000
        )
        transform = "每万人"

    column = f"Z_{concept}"
    vector[column] = robust_z(values) * direction

    result = result.merge(
        vector[["MATCH_KEY", column]],
        on="MATCH_KEY",
        how="left",
    )
    theme_concepts.setdefault(theme, []).append(
        column
    )

    selection_records.append(
        {
            "CONCEPT": concept,
            "THEME": theme,
            "INDICATOR_CODE": indicator_code,
            "SELECTED": 1,
            "INDICATOR_RU": information[
                "INDICATOR_RU"
            ],
            "UNIT_RU": unit,
            "ATTRIBUTES": information[
                "ATTRIBUTES"
            ],
            "COVERAGE": information[
                "COVERAGE"
            ],
            "DIRECTION": (
                "原值高=更脆弱"
                if direction == 1
                else "原值高=保护性更强"
            ),
            "TRANSFORM": transform,
        }
    )


def parse_age_interval(attributes):
    """
    从ATTRIBUTES中识别单岁年龄或年龄段。
    兼容：
      vozr=65
      age=65-69
      возраст=85 и старше
    """
    raw = "" if pd.isna(attributes) else str(
        attributes
    )

    parts = raw.split(";")
    age_value = ""

    for part in parts:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key_norm = norm(key)

        if re.search(
            r"возраст|возр|vozr|age",
            key_norm,
        ):
            age_value = value
            break

    if not age_value:
        return np.nan, np.nan

    value_norm = norm(age_value)

    if re.search(
        r"всего|итого|total|all",
        value_norm,
    ):
        return np.nan, np.nan

    numbers = [
        int(x)
        for x in re.findall(
            r"(?<!\d)(\d{1,3})(?!\d)",
            str(age_value),
        )
    ]

    if not numbers:
        return np.nan, np.nan

    lower = numbers[0]
    upper = numbers[1] if len(numbers) >= 2 else lower

    if re.search(
        r"старше|и более|и старше|plus|older",
        value_norm,
    ):
        upper = 200

    return lower, upper


def is_total_sex(attributes):
    raw = "" if pd.isna(attributes) else str(
        attributes
    )

    for part in raw.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if not re.search(
            r"пол|pol|sex|gender",
            norm(key),
        ):
            continue

        value_norm = norm(value)
        return bool(
            re.search(
                r"оба пола|всего|итого|total|all",
                value_norm,
            )
        )

    return False


def add_age_share_concepts():
    global result

    rows = candidate[
        candidate["INDICATOR_CODE"].eq(
            "Y48112014"
        )
    ].copy()

    if rows.empty:
        for concept in (
            "ELDERLY_SHARE",
            "CHILD_SHARE",
        ):
            selection_records.append(
                {
                    "CONCEPT": concept,
                    "THEME": "DEMOGRAPHIC",
                    "INDICATOR_CODE": "Y48112014",
                    "SELECTED": 0,
                    "COVERAGE": 0,
                }
            )
        return

    rows = prefer_direct_rows(rows)

    ages = rows["ATTRIBUTES"].apply(
        parse_age_interval
    )
    rows["AGE_LOWER"] = [
        item[0] for item in ages
    ]
    rows["AGE_UPPER"] = [
        item[1] for item in ages
    ]
    rows["IS_TOTAL_SEX"] = (
        rows["ATTRIBUTES"].apply(
            is_total_sex
        )
    )

    rows = rows[
        rows["AGE_LOWER"].notna()
        & rows["AGE_UPPER"].notna()
        & rows["VALUE"].ge(0)
    ].copy()

    if rows.empty:
        selection_records.append(
            {
                "CONCEPT": "AGE_STRUCTURE",
                "THEME": "DEMOGRAPHIC",
                "INDICATOR_CODE": "Y48112014",
                "SELECTED": 0,
                "COVERAGE": 0,
                "NOTE": (
                    "未能从ATTRIBUTES识别年龄字段，"
                    "请查看指标选择报告中的属性示例。"
                ),
            }
        )
        return

    has_total_sex = (
        rows.groupby("MATCH_KEY")[
            "IS_TOTAL_SEX"
        ].transform("any")
    )
    rows = rows[
        ~has_total_sex
        | rows["IS_TOTAL_SEX"]
    ].copy()

    rows["TOTAL_PART"] = rows["VALUE"]
    rows["CHILD_PART"] = np.where(
        rows["AGE_UPPER"].le(17),
        rows["VALUE"],
        0,
    )
    rows["ELDERLY_PART"] = np.where(
        rows["AGE_LOWER"].ge(65),
        rows["VALUE"],
        0,
    )

    shares = (
        rows.groupby(
            "MATCH_KEY",
            as_index=False,
        )
        .agg(
            AGE_TOTAL=("TOTAL_PART", "sum"),
            CHILDREN=("CHILD_PART", "sum"),
            ELDERLY=("ELDERLY_PART", "sum"),
        )
    )

    shares["CHILD_SHARE"] = (
        shares["CHILDREN"]
        / shares["AGE_TOTAL"]
    )
    shares["ELDERLY_SHARE"] = (
        shares["ELDERLY"]
        / shares["AGE_TOTAL"]
    )

    for concept, raw_column in (
        ("CHILD_SHARE", "CHILD_SHARE"),
        ("ELDERLY_SHARE", "ELDERLY_SHARE"),
    ):
        vector = result[
            ["MATCH_KEY"]
        ].merge(
            shares[
                ["MATCH_KEY", raw_column]
            ],
            on="MATCH_KEY",
            how="left",
        )

        coverage = (
            vector[raw_column].notna().mean()
        )

        if coverage < MIN_INDICATOR_COVERAGE:
            selection_records.append(
                {
                    "CONCEPT": concept,
                    "THEME": "DEMOGRAPHIC",
                    "INDICATOR_CODE": "Y48112014",
                    "SELECTED": 0,
                    "COVERAGE": coverage,
                }
            )
            continue

        column = f"Z_{concept}"
        vector[column] = robust_z(
            vector[raw_column]
        )

        result = result.merge(
            vector[["MATCH_KEY", column]],
            on="MATCH_KEY",
            how="left",
        )
        theme_concepts.setdefault(
            "DEMOGRAPHIC",
            [],
        ).append(column)

        selection_records.append(
            {
                "CONCEPT": concept,
                "THEME": "DEMOGRAPHIC",
                "INDICATOR_CODE": "Y48112014",
                "SELECTED": 1,
                "INDICATOR_RU": (
                    "Численность всего населения "
                    "по полу и возрасту"
                ),
                "UNIT_RU": "Доля",
                "ATTRIBUTES": (
                    "由2018年单岁/年龄段人口汇总"
                ),
                "COVERAGE": coverage,
                "DIRECTION": "原值高=更脆弱",
                "TRANSFORM": "占总年龄人口比例",
            }
        )


# 第32类没有失业率指标，精确采用低工资和组织就业人数密度。
add_code_concept(
    concept="LOW_WAGE",
    theme="SOCIOECONOMIC",
    indicator_code="Y48423007",
    direction=-1,
    per_capita=False,
    aggregation="median",
)
add_code_concept(
    concept="EMPLOYMENT_DENSITY",
    theme="SOCIOECONOMIC",
    indicator_code="Y48423005",
    direction=-1,
    per_capita=True,
    aggregation="sum",
)
add_age_share_concepts()


for (
    concept,
    theme,
    section,
    include_pattern,
    exclude_pattern,
    direction,
    per_capita,
) in RULES:

    section_rows = candidate[
        candidate["SECTION"].eq(section)
    ]

    selected, information = select_best_variable(
        section_rows,
        include_pattern,
        exclude_pattern,
    )

    if (
        selected is None
        or information["COVERAGE"] < MIN_INDICATOR_COVERAGE
    ):
        selection_records.append(
            {
                "CONCEPT": concept,
                "THEME": theme,
                "SELECTED": 0,
                "COVERAGE": (
                    0 if information is None
                    else information["COVERAGE"]
                ),
            }
        )
        continue

    vector = aggregate_selected_rows(
        selected,
        aggregation="sum",
    )

    vector = result[
        ["MATCH_KEY", "POPULATION_2019"]
    ].merge(
        vector,
        on="MATCH_KEY",
        how="left",
    )

    unit = str(information["UNIT_RU"])
    values = vector["VALUE"].copy()

    # “千人”转换为“人”
    if (
        re.search(r"тыс", norm(unit))
        and not re.search(r"руб", norm(unit))
    ):
        values *= 1000

    transform = "原单位"
    if per_capita and not unit_is_rate(unit):
        values = (
            values
            / vector["POPULATION_2019"]
            * 10000
        )
        transform = "每万人"

    concept_column = f"Z_{concept}"
    vector[concept_column] = robust_z(values) * direction

    result = result.merge(
        vector[["MATCH_KEY", concept_column]],
        on="MATCH_KEY",
        how="left",
    )

    theme_concepts.setdefault(theme, []).append(concept_column)

    selection_records.append(
        {
            "CONCEPT": concept,
            "THEME": theme,
            "SELECTED": 1,
            "INDICATOR_RU": information["INDICATOR_RU"],
            "UNIT_RU": unit,
            "ATTRIBUTES": information["ATTRIBUTES"],
            "COVERAGE": information["COVERAGE"],
            "DIRECTION": (
                "原值高=更脆弱"
                if direction == 1
                else "原值高=保护性更强"
            ),
            "TRANSFORM": transform,
        }
    )

selection_report = pd.DataFrame(selection_records)
selection_report.to_csv(
    SELECTION_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

theme_columns = []
all_concept_columns = []

for theme, concept_columns in theme_concepts.items():
    if not concept_columns:
        continue

    all_concept_columns.extend(concept_columns)

    theme_raw = result[concept_columns].mean(
        axis=1,
        skipna=True,
    )
    available = result[concept_columns].notna().sum(axis=1)
    theme_raw = theme_raw.where(available >= 1)

    theme_column = f"RSVI_{theme}"
    result[theme_column] = robust_z(theme_raw)
    theme_columns.append(theme_column)

if len(theme_columns) < MIN_THEMES:
    raise RuntimeError(
        f"只有{len(theme_columns)}个主题达到覆盖率要求，"
        "不足以构建稳定RSVI。\n"
        f"请查看：{SELECTION_OUTPUT}\n"
        "确认指标名称后再调整RULES或降低覆盖率阈值。"
    )

result["N_THEMES_AVAILABLE"] = (
    result[theme_columns].notna().sum(axis=1)
)
result["N_INDICATORS_AVAILABLE"] = (
    result[all_concept_columns].notna().sum(axis=1)
)

overall_raw = (
    result[theme_columns]
    .mean(axis=1, skipna=True)
    .where(result["N_THEMES_AVAILABLE"].ge(MIN_THEMES))
)

result["RSVI_Z_2018"] = robust_z(overall_raw)
result["RSVI_PERCENTILE_2018"] = (
    result["RSVI_Z_2018"].rank(
        pct=True,
        method="average",
    )
)
result["VALID_RSVI"] = (
    result["RSVI_Z_2018"].notna().astype("int8")
)

# ============================================================
# 9. 面积与人口密度作为控制变量，不并入RSVI
# ============================================================
area_rows = candidate[candidate["SECTION"].eq(6)].copy()
area_text = (
    area_rows["INDICATOR_RU"]
    + " "
    + area_rows["UNIT_RU"]
    + " "
    + area_rows["ATTRIBUTES"]
).map(norm)

area_rows = area_rows[
    area_text.str.contains(
        r"площад.*территор|общая площадь|площадь муницип",
        regex=True,
        na=False,
    )
].copy()

if not area_rows.empty:
    area_rows["VARIABLE_KEY"] = (
        area_rows["INDICATOR_RU"]
        + "||"
        + area_rows["UNIT_RU"]
        + "||"
        + area_rows["ATTRIBUTES"]
    )

    area_rank = (
        area_rows.groupby("VARIABLE_KEY", as_index=False)
        .agg(
            N=("MATCH_KEY", "nunique"),
            UNIT_RU=("UNIT_RU", "first"),
        )
        .sort_values("N", ascending=False)
    )

    best_area_key = area_rank.iloc[0]["VARIABLE_KEY"]
    best_area_unit = str(area_rank.iloc[0]["UNIT_RU"])

    area_selected = area_rows[
        area_rows["VARIABLE_KEY"].eq(best_area_key)
    ].copy()

    area = (
        aggregate_selected_rows(
            area_selected,
            aggregation="sum",
        )
        .rename(columns={"VALUE": "AREA"})
    )

    unit_text = norm(best_area_unit)

    if re.search(r"га|гектар", unit_text):
        area["AREA_KM2"] = area["AREA"] / 100
    elif re.search(r"м2|кв м", unit_text):
        area["AREA_KM2"] = area["AREA"] / 1_000_000
    else:
        area["AREA_KM2"] = area["AREA"]

    result = result.merge(
        area[["MATCH_KEY", "AREA_KM2"]],
        on="MATCH_KEY",
        how="left",
    )
else:
    result["AREA_KM2"] = np.nan

result["POP_DENSITY_2019"] = (
    result["POPULATION_2019"] / result["AREA_KM2"]
)

# ============================================================
# 10. 输出市政总表
# ============================================================
municipal_columns = [
    "REGION",
    "MUNICIPALITY_RU",
    "MUNICIPALITY_TYPE_RU",
    "TERRITORY_CODE",
    "MATCH_KEY",
    "POPULATION_2019",
    "URBAN_POPULATION_2019",
    "RURAL_POPULATION_2019",
    "URBAN_SHARE_2019",
    "AREA_KM2",
    "POP_DENSITY_2019",
    *theme_columns,
    "RSVI_Z_2018",
    "RSVI_PERCENTILE_2018",
    "N_THEMES_AVAILABLE",
    "N_INDICATORS_AVAILABLE",
    "VALID_RSVI",
]

result[municipal_columns].sort_values(
    ["REGION", "MUNICIPALITY_RU"]
).to_csv(
    MUNICIPAL_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 11. 联邦主体汇总
# 该表可直接与疾病日数据按 REGION 合并
# ============================================================
def weighted_mean(values, weights):
    valid = (
        values.notna()
        & weights.notna()
        & weights.gt(0)
    )
    if not valid.any():
        return np.nan
    return np.average(
        values[valid],
        weights=weights[valid],
    )


def weighted_sd(values, weights):
    valid = (
        values.notna()
        & weights.notna()
        & weights.gt(0)
    )
    if not valid.any():
        return np.nan

    mean = np.average(
        values[valid],
        weights=weights[valid],
    )
    return np.sqrt(
        np.average(
            (values[valid] - mean) ** 2,
            weights=weights[valid],
        )
    )


region_population_lookup = (
    region_pop.set_index("REGION")["POPULATION_2019"]
    .to_dict()
)

summary_records = []

for region, group in result.groupby("REGION", observed=True):
    valid = group[group["RSVI_Z_2018"].notna()].copy()

    official_population = region_population_lookup.get(
        region,
        np.nan,
    )
    covered_population = valid["POPULATION_2019"].sum(
        min_count=1
    )
    population_coverage = (
        covered_population / official_population
        if pd.notna(official_population)
        and official_population > 0
        else np.nan
    )

    record = {
        "REGION": region,
        "POPULATION_2019": official_population,
        "N_MUNICIPALITIES_TOTAL": group["MATCH_KEY"].nunique(),
        "N_MUNICIPALITIES_VALID": valid["MATCH_KEY"].nunique(),
        "MUNICIPAL_POPULATION_COVERAGE": population_coverage,
        "RSVI_MEAN_2018": valid["RSVI_Z_2018"].mean(),
        "RSVI_SD_2018": valid["RSVI_Z_2018"].std(ddof=1),
        "RSVI_IQR_2018": (
            valid["RSVI_Z_2018"].quantile(0.75)
            - valid["RSVI_Z_2018"].quantile(0.25)
        ),
        "RSVI_POP_WEIGHTED_MEAN_2018": weighted_mean(
            valid["RSVI_Z_2018"],
            valid["POPULATION_2019"],
        ),
        "RSVI_POP_WEIGHTED_SD_2018": weighted_sd(
            valid["RSVI_Z_2018"],
            valid["POPULATION_2019"],
        ),
        "URBAN_SHARE_2019": (
            region_pop.loc[
                region_pop["REGION"].eq(region),
                "URBAN_SHARE_2019",
            ].iloc[0]
            if region in set(region_pop["REGION"])
            else np.nan
        ),
        "IS_FEDERAL_CITY": int(
            region in {"Moscow", "Saint Petersburg", "Sevastopol"}
        ),
    }

    for theme_column in theme_columns:
        record[f"{theme_column}_MEAN"] = valid[
            theme_column
        ].mean()
        record[f"{theme_column}_SD"] = valid[
            theme_column
        ].std(ddof=1)

    record["MAIN_ANALYSIS_ELIGIBLE"] = int(
        record["N_MUNICIPALITIES_VALID"]
        >= MIN_MUNICIPALITIES_PER_REGION
        and (
            pd.isna(record["MUNICIPAL_POPULATION_COVERAGE"])
            or record["MUNICIPAL_POPULATION_COVERAGE"]
            >= MIN_POPULATION_COVERAGE
        )
        and record["IS_FEDERAL_CITY"] == 0
    )

    summary_records.append(record)

region_summary = (
    pd.DataFrame(summary_records)
    .sort_values("REGION")
)

region_summary.to_csv(
    REGION_OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

print("\nRSVI构建完成")
print(f"市政单位总表：{MUNICIPAL_OUTPUT}")
print(f"联邦主体分析表：{REGION_OUTPUT}")
print(f"指标选择报告：{SELECTION_OUTPUT}")
print(f"未匹配检查表：{UNMATCHED_OUTPUT}")
print(f"精确读取文件表：{EXACT_MEMBER_OUTPUT}")
print(
    "主分析合格联邦主体数："
    f"{region_summary['MAIN_ANALYSIS_ELIGIBLE'].sum()}"
)
print(
    "\n后续将 01_Russia_COVID19_daily.csv 与"
    " 03_Russia_federal_subject_RSVI2018_population2019.csv"
    " 按 REGION 合并即可。"
)
