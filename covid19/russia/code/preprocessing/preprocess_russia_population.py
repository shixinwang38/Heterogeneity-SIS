
# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


# ============================================================
# 路径
# 会在“原数据/人口”中自动查找 Tabl-26-19.xlsx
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

POP_DIR = _COUNTRY_DIR / "data/raw/population"
MUNICIPAL_OUTPUT = OUT_DIR / "02_Russia_municipality_population2019.csv"
REGION_OUTPUT = OUT_DIR / "02_Russia_federal_subject_population2019.csv"
CHECK_OUTPUT = OUT_DIR / "02_人口未识别地区检查.csv"
COVERAGE_OUTPUT = OUT_DIR / "02_市政人口覆盖率检查.csv"


# ============================================================
# 俄文联邦主体名称 -> 统一英文名称
# ============================================================
REGION_MAP = {
    "республика адыгея": "Republic of Adygea",
    "республика алтай": "Altai Republic",
    "республика башкортостан": "Republic of Bashkortostan",
    "республика бурятия": "Republic of Buryatia",
    "республика дагестан": "Republic of Dagestan",
    "республика ингушетия": "Republic of Ingushetia",
    "кабардино балкарская республика": "Kabardino-Balkarian Republic",
    "республика калмыкия": "Republic of Kalmykia",
    "карачаево черкесская республика": "Karachay-Cherkess Republic",
    "республика карелия": "Republic of Karelia",
    "республика коми": "Komi Republic",
    "республика крым": "Republic of Crimea",
    "республика марий эл": "Mari El Republic",
    "республика мордовия": "Republic of Mordovia",
    "республика саха якутия": "Sakha Republic (Yakutia)",
    "республика северная осетия алания": "Republic of North Ossetia-Alania",
    "республика татарстан": "Republic of Tatarstan",
    "республика тыва": "Republic of Tuva",
    "удмуртская республика": "Udmurt Republic",
    "республика хакасия": "Republic of Khakassia",
    "чеченская республика": "Chechen Republic",
    "чувашская республика": "Chuvash Republic",
    "алтайский край": "Altai Krai",
    "забайкальский край": "Zabaykalsky Krai",
    "камчатский край": "Kamchatka Krai",
    "краснодарский край": "Krasnodar Krai",
    "красноярский край": "Krasnoyarsk Krai",
    "пермский край": "Perm Krai",
    "приморский край": "Primorsky Krai",
    "ставропольский край": "Stavropol Krai",
    "хабаровский край": "Khabarovsk Krai",
    "амурская область": "Amur Oblast",
    "архангельская область включая ненецкий автономный округ": "Arkhangelsk Oblast",
    "архангельская область без ненецкого автономного округа": "Arkhangelsk Oblast",
    "ненецкий автономный округ": "Nenets Autonomous Okrug",
    "астраханская область": "Astrakhan Oblast",
    "белгородская область": "Belgorod Oblast",
    "брянская область": "Bryansk Oblast",
    "владимирская область": "Vladimir Oblast",
    "волгоградская область": "Volgograd Oblast",
    "вологодская область": "Vologda Oblast",
    "воронежская область": "Voronezh Oblast",
    "еврейская автономная область": "Jewish Autonomous Oblast",
    "ивановская область": "Ivanovo Oblast",
    "иркутская область": "Irkutsk Oblast",
    "калининградская область": "Kaliningrad Oblast",
    "калужская область": "Kaluga Oblast",
    "кемеровская область": "Kemerovo Oblast",
    "кемеровская область кузбасс": "Kemerovo Oblast",
    "кировская область": "Kirov Oblast",
    "костромская область": "Kostroma Oblast",
    "курганская область": "Kurgan Oblast",
    "курская область": "Kursk Oblast",
    "ленинградская область": "Leningrad Oblast",
    "липецкая область": "Lipetsk Oblast",
    "магаданская область": "Magadan Oblast",
    "московская область": "Moscow Oblast",
    "мурманская область": "Murmansk Oblast",
    "нижегородская область": "Nizhny Novgorod Oblast",
    "новгородская область": "Novgorod Oblast",
    "новосибирская область": "Novosibirsk Oblast",
    "омская область": "Omsk Oblast",
    "оренбургская область": "Orenburg Oblast",
    "орловская область": "Oryol Oblast",
    "пензенская область": "Penza Oblast",
    "псковская область": "Pskov Oblast",
    "ростовская область": "Rostov Oblast",
    "рязанская область": "Ryazan Oblast",
    "самарская область": "Samara Oblast",
    "саратовская область": "Saratov Oblast",
    "сахалинская область": "Sakhalin Oblast",
    "свердловская область": "Sverdlovsk Oblast",
    "смоленская область": "Smolensk Oblast",
    "тамбовская область": "Tambov Oblast",
    "тверская область": "Tver Oblast",
    "томская область": "Tomsk Oblast",
    "тульская область": "Tula Oblast",
    "тюменская область включая автономные округа": "Tyumen Oblast",
    "тюменская область кроме ханты мансийского автономного округа югры и ямало ненецкого автономного округа": "Tyumen Oblast",
    "ульяновская область": "Ulyanovsk Oblast",
    "челябинская область": "Chelyabinsk Oblast",
    "ярославская область": "Yaroslavl Oblast",
    "ханты мансийский автономный округ югра": "Khanty-Mansi Autonomous Okrug - Yugra",
    "чукотский автономный округ": "Chukotka Autonomous Okrug",
    "ямало ненецкий автономный округ": "Yamalo-Nenets Autonomous Okrug",
    "москва город федерального значения": "Moscow",
    "г москва": "Moscow",
    "москва": "Moscow",
    "санкт петербург город федерального значения": "Saint Petersburg",
    "г санкт петербург": "Saint Petersburg",
    "санкт петербург": "Saint Petersburg",
    "севастополь город федерального значения": "Sevastopol",
    "г севастополь": "Sevastopol",
    "севастополь": "Sevastopol",
    "г москва город федерального значения": "Moscow",
    "г санкт петербург город федерального значения": "Saint Petersburg",
    "г севастополь город федерального значения": "Sevastopol",
}


def norm(value) -> str:
    text = "" if pd.isna(value) else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[^0-9a-zа-я]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_code(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"\.0$", "", text)
    digits = re.sub(r"\D", "", text)
    return digits


def oktmo8(value) -> str:
    digits = clean_code(value)
    return digits[:8] if len(digits) >= 8 else digits


def map_region(name):
    key = norm(name)
    if key in REGION_MAP:
        return REGION_MAP[key]

    # 删除少量表格附加说明后重试
    key = re.sub(r"\bвключая\b.*$", "", key).strip()
    return REGION_MAP.get(key)


# ============================================================
# 查找人口工作簿
# ============================================================
files = list(POP_DIR.rglob("Tabl-26-19.xlsx"))
if not files:
    files = list(RAW_DIR.rglob("Tabl-26-19.xlsx"))
if not files:
    raise FileNotFoundError(
        "未找到 Tabl-26-19.xlsx。\n"
        f"请确认人口压缩包已解压到：{POP_DIR}"
    )

input_file = files[0]
print(f"读取人口文件：{input_file}")

subject_list = pd.read_excel(
    input_file,
    sheet_name="Перечень_субъектов_РФ",
    header=None,
    dtype=str,
)
subject_names = set(
    subject_list.iloc[:, 1]
    .dropna()
    .astype(str)
    .map(norm)
)

raw = pd.read_excel(
    input_file,
    sheet_name="Табл.26",
    header=None,
    dtype=str,
)

# 表中第0列为代码，第1列为名称，第2-4列为总/城镇/农村人口
data = raw.iloc[7:, [0, 1, 2, 3, 4]].copy()
data.columns = [
    "TERRITORY_CODE",
    "NAME_RU",
    "POPULATION_2019",
    "URBAN_POPULATION_2019",
    "RURAL_POPULATION_2019",
]

data["NAME_RU"] = data["NAME_RU"].astype("string").str.strip()
data["NAME_NORM"] = data["NAME_RU"].map(norm)
data["TERRITORY_CODE"] = data["TERRITORY_CODE"].map(clean_code)
data["OKTMO8"] = data["TERRITORY_CODE"].map(oktmo8)

for col in [
    "POPULATION_2019",
    "URBAN_POPULATION_2019",
    "RURAL_POPULATION_2019",
]:
    data[col] = pd.to_numeric(
        data[col]
        .astype("string")
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False),
        errors="coerce",
    )

# 识别联邦主体行并向下填充所属地区
data["REGION"] = data["NAME_RU"].map(map_region)
data["IS_REGION_ROW"] = data["REGION"].notna()

current_region = None
region_values = []
for _, row in data.iterrows():
    if row["IS_REGION_ROW"]:
        current_region = row["REGION"]
    region_values.append(current_region)
data["REGION"] = region_values

# 上一级市政单位：市政区、城市区、市政专区，以及联邦城市内部市政单位
upper_pattern = (
    r"муниципальн.*район"
    r"|городск.*округ"
    r"|муниципальн.*округ"
    r"|внутригородск.*территор"
    r"|внутригородск.*муниципальн.*образован"
    r"|внутригородск.*район"
)
data["IS_UPPER_MUNICIPALITY"] = (
    data["NAME_NORM"].str.contains(upper_pattern, regex=True, na=False)
    & ~data["IS_REGION_ROW"]
)

# ============================================================
# 联邦主体人口
# 特殊地区选取不重叠的人口口径
# ============================================================
region_rows = data[data["IS_REGION_ROW"]].copy()

def choose_region_row(group):
    region = group["REGION"].iloc[0]
    names = group["NAME_NORM"]

    if region == "Arkhangelsk Oblast":
        preferred = group[names.str.contains("без ненецкого", na=False)]
        if not preferred.empty:
            return preferred.iloc[0]

    if region == "Tyumen Oblast":
        preferred = group[names.str.contains(r"кроме ханты.*ямало", regex=True, na=False)]
        if not preferred.empty:
            return preferred.iloc[0]

    # 同一主体若有多个表述，优先人口最小的非空行，避免包含单列自治区的合计口径
    valid = group[group["POPULATION_2019"].notna()].copy()
    if valid.empty:
        return group.iloc[0]
    return valid.sort_values("POPULATION_2019").iloc[0]


region_records = []
for region, group in region_rows.groupby("REGION", observed=True):
    selected = choose_region_row(group)
    region_records.append(
        {
            "REGION": region,
            "REGION_RU": selected["NAME_RU"],
            "POPULATION_2019": selected["POPULATION_2019"],
            "URBAN_POPULATION_2019": selected["URBAN_POPULATION_2019"],
            "RURAL_POPULATION_2019": selected["RURAL_POPULATION_2019"],
        }
    )

region_pop = pd.DataFrame(region_records).sort_values("REGION")
region_pop["URBAN_SHARE_2019"] = (
    region_pop["URBAN_POPULATION_2019"] / region_pop["POPULATION_2019"]
)

# ============================================================
# 上一级市政单位人口
# ============================================================
FEDERAL_CITIES = {"Moscow", "Saint Petersburg", "Sevastopol"}

municipal = data[
    data["IS_UPPER_MUNICIPALITY"]
    & data["REGION"].notna()
    & ~data["REGION"].isin(FEDERAL_CITIES)
    & data["POPULATION_2019"].gt(0)
    & data["OKTMO8"].str.len().eq(8)
].copy()

municipal["MUNICIPALITY_RU"] = municipal["NAME_RU"]
municipal["MUNICIPALITY_TYPE_RU"] = np.select(
    [
        municipal["NAME_NORM"].str.contains("муниципальн.*район", regex=True, na=False),
        municipal["NAME_NORM"].str.contains("городск.*округ", regex=True, na=False),
        municipal["NAME_NORM"].str.contains("муниципальн.*округ", regex=True, na=False),
        municipal["NAME_NORM"].str.contains("внутригород", regex=True, na=False),
    ],
    [
        "муниципальный район",
        "городской округ",
        "муниципальный округ",
        "внутригородская территория",
    ],
    default="другое",
)

municipal = (
    municipal.sort_values(["REGION", "OKTMO8", "POPULATION_2019"], ascending=[True, True, False])
    .drop_duplicates(["REGION", "OKTMO8"], keep="first")
)

municipal = municipal[
    [
        "REGION",
        "MUNICIPALITY_RU",
        "MUNICIPALITY_TYPE_RU",
        "TERRITORY_CODE",
        "OKTMO8",
        "POPULATION_2019",
        "URBAN_POPULATION_2019",
        "RURAL_POPULATION_2019",
    ]
].sort_values(["REGION", "MUNICIPALITY_RU"])

municipal["URBAN_SHARE_2019"] = (
    municipal["URBAN_POPULATION_2019"] / municipal["POPULATION_2019"]
)

# 市政人口覆盖率检查
coverage = (
    municipal.groupby("REGION", as_index=False)["POPULATION_2019"]
    .sum()
    .rename(columns={"POPULATION_2019": "MUNICIPAL_POPULATION_SUM"})
    .merge(
        region_pop[["REGION", "POPULATION_2019"]],
        on="REGION",
        how="left",
    )
)
coverage["MUNICIPAL_POPULATION_COVERAGE"] = (
    coverage["MUNICIPAL_POPULATION_SUM"]
    / coverage["POPULATION_2019"]
)
coverage.to_csv(COVERAGE_OUTPUT, index=False, encoding="utf-8-sig")

if region_pop["REGION"].nunique() != 85:
    raise RuntimeError(
        f"联邦主体人口只识别到{region_pop['REGION'].nunique()}个，应为85个。"
    )

if municipal["REGION"].nunique() != 82:
    raise RuntimeError(
        f"市政人口覆盖{municipal['REGION'].nunique()}个普通联邦主体，"
        "应为82个（不含3个联邦城市）。"
    )

bad_coverage = coverage[
    coverage["MUNICIPAL_POPULATION_COVERAGE"] > 1.20
]
if not bad_coverage.empty:
    raise RuntimeError(
        "发现市政人口严重重复归属：\n"
        + bad_coverage[
            ["REGION", "MUNICIPAL_POPULATION_COVERAGE"]
        ].to_string(index=False)
        + f"\n详见：{COVERAGE_OUTPUT}"
    )

municipal.to_csv(MUNICIPAL_OUTPUT, index=False, encoding="utf-8-sig")
region_pop.to_csv(REGION_OUTPUT, index=False, encoding="utf-8-sig")

# 检查
unmapped = data[
    data["IS_REGION_ROW"].eq(False)
    & data["NAME_NORM"].isin(subject_names)
    & data["REGION"].isna()
][["NAME_RU"]].drop_duplicates()

if not unmapped.empty:
    unmapped.to_csv(CHECK_OUTPUT, index=False, encoding="utf-8-sig")

print("\n人口数据清洗完成")
print(f"联邦主体人口数量：{region_pop['REGION'].nunique()}（应为85）")
print(f"普通联邦主体数量：{municipal['REGION'].nunique()}（应为82）")
print(f"上一级市政单位数量：{len(municipal)}")
print(f"市政人口表：{MUNICIPAL_OUTPUT}")
print(f"联邦主体人口表：{REGION_OUTPUT}")

if region_pop["REGION"].nunique() != 85:
    print("警告：联邦主体数量不是85，请查看人口表和未识别检查文件。")
