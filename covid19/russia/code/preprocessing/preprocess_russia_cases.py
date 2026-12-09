
# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 路径
# 目录结构：
# RUS/
# └─ 日数据/
#    ├─ 原数据/
#    │  └─ Russia_COVID19_daily.txt
#    └─ 预处理数据/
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
INPUT_FILE = RAW_DIR / "Russia_COVID19_daily.txt"
OUTPUT_FILE = OUT_DIR / "01_Russia_COVID19_daily.csv"
UNMAPPED_FILE = OUT_DIR / "01_COVID地区名称未匹配.csv"


# ============================================================
# 原始地区名称 -> 统一英文名称
# 与后续RSVI联邦主体表保持一致
# ============================================================
REGION_MAP = {
    "Adygea": "Republic of Adygea",
    "Altay krai": "Altai Krai",
    "Altay rep.": "Altai Republic",
    "Amur region": "Amur Oblast",
    "Arkhangelsk": "Arkhangelsk Oblast",
    "Astrakhan": "Astrakhan Oblast",
    "Bashkortostan": "Republic of Bashkortostan",
    "Belgorod": "Belgorod Oblast",
    "Birobidzhan": "Jewish Autonomous Oblast",
    "Briansk": "Bryansk Oblast",
    "Buryatia": "Republic of Buryatia",
    "Chechen rep.": "Chechen Republic",
    "Cheliabinsk": "Chelyabinsk Oblast",
    "Chita": "Zabaykalsky Krai",
    "Chukotka": "Chukotka Autonomous Okrug",
    "Chuvashia": "Chuvash Republic",
    "Crimea [annex.]": "Republic of Crimea",
    "Dagestan": "Republic of Dagestan",
    "Ekaterinburg": "Sverdlovsk Oblast",
    "Ingushetia": "Republic of Ingushetia",
    "Irkutsk": "Irkutsk Oblast",
    "Ivanovo": "Ivanovo Oblast",
    "Kaliningrad": "Kaliningrad Oblast",
    "Kalmykia": "Republic of Kalmykia",
    "Kaluga": "Kaluga Oblast",
    "Kamchatka": "Kamchatka Krai",
    "Karachay-Cherkessia": "Karachay-Cherkess Republic",
    "Karelia": "Republic of Karelia",
    "Kazan": "Republic of Tatarstan",
    "Kemerovo": "Kemerovo Oblast",
    "Khabarovsk": "Khabarovsk Krai",
    "Khakassia": "Republic of Khakassia",
    "Khanty-Mansiisk": "Khanty-Mansi Autonomous Okrug - Yugra",
    "Kirov": "Kirov Oblast",
    "Komi": "Komi Republic",
    "Kostroma": "Kostroma Oblast",
    "Krasnodar": "Krasnodar Krai",
    "Krasnoyarsk": "Krasnoyarsk Krai",
    "Kurgan": "Kurgan Oblast",
    "Kursk": "Kursk Oblast",
    "Leningrad region": "Leningrad Oblast",
    "Lipetsk": "Lipetsk Oblast",
    "Magadan": "Magadan Oblast",
    "Mari El": "Mari El Republic",
    "Mordovia": "Republic of Mordovia",
    "Moscow": "Moscow",
    "Moscow region": "Moscow Oblast",
    "Murmansk": "Murmansk Oblast",
    "N. Ossetia-Alania": "Republic of North Ossetia-Alania",
    "Nalchik": "Kabardino-Balkarian Republic",
    "Nenets AO": "Nenets Autonomous Okrug",
    "Nizhnii Novgorod": "Nizhny Novgorod Oblast",
    "Novgorod": "Novgorod Oblast",
    "Novosibirsk": "Novosibirsk Oblast",
    "Omsk": "Omsk Oblast",
    "Orel": "Oryol Oblast",
    "Orenburg": "Orenburg Oblast",
    "Penza": "Penza Oblast",
    "Perm krai": "Perm Krai",
    "Pskov": "Pskov Oblast",
    "Rostov-on-Don": "Rostov Oblast",
    "Ryazan": "Ryazan Oblast",
    "Sakhalin": "Sakhalin Oblast",
    "Samara": "Samara Oblast",
    "Saratov": "Saratov Oblast",
    "Sevastopol": "Sevastopol",
    "Smolensk": "Smolensk Oblast",
    "St. Petersburg": "Saint Petersburg",
    "Stavropol": "Stavropol Krai",
    "Tambov": "Tambov Oblast",
    "Tiumen": "Tyumen Oblast",
    "Tomsk": "Tomsk Oblast",
    "Tula": "Tula Oblast",
    "Tver": "Tver Oblast",
    "Tyva": "Republic of Tuva",
    "Udmurtia": "Udmurt Republic",
    "Ulianovsk": "Ulyanovsk Oblast",
    "Vladimir": "Vladimir Oblast",
    "Vladivostok": "Primorsky Krai",
    "Volgograd": "Volgograd Oblast",
    "Vologda": "Vologda Oblast",
    "Voronezh": "Voronezh Oblast",
    "Yakutsk": "Sakha Republic (Yakutia)",
    "Yamalo-Nenets AO": "Yamalo-Nenets Autonomous Okrug",
    "Yaroslavl": "Yaroslavl Oblast",
}

EVENT_MAP = {
    "detected": "NEW_CASES",
    "recovered": "NEW_RECOVERED",
    "deceased": "NEW_DEATHS",
}


# ============================================================
# 读取和清洗
# ============================================================
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"未找到原始疾病文件：{INPUT_FILE}")

raw = pd.read_csv(
    INPUT_FILE,
    sep="\t",
    encoding="utf-8-sig",
    dtype=str,
    low_memory=False,
)

required = {"TIMESTAMP", "EVENT", "LOCUS", "NUMBER"}
missing = required - set(raw.columns)
if missing:
    raise ValueError(f"原始文件缺少字段：{sorted(missing)}")

raw["DATE"] = pd.to_datetime(raw["TIMESTAMP"], errors="coerce").dt.normalize()
raw["REGION_SOURCE"] = raw["LOCUS"].astype("string").str.strip()
raw["EVENT"] = raw["EVENT"].astype("string").str.strip().str.lower()
raw["NUMBER"] = pd.to_numeric(
    raw["NUMBER"]
    .astype("string")
    .str.replace("\u00a0", "", regex=False)
    .str.replace(" ", "", regex=False)
    .str.replace(",", ".", regex=False),
    errors="coerce",
)
raw["REGION"] = raw["REGION_SOURCE"].map(REGION_MAP)

unmapped = (
    raw.loc[raw["REGION"].isna(), ["REGION_SOURCE"]]
    .dropna()
    .drop_duplicates()
    .sort_values("REGION_SOURCE")
)
if not unmapped.empty:
    unmapped.to_csv(UNMAPPED_FILE, index=False, encoding="utf-8-sig")
    print(f"警告：存在{len(unmapped)}个未匹配地区，见：{UNMAPPED_FILE}")

valid = raw[
    raw["DATE"].notna()
    & raw["REGION"].notna()
    & raw["NUMBER"].ge(0)
    & raw["EVENT"].isin(EVENT_MAP)
].copy()

# 只删除所有字段完全相同的重复通报
valid = valid.drop_duplicates()
valid["VARIABLE"] = valid["EVENT"].map(EVENT_MAP)

daily = (
    valid.groupby(
        ["DATE", "REGION", "REGION_SOURCE", "VARIABLE"],
        as_index=False,
        observed=True,
    )["NUMBER"]
    .sum()
    .pivot_table(
        index=["DATE", "REGION"],
        columns="VARIABLE",
        values="NUMBER",
        aggfunc="sum",
    )
    .reset_index()
)
daily.columns.name = None

for col in ["NEW_CASES", "NEW_RECOVERED", "NEW_DEATHS"]:
    if col not in daily.columns:
        daily[col] = np.nan

# 建立完整“日期 × 地区”面板。
# 原始文件没有报告的日期保留NaN，不误认为0例。
all_dates = pd.date_range(daily["DATE"].min(), daily["DATE"].max(), freq="D")
all_regions = sorted(daily["REGION"].dropna().unique())
grid = pd.MultiIndex.from_product(
    [all_dates, all_regions],
    names=["DATE", "REGION"],
).to_frame(index=False)

panel = (
    grid.merge(daily, on=["DATE", "REGION"], how="left")
    .sort_values(["REGION", "DATE"])
    .reset_index(drop=True)
)

panel["HAS_CASE_REPORT"] = panel["NEW_CASES"].notna().astype("int8")

# 7日移动平均要求7天都有报告，避免缺报被当成0。
panel["NEW_CASES_MA7"] = (
    panel.groupby("REGION", observed=True)["NEW_CASES"]
    .transform(lambda s: s.rolling(7, min_periods=7).mean())
)

# 累计值仅用于辅助核验。
panel["CUM_CASES"] = (
    panel.groupby("REGION", observed=True)["NEW_CASES"]
    .transform(lambda s: s.fillna(0).cumsum())
)
panel["CUM_DEATHS"] = (
    panel.groupby("REGION", observed=True)["NEW_DEATHS"]
    .transform(lambda s: s.fillna(0).cumsum())
)

panel = panel[
    [
        "DATE",
        "REGION",
        "NEW_CASES",
        "NEW_CASES_MA7",
        "NEW_RECOVERED",
        "NEW_DEATHS",
        "CUM_CASES",
        "CUM_DEATHS",
        "HAS_CASE_REPORT",
    ]
]

panel.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\n疾病数据清洗完成")
print(f"地区数量：{panel['REGION'].nunique()}")
print(f"日期范围：{panel['DATE'].min().date()} 至 {panel['DATE'].max().date()}")
print(f"输出文件：{OUTPUT_FILE}")
