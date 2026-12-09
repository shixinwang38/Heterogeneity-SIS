
# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())

from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 1. 路径设置
# 把本代码与 Russia_COVID19_daily.txt 放在同一文件夹
# ============================================================
BASE_DIR = _COUNTRY_DIR
INPUT_FILE = _COUNTRY_DIR / "data/raw/Russia_COVID19_daily.txt"
OUTPUT_DIR = BASE_DIR / "俄罗斯日数据_清洗结果"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 单独输出你当前计划研究的候选波期
ANALYSIS_START = "2021-06-01"
ANALYSIS_END = "2021-12-31"

# ============================================================
# 2. 原始地区名 -> 统一地区名
# LOCUS 是该数据集中较稳定的地区键；LOCUS.ORIG 不建议直接用于匹配
# ============================================================
REGION_STANDARD_MAP = {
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

FEDERAL_CITIES = {"Moscow", "Saint Petersburg", "Sevastopol"}
DISPUTED_RECORDS = {"Republic of Crimea", "Sevastopol"}
AUTONOMOUS_OKRUGS = {
    "Chukotka Autonomous Okrug",
    "Khanty-Mansi Autonomous Okrug - Yugra",
    "Nenets Autonomous Okrug",
    "Yamalo-Nenets Autonomous Okrug",
}

EVENT_MAP = {
    "detected": "NEW_CASES",
    "recovered": "NEW_RECOVERED",
    "deceased": "NEW_DEATHS",
}

# ============================================================
# 3. 读取原始数据
# ============================================================
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"未找到文件：{INPUT_FILE}\n"
        "请把代码和 Russia_COVID19_daily.txt 放在同一文件夹。"
    )

print("正在读取原始数据……")
raw = pd.read_csv(
    INPUT_FILE,
    sep="\t",
    encoding="utf-8-sig",
    quotechar='"',
    low_memory=False,
)

required_columns = {"TIMESTAMP", "EVENT", "LOCUS", "NUMBER"}
missing_columns = required_columns - set(raw.columns)
if missing_columns:
    raise ValueError(
        f"原始文件缺少必要字段：{sorted(missing_columns)}\n"
        f"当前字段：{list(raw.columns)}"
    )

raw_rows = len(raw)

# 清理文本空格
for col in raw.select_dtypes(include="object").columns:
    raw[col] = raw[col].astype("string").str.strip()

# 解析时间和数值
raw["REPORT_TIME"] = pd.to_datetime(raw["TIMESTAMP"], errors="coerce")
raw["NUMBER"] = pd.to_numeric(raw["NUMBER"], errors="coerce")
raw["EVENT"] = raw["EVENT"].str.lower()
raw["LOCUS"] = raw["LOCUS"].str.strip()

# 无法使用的记录单独保存
invalid_mask = (
    raw["REPORT_TIME"].isna()
    | raw["LOCUS"].isna()
    | raw["NUMBER"].isna()
    | (raw["NUMBER"] < 0)
    | ~raw["EVENT"].isin(EVENT_MAP)
)
invalid_rows = raw.loc[invalid_mask].copy()
valid = raw.loc[~invalid_mask].copy()

# 只删除完全一致的重复记录。
# 不直接删除“同日-同地区-同事件”的多条记录，因为早期可能是分批通报。
exact_duplicate_mask = valid.duplicated(keep="first")
exact_duplicates = valid.loc[exact_duplicate_mask].copy()
valid = valid.loc[~exact_duplicate_mask].copy()

valid["DATE"] = valid["REPORT_TIME"].dt.normalize()
valid["REGION_SOURCE"] = valid["LOCUS"]
valid["REGION"] = valid["REGION_SOURCE"].map(REGION_STANDARD_MAP)

unmapped_regions = sorted(
    valid.loc[valid["REGION"].isna(), "REGION_SOURCE"].dropna().unique()
)
if unmapped_regions:
    raise ValueError(
        "发现尚未加入映射表的地区：\n" + "\n".join(unmapped_regions)
    )

valid["EVENT_STD"] = valid["EVENT"].map(EVENT_MAP)

# ============================================================
# 4. 聚合为“日期-地区-事件”日新增数据
# ============================================================
long_daily = (
    valid.groupby(
        ["DATE", "REGION_SOURCE", "REGION", "EVENT_STD"],
        as_index=False,
        observed=True,
    )
    .agg(
        VALUE=("NUMBER", "sum"),
        SOURCE_RECORDS=("NUMBER", "size"),
        FIRST_REPORT_TIME=("REPORT_TIME", "min"),
        LAST_REPORT_TIME=("REPORT_TIME", "max"),
    )
    .sort_values(["REGION", "DATE", "EVENT_STD"])
)

# 宽表：每个地区每天一行
value_wide = long_daily.pivot(
    index=["DATE", "REGION_SOURCE", "REGION"],
    columns="EVENT_STD",
    values="VALUE",
).reset_index()
value_wide.columns.name = None

record_wide = long_daily.pivot(
    index=["DATE", "REGION_SOURCE", "REGION"],
    columns="EVENT_STD",
    values="SOURCE_RECORDS",
).reset_index()
record_wide.columns.name = None
record_wide = record_wide.rename(
    columns={
        "NEW_CASES": "CASE_SOURCE_RECORDS",
        "NEW_RECOVERED": "RECOVERED_SOURCE_RECORDS",
        "NEW_DEATHS": "DEATH_SOURCE_RECORDS",
    }
)

panel_observed = value_wide.merge(
    record_wide,
    on=["DATE", "REGION_SOURCE", "REGION"],
    how="left",
)

for col in ["NEW_CASES", "NEW_RECOVERED", "NEW_DEATHS"]:
    if col not in panel_observed.columns:
        panel_observed[col] = np.nan

# ============================================================
# 5. 建立完整“日期 × 地区”面板
# 缺失报告保留为 NaN，不自动填 0
# ============================================================
all_dates = pd.date_range(
    panel_observed["DATE"].min(),
    panel_observed["DATE"].max(),
    freq="D",
)
region_table = (
    panel_observed[["REGION_SOURCE", "REGION"]]
    .drop_duplicates()
    .sort_values("REGION")
    .reset_index(drop=True)
)

full_grid = pd.MultiIndex.from_product(
    [all_dates, region_table["REGION_SOURCE"]],
    names=["DATE", "REGION_SOURCE"],
).to_frame(index=False)
full_grid = full_grid.merge(region_table, on="REGION_SOURCE", how="left")

panel = full_grid.merge(
    panel_observed,
    on=["DATE", "REGION_SOURCE", "REGION"],
    how="left",
)

panel["HAS_CASE_REPORT"] = panel["NEW_CASES"].notna().astype("int8")
panel["HAS_RECOVERED_REPORT"] = panel["NEW_RECOVERED"].notna().astype("int8")
panel["HAS_DEATH_REPORT"] = panel["NEW_DEATHS"].notna().astype("int8")

# 地区属性标记：保留数据，但方便后续决定是否剔除
panel["IS_FEDERAL_CITY"] = panel["REGION"].isin(FEDERAL_CITIES).astype("int8")
panel["IS_DISPUTED_RECORD"] = panel["REGION"].isin(DISPUTED_RECORDS).astype("int8")
panel["IS_AUTONOMOUS_OKRUG"] = panel["REGION"].isin(AUTONOMOUS_OKRUGS).astype("int8")

# 地区病例报告的实际起止日期
case_period = (
    panel.loc[panel["HAS_CASE_REPORT"].eq(1)]
    .groupby("REGION", observed=True)["DATE"]
    .agg(FIRST_CASE_REPORT_DATE="min", LAST_CASE_REPORT_DATE="max")
    .reset_index()
)
panel = panel.merge(case_period, on="REGION", how="left")
panel["IN_CASE_REPORTING_PERIOD"] = (
    panel["DATE"].between(
        panel["FIRST_CASE_REPORT_DATE"],
        panel["LAST_CASE_REPORT_DATE"],
        inclusive="both",
    )
).astype("int8")

# 7日移动平均：必须有完整7个有效病例日才给结果
panel = panel.sort_values(["REGION", "DATE"]).reset_index(drop=True)
panel["NEW_CASES_MA7"] = (
    panel.groupby("REGION", observed=True)["NEW_CASES"]
    .transform(lambda s: s.rolling(7, min_periods=7).mean())
)

# 累计值仅作检查；缺失报告日仍保留 NaN
panel["CUM_CASES"] = (
    panel.groupby("REGION", observed=True)["NEW_CASES"].cumsum()
)
panel["CUM_DEATHS"] = (
    panel.groupby("REGION", observed=True)["NEW_DEATHS"].cumsum()
)

# 调整字段顺序
panel_columns = [
    "DATE",
    "REGION_SOURCE",
    "REGION",
    "NEW_CASES",
    "NEW_CASES_MA7",
    "NEW_RECOVERED",
    "NEW_DEATHS",
    "CUM_CASES",
    "CUM_DEATHS",
    "HAS_CASE_REPORT",
    "HAS_RECOVERED_REPORT",
    "HAS_DEATH_REPORT",
    "IN_CASE_REPORTING_PERIOD",
    "FIRST_CASE_REPORT_DATE",
    "LAST_CASE_REPORT_DATE",
    "CASE_SOURCE_RECORDS",
    "RECOVERED_SOURCE_RECORDS",
    "DEATH_SOURCE_RECORDS",
    "IS_FEDERAL_CITY",
    "IS_DISPUTED_RECORD",
    "IS_AUTONOMOUS_OKRUG",
]
panel = panel[[c for c in panel_columns if c in panel.columns]]

# ============================================================
# 6. 地区数据质量汇总
# ============================================================
def summarize_region(g: pd.DataFrame) -> pd.Series:
    reporting = g[g["IN_CASE_REPORTING_PERIOD"].eq(1)]
    n_period_days = len(reporting)
    n_case_days = int(reporting["HAS_CASE_REPORT"].sum())

    return pd.Series(
        {
            "FIRST_DATE": g["DATE"].min(),
            "LAST_DATE": g["DATE"].max(),
            "FIRST_CASE_REPORT_DATE": g["FIRST_CASE_REPORT_DATE"].iloc[0],
            "LAST_CASE_REPORT_DATE": g["LAST_CASE_REPORT_DATE"].iloc[0],
            "CASE_REPORTING_PERIOD_DAYS": n_period_days,
            "CASE_REPORTED_DAYS": n_case_days,
            "CASE_MISSING_DAYS": n_period_days - n_case_days,
            "CASE_COVERAGE_RATE": (
                n_case_days / n_period_days if n_period_days > 0 else np.nan
            ),
            "TOTAL_REPORTED_CASES": g["NEW_CASES"].sum(min_count=1),
            "TOTAL_REPORTED_DEATHS": g["NEW_DEATHS"].sum(min_count=1),
            "IS_FEDERAL_CITY": int(g["IS_FEDERAL_CITY"].max()),
            "IS_DISPUTED_RECORD": int(g["IS_DISPUTED_RECORD"].max()),
            "IS_AUTONOMOUS_OKRUG": int(g["IS_AUTONOMOUS_OKRUG"].max()),
        }
    )

quality = (
    panel.groupby(["REGION_SOURCE", "REGION"], observed=True)
    .apply(summarize_region, include_groups=False)
    .reset_index()
    .sort_values("REGION")
)

# 2021年6—12月病例报告覆盖率
window_mask = panel["DATE"].between(ANALYSIS_START, ANALYSIS_END)
window_quality = (
    panel.loc[window_mask]
    .groupby("REGION", observed=True)
    .agg(
        WINDOW_DAYS=("DATE", "size"),
        WINDOW_CASE_REPORTED_DAYS=("HAS_CASE_REPORT", "sum"),
    )
    .reset_index()
)
window_quality["WINDOW_CASE_COVERAGE_RATE"] = (
    window_quality["WINDOW_CASE_REPORTED_DAYS"]
    / window_quality["WINDOW_DAYS"]
)
quality = quality.merge(window_quality, on="REGION", how="left")

# 地区映射表
region_mapping = region_table.copy()
region_mapping["IS_FEDERAL_CITY"] = region_mapping["REGION"].isin(FEDERAL_CITIES).astype("int8")
region_mapping["IS_DISPUTED_RECORD"] = region_mapping["REGION"].isin(DISPUTED_RECORDS).astype("int8")
region_mapping["IS_AUTONOMOUS_OKRUG"] = region_mapping["REGION"].isin(AUTONOMOUS_OKRUGS).astype("int8")

# ============================================================
# 7. 保存结果
# ============================================================
long_daily.to_csv(
    OUTPUT_DIR / "01_Russia_COVID19_daily_clean_long.csv",
    index=False,
    encoding="utf-8-sig",
)

panel.to_csv(
    OUTPUT_DIR / "02_Russia_COVID19_daily_clean_panel.csv",
    index=False,
    encoding="utf-8-sig",
)

panel.loc[window_mask].to_csv(
    OUTPUT_DIR / "03_Russia_COVID19_2021-06_to_2021-12.csv",
    index=False,
    encoding="utf-8-sig",
)

quality.to_csv(
    OUTPUT_DIR / "04_Russia_region_data_quality.csv",
    index=False,
    encoding="utf-8-sig",
)

region_mapping.to_csv(
    OUTPUT_DIR / "05_Russia_region_name_mapping.csv",
    index=False,
    encoding="utf-8-sig",
)

if not invalid_rows.empty:
    invalid_rows.to_csv(
        OUTPUT_DIR / "90_invalid_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )

if not exact_duplicates.empty:
    exact_duplicates.to_csv(
        OUTPUT_DIR / "91_exact_duplicate_rows_removed.csv",
        index=False,
        encoding="utf-8-sig",
    )

# ============================================================
# 8. 输出检查信息
# ============================================================
print("\n清洗完成")
print(f"原始行数：{raw_rows:,}")
print(f"无效行数：{len(invalid_rows):,}")
print(f"删除的完全重复行：{len(exact_duplicates):,}")
print(f"地区数量：{panel['REGION'].nunique()}")
print(f"日期范围：{panel['DATE'].min().date()} 至 {panel['DATE'].max().date()}")
print(f"完整面板行数：{len(panel):,}")
print(f"结果目录：{OUTPUT_DIR}")

low_coverage = quality.loc[
    quality["WINDOW_CASE_COVERAGE_RATE"] < 0.95,
    ["REGION", "WINDOW_CASE_COVERAGE_RATE"],
]
if not low_coverage.empty:
    print("\n2021-06 至 2021-12 病例日覆盖率低于95%的地区：")
    print(low_coverage.to_string(index=False))
