# COVID-19 数据与代码

## English quick start

This section reproduces the COVID-19 analyses for the United States, Germany, and Russia. Each country has a `data/` directory and a `code/` directory. The `code/plotting/` subdirectories contain the plotting entry points.

Use Python with NumPy, pandas, Matplotlib, and SciPy. Map scripts also use GeoPandas and its geospatial dependencies. The Excel preprocessing scripts use openpyxl.

### Prepare the data

Extract the files required by your chosen workflow using the paths in [COMPRESSION_MANIFEST.json](../COMPRESSION_MANIFEST.json). Extract each listed file into the same directory as its ZIP. Keep source archives such as `tl_2019_us_county.zip`, the German GISD and NUTS archives, the Russian `data_section*.zip` files, and `geoBoundaries-RUS-ADM1-all.zip` in ZIP format for the scripts that read them.

- **United States.** Use `usa/data/plot_inputs/COUNTY_INFO.csv` for county attributes. Extract `COVID_WEEKLY.csv.zip` in `usa/data/plot_inputs/` for the weekly curves and `COUNTY_BOUNDARY_2019_preprocessed.gpkg.zip` in `usa/data/boundaries/` for the maps. Extract `us-counties.csv.zip` in `usa/data/raw/daily/` for the response surfaces and supplementary scatter plots. To rebuild the weekly inputs, run the four `preprocess_usa_*.py` scripts in [preprocessing](usa/code/preprocessing), then run [merge_usa_county_data.py](usa/code/preprocessing/merge_usa_county_data.py).
- **Germany.** The plotting scripts use the county information and daily case data in `germany/data/preprocessed/`. Extract `02_GERMANY_COVID_DAILY_KREIS.csv.zip` there before running the curves or scatter plots. The map also uses the NUTS2 boundary archive in `germany/data/boundaries/`. To rebuild the tables from the raw inputs, run [preprocess_germany_data.py](germany/code/preprocessing/preprocess_germany_data.py).
- **Russia.** The curves and scatter plots use the federal-subject case and RSVI tables in `russia/data/preprocessed/`. The map uses the municipality RSVI table and the archive in `russia/data/boundaries/`. To rebuild the tables, run [preprocess_russia_cases.py](russia/code/preprocessing/preprocess_russia_cases.py) and [preprocess_russia_population.py](russia/code/preprocessing/preprocess_russia_population.py), then [preprocess_russia_rsvi_exact.py](russia/code/preprocessing/preprocess_russia_rsvi_exact.py). The raw archives for sections 31 and 32 are subsets that preserve the three original 2018 files used by the exact-indicator workflow. See the [subset manifest](russia/data/raw/SUBSET_MANIFEST.json).

### Select the plotting scripts

| Paper panels | Script | Output selection |
|---|---|---|
| Figure 1(a–b), S1(a) | [plot_usa_maps.py](usa/code/plotting/plot_usa_maps.py) | U.S. state and Kentucky county maps |
| Figure 1(c–d), S1(b) | [plot_usa_weekly_curves.py](usa/code/plotting/plot_usa_weekly_curves.py) | Kentucky and national weekly case-rate curves |
| Figure 1(e–h) | [plot_usa_response_surfaces.py](usa/code/plotting/plot_usa_response_surfaces.py) | Outputs a, c, b, d in panel order |
| S1(c–f), S2(a–d) | [plot_usa_scatter.py](usa/code/plotting/plot_usa_scatter.py) | From the SVI standard-deviation series, use 01, 03, 02, 04 for S1 and 05, 06, 07, 08 for S2 |
| S3(a), S3(b), S3(c–f) | [Germany map](germany/code/plotting/plot_germany_map.py), [weekly curves](germany/code/plotting/plot_germany_weekly_curves.py), [scatter plots](germany/code/plotting/plot_germany_scatter.py) | For the scatter panels, use A, C, B, D in panel order |
| S4(a), S4(b), S4(c–f) | [Russia map](russia/code/plotting/plot_russia_map.py), [daily curves](russia/code/plotting/plot_russia_curves.py), [scatter plots](russia/code/plotting/plot_russia_scatter.py) | For the scatter panels, use A, C, B, D in panel order |

Keep each country's directory structure intact. The U.S. scatter script loads [usa_scatter_base.py](usa/code/analysis/usa_scatter_base.py) and its analysis modules. The Russian scatter script loads [analyze_russia_wave.py](russia/code/analysis/analyze_russia_wave.py).

本部分包含美国、德国、俄罗斯的病例、社会指标和空间数据，以及从原始资料清洗到文稿绘图的代码。目录和COVID-19脚本使用英文命名，数据文件及统计计算参数保留来源文件中的设置。

## 目录与运行环境

每个国家采用 `data/raw`（原始资料）、`data/preprocessed`（清洗表）、`data/boundaries`（地图边界）、`code/preprocessing`（预处理）、`code/analysis`（共用分析）和 `code/plotting`（绘图）的结构。美国另有 `data/plot_inputs` 保存合并基础表及原有参考输入。

Python需要numpy、pandas、matplotlib、scipy；地图及空间预处理另需geopandas、shapely、pyproj、pyogrio；Excel读取需openpyxl。请按所选脚本安装依赖。具体依赖可见脚本import部分。路径按当前目录自动定位，可在PyCharm打开整个code目录后运行对应脚本。

本次整理不附带生成的图片或新计算结果。脚本运行时仍会按照自己的设置生成CSV、PNG、PDF等，默认输出位置见各脚本的OUTPUT_DIR、OUT_DIR等配置。


## 先解压再运行

下表是本次新增的无损压缩包。运行所需步骤前，先将包内唯一数据文件解压到ZIP所在目录，恢复表中的数据路径；不要保留额外的同名子目录。CSV、TXT、GPKG数据内容及代码读取规则不变，压缩包可以留作分发副本。

如果直接使用已提供的预处理表绘图，只需解压对应输入；如果要从原始资料完整重跑，请先解压表中全部文件。单独运行地图时也需要解压对应的预处理GPKG。

| 压缩包（相对covid19目录） | 解压后的路径 | 压缩前 MiB | 压缩后 MiB |
|---|---|---:|---:|
| `germany/data/preprocessed/02_GERMANY_COVID_DAILY_KREIS.csv.zip` | `germany/data/preprocessed/02_GERMANY_COVID_DAILY_KREIS.csv` | 79.38 | 4.81 |
| `germany/data/raw/Aktuell_Deutschland_SarsCov2_Infektionen.csv.zip` | `germany/data/raw/Aktuell_Deutschland_SarsCov2_Infektionen.csv` | 394.12 | 31.77 |
| `russia/data/raw/Russia_COVID19_daily.txt.zip` | `russia/data/raw/Russia_COVID19_daily.txt` | 40.56 | 1.28 |
| `usa/data/boundaries/COUNTY_BOUNDARY_2019_preprocessed.gpkg.zip` | `usa/data/boundaries/COUNTY_BOUNDARY_2019_preprocessed.gpkg` | 122.48 | 72.69 |
| `usa/data/plot_inputs/COVID_WEEKLY.csv.zip` | `usa/data/plot_inputs/COVID_WEEKLY.csv` | 25.99 | 6.62 |
| `usa/data/preprocessed/COVID19_US_COUNTY_WEEKLY_preprocessed.csv.zip` | `usa/data/preprocessed/COVID19_US_COUNTY_WEEKLY_preprocessed.csv` | 31.51 | 5.28 |
| `usa/data/raw/daily/us-counties-2020.csv.zip` | `usa/data/raw/daily/us-counties-2020.csv` | 34.21 | 8.71 |
| `usa/data/raw/daily/us-counties-2021.csv.zip` | `usa/data/raw/daily/us-counties-2021.csv` | 47.98 | 13.28 |
| `usa/data/raw/daily/us-counties-2022.csv.zip` | `usa/data/raw/daily/us-counties-2022.csv` | 48.83 | 13.78 |
| `usa/data/raw/daily/us-counties.csv.zip` | `usa/data/raw/daily/us-counties.csv` | 99.94 | 26.98 |
| `usa/data/raw/weekly/Weekly_United_States_COVID-19_Cases_and_Deaths_by_County_-_ARCHIVED.csv.zip` | `usa/data/raw/weekly/Weekly_United_States_COVID-19_Cases_and_Deaths_by_County_-_ARCHIVED.csv` | 27.35 | 4.79 |

例如将 `usa/data/raw/daily/us-counties.csv.zip` 内的 `us-counties.csv` 解压为 `usa/data/raw/daily/us-counties.csv`，而不是 `usa/data/raw/daily/us-counties.csv/us-counties.csv`。

本来就是ZIP的原始资料继续由程序直接读取，不需要提前解压，包括美国原始县界ZIP、德国GISD和原始/绘图NUTS边界ZIP、俄罗斯社会经济7类ZIP和地图边界ZIP。以本表为新增解压清单。压缩文件的哈希及原数据哈希见根目录 `COMPRESSION_MANIFEST.json`。

## 美国

### 数据如何使用

- `usa/data/raw/daily/us-counties.csv`及2020—2023年度文件是纽约时报县级累计病例、死亡记录。程序根据日期和FIPS处理为日新增病例，再计算人口标准化病例率。总表存在时，原程序优先使用总表；本包保留这一规则。
- `usa/data/raw/weekly` 是归档的县级周病例和死亡数据，供周曲线预处理使用。
- `usa/data/raw/population` 和 `usa/data/raw/svi` 分别是人口与2018 SVI原始表。
- `usa/data/boundaries/tl_2019_us_county.zip` 是原始县界；同目录GPKG是已经清洗的县界，不重复保留解压后的SHP。
- `usa/data/preprocessed` 的3张CSV是人口、SVI和周病例预处理结果。
- `usa/data/plot_inputs/COUNTY_INFO.csv` 是县属性合并表，包含FIPS、人口、面积、SVI、分组及行政归属；`COVID_WEEKLY.csv`是县级周疫情合并表。
- `weekly_reference`、`map_reference`、`daily_reference` 是来源目录已有的参考输入，可核对旧图。它们不替代原始病例处理；`daily_reference/main_2d`和`si_scatter`保留原有两个版本，避免混用。

### 运行顺序

已有预处理和合并表时可以直接运行绘图脚本。需要从头处理周数据时，先运行 `preprocess_usa_boundaries.py`、`preprocess_usa_population.py`、`preprocess_usa_svi.py`、`preprocess_usa_weekly_cases.py`，再运行 `merge_usa_county_data.py`。

正文图1二维响应面用 `plot_usa_response_surfaces.py`，它直接处理日原始数据，不调用其他项目脚本。S1、S2散点图用 `plot_usa_scatter.py`，调用链为 `plot_usa_scatter.py → usa_scatter_base.py → svi_unified_state_cohort.py及calculate_usa_*.py`，这些文件都必须保留。

| 文稿子图 | 入口及输出选择 |
|---|---|
| 正文图1(a、b)、S1(a) | plot_usa_maps.py中的美国州级及Kentucky地图 |
| 正文图1(c、d)、S1(b) | plot_usa_weekly_curves.py中的Kentucky及全国曲线 |
| 正文图1(e、f、g、h) | plot_usa_response_surfaces.py输出的a、c、b、d，按此顺序组图 |
| S1(c、d、e、f) | plot_usa_scatter.py中SVI标准差8图的01、03、02、04 |
| S2(a、b、c、d) | 同上，SVI标准差8图的05、06、07、08 |

上述对应按已核对图件内容记录，最终排版中的字母可另外修改。主要研究日期、峰搜索窗口、SVI字段、最少县数、覆盖率、0—27天窗口和图轴均在脚本配置区可修改。改这些参数会改变样本或指标，应在复现记录中保留。

### 美国代码清单

| 脚本 | 功能 | 输入 | 主要输出/用途 |
|---|---|---|---|
| [calculate_usa_county_heterogeneity.py](usa/code/analysis/calculate_usa_county_heterogeneity.py) | 识别县级疫情过程，统计峰值病例率CV及日期离散程度 | 同上 | 县级疫情指标、州级异质性表和相关图 |
| [calculate_usa_onset_delay.py](usa/code/analysis/calculate_usa_onset_delay.py) | 计算州级播种代理日、暴发日及两者间隔 | 同上 | 州级播种校正暴发指标和相关图 |
| [calculate_usa_seed_peak.py](usa/code/analysis/calculate_usa_seed_peak.py) | 计算州级播种至峰值增长、播种附近波动及峰后相对病例水平 | 同上 | 州级SVI与日波次指标和相关图 |
| [calculate_usa_stage_rates.py](usa/code/analysis/calculate_usa_stage_rates.py) | 计算县级播种后、峰值后0—27天病例率并汇总到州 | COUNTY_INFO.csv及data/raw/daily中的病例数据 | 县级阶段指标、州级BC指标和相关图 |
| [svi_unified_state_cohort.py](usa/code/analysis/svi_unified_state_cohort.py) | 共用的数据结构、波期识别和州县筛选函数；由分析脚本导入 | 县级静态信息、日病例率及筛选参数 | 返回筛选结果和统计表；不是独立绘图入口 |
| [usa_scatter_base.py](usa/code/analysis/usa_scatter_base.py) | 加载共享模块和4个处理模块，统一数据定位、统计和基础散点绘制 | 同上及code/analysis中的5个依赖脚本 | 基础散点图、统计和中间表；由plot_usa_scatter.py调用 |
| [plot_usa_maps.py](usa/code/plotting/plot_usa_maps.py) | 绘制州内县级SVI标准差地图、Kentucky及Virginia县级SVI地图 | data/plot_inputs/COUNTY_INFO.csv及data/boundaries中的预处理GPKG | 地图、单独色条及空间指标表；正文图1(a、b)、S1(a) |
| [plot_usa_response_surfaces.py](usa/code/plotting/plot_usa_response_surfaces.py) | 独立处理原始日病例并拟合二维SVI均值—标准差响应面 | data/raw/daily/us-counties*.csv、data/plot_inputs/COUNTY_INFO.csv | 正文图1(e–h)所用4张二维图、等值线、色条和数据；不调用其他项目脚本 |
| [plot_usa_scatter.py](usa/code/plotting/plot_usa_scatter.py) | 在基础版上生成28张不同指标与SVI均值/标准差的散点图 | usa_scatter_base.py及其依赖、原始日病例和县信息表 | 散点单图、组合图、相关系数及中间表；S1(c–f)、S2(a–d) |
| [plot_usa_weekly_curves.py](usa/code/plotting/plot_usa_weekly_curves.py) | 按县级SVI五分组生成全国及Kentucky周病例率曲线 | data/plot_inputs/COUNTY_INFO.csv、COVID_WEEKLY.csv | 分组曲线、节点日期及曲线数据；正文图1(c、d)、S1(b) |
| [merge_usa_county_data.py](usa/code/preprocessing/merge_usa_county_data.py) | 合并县界、人口、SVI和周病例，形成绘图基础表 | 上述4项预处理结果 | data/plot_inputs/COUNTY_INFO.csv、COVID_WEEKLY.csv |
| [preprocess_usa_boundaries.py](usa/code/preprocessing/preprocess_usa_boundaries.py) | 清洗2019美国县界，计算县面积及代表点等空间信息 | data/boundaries/tl_2019_us_county.zip | data/boundaries/COUNTY_BOUNDARY_2019_preprocessed.gpkg |
| [preprocess_usa_population.py](usa/code/preprocessing/preprocess_usa_population.py) | 清洗县级人口估计，保留2010—2019人口信息 | data/raw/population/co-est2019-alldata.csv | data/preprocessed/COUNTY_POPULATION_2010_2019_preprocessed.csv |
| [preprocess_usa_svi.py](usa/code/preprocessing/preprocess_usa_svi.py) | 清洗2018县级SVI及其分组变量 | data/raw/svi/SVI_2018_US_county.csv | data/preprocessed/SVI2018_US_COUNTY_preprocessed.csv |
| [preprocess_usa_weekly_cases.py](usa/code/preprocessing/preprocess_usa_weekly_cases.py) | 清洗官方归档县级周病例和死亡数据 | data/raw/weekly/Weekly_United_States_COVID-19_Cases_and_Deaths_by_County_-_ARCHIVED.csv | data/preprocessed/COVID19_US_COUNTY_WEEKLY_preprocessed.csv |

## 德国

`germany/data/raw` 保留RKI病例CSV、2019人口XLSX、GISD ZIP及2016 NUTS2/3边界ZIP，统一预处理后生成 `01_GERMANY_KREIS_INFO_2019.csv`（县人口、GISD、归属）、`02_GERMANY_COVID_DAILY_KREIS.csv`（县日病例及病例率）、NUTS2及州汇总表。地图另用 `data/boundaries` 中的2021 NUTS2边界。

已有清洗表可直接绘图。重建时先运行 `preprocess_germany_data.py`，再运行3个绘图脚本；它们直接读取预处理表，互不依赖。默认波次为2022年初第一奥密克戎子波，分析期及峰搜索日期可在代码顶部改动。

SI3(a)用 `plot_germany_map.py`；SI3(b)用 `plot_germany_weekly_curves.py`；SI3(c、d、e、f)用 `plot_germany_scatter.py`输出的A、C、B、D。四散点横轴是NUTS2内部GISD标准差，依次展示播种至暴发间隔、播种后病例率、县级峰值CV、峰后病例率。单图地区标签去掉DE前缀。

### 德国代码清单

| 脚本 | 功能 | 输入 | 主要输出/用途 |
|---|---|---|---|
| [plot_germany_map.py](germany/code/plotting/plot_germany_map.py) | 由县级GISD重新计算NUTS2内部样本标准差并绘图 | data/preprocessed/01_GERMANY_KREIS_INFO_2019.csv及data/boundaries中的2021 NUTS2 ZIP | SI3(a)地图、色条和空间指标表 |
| [plot_germany_scatter.py](germany/code/plotting/plot_germany_scatter.py) | 独立识别疫情波，计算阶段指标并绘制GISD标准差相关散点图 | 同上 | SI3(c–f)四张单图、组合图、相关性和指标表 |
| [plot_germany_weekly_curves.py](germany/code/plotting/plot_germany_weekly_curves.py) | 由县级日病例构造GISD三分组周病例率，绘制全国曲线及敏感性图 | data/preprocessed中的01县信息表、02日病例表 | SI3(b)所需曲线、另外两套分组方案及绘图CSV |
| [preprocess_germany_data.py](germany/code/preprocessing/preprocess_germany_data.py) | 匹配Kreis编码、2019人口、GISD及NUTS归属，清洗RKI每日病例 | data/raw中的RKI病例CSV、人口XLSX、GISD ZIP、2016 NUTS2/3 ZIP | data/preprocessed/01_GERMANY_KREIS_INFO_2019.csv、02_GERMANY_COVID_DAILY_KREIS.csv及区域汇总/诊断 |

## 俄罗斯

### 原始数据与精简范围

`russia/data/raw/Russia_COVID19_daily.txt`是原始联邦主体病例资料；`population/Tabl-26-19.xlsx`是实际读取的2019人口工作簿。社会经济资料保留第6、8、12、31、32、33、34类的7个ZIP，第31和32类只保留精确指标版实际读取的3个原始成员：

```text
data_section31_112_v20250918.zip
  data_Y48112014_parts/data_Y48112014_year2018_112_v20250918.csv
data_section32_112_v20250918.zip
  data_Y48423005_parts/data_Y48423005_year2018_112_v20250918.csv
  data_Y48423007_parts/data_Y48423007_year2018_112_v20250918.csv
```

原始CSV字节、内部路径和CRC均保留；`SUBSET_MANIFEST.json`记录逐文件SHA-256。两个ZIP重新压缩后合计约11.2 MiB。其余5类ZIP保留原包，由代码按2018年筛选。这是本研究所用原始数据子集，不是完整社会经济数据库。辅助面积搜索及历史RSVI候选方案可能需要完整原包中的更多内容；本包从头复现应使用exact版。

### 预处理和绘图输入

`russia/data/preprocessed`保存5张表：01日病例；02市政人口、02联邦主体人口；03市政RSVI人口、03联邦主体RSVI人口。曲线和散点读取01日病例及03联邦主体RSVI人口表，地图读取03市政RSVI人口表和 `data/boundaries/geoBoundaries-RUS-ADM1-all.zip`。原“可用数据”的两张表与“预处理数据”内容相同，现合并保存一套。

### 运行顺序与子图

从原始资料开始，运行 `preprocess_russia_cases.py`，以及 `preprocess_russia_population.py → preprocess_russia_rsvi_exact.py`。最后运行3个绘图入口。已有清洗表时无需重复预处理。

- SI4(a)：`plot_russia_map.py`。市政RSVI表缺失时，它可调用exact构建脚本。
- SI4(b)：`plot_russia_curves.py`，按主体内部人口加权RSVI标准差五分组。
- SI4(c、d、e、f)：`plot_russia_scatter.py`输出的A、C、B、D，指标依次为播种至暴发间隔、播种后0—27天平均病例率、峰值病例率、峰后0—27天相对病例水平。
- 散点入口会导入 `code/analysis/analyze_russia_wave.py`，必须保留该文件。它使用原版本的7日平滑、波搜索和筛选设置。窗口B/C及是否使用共同样本可在人为调整时修改；默认四图共同样本78个。

### 俄罗斯代码清单

| 脚本 | 功能 | 输入 | 主要输出/用途 |
|---|---|---|---|
| [analyze_russia_wave.py](russia/code/analysis/analyze_russia_wave.py) | 识别各主体2022年初疫情波，计算播种、暴发、峰值及分组指标 | data/preprocessed/01病例表、03联邦主体RSVI人口表 | 疫情波指标、筛选名单、分组曲线及相关性；被散点脚本导入 |
| [plot_russia_curves.py](russia/code/plotting/plot_russia_curves.py) | 按RSVI人口加权标准差将主体分成5组，绘制人口加权日病例率 | data/preprocessed/01病例表、03联邦主体RSVI人口表 | SI4(b)曲线、节点日期和分组数据 |
| [plot_russia_map.py](russia/code/plotting/plot_russia_map.py) | 由市政RSVI和人口重新计算主体内部人口加权标准差并绘图 | data/preprocessed/03市政RSVI人口表及data/boundaries/geoBoundaries-RUS-ADM1-all.zip | SI4(a)地图、独立色条和地区标准差；市政表缺失时可调用exact预处理脚本 |
| [plot_russia_scatter.py](russia/code/plotting/plot_russia_scatter.py) | 调用疫情波分析函数，按0—27天窗口重算指标并绘制4张散点 | 上述2张表及code/analysis/analyze_russia_wave.py | SI4(c–f)单图、组合图、固定标签名单和相关性表 |
| [catalog_russia_indicators.py](russia/code/preprocessing/catalog_russia_indicators.py) | 列出第31、32类ZIP的指标成员，辅助选择2018指标 | data/raw中的第31、32类ZIP | 指标目录和选择信息；精简包只列出保留的3个成员 |
| [inspect_russia_cases.py](russia/code/preprocessing/diagnostics/inspect_russia_cases.py) | 旧版病例清洗及候选波期检查 | data/raw/Russia_COVID19_daily.txt | 旧版清洗表和检查结果；SI4默认使用preprocess_russia_cases.py |
| [search_russia_area.py](russia/code/preprocessing/diagnostics/search_russia_area.py) | 较全面扫描原始资料中的面积参数 | data/raw | 面积字段命中及扫描报告；可选辅助工具 |
| [search_russia_area_fast.py](russia/code/preprocessing/diagnostics/search_russia_area_fast.py) | 快速扫描原始资料中的市政面积字段 | data/raw | 面积搜索诊断；可选辅助工具，不参与SI4主流程 |
| [preprocess_russia_cases.py](russia/code/preprocessing/preprocess_russia_cases.py) | 清洗俄罗斯联邦主体日病例，统一地区名称 | data/raw/Russia_COVID19_daily.txt | data/preprocessed/01_Russia_COVID19_daily.csv |
| [preprocess_russia_population.py](russia/code/preprocessing/preprocess_russia_population.py) | 读取2019人口表并统一市政与联邦主体归属 | data/raw/population/Tabl-26-19.xlsx | data/preprocessed/02_Russia_municipality_population2019.csv、02_Russia_federal_subject_population2019.csv |
| [preprocess_russia_rsvi_coverage.py](russia/code/preprocessing/preprocess_russia_rsvi_coverage.py) | RSVI匹配与人口覆盖率处理的历史版本 | 社会经济ZIP及人口表 | 市政及联邦主体RSVI表、匹配/覆盖率诊断；备用版本 |
| [preprocess_russia_rsvi_diagnostic.py](russia/code/preprocessing/preprocess_russia_rsvi_diagnostic.py) | 诊断社会经济字段并构建RSVI的历史版本 | 社会经济ZIP及人口表 | 字段诊断和RSVI结果；备用版本 |
| [preprocess_russia_rsvi_exact.py](russia/code/preprocessing/preprocess_russia_rsvi_exact.py) | 读取2018精确社会经济指标，构建RSVI并合并2019人口；本包推荐入口 | 7个data_section ZIP及上述2张人口表 | data/preprocessed/03_Russia_municipality_RSVI2018_population2019.csv、03_Russia_federal_subject_RSVI2018_population2019.csv及缓存/诊断 |
| [preprocess_russia_rsvi_screening.py](russia/code/preprocessing/preprocess_russia_rsvi_screening.py) | RSVI候选指标快速筛选的历史版本 | 社会经济ZIP及人口表 | 候选指标、RSVI表和诊断；可作方法参考，当前精简数据以exact版为准 |

## 文件改名与验证范围

根目录 `FILE_MANIFEST.json`保存来源路径、新路径和内容哈希，`covid_script_renames`给出COVID-19脚本的新旧文件名对照。路径与调用名称已适配新的英文目录；模型、指标公式及默认研究参数保留。没有重跑完整病例处理，也没有生成文稿图片；整理验证包括数据副本哈希、ZIP原始成员一致性、Python语法、输入路径和脚本依赖检查。
