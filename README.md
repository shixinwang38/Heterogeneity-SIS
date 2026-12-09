# Reproduction code and data for SIS models and COVID-19 analyses

This repository contains the code and data used to study spatial heterogeneity in COVID-19 outcomes and in single-disease and two-disease susceptible–infected–susceptible (SIS) models.

| Directory | Contents | Where to start |
|---|---|---|
| `covid19/` | Case data, population data, social indices, boundaries, and analysis scripts for the United States, Germany, and Russia | [COVID-19 quick start](covid19/README.md#english-quick-start) |
| `single_disease/` | Transmission-potential samples, lattice simulations, finite-size analysis, and plotting scripts | [Single-disease quick start](single_disease/README.md#english-quick-start) |
| `two_disease/` | Cooperative SIS simulations and plots for square lattices and Erdős–Rényi networks | [Two-disease quick start](two_disease/README.md#english-quick-start) |

For the COVID-19 analyses, extract the required archives listed in [COMPRESSION_MANIFEST.json](COMPRESSION_MANIFEST.json) into their own directories. For example, extract `us-counties.csv` next to `us-counties.csv.zip` and preserve the filename. The original source ZIP archives used by the scripts should stay in ZIP format.

For the SIS analyses, use a C++17 compiler and run the relevant program from its simulation directory. Generate the required simulation outputs before running the corresponding Python plotting scripts. Each section gives the input locations and run order.

The [file manifest](FILE_MANIFEST.json) records the origin and current path of the files. The section READMEs also provide detailed Chinese descriptions of the inputs, outputs, and figures.

# SIS研究代码与数据

本目录由桌面SIS-code整理复制得到，来源文件保留不动。三个部分分别为：

- [covid19](covid19/README.md)：美国、德国、俄罗斯的COVID-19数据处理和绘图。
- [single_disease](single_disease/README.md)：单疾病Ri生成、SIS模拟、节点贡献及有限尺度分析。
- [two_disease](two_disease/README.md)：lattice与ER上的双疾病协同SIS、局部核心及团簇分析。

目录均使用英文，COVID-19脚本也采用简短英文功能名；C++和单/双疾病绘图源文件名保留。所有数据来源、新位置、原始内容哈希及改名记录见FILE_MANIFEST.json。重复数据按用途保留一套。俄罗斯第31、32类原始ZIP仅保留本研究精确指标版读取的3个2018 CSV成员，详见其SUBSET_MANIFEST.json和covid19/README.md。

不附带新计算结果或输出目录。已有预处理表可直接用于COVID-19绘图，单/双疾病需要先运行模拟生成数据。只调整目录定位、脚本调用名称及中间文件输出位置，研究参数和计算公式保留。

各部分README列出了每个脚本的功能、输入输出、数据处理顺序和可修改参数。Python脚本的中文注释与数据文件名保留；UTF-8保存。未在本次整理中编译或执行长时间模拟。

## 先解压，再运行

超过25 MiB、原先未打包的CSV、TXT和GPKG现已分别无损压缩为 `原文件名.zip`，例如 `us-counties.csv.zip`。请先把每个新压缩包里的同名数据文件解压到**该ZIP所在目录**，保持原文件名及位置，然后运行对应预处理或绘图脚本。

Windows中“全部解压缩”可能默认新建同名子文件夹。请将解压目标改为ZIP当前所在目录，或将解压出的文件移回该目录；不要让数据多嵌套一层文件夹。例如：

```text
解压前：covid19/usa/data/raw/daily/us-counties.csv.zip
解压后：covid19/usa/data/raw/daily/us-counties.csv
```

需要解压的完整清单见 [COVID-19说明](covid19/README.md#先解压再运行) 和 `COMPRESSION_MANIFEST.json`，其中记录解压后的文件SHA-256。数据内容和脚本的读取方式均未改变。

**原始资料本来就是ZIP的文件继续保留ZIP，程序直接读取它们**，例如 `tl_2019_us_county.zip`、德国GISD及NUTS边界ZIP、俄罗斯 `data_section*.zip` 和 `geoBoundaries-RUS-ADM1-all.zip`。它们不在本次新增解压清单内，无需人工提前解压。

单疾病、双疾病部分没有本次需要压缩的数据，运行步骤不变。

## 当前文件体积

本次将11个未打包的大数据文件从合计952.35 MiB压缩为189.99 MiB。原ZIP不重复压缩。

以下文件压缩后仍超过25 MiB；本次没有拆分ZIP，需选择合适的上传方式：

| 文件 | 大小（MiB） |
|---|---:|
| `covid19/germany/data/raw/Aktuell_Deutschland_SarsCov2_Infektionen.csv.zip` | 31.77 |
| `covid19/germany/data/raw/GISD_Release_2022_v1.3_Fortschreibung.zip` | 51.65 |
| `covid19/russia/data/boundaries/geoBoundaries-RUS-ADM1-all.zip` | 51.27 |
| `covid19/russia/data/raw/data_section8_112_v20250918_section_file.zip` | 39.89 |
| `covid19/usa/data/boundaries/COUNTY_BOUNDARY_2019_preprocessed.gpkg.zip` | 72.69 |
| `covid19/usa/data/boundaries/tl_2019_us_county.zip` | 75.57 |
| `covid19/usa/data/raw/daily/us-counties.csv.zip` | 26.98 |

桌面SIS-code中的原始副本保留不动。尚未初始化Git仓库或上传GitHub。
