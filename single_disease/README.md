# 单疾病SIS：数据生成、模拟与绘图

## English quick start

This section simulates single-disease SIS dynamics on a periodic square lattice. The C++ programs generate node-level transmission potentials `Ri` and simulation data. The Python scripts use the generated CSVs to make figures.

Use a C++17 compiler. The Python scripts mainly use NumPy, pandas, Matplotlib, and SciPy. Run each C++ executable with its corresponding `simulation/` subdirectory as the working directory so the relative input and output paths resolve correctly.

| Analysis | Simulation workflow | Plotting scripts |
|---|---|---|
| Truncated normal | In [simulation/normal](simulation/normal), generate `Ri` with `mu.cpp` for independent samples or `mu-1.cpp` for a shifted base sample. Run `SIS.cpp` for overall infection density and `SIS-space.cpp` for node-level infection occupancy. | [plotting/normal](plotting/normal) contains density, fluctuation, and node-level analysis plots. |
| Uniform | In [simulation/uniform](simulation/uniform), run `generate_Ri_uniform_sorted_shift_mu.cpp` and then the corresponding `SIS.cpp` or `SIS-space.cpp`. Confirm the input directory in `RI_ROOT_DIRS`. | Use the generated distributions and summaries in [the distribution comparison](plotting/distribution_comparison). |
| Truncated Gamma | In [simulation/gamma](simulation/gamma), generate `Ri` with `bata-mu.cpp`, then use `SIS_single_density_fixed_Ri_dir.cpp`. Confirm the input directory in `RI_ROOT_DIRS`. | Use the generated distributions and summaries in [the distribution comparison](plotting/distribution_comparison). |
| Finite-size analysis | In [simulation/finite_size](simulation/finite_size), run `L-1lattice.cpp` with the threshold settings needed by the plot. | [μc-ρ.py](plotting/finite_size/μc-ρ.py) reads the result directories configured in `RHO_PATHS`. |

For the distribution comparison, configure the sample and summary paths in `plotting/distribution_comparison/`. Run [图Bdata.py](plotting/distribution_comparison/图Bdata.py) before [图B.py](plotting/distribution_comparison/图B.py). The [schematics](schematics) directory contains illustrative plots. `μ图.py` requires two generated `Ri` samples set through `CSV1_PATH` and `CSV2_PATH`.

Match the mean `mu`, spread `sigma`, lattice sizes, and scan ranges to the target analysis. Generate the homogeneous baseline with `sigma=0` when the plot compares it with heterogeneous cases.

## 目录与基本流程

`simulation/normal`、`uniform`、`gamma`、`finite_size`分别放置正态、均匀、截断Gamma和有限尺度模拟程序；`plotting`按正态分析、多分布比较和有限尺度绘图分类；`schematics`放示意图。代码文件名保留，目录统一英文。原有3份分布说明留在各模拟子目录供参考，当前说明覆盖所有脚本。

本包只包含生成数据和绘图的程序，未附模拟结果CSV及图片。必须先生成对应数据再运行绘图；数据目录名须与程序的配置一致。

## 运行与数据衔接

1. 正态分布：在 `simulation/normal` 作为工作目录运行 `mu.cpp`或`mu-1.cpp`。两者对应独立抽样和同一样本平移两种流程，应按要复现的方法选择。对需要的sigma分别生成mu网格，包含sigma=0同质基准；再运行SIS.cpp及SIS-space.cpp。
2. 均匀分布：在 `simulation/uniform` 运行生成器，再运行SIS.cpp及SIS-space.cpp。输入目录通过RI_ROOT_DIRS指定。
3. Gamma分布：在 `simulation/gamma` 运行bata-mu.cpp，再运行SIS_single_density_fixed_Ri_dir.cpp。文件名虽保留bata，分布算法以代码中的Gamma生成与截断规则为准。
4. 正态与有限尺度绘图入口已按位置读取各自simulation目录，不依赖PyCharm启动时的工作目录。有限尺度必须事先生成绘图RHO_PATHS要求的全部阈值扫描结果。
5. 多分布比较在 `plotting/distribution_comparison` 中运行，按FILES、RI_ROOT和OUTPUT_ROOT将不同模拟程序产生的样本/汇总放到相应位置，或修改这些路径指向相应结果。先运行图Bdata.py，再运行图B.py。分布图A.py读取的data文件夹由使用者提供生成的Ri样本，整理包中不预置结果目录。
6. μ图.py需要人为将CSV1_PATH、CSV2_PATH指向所选Ri生成器的两组结果；space.py可直接生成示意图。

C++程序使用filesystem，需支持C++17；使用OpenMP的程序可按编译器配置开启并行。Python绘图依赖numpy、pandas、matplotlib，分布密度拟合等另需scipy。部分图脚本会交互询问采样点、拟合区间和刻度。

## 参数说明

mu是平均传播潜力，sigma控制正态样本宽度；均匀分布宽度由HALF_WIDTH设置，Gamma由SKEW_PROFILES等剖面参数设置。L/N、mu扫描范围与步长、恢复率、松弛/测量步数、实现次数、随机种子、输入输出根目录均可人为调整。当前参数只代表一个运行配置，不表示只能复现一个sigma或一条曲线；文稿中多sigma结果需要分别运行相应配置。

有限尺度L-1lattice.cpp默认感染阈值OUTBREAK_RHO_THRESHOLD=0.002，绘图还需要0.003—0.006。需逐一修改该阈值、相应BASE_OUTPUT_DIR并生成数据，将RHO_PATHS同步到实际目录；这一步不能由现有单次运行自动补齐。重复运行时注意结果目录与配置对应。

## 每个代码的功能和输入输出

| 代码 | 功能 | 输入来源 | 主要输出 |
|---|---|---|---|
| [simulation/normal/mu.cpp](simulation/normal/mu.cpp) | 独立抽样生成各目标均值的截断正态Ri；可交互输入sigma | 无需输入数据文件 | scan_mu_truncnorm_sigma_*/mu_*.csv |
| [simulation/normal/mu-1.cpp](simulation/normal/mu-1.cpp) | 生成或复用均值校正的基准样本，再整体平移到各目标mu | 可选已有基准Ri；无文件时生成 | 同一sigma目录中的基准样本和不同mu的Ri CSV |
| [simulation/normal/SIS.cpp](simulation/normal/SIS.cpp) | 周期方格单疾病SIS，多mu、多次实现，统计整体感染密度 | 工作目录中的scan_mu_truncnorm_sigma_*/mu_*.csv | sis_lattice_mu_output下timeseries_all_mu.csv、avg_each_realization_mu.csv、avg_all_mu.csv |
| [simulation/normal/SIS-space.cpp](simulation/normal/SIS-space.cpp) | 单疾病节点感染占据概率及跨实现统计 | 同上 | sis_lattice_R_output下R_detail_mu_*.csv、R_stats_mu_*.csv |
| [simulation/uniform/generate_Ri_uniform_sorted_shift_mu.cpp](simulation/uniform/generate_Ri_uniform_sorted_shift_mu.cpp) | 生成排序的均匀分布基准Ri并平移到目标mu | 无需输入数据文件 | uniform目录中的Ri CSV |
| [simulation/uniform/SIS.cpp](simulation/uniform/SIS.cpp) | 读取均匀分布Ri并统计整体SIS感染密度 | RI_ROOT_DIRS指定的Ri目录 | sis_lattice_Ri_rho_output下时间序列、各次实现及avg_all_mu.csv |
| [simulation/uniform/SIS-space.cpp](simulation/uniform/SIS-space.cpp) | 读取均匀分布Ri并统计节点感染占据概率 | 同上 | sis_lattice_Ri_R_output下R_detail、R_stats及索引 |
| [simulation/gamma/bata-mu.cpp](simulation/gamma/bata-mu.cpp) | 生成截断Gamma偏态剖面的Ri，排序并平移改变mu；保留原文件名 | 无需外部输入，参数见SKEW_PROFILES等 | Ri_smooth_skew_sorted_shift_mu_tailrich_output及分布汇总 |
| [simulation/gamma/SIS_single_density_fixed_Ri_dir.cpp](simulation/gamma/SIS_single_density_fixed_Ri_dir.cpp) | 读取固定Ri目录，对Gamma剖面进行单疾病SIS密度模拟 | RI_ROOT_DIRS指定的Gamma Ri CSV | sis_lattice_Ri_rho_output下时间序列、avg_each、avg_all及索引 |
| [simulation/finite_size/L-1lattice.cpp](simulation/finite_size/L-1lattice.cpp) | 内部生成Ri，对不同L与sigma递归扫描mu并验证感染维持阈值 | 无需预生成Ri | sis_lattice_outbreak_recursive_verify下Ri_values.csv、mu_scan_all.csv、realization_rho.csv及阈值/验证汇总 |
| [plotting/normal/ρ-μ.py](plotting/normal/ρ-μ.py) | 绘制不同sigma的整体感染密度随mu变化，可交互选点和刻度 | normal/SIS.cpp生成的avg_all_mu.csv | 多sigma密度曲线PNG/PDF |
| [plotting/normal/σ-μ.py](plotting/normal/σ-μ.py) | 绘制感染密度涨落随mu和sigma变化 | normal/SIS.cpp生成的avg_all_mu.csv | 多sigma涨落曲线PNG/PDF |
| [plotting/normal/ρ-R.py](plotting/normal/ρ-R.py) | 绘制节点Ri与相对同质基准的感染占据差及拟合 | normal/SIS-space.cpp的R_stats与SIS.cpp的avg_all_mu.csv | 节点贡献散点、拟合及斜率CSV |
| [plotting/normal/σ-R.py](plotting/normal/σ-R.py) | 分析节点Ri与感染占据涨落差的关系 | 同上 | 涨落贡献散点、拟合及斜率CSV |
| [plotting/normal/k.py](plotting/normal/k.py) | 分析节点占据概率对传播潜力偏差的响应及分组关系 | normal/SIS-space.cpp的R_stats | 响应关系图及统计 |
| [plotting/normal/Ri-5-简.py](plotting/normal/Ri-5-简.py) | 按Ri分组，比较高低Ri节点贡献并计算抵消高Ri正贡献所需比例 | sis_lattice_R_output及sigma=0基准 | 分组贡献、补偿比例及相关拟合图/汇总表 |
| [plotting/distribution_comparison/分布图A.py](plotting/distribution_comparison/分布图A.py) | 叠加展示不同分布的Ri概率密度 | 本脚本旁data目录中FILES映射指定的Ri样本；来自相应分布生成器 | R_distribution_overlay_groupA_minorTicks.png/.pdf |
| [plotting/distribution_comparison/图Bdata.py](plotting/distribution_comparison/图Bdata.py) | 汇总各分布Ri方差、暴发阈值、密度交叉及交叉附近斜率 | RI_ROOT中的Ri及OUTPUT_ROOT中的各分布avg_all_mu.csv | Ri_variance_outbreak_cross_slope_summary.csv，供图B.py读取 |
| [plotting/distribution_comparison/图B.py](plotting/distribution_comparison/图B.py) | 绘制不同分布的标准差、阈值差和交叉附近斜率对比 | 图Bdata.py生成的汇总CSV | stdRi_dualY_outbreak_slope_manual_ticks.png/.pdf |
| [plotting/finite_size/μc-ρ.py](plotting/finite_size/μc-ρ.py) | 比较不同L、感染判定阈值下的mu_c及异质/同质阈值差 | L-1lattice.cpp在RHO_PATHS对应目录生成的阈值结果 | 有限尺度阈值对比图 |
| [schematics/space.py](schematics/space.py) | 生成空间传播场及节点排列的示意图 | 内部参数生成，不需要模拟CSV | 空间示意组合图PNG/PDF |
| [schematics/μ图.py](schematics/μ图.py) | 读取两组Ri样本，比较整体平移与独立抽样特征并绘图 | CSV1_PATH、CSV2_PATH所指的两个mu_*.csv，来自Ri生成器 | distribution_judgement.pdf |

## 文稿图的定位

整体感染密度和涨落由SIS.cpp及ρ-μ.py、σ-μ.py对应；节点Ri响应和贡献由SIS-space.cpp及ρ-R.py、σ-R.py、k.py、Ri-5-简.py对应；不同分布比较由3种Ri生成器、相应SIS模拟及分布图A.py/图Bdata.py/图B.py对应；多尺度验证由L-1lattice.cpp及μc-ρ.py对应。图号随文稿版本调整时，以这些实际指标和输入输出关系定位。

整理只适配绘图的目录定位，不修改模拟算法、默认参数或统计公式。本次没有编译或运行模拟。
