# 双疾病协同SIS：lattice与ER

## English quick start

This section simulates cooperative two-disease SIS dynamics on periodic square lattices and Erdős–Rényi (ER) networks. The simulations write CSVs for overall infection density, coinfection density, outbreak and extinction branches, and local-core analyses.

Use a C++17 compiler. The Python scripts mainly use NumPy, pandas, Matplotlib, and SciPy. Some schematic scripts use NetworkX. Run each C++ executable from the matching [lattice simulation directory](lattice/simulation) or [ER simulation directory](er/simulation).

1. Prepare the homogeneous and uniform `Ri` inputs. The [single-disease normal generator](../single_disease/simulation/normal/mu-1.cpp) can produce the homogeneous case with `sigma=0`, and the [uniform generator](../single_disease/simulation/uniform/generate_Ri_uniform_sorted_shift_mu.cpp) produces uniform samples. Use the input paths set in the chosen two-disease simulation.
2. Use `SIS_2R_xi*.cpp` for scans of the cooperation parameter `xi` and `SIS_2R_corr*.cpp` for scans of the correlation between the two transmission landscapes. Select the parameter ranges, branches, and network used in the analysis.
3. Generate the branch results before running the local-core and cluster simulations that use them to choose sampling points. The lattice spatial simulation also uses those results when selecting points for spatial time series.
4. Run the corresponding scripts in [lattice plotting](lattice/plotting) or [ER plotting](er/plotting) after generating their input CSVs. The `two-R` scripts plot infection and coinfection density, the `lattice-xi` and `ER-xi` scripts plot thresholds across cooperation strengths, and the `corr_lattice` scripts plot thresholds across correlations for their respective networks. The `ext-stable` and `six_figures` scripts plot local responses and active-core cluster metrics.
5. Use [schematics](schematics) for conceptual figures of the two transmission landscapes, the multiplex networks, and the local bottleneck margin.

## 目录与流程

`lattice/simulation`和`er/simulation`放置C++模拟代码；各自`plotting`放置对应数据的Python绘图代码；`schematics`放置三维、双层网络、相关配对及局部瓶颈示意图。本包没有预先附带模拟输出CSV或生成图片。

1. 准备两类Ri输入，即同质 `scan_mu_truncnorm_sigma_0` 和均匀 `uniform`。可使用 `../single_disease/simulation/normal/mu-1.cpp`、`../single_disease/simulation/uniform/generate_Ri_uniform_sorted_shift_mu.cpp`生成，并按代码input_root_dir放置到当前网络simulation工作目录。两疾病程序也含部分自动生成/修复设置，是否启用以对应源码为准。
2. 在相应网络的simulation目录作为工作目录，运行SIS_2R_xi*.cpp生成协同强度扫描；运行SIS_2R_corr*.cpp生成相关性扫描。两者共用部分输出根名称，运行时需按xi、相关组、分支和mu范围区分配置。
3. 局部核心散点程序和团簇程序读取第一步Ri及第二步已有分支结果来选取/修复阈值附近采样点，需先有旧结果根目录。lattice的space程序进一步导出空间时间序列。
4. 绘图入口已适配到对应simulation目录读取CSV；先生成所需模拟数据再运行。含交互选项的脚本会询问xi、分支、mu、显示列或刻度。
5. schematics中的概念图由内部参数生成，可单独运行，不要求模拟CSV。

C++使用filesystem，需C++17支持；涉及OpenMP并行时按编译器配置启用。Python主要需要numpy、pandas、matplotlib、scipy，网络示意可能需networkx。未运行编译或数值模拟。

## 可修改的参数

mu及扫描范围/步长、xi、两病传播场相关系数、暴发/消退初始条件、N或L、ER平均度与网络种子、恢复率、松弛和观测时间、重复次数、局部邻域尺度、活跃阈值ETA_AB、自动补算轮数、并行数、输入输出路径均在源码中设置或交互输入。当前xi=4、一个mu区间或一个相关配置可修改后生成其他图所需数据。

局部团簇活跃判定默认ETA_AB=0.03；lattice核心邻域默认9×9，ER为半径3拓扑邻域并有最小核心大小判定。保持模拟和绘图的阈值、网络和邻域定义一致。mu范围不覆盖所需阈值时，应扩大模拟范围后再绘图。

## 各代码的功能和输入输出

| 代码 | 功能 | 输入来源 | 主要输出 |
|---|---|---|---|
| [er/plotting/corr_lattice_dual_y_xi4_PRL_Nature_manual_ticks_full_frame.py](er/plotting/corr_lattice_dual_y_xi4_PRL_Nature_manual_ticks_full_frame.py) | 绘制xi=4下临界mu、阈值差随两传播场相关性变化 | sis_double_er_k4_mu_output中的相关性扫描分支表 | 相关性双纵轴图及阈值汇总CSV |
| [er/plotting/ER-xi_PRL_fig13_newcolors_bottomleftticks.py](er/plotting/ER-xi_PRL_fig13_newcolors_bottomleftticks.py) | 提取各xi下分支首个非零点，绘制临界mu和该点密度 | sis_double_er_k4_mu_output中的avg_all_mu.csv | xi_first_nonzero_mu_figures_PRL_fig13及first_nonzero_mu_summary_PRL_fig13.csv |
| [er/plotting/ER_xi4_local_core_radius3_cluster_six_figures_PRL_pair_shared_xaxis_bold_for_2x4.py](er/plotting/ER_xi4_local_core_radius3_cluster_six_figures_PRL_pair_shared_xaxis_bold_for_2x4.py) | 绘制局部活跃核心团簇的6套指标单图与比较图 | sis_double_er_xi4_local_core_radius3_cluster_metrics_output中的xi_4统计表 | 团簇/核心指标PNG、PDF，ER版含成对共用横轴样式 |
| [er/plotting/ext-stable_ER_uniform_colors_three_ticks_samelevel_output.py](er/plotting/ext-stable_ER_uniform_colors_three_ticks_samelevel_output.py) | 绘制阈值及稳定状态的局部传播量/瓶颈裕度与核心共感染概率关系 | sis_double_er_xi4_core_radius3_output中的repeat_mean.csv | 局部响应散点、分箱趋势及辅助图 |
| [er/plotting/two-R_PRL_axis_custom_xi1_endpoint_fixed.py](er/plotting/two-R_PRL_axis_custom_xi1_endpoint_fixed.py) | 绘制不同相关配对、xi的整体感染/共感染密度随mu变化及双分支 | sis_double_er_k4_mu_output中的avg_all_mu.csv | 密度曲线PNG/PDF，可选择列及坐标范围 |
| [er/simulation/SIS_2R_corr.cpp](er/simulation/SIS_2R_corr.cpp) | 在ER随机网络上扫描两病传播场相关性，计算暴发/消退分支与共感染密度 | sigma=0和uniform Ri输入，可由单疾病生成器提供 | sis_double_er_k4_mu_output/xi_*/相关性组/分支/avg_all_mu.csv及逐次实现记录 |
| [er/simulation/SIS_2R_xi.cpp](er/simulation/SIS_2R_xi.cpp) | 在ER随机网络上扫描协同参数xi和mu，比较同质及不同相关配对 | 同上 | sis_double_er_k4_mu_output/xi_*/组别/分支/avg_all_mu.csv、逐mu/实现统计及运行记录 |
| [er/simulation/SIS_2R_xi4_core_er_radius3.cpp](er/simulation/SIS_2R_xi4_core_er_radius3.cpp) | xi=4下计算ER随机网络的局部Ri/瓶颈裕度与共感染占据概率；ER使用半径3拓扑邻域，lattice使用9×9邻域 | sis_double_er_k4_mu_output中的分支阈值及Ri输入 | sis_double_er_xi4_core_radius3_output下repeat_all、repeat_mean、运行/邻域信息CSV |
| [er/simulation/SIS_2R_xi4_ER_local_core_radius3_cluster_two_metrics_adaptive_repair.cpp](er/simulation/SIS_2R_xi4_ER_local_core_radius3_cluster_two_metrics_adaptive_repair.cpp) | xi=4下按mu扫描局部活跃核心连通团簇，两类指标并自适应补算 | sis_double_er_k4_mu_output中的阈值及Ri输入；代码含均匀Ri生成设置 | sis_double_er_xi4_local_core_radius3_cluster_metrics_output下团簇、核心占据和重复实验统计CSV |
| [lattice/plotting/corr_lattice_dual_y_xi4_PRL_Nature_manual_ticks_full_frame.py](lattice/plotting/corr_lattice_dual_y_xi4_PRL_Nature_manual_ticks_full_frame.py) | 绘制xi=4下临界mu、阈值差随两传播场相关性变化 | sis_double_lattice_k4_mu_output中的相关性扫描分支表 | 相关性双纵轴图及阈值汇总CSV |
| [lattice/plotting/ext-stable_uniform_colors_output_folder_same_level.py](lattice/plotting/ext-stable_uniform_colors_output_folder_same_level.py) | 绘制阈值及稳定状态的局部传播量/瓶颈裕度与核心共感染概率关系 | sis_double_lattice_xi4_core_scatter_output中的repeat_mean.csv | 局部响应散点、分箱趋势及辅助图 |
| [lattice/plotting/lattice-xi_PRL_fig13_newcolors_bottomleftticks.py](lattice/plotting/lattice-xi_PRL_fig13_newcolors_bottomleftticks.py) | 提取各xi下分支首个非零点，绘制临界mu和该点密度 | sis_double_lattice_k4_mu_output中的avg_all_mu.csv | xi_first_nonzero_mu_figures_PRL_fig13及first_nonzero_mu_summary_PRL_fig13.csv |
| [lattice/plotting/lattice_xi4_local_core_cluster_six_figures_PRL_bold_for_2x4.py](lattice/plotting/lattice_xi4_local_core_cluster_six_figures_PRL_bold_for_2x4.py) | 绘制局部活跃核心团簇的6套指标单图与比较图 | sis_double_lattice_xi4_local_core_cluster_metrics_output中的xi_4统计表 | 团簇/核心指标PNG、PDF，ER版含成对共用横轴样式 |
| [lattice/plotting/two-R_PRL_axis_custom_xi1_endpoint_fixed.py](lattice/plotting/two-R_PRL_axis_custom_xi1_endpoint_fixed.py) | 绘制不同相关配对、xi的整体感染/共感染密度随mu变化及双分支 | sis_double_lattice_k4_mu_output中的avg_all_mu.csv | 密度曲线PNG/PDF，可选择列及坐标范围 |
| [lattice/plotting/三分类-三分支.py](lattice/plotting/三分类-三分支.py) | 按局部瓶颈裕度和共感染占据划分三分支，并映射回空间位置 | core_scatter输出中CSV_FILE指定的repeat_mean.csv | 三分支散点及空间映射图；CSV_FILE含mu0p976示例，需与实际阈值结果对应 |
| [lattice/simulation/SIS_2R_corr_lattice.cpp](lattice/simulation/SIS_2R_corr_lattice.cpp) | 在周期方格网络上扫描两病传播场相关性，计算暴发/消退分支与共感染密度 | sigma=0和uniform Ri输入，可由单疾病生成器提供 | sis_double_lattice_k4_mu_output/xi_*/相关性组/分支/avg_all_mu.csv及逐次实现记录 |
| [lattice/simulation/SIS_2R_xi4_core_lattice_scatter.cpp](lattice/simulation/SIS_2R_xi4_core_lattice_scatter.cpp) | xi=4下计算周期方格网络的局部Ri/瓶颈裕度与共感染占据概率；ER使用半径3拓扑邻域，lattice使用9×9邻域 | sis_double_lattice_k4_mu_output中的分支阈值及Ri输入 | sis_double_lattice_xi4_core_scatter_output下repeat_all、repeat_mean、运行/邻域信息CSV |
| [lattice/simulation/SIS_2R_xi4_lattice_local_core_cluster_two_metrics_adaptive_repair.cpp](lattice/simulation/SIS_2R_xi4_lattice_local_core_cluster_two_metrics_adaptive_repair.cpp) | xi=4下按mu扫描局部活跃核心连通团簇，两类指标并自适应补算 | sis_double_lattice_k4_mu_output中的阈值及Ri输入；代码含均匀Ri生成设置 | sis_double_lattice_xi4_local_core_cluster_metrics_output下团簇、核心占据和重复实验统计CSV |
| [lattice/simulation/SIS_2R_xi_lattice.cpp](lattice/simulation/SIS_2R_xi_lattice.cpp) | 在周期方格网络上扫描协同参数xi和mu，比较同质及不同相关配对 | 同上 | sis_double_lattice_k4_mu_output/xi_*/组别/分支/avg_all_mu.csv、逐mu/实现统计及运行记录 |
| [lattice/simulation/SIS_2R_xi_lattice_space.cpp](lattice/simulation/SIS_2R_xi_lattice_space.cpp) | 沿已有暴发/消退阈值选点重跑，保存节点空间状态和密度时间序列 | Ri输入及sis_double_lattice_k4_mu_output的已有分支结果 | sis_double_lattice_k4_mu_space_output下空间/密度CSV |
| [schematics/3d_PRL_Nature_black_purple_cyan_blue.py](schematics/3d_PRL_Nature_black_purple_cyan_blue.py) | 生成两疾病传播潜力及空间重叠的三维概念示意 | 代码内部生成的示意数据 | figure_3d_surface_PRL_Nature_style.png/.pdf |
| [schematics/B示意图.py](schematics/B示意图.py) | 绘制局部瓶颈裕度B及关联结构的概念示意 | 内部构造的示意网络和参数 | 示意图PNG/PDF |
| [schematics/相关系数示意图_PRL强化版_图4黑紫青蓝_刻度向内_3percent空白.py](schematics/相关系数示意图_PRL强化版_图4黑紫青蓝_刻度向内_3percent空白.py) | 绘制不同相关配对的两疾病Ri场示意 | 内部生成的Ri场及配对设置 | ri_correlation_prl_style_figures中的示意图 |
| [schematics/示意图2.py](schematics/示意图2.py) | 绘制lattice与ER双层网络的节点对应及层间连接示意 | 内部网络和布局参数 | duplex_network_figures_correspondence中的示意图 |

## 如何定位文稿图

两病密度与双分支由xi模拟及two-R绘图对应；协同强度与临界点由xi模拟及lattice-xi/ER-xi绘图对应；两传播场相关性与临界点由corr模拟及corr_lattice_dual_y绘图对应；局部核心响应由core模拟及ext-stable绘图对应；核心团簇指标由local_core_cluster模拟及six_figures绘图对应。图号随文稿版次变化时，按这些指标和数据来源核对。

三分类-三分支.py中指定了一个具体mu的文件名，复现不同参数图时应同步修改CSV_FILE。绘图本身不会生成缺失的数值模拟数据。
