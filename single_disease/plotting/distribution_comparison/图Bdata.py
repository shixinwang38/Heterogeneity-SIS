import os
import re
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 使用方法：
# 将本代码放在 Ri 文件夹 和 sis_lattice_mu_output 文件夹的同级目录下
#
# 目录结构示例：
# project/
# ├── calc_Ri_variance_outbreak_cross.py
# ├── Ri/
# │   ├── left_skew/
# │   ├── right_skew/
# │   ├── scan_mu_truncnorm_sigma_0/
# │   ├── scan_mu_truncnorm_sigma_0p333/
# │   └── uniform/
# └── sis_lattice_mu_output/
#     ├── left_skew/
#     │   └── avg_all_mu.csv
#     ├── right_skew/
#     │   └── avg_all_mu.csv
#     ├── scan_mu_truncnorm_sigma_0/
#     │   └── avg_all_mu.csv
#     ├── scan_mu_truncnorm_sigma_0p333/
#     │   └── avg_all_mu.csv
#     └── uniform/
#         └── avg_all_mu.csv
#
# 运行：
# python calc_Ri_variance_outbreak_cross.py
# ============================================================


RI_ROOT = Path("Ri")
OUTPUT_ROOT = Path("sis_lattice_mu_output")

# 爆发判据：首个 rho > 0.002 的 μ
OUTBREAK_THRESHOLD = 0.002

# σ = 0 的文件夹名
SIGMA0_FOLDER_NAME = "scan_mu_truncnorm_sigma_0"

# 交叉点搜索范围：只在 1.4 到 1.5 之间找交叉点
CROSS_MU_MIN = 1.44
CROSS_MU_MAX = 1.48

# 交叉点左右计算范围：cross_mu ± 0.03
CROSS_SLOPE_DELTA = 0.03

SUPPORTED_EXTS = [".csv", ".txt", ".dat", ".xlsx", ".xls"]

# 如果 avg_all_mu.csv 里列名特殊，可以手动指定
# 例如：
# MU_COLUMN = "mu"
# DENSITY_COLUMN = "avg_rho_total"
MU_COLUMN = None
DENSITY_COLUMN = None


def is_mu_1_file(file_path: Path):
    """
    判断文件名是否像 μ=1 的 Ri 数据文件。
    支持：
    mu_1
    mu_1.0
    mu_1.000
    mu=1
    μ=1
    mean_1
    """
    name = file_path.stem.lower()

    patterns = [
        r"mu[_=\-]?1(?:\.0+)?(?:_|$)",
        r"μ[_=\-]?1(?:\.0+)?(?:_|$)",
        r"mean[_=\-]?1(?:\.0+)?(?:_|$)",
    ]

    return any(re.search(p, name) for p in patterns)


def read_numeric_values(file_path: Path):
    """
    读取 Ri 数值。
    默认读取第一个数值列。
    """
    ext = file_path.suffix.lower()

    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path, header=None)
    elif ext in [".csv", ".txt", ".dat"]:
        df = pd.read_csv(file_path, header=None)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    df = df.apply(pd.to_numeric, errors="coerce")

    numeric_cols = []
    for col in df.columns:
        if df[col].notna().sum() > 0:
            numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError(f"No numeric data found in {file_path}")

    values = df[numeric_cols[0]].dropna().to_numpy(dtype=float)

    # 只保留 0 <= Ri <= 2 的数据
    values = values[(values >= 0) & (values <= 2)]

    return values


def find_mu_1_file(folder: Path):
    """
    在一个 Ri 子文件夹中寻找 μ=1 的数据文件。
    """
    all_files = [
        f for f in folder.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    ]

    mu1_files = [f for f in all_files if is_mu_1_file(f)]

    if len(mu1_files) == 0:
        return None

    if len(mu1_files) > 1:
        print(f"\nWarning: folder {folder} contains multiple mu=1 files:")
        for f in mu1_files:
            print(f"  {f}")
        print(f"Using: {mu1_files[0]}")

    return mu1_files[0]


def find_column_by_candidates(df, candidates, required_name):
    """
    根据候选列名自动寻找列。
    """
    lower_map = {str(col).lower().strip(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for col in df.columns:
        col_lower = str(col).lower().strip()
        for candidate in candidates:
            if candidate.lower() in col_lower:
                return col

    raise ValueError(
        f"Cannot find {required_name} column. Available columns: {list(df.columns)}"
    )


def get_mu_column(df):
    """
    自动识别 μ 列。
    """
    if MU_COLUMN is not None:
        if MU_COLUMN not in df.columns:
            raise ValueError(
                f"MU_COLUMN='{MU_COLUMN}' not found. Columns: {list(df.columns)}"
            )
        return MU_COLUMN

    candidates = [
        "mu",
        "μ",
        "Mu",
        "MU",
        "mean",
        "R_mean",
        "ri_mean",
    ]

    return find_column_by_candidates(df, candidates, "mu")


def get_density_column(df):
    """
    自动识别感染密度列。
    优先使用 total rho。
    """
    if DENSITY_COLUMN is not None:
        if DENSITY_COLUMN not in df.columns:
            raise ValueError(
                f"DENSITY_COLUMN='{DENSITY_COLUMN}' not found. Columns: {list(df.columns)}"
            )
        return DENSITY_COLUMN

    candidates = [
        "avg_rho_total",
        "rho_total",
        "avg_density_total",
        "density_total",
        "avg_rho",
        "rho",
        "density",
        "avg_infected_density",
        "infected_density",
    ]

    return find_column_by_candidates(df, candidates, "density")


def read_avg_all_mu(distribution_name: str):
    """
    读取某个分布下的 avg_all_mu.csv，
    返回只包含 mu 和 rho 两列的 DataFrame。
    """
    avg_file = OUTPUT_ROOT / distribution_name / "avg_all_mu.csv"

    if not avg_file.exists():
        print(f"Warning: cannot find avg_all_mu.csv for {distribution_name}: {avg_file}")
        return None

    df = pd.read_csv(avg_file)

    if df.empty:
        print(f"Warning: empty avg_all_mu.csv for {distribution_name}")
        return None

    mu_col = get_mu_column(df)
    density_col = get_density_column(df)

    data = pd.DataFrame({
        "mu": pd.to_numeric(df[mu_col], errors="coerce"),
        "rho": pd.to_numeric(df[density_col], errors="coerce"),
    })

    data = data.dropna(subset=["mu", "rho"])

    if data.empty:
        print(f"Warning: no valid mu/rho data for {distribution_name}")
        return None

    data = data.sort_values("mu").reset_index(drop=True)

    return data


def find_outbreak_mu(avg_data):
    """
    寻找首个 rho > OUTBREAK_THRESHOLD 的 μ。
    """
    if avg_data is None or avg_data.empty:
        return np.nan

    outbreak_rows = avg_data[avg_data["rho"] > OUTBREAK_THRESHOLD]

    if outbreak_rows.empty:
        return np.nan

    return outbreak_rows.iloc[0]["mu"]


def find_cross_mu_with_sigma0(target_data, sigma0_data):
    """
    在 [CROSS_MU_MIN, CROSS_MU_MAX] 内，
    寻找目标分布与 sigma=0 分布感染密度最接近的位置。

    定义：
    cross_mu = argmin_mu |rho_sigma0(mu) - rho_target(mu)|

    当前范围：
    μ ∈ [1.4, 1.5]
    """
    if target_data is None or sigma0_data is None:
        return np.nan

    if target_data.empty or sigma0_data.empty:
        return np.nan

    mu_target = target_data["mu"].to_numpy(dtype=float)
    rho_target = target_data["rho"].to_numpy(dtype=float)

    mu_sigma0 = sigma0_data["mu"].to_numpy(dtype=float)
    rho_sigma0 = sigma0_data["rho"].to_numpy(dtype=float)

    # 两组数据自身的共同 μ 范围
    data_mu_min = max(np.min(mu_target), np.min(mu_sigma0))
    data_mu_max = min(np.max(mu_target), np.max(mu_sigma0))

    # 叠加人为指定范围 [1.4, 1.5]
    mu_min = max(data_mu_min, CROSS_MU_MIN)
    mu_max = min(data_mu_max, CROSS_MU_MAX)

    if mu_min > mu_max:
        return np.nan

    # 使用两组已有 μ 点的并集作为比较网格
    common_mu = np.unique(np.concatenate([mu_target, mu_sigma0]))

    # 只保留 μ ∈ [1.4, 1.5]
    common_mu = common_mu[
        (common_mu >= mu_min) &
        (common_mu <= mu_max)
    ]

    if len(common_mu) == 0:
        return np.nan

    # 插值到共同 μ 网格
    rho_target_interp = np.interp(common_mu, mu_target, rho_target)
    rho_sigma0_interp = np.interp(common_mu, mu_sigma0, rho_sigma0)

    # 计算密度差绝对值
    abs_diff = np.abs(rho_sigma0_interp - rho_target_interp)

    # 找到差值最小的位置
    idx = np.argmin(abs_diff)

    return common_mu[idx]


def calc_near_cross_abs_slopes(target_data, sigma0_data, cross_mu):
    """
    计算交叉点左右两侧 0.03 范围内的平均分离强度。

    左侧：
    left_abs_slope =
    mean[
        |rho_target(mu) - rho_sigma0(mu)| / |cross_mu - mu|
    ],
    mu ∈ [cross_mu - 0.03, cross_mu)

    右侧：
    right_abs_slope =
    mean[
        |rho_target(mu) - rho_sigma0(mu)| / |mu - cross_mu|
    ],
    mu ∈ (cross_mu, cross_mu + 0.03]

    注意：
    这里分子和分母都取绝对值。
    """
    if target_data is None or sigma0_data is None:
        return np.nan, np.nan

    if target_data.empty or sigma0_data.empty:
        return np.nan, np.nan

    if pd.isna(cross_mu):
        return np.nan, np.nan

    mu_target = target_data["mu"].to_numpy(dtype=float)
    rho_target = target_data["rho"].to_numpy(dtype=float)

    mu_sigma0 = sigma0_data["mu"].to_numpy(dtype=float)
    rho_sigma0 = sigma0_data["rho"].to_numpy(dtype=float)

    data_mu_min = max(np.min(mu_target), np.min(mu_sigma0))
    data_mu_max = min(np.max(mu_target), np.max(mu_sigma0))

    common_mu = np.unique(np.concatenate([mu_target, mu_sigma0]))

    common_mu = common_mu[
        (common_mu >= data_mu_min) &
        (common_mu <= data_mu_max)
    ]

    if len(common_mu) == 0:
        return np.nan, np.nan

    # 插值到共同 μ 网格
    rho_target_interp = np.interp(common_mu, mu_target, rho_target)
    rho_sigma0_interp = np.interp(common_mu, mu_sigma0, rho_sigma0)

    # 密度差取绝对值
    abs_delta_rho = np.abs(rho_target_interp - rho_sigma0_interp)

    # 左侧范围：[cross_mu - 0.03, cross_mu)
    left_mask = (
        (common_mu >= cross_mu - CROSS_SLOPE_DELTA) &
        (common_mu < cross_mu)
    )

    # 右侧范围：(cross_mu, cross_mu + 0.03]
    right_mask = (
        (common_mu > cross_mu) &
        (common_mu <= cross_mu + CROSS_SLOPE_DELTA)
    )

    if np.any(left_mask):
        left_mu = common_mu[left_mask]
        left_abs_delta_rho = abs_delta_rho[left_mask]

        # 分母取绝对值
        left_distance = np.abs(cross_mu - left_mu)

        valid = left_distance > 0

        if np.any(valid):
            left_values = left_abs_delta_rho[valid] / left_distance[valid]
            left_abs_slope_near_cross = np.sum(left_values) / len(left_values)
        else:
            left_abs_slope_near_cross = np.nan
    else:
        left_abs_slope_near_cross = np.nan

    if np.any(right_mask):
        right_mu = common_mu[right_mask]
        right_abs_delta_rho = abs_delta_rho[right_mask]

        # 分母取绝对值
        right_distance = np.abs(right_mu - cross_mu)

        valid = right_distance > 0

        if np.any(valid):
            right_values = right_abs_delta_rho[valid] / right_distance[valid]
            right_abs_slope_near_cross = np.sum(right_values) / len(right_values)
        else:
            right_abs_slope_near_cross = np.nan
    else:
        right_abs_slope_near_cross = np.nan

    return left_abs_slope_near_cross, right_abs_slope_near_cross


def main():
    if not RI_ROOT.exists():
        raise FileNotFoundError(f"Cannot find folder: {RI_ROOT.resolve()}")

    if not OUTPUT_ROOT.exists():
        raise FileNotFoundError(f"Cannot find folder: {OUTPUT_ROOT.resolve()}")

    # 先读取 sigma=0 的感染密度曲线
    sigma0_data = read_avg_all_mu(SIGMA0_FOLDER_NAME)

    if sigma0_data is None:
        raise FileNotFoundError(
            f"Cannot read sigma=0 avg_all_mu.csv from: "
            f"{OUTPUT_ROOT / SIGMA0_FOLDER_NAME / 'avg_all_mu.csv'}"
        )

    results = []

    subfolders = [p for p in RI_ROOT.iterdir() if p.is_dir()]

    for folder in subfolders:
        distribution_name = folder.name

        # 读取 Ri μ=1 数据文件
        file_path = find_mu_1_file(folder)

        if file_path is None:
            print(f"Warning: no mu=1 Ri file found in {folder}")
            continue

        Ri = read_numeric_values(file_path)

        if len(Ri) == 0:
            print(f"Warning: no valid Ri values in {file_path}")
            continue

        mean_Ri = np.mean(Ri)

        # 总体方差，推荐用于你的模拟数据
        var_Ri = np.var(Ri, ddof=0)

        # 样本方差，备用
        var_Ri_sample = np.var(Ri, ddof=1)

        std_Ri = np.std(Ri, ddof=0)

        # 读取该分布的 avg_all_mu.csv
        avg_data = read_avg_all_mu(distribution_name)

        # 首个 rho > 0.002 的爆发点 μ
        outbreak_mu = find_outbreak_mu(avg_data)

        # 与 sigma=0 的密度交叉点 μ，只在 [1.4, 1.5] 内寻找
        if distribution_name == SIGMA0_FOLDER_NAME:
            cross_mu_with_sigma0 = np.nan
            left_abs_slope_near_cross = np.nan
            right_abs_slope_near_cross = np.nan
        else:
            cross_mu_with_sigma0 = find_cross_mu_with_sigma0(
                target_data=avg_data,
                sigma0_data=sigma0_data,
            )

            left_abs_slope_near_cross, right_abs_slope_near_cross = (
                calc_near_cross_abs_slopes(
                    target_data=avg_data,
                    sigma0_data=sigma0_data,
                    cross_mu=cross_mu_with_sigma0,
                )
            )

        results.append({
            "distribution": distribution_name,
            "mean_Ri": mean_Ri,
            "Var_Ri_ddof0": var_Ri,
            "Var_Ri_ddof1": var_Ri_sample,
            "Std_Ri": std_Ri,
            "min_Ri": np.min(Ri),
            "max_Ri": np.max(Ri),
            "outbreak_mu": outbreak_mu,
            "cross_mu_with_sigma0": cross_mu_with_sigma0,
            "left_abs_slope_near_cross": left_abs_slope_near_cross,
            "right_abs_slope_near_cross": right_abs_slope_near_cross,
        })

    if not results:
        print("No valid results found.")
        return

    summary = pd.DataFrame(results)

    # 按方差从小到大排序
    summary = summary.sort_values("Var_Ri_ddof0").reset_index(drop=True)

    print("\n========== Ri variance, outbreak, crossing, and near-cross slopes summary ==========")
    print(summary.to_string(index=False))

    output_file = "Ri_variance_outbreak_cross_slope_summary.csv"
    summary.to_csv(output_file, index=False, encoding="utf-8-sig")

    print(f"\nSaved summary to: {output_file}")


if __name__ == "__main__":
    main()