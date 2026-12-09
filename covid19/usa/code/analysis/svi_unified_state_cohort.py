# -*- coding: utf-8 -*-
"""
四个SVI-COVID日数据程序共用的“州名单统一”筛选模块。

本模块只统一分析州范围，不强迫不同指标使用同一批县。

统一规则
--------
1. 主程序先构造基础有效县：
   - 美国50州；
   - FIPS、人口、SVI有效；
   - 研究期内有效日新增病例比例 >= 50%；
   - 非连续日期差值不作为单日新增；
   - 负日新增病例按NaN处理；
   - 7日居中移动平均，min_periods=4。
2. 在基础有效县中识别“共同阶段完整县”：
   - 县级主峰搜索期为2021-07-01至2021-11-15；
   - 峰值搜索期内至少30个有效移动平均值，且峰值>0；
   - 可识别县级播种代理日；
   - 排除播种左删失县；
   - 播种后0—27天完整且全部有效；
   - 峰值后0—27天完整且全部有效。
3. 一个州至少有10个共同阶段完整县，才进入四个程序的共同州名单。
4. 进入共同州名单后：
   - 州内SVI均值、标准差、人口等由该州全部基础有效县计算；
   - 播种校正和夏秋波程序的州级病例率由全部基础有效县汇总；
   - B/C指标只使用共同阶段完整县；
   - 县级疫情异质性指标使用共同州内全部基础有效县，并保留指标覆盖率筛选。
"""

from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UnifiedScreeningConfig:
    peak_search_start: pd.Timestamp = pd.Timestamp("2021-07-01")
    peak_search_end: pd.Timestamp = pd.Timestamp("2021-11-15")
    min_stage_counties: int = 10

    seed_min_increase_daily: float = 1.0 / 7.0
    seed_fraction_of_amplitude: float = 0.03
    seed_consecutive_days: int = 7

    early_start_day: int = 0
    early_end_day: int = 27
    late_start_day_after_peak: int = 0
    late_end_day_after_peak: int = 27

    @property
    def early_window_length(self) -> int:
        return self.early_end_day - self.early_start_day + 1

    @property
    def late_window_length(self) -> int:
        return (
            self.late_end_day_after_peak
            - self.late_start_day_after_peak
            + 1
        )


@dataclass
class UnifiedStateCohort:
    # 共同州中的全部基础有效县，用于SVI、州级病例率和县级异质性指标。
    valid_panel: pd.DataFrame
    valid_info: pd.DataFrame

    # 同时具备B/C完整窗口的县，用于确定共同州和计算B/C指标。
    stage_county: pd.DataFrame
    stage_panel: pd.DataFrame
    stage_info: pd.DataFrame

    # 基于全部基础有效县计算SVI；同时保存阶段完整县数量。
    state_summary: pd.DataFrame


def _find_seed_proxy_index(
    rates: np.ndarray,
    peak_index: int,
    config: UnifiedScreeningConfig,
) -> Tuple[Optional[int], Optional[int], float, str]:
    pre_peak_rates = rates[:peak_index + 1]
    valid_indices = np.flatnonzero(np.isfinite(pre_peak_rates))

    if len(valid_indices) < 21:
        return None, None, np.nan, "峰前有效数据不足"

    latest_trough_index = max(
        int(valid_indices[0]),
        peak_index - config.seed_consecutive_days,
    )
    trough_candidates = valid_indices[
        valid_indices <= latest_trough_index
    ]

    if len(trough_candidates) == 0:
        return None, None, np.nan, "没有谷值候选"

    minimum_rate = np.nanmin(rates[trough_candidates])
    near_minimum = trough_candidates[
        np.isclose(
            rates[trough_candidates],
            minimum_rate,
            rtol=1e-10,
            atol=1e-10,
        )
    ]

    trough_index = int(near_minimum[-1])
    trough_rate = float(rates[trough_index])
    peak_rate = float(rates[peak_index])
    amplitude = max(0.0, peak_rate - trough_rate)

    seed_threshold = trough_rate + max(
        config.seed_min_increase_daily,
        config.seed_fraction_of_amplitude * amplitude,
    )

    n_days = config.seed_consecutive_days
    last_start = peak_index - n_days + 1

    for start_index in range(trough_index, last_start + 1):
        segment = rates[start_index:start_index + n_days]
        if (
            len(segment) == n_days
            and np.all(np.isfinite(segment))
            and np.all(segment >= seed_threshold)
        ):
            slope = float(
                np.polyfit(
                    np.arange(n_days, dtype=float),
                    segment,
                    1,
                )[0]
            )
            if slope > 0:
                return (
                    start_index,
                    trough_index,
                    seed_threshold,
                    "谷值后连续7天持续上升",
                )

    candidates = np.flatnonzero(
        np.isfinite(rates[trough_index:peak_index + 1])
        & (
            rates[trough_index:peak_index + 1]
            >= seed_threshold
        )
    )
    if len(candidates):
        return (
            int(candidates[0] + trough_index),
            trough_index,
            seed_threshold,
            "首次达到播种阈值回退",
        )

    return (
        trough_index,
        trough_index,
        seed_threshold,
        "谷值回退",
    )


def _extract_stage_complete_county(
    county_data: pd.DataFrame,
    rate_column: str,
    config: UnifiedScreeningConfig,
) -> Optional[dict]:
    data = county_data.sort_values("DATE").reset_index(drop=True)
    dates = pd.to_datetime(data["DATE"], errors="coerce")
    rates = pd.to_numeric(
        data[rate_column],
        errors="coerce",
    ).to_numpy(dtype=float)

    peak_mask = (
        dates.between(
            config.peak_search_start,
            config.peak_search_end,
            inclusive="both",
        ).to_numpy()
        & np.isfinite(rates)
    )
    peak_candidates = np.flatnonzero(peak_mask)

    if len(peak_candidates) < 30:
        return None

    peak_index = int(
        peak_candidates[
            np.nanargmax(rates[peak_candidates])
        ]
    )
    peak_rate = float(rates[peak_index])

    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None

    (
        seed_index,
        trough_index,
        seed_threshold,
        seed_method,
    ) = _find_seed_proxy_index(
        rates,
        peak_index,
        config,
    )

    if seed_index is None or trough_index is None:
        return None

    first_valid_indices = np.flatnonzero(
        np.isfinite(rates[:peak_index + 1])
    )
    if len(first_valid_indices) == 0:
        return None

    first_valid_index = int(first_valid_indices[0])
    if trough_index <= first_valid_index + 1:
        return None

    early_start_index = seed_index + config.early_start_day
    early_end_index = seed_index + config.early_end_day
    late_start_index = (
        peak_index + config.late_start_day_after_peak
    )
    late_end_index = (
        peak_index + config.late_end_day_after_peak
    )

    if (
        early_end_index >= len(data)
        or late_end_index >= len(data)
    ):
        return None

    early_segment = rates[
        early_start_index:early_end_index + 1
    ]
    late_segment = rates[
        late_start_index:late_end_index + 1
    ]

    if (
        len(early_segment) != config.early_window_length
        or len(late_segment) != config.late_window_length
        or not np.all(np.isfinite(early_segment))
        or not np.all(np.isfinite(late_segment))
    ):
        return None

    result = {
        "FIPS": str(data.loc[0, "FIPS"]),
        "STATE": str(data.loc[0, "STATE"]),
        "SEED_PROXY_DATE": pd.Timestamp(
            data.loc[seed_index, "DATE"]
        ),
        "PREWAVE_TROUGH_DATE": pd.Timestamp(
            data.loc[trough_index, "DATE"]
        ),
        "PEAK_DATE": pd.Timestamp(
            data.loc[peak_index, "DATE"]
        ),
        "PEAK_RATE_PER_100K_DAY": peak_rate,
        "SEED_THRESHOLD_PER_100K_DAY": seed_threshold,
        "SEED_METHOD": seed_method,
        "EARLY_WINDOW_START_DATE": pd.Timestamp(
            data.loc[early_start_index, "DATE"]
        ),
        "EARLY_WINDOW_END_DATE": pd.Timestamp(
            data.loc[early_end_index, "DATE"]
        ),
        "COMMON_EARLY_MEAN_RATE": float(
            np.mean(early_segment)
        ),
        "LATE_WINDOW_START_DATE": pd.Timestamp(
            data.loc[late_start_index, "DATE"]
        ),
        "LATE_WINDOW_END_DATE": pd.Timestamp(
            data.loc[late_end_index, "DATE"]
        ),
        "COMMON_LATE_MEAN_RATE": float(
            np.mean(late_segment)
        ),
    }

    for column in (
        "COUNTY",
        "COUNTY_NAME",
        "POPULATION",
        "SVI",
        "VALID_DAY_FRACTION",
        "POP_DENSITY_KM2",
    ):
        if column in data.columns:
            result[column] = data.loc[0, column]

    return result


def build_unified_state_cohort(
    panel: pd.DataFrame,
    valid_info: pd.DataFrame,
    rate_column: str,
    config: UnifiedScreeningConfig = UnifiedScreeningConfig(),
) -> UnifiedStateCohort:
    required_panel = {"FIPS", "STATE", "DATE", rate_column}
    missing_panel = required_panel - set(panel.columns)
    if missing_panel:
        raise KeyError(
            f"统一筛选缺少面板字段：{sorted(missing_panel)}"
        )

    required_info = {"FIPS", "STATE", "POPULATION", "SVI"}
    missing_info = required_info - set(valid_info.columns)
    if missing_info:
        raise KeyError(
            f"统一筛选缺少县信息字段：{sorted(missing_info)}"
        )

    records = []
    for _, county_data in panel.groupby("FIPS", sort=False):
        record = _extract_stage_complete_county(
            county_data,
            rate_column,
            config,
        )
        if record is not None:
            records.append(record)

    stage_county = pd.DataFrame(records)
    if stage_county.empty:
        raise RuntimeError(
            "没有县同时满足播种后0—27天和峰值后0—27天完整窗口要求。"
        )

    stage_counts = (
        stage_county.groupby("STATE", as_index=False)
        .agg(N_STAGE_COUNTIES=("FIPS", "nunique"))
    )
    stage_counts = stage_counts.loc[
        stage_counts["N_STAGE_COUNTIES"].ge(
            config.min_stage_counties
        )
    ].copy()

    if stage_counts.empty:
        raise RuntimeError(
            f"没有州满足至少{config.min_stage_counties}个共同阶段完整县。"
        )

    common_states = set(stage_counts["STATE"].astype(str))

    # 共同州中的全部基础有效县：用于SVI、州级曲线和县级异质性分析。
    common_valid_info = valid_info.loc[
        valid_info["STATE"].astype(str).isin(common_states)
    ].copy()
    common_valid_panel = panel.loc[
        panel["STATE"].astype(str).isin(common_states)
    ].copy()

    # 共同阶段完整县：只用于B/C指标和共同州准入。
    stage_county = stage_county.loc[
        stage_county["STATE"].astype(str).isin(common_states)
    ].copy()
    stage_fips = set(stage_county["FIPS"].astype(str))
    stage_info = common_valid_info.loc[
        common_valid_info["FIPS"].astype(str).isin(stage_fips)
    ].copy()
    stage_panel = common_valid_panel.loc[
        common_valid_panel["FIPS"].astype(str).isin(stage_fips)
    ].copy()

    expected = set(stage_county["FIPS"].astype(str))
    observed = set(stage_info["FIPS"].astype(str))
    missing_info_fips = expected - observed
    if missing_info_fips:
        raise RuntimeError(
            "共同阶段完整县在valid_info中缺失："
            + ", ".join(sorted(missing_info_fips)[:10])
        )

    state_summary = (
        common_valid_info.groupby("STATE", as_index=False)
        .agg(
            N_VALID_COUNTIES=("FIPS", "nunique"),
            SVI_MEAN=("SVI", "mean"),
            SVI_STD=("SVI", lambda x: x.std(ddof=1)),
            SVI_MEDIAN=("SVI", "median"),
            TOTAL_POPULATION=("POPULATION", "sum"),
        )
        .merge(stage_counts, on="STATE", how="inner")
    )
    state_summary["STAGE_COUNTY_COVERAGE"] = (
        state_summary["N_STAGE_COUNTIES"]
        / state_summary["N_VALID_COUNTIES"]
    )
    state_summary = (
        state_summary.sort_values("STATE")
        .reset_index(drop=True)
    )

    final_states = set(state_summary["STATE"].astype(str))
    common_valid_info = common_valid_info.loc[
        common_valid_info["STATE"].astype(str).isin(final_states)
    ].copy()
    common_valid_panel = common_valid_panel.loc[
        common_valid_panel["STATE"].astype(str).isin(final_states)
    ].copy()
    stage_county = stage_county.loc[
        stage_county["STATE"].astype(str).isin(final_states)
    ].copy()
    stage_info = stage_info.loc[
        stage_info["STATE"].astype(str).isin(final_states)
    ].copy()
    stage_panel = stage_panel.loc[
        stage_panel["STATE"].astype(str).isin(final_states)
    ].copy()

    return UnifiedStateCohort(
        valid_panel=common_valid_panel.reset_index(drop=True),
        valid_info=common_valid_info.reset_index(drop=True),
        stage_county=stage_county.sort_values(
            ["STATE", "FIPS"]
        ).reset_index(drop=True),
        stage_panel=stage_panel.reset_index(drop=True),
        stage_info=stage_info.reset_index(drop=True),
        state_summary=state_summary,
    )


def save_unified_state_cohort(
    cohort: UnifiedStateCohort,
    output_dir: Path,
    prefix: str = "00",
) -> Tuple[Path, Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stage_county_file = (
        output_dir / f"{prefix}_共同阶段完整县名单.csv"
    )
    valid_county_file = (
        output_dir / f"{prefix}_共同州基础有效县名单.csv"
    )
    state_file = (
        output_dir / f"{prefix}_共同分析州名单.csv"
    )

    cohort.stage_county.to_csv(
        stage_county_file,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )
    cohort.valid_info.to_csv(
        valid_county_file,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )
    cohort.state_summary.to_csv(
        state_file,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    return stage_county_file, valid_county_file, state_file
