# -*- coding: utf-8 -*-
"""四个二维 SVI 图：原始日疫情处理与绘图独立版。

输入为日原数据目录中的 COUNTY_INFO.csv 与 us-counties.csv。
总表缺失时按原程序规则尝试读取分年表。
运行需要 NumPy、pandas、Matplotlib。Python 3.10 或更新版本。

计算方法沿用原 12 图/28 图流程，所有实际调用的处理函数已整合到本文件。
使用 SVI_TOTAL、2019 年人口、2021-06-15 至 2021-12-31 的日疫情。
负日新增作为缺失值；7 日居中平滑至少需要 4 个有效值。
共同州筛选使用县级播种后和峰后 0–27 日完整窗口，每州至少 10 个阶段完整县。
州级 SVI 与病例率使用共同州内的基础有效县。
县级暴发至峰值指标要求连续 14 日达到暴发判据。
峰后相对病例水平使用原二维图归档对应的 0–27 日窗口。

图形参数直接沿用均值-标准差对比图.py，包括颜色、色条刻度、
二次响应面、共同坐标范围、五条等值线、单图、组合图和独立色条。
默认输出在本脚本旁的独立结果目录。--raw-dir、--county-info、
--output-dir 可指定输入输出位置。脚本运行时直接读取数据文件。
"""
from __future__ import annotations

# Paths adapted for the public directory structure. Numerical settings are retained.
from pathlib import Path as _BundlePath
_COUNTRY_DIR = next(p for p in _BundlePath(__file__).resolve().parents
                    if (p / "data").is_dir())


import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FixedLocator
from types import SimpleNamespace


# cohort: 原流程的计算函数
@dataclass(frozen=True)
class cohort_UnifiedScreeningConfig:
    peak_search_start: pd.Timestamp = pd.Timestamp('2021-07-01')
    peak_search_end: pd.Timestamp = pd.Timestamp('2021-11-15')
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
        return self.late_end_day_after_peak - self.late_start_day_after_peak + 1

@dataclass
class cohort_UnifiedStateCohort:
    valid_panel: pd.DataFrame
    valid_info: pd.DataFrame
    stage_county: pd.DataFrame
    stage_panel: pd.DataFrame
    stage_info: pd.DataFrame
    state_summary: pd.DataFrame

def cohort__find_seed_proxy_index(rates: np.ndarray,
    peak_index: int,
    config: cohort_UnifiedScreeningConfig) -> Tuple[Optional[int],
    Optional[int],
    float,
    str]:
    pre_peak_rates = rates[:peak_index + 1]
    valid_indices = np.flatnonzero(np.isfinite(pre_peak_rates))
    if len(valid_indices) < 21:
        return (None, None, np.nan, '峰前有效数据不足')
    latest_trough_index = max(int(valid_indices[0]), peak_index - config.seed_consecutive_days)
    trough_candidates = valid_indices[valid_indices <= latest_trough_index]
    if len(trough_candidates) == 0:
        return (None, None, np.nan, '没有谷值候选')
    minimum_rate = np.nanmin(rates[trough_candidates])
    near_minimum = trough_candidates[np.isclose(rates[trough_candidates],
            minimum_rate,
            rtol=1e-10,
            atol=1e-10)]
    trough_index = int(near_minimum[-1])
    trough_rate = float(rates[trough_index])
    peak_rate = float(rates[peak_index])
    amplitude = max(0.0, peak_rate - trough_rate)
    seed_threshold = trough_rate + max(config.seed_min_increase_daily,
        config.seed_fraction_of_amplitude * amplitude)
    n_days = config.seed_consecutive_days
    last_start = peak_index - n_days + 1
    for start_index in range(trough_index, last_start + 1):
        segment = rates[start_index:start_index + n_days]
        if len(segment) == n_days and np.all(np.isfinite(segment)) and np.all(segment >= seed_threshold):
            slope = float(np.polyfit(np.arange(n_days, dtype=float), segment, 1)[0])
            if slope > 0:
                return (start_index, trough_index, seed_threshold, '谷值后连续7天持续上升')
    candidates = np.flatnonzero(np.isfinite(rates[trough_index:peak_index + 1]) & (rates[trough_index:peak_index + 1] >= seed_threshold))
    if len(candidates):
        return (int(candidates[0] + trough_index), trough_index, seed_threshold, '首次达到播种阈值回退')
    return (trough_index, trough_index, seed_threshold, '谷值回退')

def cohort__extract_stage_complete_county(county_data: pd.DataFrame,
    rate_column: str,
    config: cohort_UnifiedScreeningConfig) -> Optional[dict]:
    data = county_data.sort_values('DATE').reset_index(drop=True)
    dates = pd.to_datetime(data['DATE'], errors='coerce')
    rates = pd.to_numeric(data[rate_column], errors='coerce').to_numpy(dtype=float)
    peak_mask = dates.between(config.peak_search_start,
        config.peak_search_end,
        inclusive='both').to_numpy() & np.isfinite(rates)
    peak_candidates = np.flatnonzero(peak_mask)
    if len(peak_candidates) < 30:
        return None
    peak_index = int(peak_candidates[np.nanargmax(rates[peak_candidates])])
    peak_rate = float(rates[peak_index])
    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None
    seed_index, trough_index, seed_threshold, seed_method = cohort__find_seed_proxy_index(rates,
        peak_index,
        config)
    if seed_index is None or trough_index is None:
        return None
    first_valid_indices = np.flatnonzero(np.isfinite(rates[:peak_index + 1]))
    if len(first_valid_indices) == 0:
        return None
    first_valid_index = int(first_valid_indices[0])
    if trough_index <= first_valid_index + 1:
        return None
    early_start_index = seed_index + config.early_start_day
    early_end_index = seed_index + config.early_end_day
    late_start_index = peak_index + config.late_start_day_after_peak
    late_end_index = peak_index + config.late_end_day_after_peak
    if early_end_index >= len(data) or late_end_index >= len(data):
        return None
    early_segment = rates[early_start_index:early_end_index + 1]
    late_segment = rates[late_start_index:late_end_index + 1]
    if len(early_segment) != config.early_window_length or len(late_segment) != config.late_window_length or (not np.all(np.isfinite(early_segment))) or (not np.all(np.isfinite(late_segment))):
        return None
    result = {'FIPS': str(data.loc[0,
                'FIPS']),
        'STATE': str(data.loc[0,
                'STATE']),
        'SEED_PROXY_DATE': pd.Timestamp(data.loc[seed_index,
                'DATE']),
        'PREWAVE_TROUGH_DATE': pd.Timestamp(data.loc[trough_index,
                'DATE']),
        'PEAK_DATE': pd.Timestamp(data.loc[peak_index,
                'DATE']),
        'PEAK_RATE_PER_100K_DAY': peak_rate,
        'SEED_THRESHOLD_PER_100K_DAY': seed_threshold,
        'SEED_METHOD': seed_method,
        'EARLY_WINDOW_START_DATE': pd.Timestamp(data.loc[early_start_index,
                'DATE']),
        'EARLY_WINDOW_END_DATE': pd.Timestamp(data.loc[early_end_index,
                'DATE']),
        'COMMON_EARLY_MEAN_RATE': float(np.mean(early_segment)),
        'LATE_WINDOW_START_DATE': pd.Timestamp(data.loc[late_start_index,
                'DATE']),
        'LATE_WINDOW_END_DATE': pd.Timestamp(data.loc[late_end_index,
                'DATE']),
        'COMMON_LATE_MEAN_RATE': float(np.mean(late_segment))}
    for column in ('COUNTY', 'COUNTY_NAME', 'POPULATION', 'SVI', 'VALID_DAY_FRACTION', 'POP_DENSITY_KM2'):
        if column in data.columns:
            result[column] = data.loc[0, column]
    return result

def cohort_build_unified_state_cohort(panel: pd.DataFrame,
    valid_info: pd.DataFrame,
    rate_column: str,
    config: cohort_UnifiedScreeningConfig=cohort_UnifiedScreeningConfig()) -> cohort_UnifiedStateCohort:
    required_panel = {'FIPS', 'STATE', 'DATE', rate_column}
    missing_panel = required_panel - set(panel.columns)
    if missing_panel:
        raise KeyError(f'统一筛选缺少面板字段：{sorted(missing_panel)}')
    required_info = {'FIPS', 'STATE', 'POPULATION', 'SVI'}
    missing_info = required_info - set(valid_info.columns)
    if missing_info:
        raise KeyError(f'统一筛选缺少县信息字段：{sorted(missing_info)}')
    records = []
    for _, county_data in panel.groupby('FIPS', sort=False):
        record = cohort__extract_stage_complete_county(county_data, rate_column, config)
        if record is not None:
            records.append(record)
    stage_county = pd.DataFrame(records)
    if stage_county.empty:
        raise RuntimeError('没有县同时满足播种后0—27天和峰值后0—27天完整窗口要求。')
    stage_counts = stage_county.groupby('STATE', as_index=False).agg(N_STAGE_COUNTIES=('FIPS', 'nunique'))
    stage_counts = stage_counts.loc[stage_counts['N_STAGE_COUNTIES'].ge(config.min_stage_counties)].copy()
    if stage_counts.empty:
        raise RuntimeError(f'没有州满足至少{config.min_stage_counties}个共同阶段完整县。')
    common_states = set(stage_counts['STATE'].astype(str))
    common_valid_info = valid_info.loc[valid_info['STATE'].astype(str).isin(common_states)].copy()
    common_valid_panel = panel.loc[panel['STATE'].astype(str).isin(common_states)].copy()
    stage_county = stage_county.loc[stage_county['STATE'].astype(str).isin(common_states)].copy()
    stage_fips = set(stage_county['FIPS'].astype(str))
    stage_info = common_valid_info.loc[common_valid_info['FIPS'].astype(str).isin(stage_fips)].copy()
    stage_panel = common_valid_panel.loc[common_valid_panel['FIPS'].astype(str).isin(stage_fips)].copy()
    expected = set(stage_county['FIPS'].astype(str))
    observed = set(stage_info['FIPS'].astype(str))
    missing_info_fips = expected - observed
    if missing_info_fips:
        raise RuntimeError('共同阶段完整县在valid_info中缺失：' + ', '.join(sorted(missing_info_fips)[:10]))
    state_summary = common_valid_info.groupby('STATE',
        as_index=False).agg(N_VALID_COUNTIES=('FIPS',
            'nunique'),
        SVI_MEAN=('SVI',
            'mean'),
        SVI_STD=('SVI',
            lambda x: x.std(ddof=1)),
        SVI_MEDIAN=('SVI',
            'median'),
        TOTAL_POPULATION=('POPULATION',
            'sum')).merge(stage_counts,
        on='STATE',
        how='inner')
    state_summary['STAGE_COUNTY_COVERAGE'] = state_summary['N_STAGE_COUNTIES'] / state_summary['N_VALID_COUNTIES']
    state_summary = state_summary.sort_values('STATE').reset_index(drop=True)
    final_states = set(state_summary['STATE'].astype(str))
    common_valid_info = common_valid_info.loc[common_valid_info['STATE'].astype(str).isin(final_states)].copy()
    common_valid_panel = common_valid_panel.loc[common_valid_panel['STATE'].astype(str).isin(final_states)].copy()
    stage_county = stage_county.loc[stage_county['STATE'].astype(str).isin(final_states)].copy()
    stage_info = stage_info.loc[stage_info['STATE'].astype(str).isin(final_states)].copy()
    stage_panel = stage_panel.loc[stage_panel['STATE'].astype(str).isin(final_states)].copy()
    return cohort_UnifiedStateCohort(valid_panel=common_valid_panel.reset_index(drop=True),
        valid_info=common_valid_info.reset_index(drop=True),
        stage_county=stage_county.sort_values(['STATE',
                'FIPS']).reset_index(drop=True),
        stage_panel=stage_panel.reset_index(drop=True),
        stage_info=stage_info.reset_index(drop=True),
        state_summary=state_summary)


# bc: 原流程的计算函数
bc_DATA_START = pd.Timestamp('2021-06-15')

bc_DATA_END = pd.Timestamp('2021-12-31')

bc_PEAK_SEARCH_START = pd.Timestamp('2021-07-01')

bc_PEAK_SEARCH_END = pd.Timestamp('2021-11-15')

bc_MIN_COUNTIES = 10

bc_MIN_COUNTY_VALID_DAY_FRACTION = 0.5

bc_MOVING_AVERAGE_DAYS = 7

bc_ROLLING_CENTERED = True

bc_ROLLING_MIN_PERIODS = 4

bc_SEED_MIN_INCREASE_DAILY = 1.0 / 7.0

bc_SEED_FRACTION_OF_AMPLITUDE = 0.03

bc_SEED_CONSECUTIVE_DAYS = 7

bc_EARLY_START_DAY = 0

bc_EARLY_END_DAY = 27

bc_LATE_START_DAY_AFTER_PEAK = 0

bc_LATE_END_DAY_AFTER_PEAK = 27

bc_EARLY_METRIC_COL = f'EARLY_MEAN_RATE_SEED_PLUS_{bc_EARLY_START_DAY}_{bc_EARLY_END_DAY}'

bc_LATE_METRIC_COL = f'LATE_MEAN_RATE_PEAK_PLUS_{bc_LATE_START_DAY_AFTER_PEAK}_{bc_LATE_END_DAY_AFTER_PEAK}'

bc_EARLY_POP_WEIGHTED_COL = bc_EARLY_METRIC_COL + '_POP_WEIGHTED'

bc_LATE_POP_WEIGHTED_COL = bc_LATE_METRIC_COL + '_POP_WEIGHTED'

bc_FORCE_SVI_COLUMN: Optional[str] = None

bc_NEGATIVE_DAILY_CASE_POLICY = 'nan'

bc_COUNTY_INFO_FILE = Path()

bc_ALL_COVID_FILE = Path()

bc_YEARLY_COVID_FILES = []

bc_OUTPUT_DIR = Path()

bc_STATE_METRICS_CSV = bc_OUTPUT_DIR / '02_州级BC指标.csv'

bc_US_50_STATES = {'AL',
    'AK',
    'AZ',
    'AR',
    'CA',
    'CO',
    'CT',
    'DE',
    'FL',
    'GA',
    'HI',
    'ID',
    'IL',
    'IN',
    'IA',
    'KS',
    'KY',
    'LA',
    'ME',
    'MD',
    'MA',
    'MI',
    'MN',
    'MS',
    'MO',
    'MT',
    'NE',
    'NV',
    'NH',
    'NJ',
    'NM',
    'NY',
    'NC',
    'ND',
    'OH',
    'OK',
    'OR',
    'PA',
    'RI',
    'SC',
    'SD',
    'TN',
    'TX',
    'UT',
    'VT',
    'VA',
    'WA',
    'WV',
    'WI',
    'WY'}

bc_FIPS_ALIASES = ['FIPS', 'fips', 'GEOID', 'COUNTY_FIPS', 'county_fips']

bc_STATE_ABBR_ALIASES = ['ST_ABBR', 'STATE_ABBR', 'State Abbreviation', 'ST']

bc_COUNTY_ALIASES = ['COUNTY', 'County', 'county', 'COUNTY_NAME', 'County Name']

bc_POPULATION_ALIASES = ['POPULATION_2019',
    'population_2019',
    'POPULATION',
    'population',
    'Population',
    'POPESTIMATE2019',
    'POP_2019',
    'POP',
    'pop']

bc_SVI_ALIASES = ['SVI_TOTAL',
    'RPL_THEMES',
    'SVI_OVERALL',
    'SVI',
    'SVI_THEME1',
    'RPL_THEME1',
    'svi',
    'rpl_themes']

def bc_read_csv_safely(path: Path, dtype: Optional[dict]=None) -> pd.DataFrame:
    for encoding in ('utf-8-sig', 'utf-8', 'gbk', 'latin1'):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=dtype, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'无法读取CSV：{path}')

def bc_find_column(df: pd.DataFrame, aliases: List[str], label: str) -> str:
    mapping = {str(column).strip().lower(): str(column) for column in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    raise KeyError(f'无法识别{label}字段；当前字段：{list(df.columns)}')

def bc_find_optional_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    mapping = {str(column).strip().lower(): str(column) for column in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    return None

def bc_normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors='coerce').astype('Int64')
    return numeric.astype('string').str.zfill(5)

def bc_load_county_info() -> Tuple[pd.DataFrame, str]:
    if not bc_COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(f'没有找到县信息文件：{bc_COUNTY_INFO_FILE}')
    raw = bc_read_csv_safely(bc_COUNTY_INFO_FILE)
    fips_col = bc_find_column(raw, bc_FIPS_ALIASES, 'FIPS')
    state_col = bc_find_column(raw, bc_STATE_ABBR_ALIASES, '州缩写')
    population_col = bc_find_column(raw, bc_POPULATION_ALIASES, '人口')
    county_col = bc_find_optional_column(raw, bc_COUNTY_ALIASES)
    if bc_FORCE_SVI_COLUMN is not None:
        if bc_FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(f'指定的SVI字段不存在：{bc_FORCE_SVI_COLUMN}')
        svi_col = bc_FORCE_SVI_COLUMN
    else:
        svi_col = bc_find_column(raw, bc_SVI_ALIASES, 'SVI')
    selected = [fips_col, state_col, population_col, svi_col]
    if county_col is not None:
        selected.append(county_col)
    info = raw[selected].rename(columns={fips_col: 'FIPS',
            state_col: 'STATE',
            population_col: 'POPULATION',
            svi_col: 'SVI',
            **({county_col: 'COUNTY'} if county_col is not None else {})}).copy()
    if 'COUNTY' not in info.columns:
        info['COUNTY'] = ''
    info['FIPS'] = bc_normalize_fips(info['FIPS'])
    info['STATE'] = info['STATE'].astype('string').str.strip().str.upper()
    info['COUNTY'] = info['COUNTY'].astype('string').str.strip()
    info['POPULATION'] = pd.to_numeric(info['POPULATION'], errors='coerce')
    info['SVI'] = pd.to_numeric(info['SVI'], errors='coerce')
    info.loc[info['SVI'] < 0, 'SVI'] = np.nan
    info = info.loc[info['FIPS'].notna() & info['STATE'].isin(bc_US_50_STATES) & info['POPULATION'].gt(0) & info['SVI'].notna()].copy()
    info = info.sort_values('FIPS').drop_duplicates('FIPS', keep='first').reset_index(drop=True)
    return (info, svi_col)

def bc_load_daily_cases() -> pd.DataFrame:
    if bc_ALL_COVID_FILE.exists():
        files = [bc_ALL_COVID_FILE]
    else:
        files = [path for path in bc_YEARLY_COVID_FILES if path.exists()]
    if not files:
        raise FileNotFoundError('没有找到us-counties.csv，也没有找到us-counties-2020.csv至us-counties-2023.csv。')
    parts = []
    for path in files:
        print(f'读取疫情文件：{path.name}')
        raw = bc_read_csv_safely(path, dtype={'fips': 'string'})
        required = {'date', 'fips', 'cases'}
        missing = required - set(raw.columns)
        if missing:
            raise KeyError(f'{path.name}缺少字段：{missing}')
        parts.append(raw[['date', 'fips', 'cases']].copy())
    data = pd.concat(parts, ignore_index=True)
    data['DATE'] = pd.to_datetime(data['date'], errors='coerce')
    data['FIPS'] = bc_normalize_fips(data['fips'])
    data['CUMULATIVE_CASES'] = pd.to_numeric(data['cases'], errors='coerce')
    data = data.dropna(subset=['DATE', 'FIPS', 'CUMULATIVE_CASES'])
    data = data.groupby(['FIPS',
            'DATE'],
        as_index=False).agg(CUMULATIVE_CASES=('CUMULATIVE_CASES',
            'max')).sort_values(['FIPS',
            'DATE'])
    data['DAY_GAP'] = data.groupby('FIPS')['DATE'].diff().dt.days
    data['DAILY_CASES'] = data.groupby('FIPS')['CUMULATIVE_CASES'].diff()
    data.loc[data['DAY_GAP'] != 1, 'DAILY_CASES'] = np.nan
    if bc_NEGATIVE_DAILY_CASE_POLICY == 'nan':
        data.loc[data['DAILY_CASES'] < 0, 'DAILY_CASES'] = np.nan
    elif bc_NEGATIVE_DAILY_CASE_POLICY == 'zero':
        data['DAILY_CASES'] = data['DAILY_CASES'].clip(lower=0)
    else:
        raise ValueError("NEGATIVE_DAILY_CASE_POLICY只能是'nan'或'zero'")
    data = data.loc[data['DATE'].between(bc_DATA_START, bc_DATA_END, inclusive='both')].copy()
    return data[['FIPS', 'DATE', 'DAILY_CASES']]

def bc_prepare_county_day_panel(info: pd.DataFrame, daily: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range(bc_DATA_START, bc_DATA_END, freq='D')
    full_index = pd.MultiIndex.from_product([info['FIPS'].tolist(), dates], names=['FIPS', 'DATE'])
    panel = daily.set_index(['FIPS',
            'DATE'])['DAILY_CASES'].reindex(full_index).rename('DAILY_CASES').reset_index().merge(info,
        on='FIPS',
        how='left',
        validate='many_to_one')
    valid_fraction = panel.groupby('FIPS')['DAILY_CASES'].apply(lambda values: values.notna().mean()).rename('VALID_DAY_FRACTION').reset_index()
    valid_info = info.merge(valid_fraction, on='FIPS', how='left')
    valid_info = valid_info.loc[valid_info['VALID_DAY_FRACTION'] >= bc_MIN_COUNTY_VALID_DAY_FRACTION].copy()
    panel = panel.loc[panel['FIPS'].isin(valid_info['FIPS'])].copy()
    panel['CASE_RATE_PER_100K_DAY'] = panel['DAILY_CASES'] / panel['POPULATION'] * 100000.0
    panel = panel.sort_values(['FIPS', 'DATE'])
    panel['CASE_RATE_MA7'] = panel.groupby('FIPS')['CASE_RATE_PER_100K_DAY'].transform(lambda values: values.rolling(bc_MOVING_AVERAGE_DAYS,
            center=bc_ROLLING_CENTERED,
            min_periods=bc_ROLLING_MIN_PERIODS).mean())
    return (panel, valid_info)

def bc_build_state_metrics(valid_info: pd.DataFrame, county_metrics: pd.DataFrame) -> pd.DataFrame:
    state_svi = valid_info.groupby('STATE',
        as_index=False).agg(N_VALID_COUNTIES=('FIPS',
            'nunique'),
        SVI_MEAN=('SVI',
            'mean'),
        SVI_STD=('SVI',
            lambda values: values.std(ddof=1)))
    records = []
    for state, group in county_metrics.groupby('STATE'):
        if len(group) < bc_MIN_COUNTIES:
            continue
        records.append({'STATE': state,
                'N_STAGE_COUNTIES': int(len(group)),
                bc_EARLY_METRIC_COL: float(group[bc_EARLY_METRIC_COL].mean()),
                bc_LATE_METRIC_COL: float(group[bc_LATE_METRIC_COL].mean()),
                bc_EARLY_POP_WEIGHTED_COL: float(np.average(group[bc_EARLY_METRIC_COL],
                        weights=group['POPULATION'])),
                bc_LATE_POP_WEIGHTED_COL: float(np.average(group[bc_LATE_METRIC_COL],
                        weights=group['POPULATION']))})
    stage_state = pd.DataFrame(records)
    if stage_state.empty:
        raise RuntimeError(f'没有州满足至少{bc_MIN_COUNTIES}个县同时具备前期和后期窗口。')
    result = state_svi.merge(stage_state, on='STATE', how='inner')
    result['STAGE_COUNTY_COVERAGE'] = result['N_STAGE_COUNTIES'] / result['N_VALID_COUNTIES']
    result = result.dropna(subset=['SVI_STD',
            bc_EARLY_METRIC_COL,
            bc_LATE_METRIC_COL]).sort_values('SVI_STD').reset_index(drop=True)
    if len(result) < 8:
        raise RuntimeError(f'最终只有{len(result)}个州，无法稳定绘图。')
    result.to_csv(bc_STATE_METRICS_CSV, index=False, encoding='utf-8-sig', float_format='%.8f')
    return result


# timing: 原流程的计算函数
timing_DATA_START = pd.Timestamp('2021-06-15')

timing_DATA_END = pd.Timestamp('2021-12-31')

timing_REFERENCE_DATE = pd.Timestamp('2021-06-15')

timing_PEAK_SEARCH_START = pd.Timestamp('2021-07-01')

timing_PEAK_SEARCH_END = pd.Timestamp('2021-11-15')

timing_MIN_COUNTIES = 10

timing_MIN_COUNTY_VALID_DAY_FRACTION = 0.5

timing_MIN_STATE_POPULATION_COVERAGE = 0.9

timing_MOVING_AVERAGE_DAYS = 7

timing_ROLLING_CENTERED = True

timing_ROLLING_MIN_PERIODS = 4

timing_SEED_MIN_INCREASE_DAILY = 1.0 / 7.0

timing_SEED_FRACTION_OF_AMPLITUDE = 0.03

timing_SEED_CONSECUTIVE_DAYS = 7

timing_COMMON_EARLY_START_DAY = 0

timing_COMMON_EARLY_END_DAY = 27

timing_COMMON_LATE_START_DAY_AFTER_PEAK = 0

timing_COMMON_LATE_END_DAY_AFTER_PEAK = 27

timing_MIN_OUTBREAK_RATE_DAILY = 10.0 / 7.0

timing_OUTBREAK_FRACTION_OF_PEAK = 0.1

timing_OUTBREAK_CONSECUTIVE_DAYS = 14

timing_FORCE_SVI_COLUMN: Optional[str] = None

timing_NEGATIVE_DAILY_CASE_POLICY = 'nan'

timing_COUNTY_INFO_FILE = Path()

timing_ALL_COVID_FILE = Path()

timing_YEARLY_COVID_FILES = []

timing_OUTPUT_DIR = Path()

timing_STATE_METRICS_CSV = timing_OUTPUT_DIR / '03_共同州播种与暴发指标.csv'

timing_US_50_STATES = {'AL',
    'AK',
    'AZ',
    'AR',
    'CA',
    'CO',
    'CT',
    'DE',
    'FL',
    'GA',
    'HI',
    'ID',
    'IL',
    'IN',
    'IA',
    'KS',
    'KY',
    'LA',
    'ME',
    'MD',
    'MA',
    'MI',
    'MN',
    'MS',
    'MO',
    'MT',
    'NE',
    'NV',
    'NH',
    'NJ',
    'NM',
    'NY',
    'NC',
    'ND',
    'OH',
    'OK',
    'OR',
    'PA',
    'RI',
    'SC',
    'SD',
    'TN',
    'TX',
    'UT',
    'VT',
    'VA',
    'WA',
    'WV',
    'WI',
    'WY'}

timing_FIPS_ALIASES = ['FIPS', 'fips', 'GEOID', 'COUNTY_FIPS', 'county_fips']

timing_STATE_ABBR_ALIASES = ['ST_ABBR', 'STATE_ABBR', 'State Abbreviation', 'ST']

timing_POPULATION_ALIASES = ['POPULATION_2019',
    'population_2019',
    'POPULATION',
    'population',
    'Population',
    'POPESTIMATE2019',
    'POP_2019',
    'POP',
    'pop']

timing_SVI_ALIASES = ['SVI_TOTAL',
    'RPL_THEMES',
    'SVI_OVERALL',
    'SVI',
    'SVI_THEME1',
    'RPL_THEME1',
    'svi',
    'rpl_themes']

def timing_read_csv_safely(path: Path, dtype: Optional[dict]=None) -> pd.DataFrame:
    for encoding in ('utf-8-sig', 'utf-8', 'gbk', 'latin1'):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=dtype, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'无法读取CSV：{path}')

def timing_find_column(df: pd.DataFrame, aliases: List[str], label: str) -> str:
    mapping = {str(column).strip().lower(): str(column) for column in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    raise KeyError(f'无法识别{label}字段；当前字段：{list(df.columns)}')

def timing_normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors='coerce').astype('Int64')
    return numeric.astype('string').str.zfill(5)

def timing_load_county_info() -> Tuple[pd.DataFrame, str]:
    if not timing_COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(f'没有找到县信息文件：{timing_COUNTY_INFO_FILE}')
    raw = timing_read_csv_safely(timing_COUNTY_INFO_FILE)
    fips_col = timing_find_column(raw, timing_FIPS_ALIASES, 'FIPS')
    state_col = timing_find_column(raw, timing_STATE_ABBR_ALIASES, '州缩写')
    population_col = timing_find_column(raw, timing_POPULATION_ALIASES, '人口')
    if timing_FORCE_SVI_COLUMN is not None:
        if timing_FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(f'指定的SVI字段不存在：{timing_FORCE_SVI_COLUMN}')
        svi_col = timing_FORCE_SVI_COLUMN
    else:
        svi_col = timing_find_column(raw, timing_SVI_ALIASES, 'SVI')
    info = raw[[fips_col,
            state_col,
            population_col,
            svi_col]].rename(columns={fips_col: 'FIPS',
            state_col: 'STATE',
            population_col: 'POPULATION',
            svi_col: 'SVI'}).copy()
    info['FIPS'] = timing_normalize_fips(info['FIPS'])
    info['STATE'] = info['STATE'].astype('string').str.strip().str.upper()
    info['POPULATION'] = pd.to_numeric(info['POPULATION'], errors='coerce')
    info['SVI'] = pd.to_numeric(info['SVI'], errors='coerce')
    info.loc[info['SVI'] < 0, 'SVI'] = np.nan
    info = info.loc[info['FIPS'].notna() & info['STATE'].isin(timing_US_50_STATES) & info['POPULATION'].gt(0) & info['SVI'].notna()].copy()
    info = info.sort_values('FIPS').drop_duplicates('FIPS', keep='first').reset_index(drop=True)
    return (info, svi_col)

def timing_load_daily_cases() -> pd.DataFrame:
    if timing_ALL_COVID_FILE.exists():
        files = [timing_ALL_COVID_FILE]
    else:
        files = [path for path in timing_YEARLY_COVID_FILES if path.exists()]
    if not files:
        raise FileNotFoundError('没有找到us-counties.csv，也没有找到us-counties-2020.csv至us-counties-2023.csv。')
    parts = []
    for path in files:
        print(f'读取疫情文件：{path.name}')
        raw = timing_read_csv_safely(path, dtype={'fips': 'string'})
        required = {'date', 'fips', 'cases'}
        missing = required - set(raw.columns)
        if missing:
            raise KeyError(f'{path.name}缺少字段：{missing}')
        parts.append(raw[['date', 'fips', 'cases']].copy())
    data = pd.concat(parts, ignore_index=True)
    data['DATE'] = pd.to_datetime(data['date'], errors='coerce')
    data['FIPS'] = timing_normalize_fips(data['fips'])
    data['CUMULATIVE_CASES'] = pd.to_numeric(data['cases'], errors='coerce')
    data = data.dropna(subset=['DATE', 'FIPS', 'CUMULATIVE_CASES'])
    data = data.groupby(['FIPS',
            'DATE'],
        as_index=False).agg(CUMULATIVE_CASES=('CUMULATIVE_CASES',
            'max')).sort_values(['FIPS',
            'DATE'])
    data['DAY_GAP'] = data.groupby('FIPS')['DATE'].diff().dt.days
    data['DAILY_CASES'] = data.groupby('FIPS')['CUMULATIVE_CASES'].diff()
    data.loc[data['DAY_GAP'] != 1, 'DAILY_CASES'] = np.nan
    if timing_NEGATIVE_DAILY_CASE_POLICY == 'nan':
        data.loc[data['DAILY_CASES'] < 0, 'DAILY_CASES'] = np.nan
    elif timing_NEGATIVE_DAILY_CASE_POLICY == 'zero':
        data['DAILY_CASES'] = data['DAILY_CASES'].clip(lower=0)
    else:
        raise ValueError("NEGATIVE_DAILY_CASE_POLICY只能是'nan'或'zero'")
    data = data.loc[data['DATE'].between(timing_DATA_START, timing_DATA_END, inclusive='both')].copy()
    return data[['FIPS', 'DATE', 'DAILY_CASES']]

def timing_prepare_county_day_panel(info: pd.DataFrame,
    daily: pd.DataFrame) -> Tuple[pd.DataFrame,
    pd.DataFrame]:
    dates = pd.date_range(timing_DATA_START, timing_DATA_END, freq='D')
    full_index = pd.MultiIndex.from_product([info['FIPS'].tolist(), dates], names=['FIPS', 'DATE'])
    panel = daily.set_index(['FIPS',
            'DATE'])['DAILY_CASES'].reindex(full_index).rename('DAILY_CASES').reset_index().merge(info,
        on='FIPS',
        how='left',
        validate='many_to_one')
    valid_fraction = panel.groupby('FIPS')['DAILY_CASES'].apply(lambda values: values.notna().mean()).rename('VALID_DAY_FRACTION').reset_index()
    valid_info = info.merge(valid_fraction, on='FIPS', how='left')
    valid_info = valid_info.loc[valid_info['VALID_DAY_FRACTION'] >= timing_MIN_COUNTY_VALID_DAY_FRACTION].copy()
    panel = panel.loc[panel['FIPS'].isin(valid_info['FIPS'])].copy()
    panel['CASE_RATE_PER_100K_DAY'] = panel['DAILY_CASES'] / panel['POPULATION'] * 100000.0
    panel = panel.sort_values(['FIPS', 'DATE'])
    panel['CASE_RATE_MA7'] = panel.groupby('FIPS')['CASE_RATE_PER_100K_DAY'].transform(lambda values: values.rolling(timing_MOVING_AVERAGE_DAYS,
            center=timing_ROLLING_CENTERED,
            min_periods=timing_ROLLING_MIN_PERIODS).mean())
    return (panel, valid_info)

def timing_build_state_tables(panel: pd.DataFrame,
    valid_info: pd.DataFrame) -> Tuple[pd.DataFrame,
    pd.DataFrame]:
    state_svi = valid_info.groupby('STATE',
        as_index=False).agg(N_COUNTIES=('FIPS',
            'nunique'),
        SVI_MEAN=('SVI',
            'mean'),
        SVI_STD=('SVI',
            lambda values: values.std(ddof=1)),
        TOTAL_POPULATION=('POPULATION',
            'sum'))
    state_svi = state_svi.loc[state_svi['N_COUNTIES'] >= timing_MIN_COUNTIES].copy()
    if len(state_svi) < 8:
        raise RuntimeError(f'有效县数至少{timing_MIN_COUNTIES}的州只有{len(state_svi)}个，无法进行稳定分析。')
    valid_states = set(state_svi['STATE'])
    work = panel.loc[panel['STATE'].isin(valid_states)].copy()
    work['VALID_POPULATION'] = np.where(work['DAILY_CASES'].notna(), work['POPULATION'], 0.0)
    work['CASES_FOR_SUM'] = work['DAILY_CASES'].fillna(0.0)
    state_daily = work.groupby(['STATE',
            'DATE'],
        as_index=False).agg(DAILY_CASES=('CASES_FOR_SUM',
            'sum'),
        POPULATION_COVERED=('VALID_POPULATION',
            'sum'))
    total_population = state_svi.set_index('STATE')['TOTAL_POPULATION']
    state_daily['TOTAL_POPULATION'] = state_daily['STATE'].map(total_population)
    state_daily['POPULATION_COVERAGE'] = state_daily['POPULATION_COVERED'] / state_daily['TOTAL_POPULATION']
    state_daily['CASE_RATE_PER_100K_DAY'] = state_daily['DAILY_CASES'] / state_daily['POPULATION_COVERED'] * 100000.0
    state_daily.loc[state_daily['POPULATION_COVERAGE'] < timing_MIN_STATE_POPULATION_COVERAGE,
        'CASE_RATE_PER_100K_DAY'] = np.nan
    state_daily = state_daily.sort_values(['STATE', 'DATE'])
    state_daily['CASE_RATE_MA7'] = state_daily.groupby('STATE')['CASE_RATE_PER_100K_DAY'].transform(lambda values: values.rolling(timing_MOVING_AVERAGE_DAYS,
            center=timing_ROLLING_CENTERED,
            min_periods=timing_ROLLING_MIN_PERIODS).mean())
    return (state_svi, state_daily)

def timing_find_seed_proxy_index(rates: np.ndarray,
    peak_index: int) -> Tuple[Optional[int],
    Optional[int],
    float,
    str]:
    """
    返回：
    seed_index, trough_index, seed_threshold, method

    播种代理日识别：
    1. 在主峰前寻找波前谷值；
    2. 谷值以后，病例率首次连续7天超过播种阈值；
    3. 同时要求该7天线性斜率为正。
    """
    pre_peak_rates = rates[:peak_index + 1]
    valid_indices = np.flatnonzero(np.isfinite(pre_peak_rates))
    if len(valid_indices) < 21:
        return (None, None, np.nan, '峰前有效数据不足')
    latest_trough_index = max(valid_indices[0], peak_index - timing_OUTBREAK_CONSECUTIVE_DAYS)
    trough_candidates = valid_indices[valid_indices <= latest_trough_index]
    if len(trough_candidates) == 0:
        return (None, None, np.nan, '没有有效谷值候选')
    candidate_rates = rates[trough_candidates]
    minimum_rate = np.nanmin(candidate_rates)
    near_minimum = trough_candidates[np.isclose(rates[trough_candidates],
            minimum_rate,
            rtol=1e-10,
            atol=1e-10)]
    trough_index = int(near_minimum[-1])
    trough_rate = float(rates[trough_index])
    peak_rate = float(rates[peak_index])
    amplitude = max(0.0, peak_rate - trough_rate)
    seed_threshold = trough_rate + max(timing_SEED_MIN_INCREASE_DAILY,
        timing_SEED_FRACTION_OF_AMPLITUDE * amplitude)
    n_days = timing_SEED_CONSECUTIVE_DAYS
    for start_index in range(trough_index, max(trough_index, peak_index - n_days + 2)):
        segment = rates[start_index:start_index + n_days]
        if len(segment) == n_days and np.all(np.isfinite(segment)) and np.all(segment >= seed_threshold):
            x = np.arange(n_days, dtype=float)
            slope = float(np.polyfit(x, segment, 1)[0])
            if slope > 0:
                return (start_index, trough_index, seed_threshold, '谷值后持续上升')
    candidates = np.flatnonzero(np.isfinite(rates[trough_index:peak_index + 1]) & (rates[trough_index:peak_index + 1] >= seed_threshold))
    if len(candidates):
        return (int(candidates[0] + trough_index), trough_index, seed_threshold, '首次达到播种阈值回退')
    return (trough_index, trough_index, seed_threshold, '谷值回退')

def timing_find_outbreak_index(rates: np.ndarray,
    dates: pd.Series,
    peak_index: int,
    seed_index: int,
    threshold: float) -> Optional[int]:
    """
    暴发日：
    从max(2021-06-15, 播种代理日)开始搜索，
    首次连续14天不低于暴发阈值。
    """
    reference_candidates = np.flatnonzero(dates.ge(timing_REFERENCE_DATE).to_numpy())
    if len(reference_candidates) == 0:
        return None
    search_start = max(int(reference_candidates[0]), seed_index)
    n_days = timing_OUTBREAK_CONSECUTIVE_DAYS
    for start_index in range(search_start, max(search_start, peak_index - n_days + 2)):
        segment = rates[start_index:start_index + n_days]
        if len(segment) == n_days and np.all(np.isfinite(segment)) and np.all(segment >= threshold):
            return start_index
    candidates = np.flatnonzero(np.isfinite(rates[search_start:peak_index + 1]) & (rates[search_start:peak_index + 1] >= threshold))
    if len(candidates):
        return int(candidates[0] + search_start)
    return None

def timing_extract_state_timing(state_data: pd.DataFrame) -> Optional[dict]:
    data = state_data.sort_values('DATE').reset_index(drop=True)
    if len(data) < 90:
        return None
    dates = data['DATE']
    rates = data['CASE_RATE_MA7'].to_numpy(dtype=float)
    peak_mask = dates.between(timing_PEAK_SEARCH_START,
        timing_PEAK_SEARCH_END,
        inclusive='both').to_numpy() & np.isfinite(rates)
    peak_candidates = np.flatnonzero(peak_mask)
    if len(peak_candidates) < 30:
        return None
    peak_index = int(peak_candidates[np.nanargmax(rates[peak_candidates])])
    peak_rate = float(rates[peak_index])
    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None
    seed_index, trough_index, seed_threshold, seed_method = timing_find_seed_proxy_index(rates=rates,
        peak_index=peak_index)
    if seed_index is None or trough_index is None:
        return None
    outbreak_threshold = max(timing_MIN_OUTBREAK_RATE_DAILY, timing_OUTBREAK_FRACTION_OF_PEAK * peak_rate)
    outbreak_index = timing_find_outbreak_index(rates=rates,
        dates=dates,
        peak_index=peak_index,
        seed_index=seed_index,
        threshold=outbreak_threshold)
    if outbreak_index is None:
        return None
    if seed_index > outbreak_index:
        return None
    seed_date = pd.Timestamp(data.loc[seed_index, 'DATE'])
    trough_date = pd.Timestamp(data.loc[trough_index, 'DATE'])
    outbreak_date = pd.Timestamp(data.loc[outbreak_index, 'DATE'])
    peak_date = pd.Timestamp(data.loc[peak_index, 'DATE'])
    reference_index_candidates = np.flatnonzero(dates.ge(timing_REFERENCE_DATE).to_numpy())
    reference_index = int(reference_index_candidates[0]) if len(reference_index_candidates) else 0
    outbreak_left_censored = bool(outbreak_index <= reference_index and np.isfinite(rates[outbreak_index]) and (rates[outbreak_index] >= outbreak_threshold))
    if outbreak_left_censored:
        return None
    first_valid_indices = np.flatnonzero(np.isfinite(rates[:peak_index + 1]))
    first_valid_index = int(first_valid_indices[0]) if len(first_valid_indices) else 0
    seed_left_censored = bool(trough_index <= first_valid_index + 1)
    if seed_left_censored:
        return None
    outbreak_delay_days = (outbreak_date - seed_date).days
    outbreak_day_from_reference = (outbreak_date - timing_REFERENCE_DATE).days
    if outbreak_delay_days < 0:
        return None
    return {'SEED_PROXY_DATE': seed_date,
        'PREWAVE_TROUGH_DATE': trough_date,
        'OUTBREAK_DATE': outbreak_date,
        'PEAK_DATE': peak_date,
        'SEED_METHOD': seed_method,
        'SEED_THRESHOLD_PER_100K_DAY': seed_threshold,
        'OUTBREAK_THRESHOLD_PER_100K_DAY': outbreak_threshold,
        'OUTBREAK_DELAY_FROM_SEED_DAYS': outbreak_delay_days,
        'OUTBREAK_DAY_FROM_2021_06_15': outbreak_day_from_reference}

def timing_build_state_metrics(state_svi: pd.DataFrame, state_daily: pd.DataFrame) -> pd.DataFrame:
    """
    保留共同分析队列中的全部州。

    若某州因州级播种/暴发左删失等原因无法计算该指标，
    仅将相应指标记为NaN，不再改变共同州名单。
    """
    records = []
    timing_columns = ['SEED_PROXY_DATE',
        'PREWAVE_TROUGH_DATE',
        'OUTBREAK_DATE',
        'PEAK_DATE',
        'SEED_METHOD',
        'SEED_THRESHOLD_PER_100K_DAY',
        'OUTBREAK_THRESHOLD_PER_100K_DAY',
        'OUTBREAK_DELAY_FROM_SEED_DAYS',
        'OUTBREAK_DAY_FROM_2021_06_15']
    for _, svi_row in state_svi.iterrows():
        state = str(svi_row['STATE'])
        group = state_daily.loc[state_daily['STATE'].eq(state)].copy()
        timing = timing_extract_state_timing(group) if not group.empty else None
        record = {'STATE': state,
            'N_COUNTIES': int(svi_row['N_COUNTIES']),
            'SVI_MEAN': float(svi_row['SVI_MEAN']),
            'SVI_STD': float(svi_row['SVI_STD']),
            'TIMING_METRIC_AVAILABLE': timing is not None}
        if timing is None:
            for column in timing_columns:
                record[column] = pd.NaT if column.endswith('_DATE') else np.nan
            record['SEED_METHOD'] = '无法可靠识别'
        else:
            record.update(timing)
        records.append(record)
    metrics = pd.DataFrame(records)
    if len(metrics) < 8:
        raise RuntimeError(f'共同分析队列只有{len(metrics)}个州，无法稳定绘图。')
    metrics = metrics.sort_values('SVI_STD').reset_index(drop=True)
    metrics.to_csv(timing_STATE_METRICS_CSV,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return metrics


# peak: 原流程的计算函数
peak_ANALYSIS_START = pd.Timestamp('2021-06-15')

peak_ANALYSIS_END = pd.Timestamp('2021-12-31')

peak_PEAK_SEARCH_START = pd.Timestamp('2021-07-01')

peak_PEAK_SEARCH_END = pd.Timestamp('2021-11-15')

peak_MIN_COUNTIES = 10

peak_MIN_COUNTY_VALID_DAY_FRACTION = 0.5

peak_BC_SEED_MIN_INCREASE_DAILY = 1.0 / 7.0

peak_BC_SEED_FRACTION_OF_AMPLITUDE = 0.03

peak_BC_SEED_CONSECUTIVE_DAYS = 7

peak_BC_EARLY_START_DAY = 0

peak_BC_EARLY_END_DAY = 27

peak_BC_LATE_START_DAY_AFTER_PEAK = 0

peak_BC_LATE_END_DAY_AFTER_PEAK = 27

peak_MIN_STATE_POPULATION_COVERAGE = 0.9

peak_MOVING_AVERAGE_DAYS = 7

peak_ROLLING_CENTERED = True

peak_ROLLING_MIN_PERIODS = 4

peak_SEED_MIN_INCREASE_DAILY = 1.0 / 7.0

peak_SEED_FRACTION_OF_AMPLITUDE = 0.03

peak_SEED_CONSECUTIVE_DAYS = 7

peak_SEED_TROUGH_MIN_DAYS_BEFORE_PEAK = 14

peak_MIN_SEED_TO_PEAK_VALID_DAYS = 14

peak_MIN_POST_PEAK_VALID_DAYS = 7

peak_POST_PEAK_START_DAY = 0

peak_POST_PEAK_END_DAY = 27

peak_FORCE_SVI_COLUMN: Optional[str] = None

peak_NEGATIVE_DAILY_CASE_POLICY = 'nan'

peak_COUNTY_INFO_FILE = Path()

peak_ALL_COVID_FILE = Path()

peak_YEARLY_COVID_FILES = []

peak_OUTPUT_DIR = Path()

peak_MERGE_CHECK_FILE = peak_OUTPUT_DIR / '01_县级日合并检查表.csv'

peak_STATE_DAILY_FILE = peak_OUTPUT_DIR / '02_州级日病例率.csv'

peak_STATE_METRICS_FILE = peak_OUTPUT_DIR / '03_州级SVI与日波次指标.csv'

peak_US_50_STATES = {'AL',
    'AK',
    'AZ',
    'AR',
    'CA',
    'CO',
    'CT',
    'DE',
    'FL',
    'GA',
    'HI',
    'ID',
    'IL',
    'IN',
    'IA',
    'KS',
    'KY',
    'LA',
    'ME',
    'MD',
    'MA',
    'MI',
    'MN',
    'MS',
    'MO',
    'MT',
    'NE',
    'NV',
    'NH',
    'NJ',
    'NM',
    'NY',
    'NC',
    'ND',
    'OH',
    'OK',
    'OR',
    'PA',
    'RI',
    'SC',
    'SD',
    'TN',
    'TX',
    'UT',
    'VT',
    'VA',
    'WA',
    'WV',
    'WI',
    'WY'}

peak_FIPS_ALIASES = ['FIPS', 'fips', 'GEOID', 'COUNTY_FIPS', 'county_fips']

peak_STATE_ABBR_ALIASES = ['ST_ABBR', 'STATE_ABBR', 'State Abbreviation', 'ST']

peak_COUNTY_ALIASES = ['COUNTY', 'County', 'county', 'COUNTY_NAME', 'County Name']

peak_POPULATION_ALIASES = ['POPULATION_2019',
    'population_2019',
    'POPULATION',
    'population',
    'Population',
    'POPESTIMATE2019',
    'POP_2019',
    'POP',
    'pop']

peak_SVI_ALIASES = ['SVI_TOTAL',
    'RPL_THEMES',
    'SVI_OVERALL',
    'SVI',
    'SVI_THEME1',
    'RPL_THEME1',
    'svi',
    'rpl_themes']

def peak_read_csv_safely(path: Path, dtype: Optional[dict]=None) -> pd.DataFrame:
    for encoding in ('utf-8-sig', 'utf-8', 'gbk', 'latin1'):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=dtype, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'无法读取CSV：{path}')

def peak_find_column(df: pd.DataFrame, aliases: List[str], label: str) -> str:
    mapping = {str(c).strip().lower(): str(c) for c in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    raise KeyError(f'无法识别{label}字段；当前字段：{list(df.columns)}')

def peak_find_optional_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    mapping = {str(c).strip().lower(): str(c) for c in df.columns}
    for alias in aliases:
        if alias.lower() in mapping:
            return mapping[alias.lower()]
    return None

def peak_normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors='coerce').astype('Int64')
    return numeric.astype('string').str.zfill(5)

def peak_load_county_info() -> Tuple[pd.DataFrame, Dict[str, str]]:
    if not peak_COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(f'没有找到：{peak_COUNTY_INFO_FILE}')
    raw = peak_read_csv_safely(peak_COUNTY_INFO_FILE)
    fips_col = peak_find_column(raw, peak_FIPS_ALIASES, 'FIPS')
    abbr_col = peak_find_column(raw, peak_STATE_ABBR_ALIASES, '州缩写')
    pop_col = peak_find_column(raw, peak_POPULATION_ALIASES, '人口')
    county_col = peak_find_optional_column(raw, peak_COUNTY_ALIASES)
    if peak_FORCE_SVI_COLUMN is not None:
        if peak_FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(f'指定SVI字段不存在：{peak_FORCE_SVI_COLUMN}')
        svi_col = peak_FORCE_SVI_COLUMN
    else:
        svi_col = peak_find_column(raw, peak_SVI_ALIASES, 'SVI')
    selected = [fips_col, abbr_col, pop_col, svi_col]
    if county_col is not None:
        selected.append(county_col)
    info = raw[selected].rename(columns={fips_col: 'FIPS',
            abbr_col: 'STATE',
            pop_col: 'POPULATION',
            svi_col: 'SVI',
            **({county_col: 'COUNTY'} if county_col else {})}).copy()
    info['FIPS'] = peak_normalize_fips(info['FIPS'])
    info['STATE'] = info['STATE'].astype('string').str.strip().str.upper()
    info['POPULATION'] = pd.to_numeric(info['POPULATION'], errors='coerce')
    info['SVI'] = pd.to_numeric(info['SVI'], errors='coerce')
    info.loc[info['SVI'] < 0, 'SVI'] = np.nan
    info = info.loc[info['FIPS'].notna() & info['STATE'].isin(peak_US_50_STATES) & info['POPULATION'].gt(0) & info['SVI'].notna()].copy()
    info = info.sort_values('FIPS').drop_duplicates('FIPS', keep='first').reset_index(drop=True)
    detected = {'FIPS': fips_col, 'STATE': abbr_col, 'POPULATION': pop_col, 'SVI': svi_col}
    return (info, detected)

def peak_load_daily_cases() -> Tuple[pd.DataFrame, str]:
    if peak_ALL_COVID_FILE.exists():
        files = [peak_ALL_COVID_FILE]
    else:
        files = [p for p in peak_YEARLY_COVID_FILES if p.exists()]
    if not files:
        raise FileNotFoundError('没有找到us-counties.csv或us-counties-2020—2023.csv')
    parts = []
    for path in files:
        print(f'读取疫情文件：{path.name}')
        raw = peak_read_csv_safely(path, dtype={'fips': 'string'})
        required = {'date', 'fips', 'cases'}
        if not required.issubset(raw.columns):
            raise KeyError(f'{path.name}缺少字段：{required - set(raw.columns)}')
        parts.append(raw[['date', 'fips', 'cases']].copy())
    data = pd.concat(parts, ignore_index=True)
    data['DATE'] = pd.to_datetime(data['date'], errors='coerce')
    data['FIPS'] = peak_normalize_fips(data['fips'])
    data['CUMULATIVE_CASES'] = pd.to_numeric(data['cases'], errors='coerce')
    data = data.dropna(subset=['DATE', 'FIPS', 'CUMULATIVE_CASES'])
    data = data.groupby(['FIPS',
            'DATE'],
        as_index=False).agg(CUMULATIVE_CASES=('CUMULATIVE_CASES',
            'max')).sort_values(['FIPS',
            'DATE'])
    data['DAY_GAP'] = data.groupby('FIPS')['DATE'].diff().dt.days
    data['DAILY_CASES'] = data.groupby('FIPS')['CUMULATIVE_CASES'].diff()
    data.loc[data['DAY_GAP'] != 1, 'DAILY_CASES'] = np.nan
    if peak_NEGATIVE_DAILY_CASE_POLICY == 'nan':
        data.loc[data['DAILY_CASES'] < 0, 'DAILY_CASES'] = np.nan
    elif peak_NEGATIVE_DAILY_CASE_POLICY == 'zero':
        data['DAILY_CASES'] = data['DAILY_CASES'].clip(lower=0)
    else:
        raise ValueError('NEGATIVE_DAILY_CASE_POLICY只能为nan或zero')
    data = data.loc[data['DATE'].between(peak_ANALYSIS_START, peak_ANALYSIS_END, inclusive='both')].copy()
    return (data[['FIPS', 'DATE', 'DAILY_CASES']], ' + '.join((str(p) for p in files)))

def peak_prepare_county_day_panel(info: pd.DataFrame,
    daily: pd.DataFrame) -> Tuple[pd.DataFrame,
    pd.DataFrame]:
    dates = pd.date_range(peak_ANALYSIS_START, peak_ANALYSIS_END, freq='D')
    index = pd.MultiIndex.from_product([info['FIPS'].tolist(), dates], names=['FIPS', 'DATE'])
    panel = daily.set_index(['FIPS',
            'DATE'])['DAILY_CASES'].reindex(index).rename('DAILY_CASES').reset_index().merge(info,
        on='FIPS',
        how='left',
        validate='many_to_one')
    valid_fraction = panel.groupby('FIPS')['DAILY_CASES'].apply(lambda x: x.notna().mean()).rename('VALID_DAY_FRACTION').reset_index()
    info_valid = info.merge(valid_fraction, on='FIPS', how='left')
    info_valid = info_valid.loc[info_valid['VALID_DAY_FRACTION'] >= peak_MIN_COUNTY_VALID_DAY_FRACTION].copy()
    panel = panel.loc[panel['FIPS'].isin(info_valid['FIPS'])].copy()
    panel['COUNTY_RATE_PER_100K'] = panel['DAILY_CASES'] / panel['POPULATION'] * 100000.0
    panel = panel.sort_values(['FIPS', 'DATE'])
    panel['COUNTY_RATE_MA7'] = panel.groupby('FIPS')['COUNTY_RATE_PER_100K'].transform(lambda x: x.rolling(peak_MOVING_AVERAGE_DAYS,
            center=peak_ROLLING_CENTERED,
            min_periods=peak_ROLLING_MIN_PERIODS).mean())
    panel.to_csv(peak_MERGE_CHECK_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return (panel, info_valid)

def peak_build_state_tables(panel: pd.DataFrame,
    info_valid: pd.DataFrame,
    common_state_summary: pd.DataFrame) -> Tuple[pd.DataFrame,
    pd.DataFrame]:
    """
    在统一共同州中，使用全部基础有效县计算SVI和州级病例率。

    common_state_summary中的N_STAGE_COUNTIES只用于说明州为何进入分析，
    不用于限制州级病例率的县样本。
    """
    state_svi = info_valid.groupby('STATE',
        as_index=False).agg(N_COUNTIES=('FIPS',
            'nunique'),
        SVI_MEAN=('SVI',
            'mean'),
        SVI_STD=('SVI',
            lambda x: x.std(ddof=1)),
        SVI_MEDIAN=('SVI',
            'median'),
        TOTAL_POPULATION=('POPULATION',
            'sum'))
    stage_summary = common_state_summary[['STATE', 'N_STAGE_COUNTIES', 'STAGE_COUNTY_COVERAGE']].copy()
    state_svi = state_svi.merge(stage_summary, on='STATE', how='inner', validate='one_to_one')
    if len(state_svi) < 8:
        raise RuntimeError(f'共同分析州只有{len(state_svi)}个。')
    valid_states = set(state_svi['STATE'])
    work = panel.loc[panel['STATE'].isin(valid_states)].copy()
    work['VALID_POPULATION'] = np.where(work['DAILY_CASES'].notna(), work['POPULATION'], 0.0)
    work['CASES_FOR_SUM'] = work['DAILY_CASES'].fillna(0.0)
    state_daily = work.groupby(['STATE',
            'DATE'],
        as_index=False).agg(DAILY_CASES=('CASES_FOR_SUM',
            'sum'),
        POPULATION_COVERED=('VALID_POPULATION',
            'sum'),
        N_COUNTIES_DAY=('DAILY_CASES',
            'count'))
    total_pop = state_svi.set_index('STATE')['TOTAL_POPULATION']
    state_daily['TOTAL_POPULATION'] = state_daily['STATE'].map(total_pop)
    state_daily['POPULATION_COVERAGE'] = state_daily['POPULATION_COVERED'] / state_daily['TOTAL_POPULATION']
    state_daily['CASE_RATE_PER_100K_DAY'] = state_daily['DAILY_CASES'] / state_daily['POPULATION_COVERED'] * 100000.0
    state_daily.loc[state_daily['POPULATION_COVERAGE'] < peak_MIN_STATE_POPULATION_COVERAGE,
        'CASE_RATE_PER_100K_DAY'] = np.nan
    state_daily = state_daily.sort_values(['STATE', 'DATE'])
    state_daily['CASE_RATE_MA7'] = state_daily.groupby('STATE')['CASE_RATE_PER_100K_DAY'].transform(lambda x: x.rolling(peak_MOVING_AVERAGE_DAYS,
            center=peak_ROLLING_CENTERED,
            min_periods=peak_ROLLING_MIN_PERIODS).mean())
    state_daily.to_csv(peak_STATE_DAILY_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return (state_svi, state_daily)

def peak_find_seed_proxy_index(rates: np.ndarray,
    peak_index: int) -> Tuple[Optional[int],
    Optional[int],
    float,
    str]:
    """
    返回：seed_index, trough_index, seed_threshold, method。

    规则与播种校正程序一致：
    1. 在主峰前寻找波前谷值；
    2. 谷值后首次连续7天不低于播种阈值；
    3. 同时要求这7天的线性趋势为正；
    4. 若连续条件失败，则回退到首次达到阈值，最后回退到谷值。
    """
    valid_indices = np.flatnonzero(np.isfinite(rates[:peak_index + 1]))
    if len(valid_indices) < 21:
        return (None, None, np.nan, '峰前有效数据不足')
    latest_trough_index = max(int(valid_indices[0]), peak_index - peak_SEED_TROUGH_MIN_DAYS_BEFORE_PEAK)
    trough_candidates = valid_indices[valid_indices <= latest_trough_index]
    if len(trough_candidates) == 0:
        return (None, None, np.nan, '没有有效谷值候选')
    minimum_rate = np.nanmin(rates[trough_candidates])
    near_minimum = trough_candidates[np.isclose(rates[trough_candidates],
            minimum_rate,
            rtol=1e-10,
            atol=1e-10)]
    trough_index = int(near_minimum[-1])
    trough_rate = float(rates[trough_index])
    peak_rate = float(rates[peak_index])
    amplitude = max(0.0, peak_rate - trough_rate)
    seed_threshold = trough_rate + max(peak_SEED_MIN_INCREASE_DAILY,
        peak_SEED_FRACTION_OF_AMPLITUDE * amplitude)
    n_days = peak_SEED_CONSECUTIVE_DAYS
    last_start = peak_index - n_days + 1
    for start_index in range(trough_index, last_start + 1):
        segment = rates[start_index:start_index + n_days]
        if len(segment) == n_days and np.all(np.isfinite(segment)) and np.all(segment >= seed_threshold):
            slope = float(np.polyfit(np.arange(n_days, dtype=float), segment, 1)[0])
            if slope > 0:
                return (start_index, trough_index, seed_threshold, '谷值后连续7天持续上升')
    candidates = np.flatnonzero(np.isfinite(rates[trough_index:peak_index + 1]) & (rates[trough_index:peak_index + 1] >= seed_threshold))
    if len(candidates):
        return (int(candidates[0] + trough_index), trough_index, seed_threshold, '首次达到播种阈值回退')
    return (trough_index, trough_index, seed_threshold, '谷值回退')

def peak_extract_one_state_seed_peak(state_data: pd.DataFrame) -> Optional[Dict[str, object]]:
    """
    只要求州级播种代理日和主峰能够可靠识别。

    不再识别波期终点，也不因12月31日前病例率仍较高而排除州。
    峰后相对病例水平直接使用峰值后21—42天固定窗口。
    """
    data = state_data.sort_values('DATE').reset_index(drop=True)
    if len(data) < 90:
        return None
    dates = data['DATE']
    rates = data['CASE_RATE_MA7'].to_numpy(dtype=float)
    peak_mask = dates.between(peak_PEAK_SEARCH_START,
        peak_PEAK_SEARCH_END,
        inclusive='both').to_numpy() & np.isfinite(rates)
    peak_candidates = np.flatnonzero(peak_mask)
    if len(peak_candidates) < 30:
        return None
    peak_index = int(peak_candidates[np.nanargmax(rates[peak_candidates])])
    peak_rate = float(rates[peak_index])
    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None
    seed_index, trough_index, seed_threshold, seed_method = peak_find_seed_proxy_index(rates=rates,
        peak_index=peak_index)
    if seed_index is None or trough_index is None:
        return None
    first_valid_indices = np.flatnonzero(np.isfinite(rates[:peak_index + 1]))
    if len(first_valid_indices) == 0:
        return None
    first_valid_index = int(first_valid_indices[0])
    if trough_index <= first_valid_index + 1:
        return None
    seed_date = pd.Timestamp(data.loc[seed_index, 'DATE'])
    trough_date = pd.Timestamp(data.loc[trough_index, 'DATE'])
    peak_date = pd.Timestamp(data.loc[peak_index, 'DATE'])
    seed_day = int((seed_date - peak_ANALYSIS_START).days)
    time_seed_to_peak = int(peak_index - seed_index)
    growth_segment = rates[seed_index:peak_index + 1]
    growth_segment = growth_segment[np.isfinite(growth_segment)]
    if len(growth_segment) >= peak_MIN_SEED_TO_PEAK_VALID_DAYS:
        time_in_weeks = np.arange(len(growth_segment), dtype=float) / 7.0
        growth_rate = float(np.polyfit(time_in_weeks, np.log1p(growth_segment), 1)[0])
    else:
        growth_rate = np.nan
    fluctuation_segment = rates[max(0, seed_index - 7):min(len(rates), seed_index + 8)]
    fluctuation_segment = fluctuation_segment[np.isfinite(fluctuation_segment)]
    seed_fluctuation = float(np.std(fluctuation_segment, ddof=1)) if len(fluctuation_segment) >= 7 else np.nan
    post_start_index = peak_index + peak_POST_PEAK_START_DAY
    post_end_index = min(peak_index + peak_POST_PEAK_END_DAY + 1, len(rates))
    if post_start_index < post_end_index:
        post_segment = rates[post_start_index:post_end_index]
        post_segment = post_segment[np.isfinite(post_segment)]
    else:
        post_segment = np.array([], dtype=float)
    if len(post_segment) >= peak_MIN_POST_PEAK_VALID_DAYS:
        post_peak_mean = float(np.mean(post_segment))
        post_peak_relative = post_peak_mean / peak_rate
    else:
        post_peak_mean = np.nan
        post_peak_relative = np.nan
    return {'SEED_PROXY_DATE': seed_date,
        'PREWAVE_TROUGH_DATE': trough_date,
        'PEAK_DATE': peak_date,
        'SEED_METHOD': seed_method,
        'SEED_THRESHOLD_PER_100K_DAY': seed_threshold,
        'SEED_DAY_FROM_2021_06_15': seed_day,
        'TIME_SEED_TO_PEAK_DAYS': time_seed_to_peak,
        'EARLY_LOG_GROWTH_RATE_PER_WEEK': growth_rate,
        'SEED_FLUCTUATION_STD': seed_fluctuation,
        'PEAK_CASE_RATE_PER_100K_DAY': peak_rate,
        'POST_PEAK_MEAN_RATE_PER_100K_DAY': post_peak_mean,
        'POST_PEAK_RELATIVE_LEVEL': post_peak_relative}

def peak_build_state_metrics(state_svi: pd.DataFrame, state_daily: pd.DataFrame) -> pd.DataFrame:
    """
    从共同州名单出发，只保留能可靠识别州级播种代理日和主峰的州。
    不再以波期终点作为州级筛选条件。
    """
    svi_index = state_svi.set_index('STATE')
    records = []
    for state, group in state_daily.groupby('STATE'):
        metrics = peak_extract_one_state_seed_peak(group)
        if metrics is None:
            continue
        row = svi_index.loc[state]
        record = {'STATE': state,
            'N_COUNTIES': int(row['N_COUNTIES']),
            'N_STAGE_COUNTIES': int(row['N_STAGE_COUNTIES']),
            'STAGE_COUNTY_COVERAGE': float(row['STAGE_COUNTY_COVERAGE']),
            'SVI_MEAN': float(row['SVI_MEAN']),
            'SVI_STD': float(row['SVI_STD']),
            'SVI_MEDIAN': float(row['SVI_MEDIAN']),
            'TOTAL_POPULATION': float(row['TOTAL_POPULATION'])}
        record.update(metrics)
        records.append(record)
    result = pd.DataFrame(records)
    if len(result) < 8:
        raise RuntimeError(f'成功提取州级播种—峰值指标的州只有{len(result)}个。')
    result = result.sort_values('SVI_STD').reset_index(drop=True)
    result.to_csv(peak_STATE_METRICS_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return result


# county: 原流程的计算函数
county_ANALYSIS_START = pd.Timestamp('2021-06-15')

county_ANALYSIS_END = pd.Timestamp('2021-12-31')

county_PEAK_SEARCH_START = pd.Timestamp('2021-07-01')

county_PEAK_SEARCH_END = pd.Timestamp('2021-11-15')

county_MIN_COUNTIES = 10

county_MIN_COUNTY_VALID_DAY_FRACTION = 0.5

county_MIN_METRIC_COVERAGE = 0.6

county_MIN_METRIC_COUNTIES = 10

county_MIN_STATE_POPULATION_COVERAGE = 0.9

county_MOVING_AVERAGE_DAYS = 7

county_ROLLING_CENTERED = True

county_ROLLING_MIN_PERIODS = 4

county_STATE_MIN_ONSET_RATE_DAILY = 10.0 / 7.0

county_STATE_ONSET_FRACTION_OF_PEAK = 0.1

county_STATE_ONSET_CONSECUTIVE_DAYS = 14

county_STATE_END_FRACTION_OF_PEAK = 0.2

county_STATE_END_CONSECUTIVE_DAYS = 14

county_STATE_MIN_DAYS_AFTER_PEAK = 14

county_COUNTY_MIN_ONSET_RATE_DAILY = 10.0 / 7.0

county_COUNTY_ONSET_FRACTION_OF_PEAK = 0.1

county_COUNTY_ONSET_CONSECUTIVE_DAYS = 7

county_COUNTY_END_FRACTION_OF_PEAK = 0.2

county_COUNTY_END_CONSECUTIVE_DAYS = 7

county_COUNTY_MIN_DAYS_AFTER_PEAK = 7

county_MIN_GROWTH_DAYS = 14

county_MIN_DECLINE_DAYS = 14

county_FORCE_SVI_COLUMN: Optional[str] = None

county_NEGATIVE_DAILY_CASE_POLICY = 'nan'

county_COUNTY_INFO_FILE = Path()

county_COVID_FILE_CANDIDATES = []

county_OUTPUT_DIR = Path()

county_COUNTY_PANEL_FILE = county_OUTPUT_DIR / '01_县级日面板.csv'

county_STATE_WAVE_FILE = county_OUTPUT_DIR / '02_州级共同波期.csv'

county_COUNTY_METRICS_FILE = county_OUTPUT_DIR / '03_县级疫情指标.csv'

county_STATE_METRICS_FILE = county_OUTPUT_DIR / '04_州级SVI与县级疫情异质性指标.csv'

county_US_50_STATES = {'AL',
    'AK',
    'AZ',
    'AR',
    'CA',
    'CO',
    'CT',
    'DE',
    'FL',
    'GA',
    'HI',
    'ID',
    'IL',
    'IN',
    'IA',
    'KS',
    'KY',
    'LA',
    'ME',
    'MD',
    'MA',
    'MI',
    'MN',
    'MS',
    'MO',
    'MT',
    'NE',
    'NV',
    'NH',
    'NJ',
    'NM',
    'NY',
    'NC',
    'ND',
    'OH',
    'OK',
    'OR',
    'PA',
    'RI',
    'SC',
    'SD',
    'TN',
    'TX',
    'UT',
    'VT',
    'VA',
    'WA',
    'WV',
    'WI',
    'WY'}

county_FIPS_ALIASES = ['FIPS', 'fips', 'GEOID', 'COUNTY_FIPS', 'county_fips']

county_STATE_ABBR_ALIASES = ['ST_ABBR', 'STATE_ABBR', 'State Abbreviation', 'ST']

county_COUNTY_ALIASES = ['COUNTY', 'County', 'county', 'COUNTY_NAME', 'County Name']

county_POPULATION_ALIASES = ['POPULATION_2019',
    'population_2019',
    'POPULATION',
    'population',
    'Population',
    'POPESTIMATE2019',
    'POP_2019',
    'POP',
    'pop']

county_DENSITY_ALIASES = ['POP_DENSITY_KM2',
    'population_density_km2',
    'POP_DENSITY',
    'population_density',
    'DENSITY',
    'density']

county_SVI_ALIASES = ['SVI_TOTAL',
    'RPL_THEMES',
    'SVI_OVERALL',
    'SVI',
    'SVI_THEME1',
    'RPL_THEME1',
    'svi',
    'rpl_themes']

def county_read_csv_safely(path: Path,
    dtype: Optional[dict]=None,
    usecols: Optional[List[str]]=None) -> pd.DataFrame:
    for encoding in ('utf-8-sig', 'utf-8', 'gbk', 'latin1'):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=dtype, usecols=usecols, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'无法读取CSV：{path}')

def county_find_column(data: pd.DataFrame, aliases: List[str], label: str) -> str:
    column_map = {str(column).strip().lower(): str(column) for column in data.columns}
    for alias in aliases:
        if alias.lower() in column_map:
            return column_map[alias.lower()]
    raise KeyError(f'无法识别{label}字段。\n尝试过：{aliases}\n当前表头：{list(data.columns)}')

def county_find_optional_column(data: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    column_map = {str(column).strip().lower(): str(column) for column in data.columns}
    for alias in aliases:
        if alias.lower() in column_map:
            return column_map[alias.lower()]
    return None

def county_normalize_fips(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors='coerce').astype('Int64')
    return numeric.astype('string').str.zfill(5)

def county_weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.nan
    return float(np.average(values[valid], weights=weights[valid]))

def county_weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if np.sum(valid) < 2:
        return np.nan
    values = values[valid]
    weights = weights[valid]
    mean_value = np.average(values, weights=weights)
    variance = np.average((values - mean_value) ** 2, weights=weights)
    return float(np.sqrt(variance))

def county_enough_metric_count(count: int, state_counties: int) -> bool:
    required = max(county_MIN_METRIC_COUNTIES, int(np.ceil(county_MIN_METRIC_COVERAGE * state_counties)))
    return count >= required

def county_first_consecutive_index(values: np.ndarray,
    start_index: int,
    end_index: int,
    threshold: float,
    consecutive_days: int,
    relation: str) -> Optional[int]:
    """
    在[start_index, end_index]内寻找第一个连续满足阈值的区间。

    relation:
        "ge"：连续大于等于阈值
        "le"：连续小于等于阈值
    """
    last_start = end_index - consecutive_days + 1
    if last_start < start_index:
        return None
    for index in range(start_index, last_start + 1):
        segment = values[index:index + consecutive_days]
        if len(segment) != consecutive_days or not np.all(np.isfinite(segment)):
            continue
        if relation == 'ge':
            condition = np.all(segment >= threshold)
        elif relation == 'le':
            condition = np.all(segment <= threshold)
        else:
            raise ValueError("relation只能为'ge'或'le'")
        if condition:
            return index
    return None

def county_fit_log_slope_per_week(rates: np.ndarray, minimum_days: int) -> float:
    valid = np.isfinite(rates)
    rates = rates[valid]
    if len(rates) < minimum_days:
        return np.nan
    time_weeks = np.arange(len(rates), dtype=float) / 7.0
    return float(np.polyfit(time_weeks, np.log1p(rates), 1)[0])

def county_load_county_info() -> Tuple[pd.DataFrame, Dict[str, str]]:
    if not county_COUNTY_INFO_FILE.exists():
        raise FileNotFoundError(f'没有找到县信息表：\n{county_COUNTY_INFO_FILE}')
    raw = county_read_csv_safely(county_COUNTY_INFO_FILE)
    fips_column = county_find_column(raw, county_FIPS_ALIASES, '县FIPS')
    state_column = county_find_column(raw, county_STATE_ABBR_ALIASES, '州缩写')
    population_column = county_find_column(raw, county_POPULATION_ALIASES, '人口')
    county_column = county_find_optional_column(raw, county_COUNTY_ALIASES)
    density_column = county_find_optional_column(raw, county_DENSITY_ALIASES)
    if county_FORCE_SVI_COLUMN is not None:
        if county_FORCE_SVI_COLUMN not in raw.columns:
            raise KeyError(f'指定的SVI字段不存在：{county_FORCE_SVI_COLUMN}')
        svi_column = county_FORCE_SVI_COLUMN
    else:
        svi_column = county_find_column(raw, county_SVI_ALIASES, 'SVI')
    selected_columns = [fips_column, state_column, population_column, svi_column]
    if county_column is not None:
        selected_columns.append(county_column)
    if density_column is not None:
        selected_columns.append(density_column)
    rename_map = {fips_column: 'FIPS',
        state_column: 'STATE',
        population_column: 'POPULATION',
        svi_column: 'SVI'}
    if county_column is not None:
        rename_map[county_column] = 'COUNTY_NAME'
    if density_column is not None:
        rename_map[density_column] = 'POP_DENSITY_KM2'
    info = raw[selected_columns].rename(columns=rename_map).copy()
    info['FIPS'] = county_normalize_fips(info['FIPS'])
    info['STATE'] = info['STATE'].astype('string').str.strip().str.upper()
    info['POPULATION'] = pd.to_numeric(info['POPULATION'], errors='coerce')
    info['SVI'] = pd.to_numeric(info['SVI'], errors='coerce')
    info.loc[info['SVI'] < 0, 'SVI'] = np.nan
    if 'POP_DENSITY_KM2' in info.columns:
        info['POP_DENSITY_KM2'] = pd.to_numeric(info['POP_DENSITY_KM2'], errors='coerce')
    info = info.loc[info['FIPS'].notna() & info['STATE'].isin(county_US_50_STATES) & info['POPULATION'].gt(0) & info['SVI'].notna()].copy()
    info = info.sort_values('FIPS').drop_duplicates('FIPS', keep='first').reset_index(drop=True)
    detected = {'FIPS': fips_column,
        'STATE': state_column,
        'POPULATION': population_column,
        'SVI': svi_column,
        'DENSITY': density_column if density_column is not None else '未识别'}
    return (info, detected)

def county_choose_covid_file() -> Path:
    for path in county_COVID_FILE_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError('没有找到疫情文件。\n需要日原数据/us-counties-2021.csv或日原数据/us-counties.csv。')

def county_load_daily_cases() -> Tuple[pd.DataFrame, Path]:
    covid_file = county_choose_covid_file()
    print(f'读取疫情文件：{covid_file}')
    raw = county_read_csv_safely(covid_file, dtype={'fips': 'string'}, usecols=['date', 'fips', 'cases'])
    raw['DATE'] = pd.to_datetime(raw['date'], errors='coerce')
    raw['FIPS'] = county_normalize_fips(raw['fips'])
    raw['CUMULATIVE_CASES'] = pd.to_numeric(raw['cases'], errors='coerce')
    raw = raw.dropna(subset=['DATE', 'FIPS', 'CUMULATIVE_CASES'])
    load_start = county_ANALYSIS_START - pd.Timedelta(days=1)
    raw = raw.loc[raw['DATE'].between(load_start, county_ANALYSIS_END, inclusive='both')].copy()
    daily = raw.groupby(['FIPS',
            'DATE'],
        as_index=False).agg(CUMULATIVE_CASES=('CUMULATIVE_CASES',
            'max')).sort_values(['FIPS',
            'DATE'])
    daily['DAY_GAP'] = daily.groupby('FIPS')['DATE'].diff().dt.days
    daily['DAILY_CASES'] = daily.groupby('FIPS')['CUMULATIVE_CASES'].diff()
    daily.loc[daily['DAY_GAP'] != 1, 'DAILY_CASES'] = np.nan
    if county_NEGATIVE_DAILY_CASE_POLICY == 'nan':
        daily.loc[daily['DAILY_CASES'] < 0, 'DAILY_CASES'] = np.nan
    elif county_NEGATIVE_DAILY_CASE_POLICY == 'zero':
        daily['DAILY_CASES'] = daily['DAILY_CASES'].clip(lower=0)
    else:
        raise ValueError("NEGATIVE_DAILY_CASE_POLICY只能为'nan'或'zero'")
    daily = daily.loc[daily['DATE'].between(county_ANALYSIS_START,
            county_ANALYSIS_END,
            inclusive='both')].copy()
    return (daily[['FIPS', 'DATE', 'DAILY_CASES']], covid_file)

def county_build_county_day_panel(info: pd.DataFrame,
    daily: pd.DataFrame) -> Tuple[pd.DataFrame,
    pd.DataFrame]:
    dates = pd.date_range(county_ANALYSIS_START, county_ANALYSIS_END, freq='D')
    full_index = pd.MultiIndex.from_product([info['FIPS'].tolist(), dates], names=['FIPS', 'DATE'])
    panel = daily.set_index(['FIPS',
            'DATE'])['DAILY_CASES'].reindex(full_index).rename('DAILY_CASES').reset_index().merge(info,
        on='FIPS',
        how='left',
        validate='many_to_one')
    valid_fraction = panel.groupby('FIPS',
        as_index=False).agg(VALID_DAY_FRACTION=('DAILY_CASES',
            lambda values: values.notna().mean()))
    valid_info = info.merge(valid_fraction, on='FIPS', how='left')
    valid_info = valid_info.loc[valid_info['VALID_DAY_FRACTION'].ge(county_MIN_COUNTY_VALID_DAY_FRACTION)].copy()
    panel = panel.loc[panel['FIPS'].isin(valid_info['FIPS'])].copy()
    panel = panel.sort_values(['FIPS', 'DATE'])
    panel['COUNTY_RATE_PER_100K_DAY'] = panel['DAILY_CASES'] / panel['POPULATION'] * 100000.0
    panel['COUNTY_RATE_MA7'] = panel.groupby('FIPS')['COUNTY_RATE_PER_100K_DAY'].transform(lambda values: values.rolling(window=county_MOVING_AVERAGE_DAYS,
            center=county_ROLLING_CENTERED,
            min_periods=county_ROLLING_MIN_PERIODS).mean())
    panel.to_csv(county_COUNTY_PANEL_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return (panel, valid_info)

def county_build_state_daily(panel: pd.DataFrame, valid_info: pd.DataFrame) -> pd.DataFrame:
    state_population = valid_info.groupby('STATE')['POPULATION'].sum()
    work = panel.copy()
    work['VALID_POPULATION'] = np.where(work['DAILY_CASES'].notna(), work['POPULATION'], 0.0)
    work['CASES_FOR_SUM'] = work['DAILY_CASES'].fillna(0.0)
    state_daily = work.groupby(['STATE',
            'DATE'],
        as_index=False).agg(DAILY_CASES=('CASES_FOR_SUM',
            'sum'),
        POPULATION_COVERED=('VALID_POPULATION',
            'sum'),
        N_COUNTIES_DAY=('DAILY_CASES',
            'count'))
    state_daily['TOTAL_POPULATION'] = state_daily['STATE'].map(state_population)
    state_daily['POPULATION_COVERAGE'] = state_daily['POPULATION_COVERED'] / state_daily['TOTAL_POPULATION']
    state_daily['STATE_RATE_PER_100K_DAY'] = state_daily['DAILY_CASES'] / state_daily['POPULATION_COVERED'] * 100000.0
    state_daily.loc[state_daily['POPULATION_COVERAGE'].lt(county_MIN_STATE_POPULATION_COVERAGE),
        'STATE_RATE_PER_100K_DAY'] = np.nan
    state_daily = state_daily.sort_values(['STATE', 'DATE'])
    state_daily['STATE_RATE_MA7'] = state_daily.groupby('STATE')['STATE_RATE_PER_100K_DAY'].transform(lambda values: values.rolling(window=county_MOVING_AVERAGE_DAYS,
            center=county_ROLLING_CENTERED,
            min_periods=county_ROLLING_MIN_PERIODS).mean())
    return state_daily

def county_detect_one_state_wave(state_data: pd.DataFrame) -> Optional[Dict[str, object]]:
    data = state_data.sort_values('DATE').reset_index(drop=True)
    rates = data['STATE_RATE_MA7'].to_numpy(dtype=float)
    peak_candidates = np.flatnonzero(data['DATE'].between(county_PEAK_SEARCH_START,
            county_PEAK_SEARCH_END,
            inclusive='both').to_numpy() & np.isfinite(rates))
    if len(peak_candidates) < 30:
        return None
    peak_index = int(peak_candidates[np.nanargmax(rates[peak_candidates])])
    peak_rate = float(rates[peak_index])
    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None
    onset_threshold = max(county_STATE_MIN_ONSET_RATE_DAILY, county_STATE_ONSET_FRACTION_OF_PEAK * peak_rate)
    onset_index = county_first_consecutive_index(rates,
        start_index=0,
        end_index=peak_index,
        threshold=onset_threshold,
        consecutive_days=county_STATE_ONSET_CONSECUTIVE_DAYS,
        relation='ge')
    if onset_index is None:
        candidates = np.flatnonzero(np.isfinite(rates[:peak_index + 1]) & (rates[:peak_index + 1] >= onset_threshold))
        if len(candidates) == 0:
            return None
        onset_index = int(candidates[0])
    first_valid = np.flatnonzero(np.isfinite(rates[:peak_index + 1]))
    first_valid_index = int(first_valid[0]) if len(first_valid) else 0
    left_censored = bool(onset_index <= first_valid_index and rates[onset_index] >= onset_threshold)
    end_threshold = max(county_STATE_MIN_ONSET_RATE_DAILY, county_STATE_END_FRACTION_OF_PEAK * peak_rate)
    end_search_start = min(peak_index + county_STATE_MIN_DAYS_AFTER_PEAK, len(rates) - 1)
    end_index = county_first_consecutive_index(rates,
        start_index=end_search_start,
        end_index=len(rates) - 1,
        threshold=end_threshold,
        consecutive_days=county_STATE_END_CONSECUTIVE_DAYS,
        relation='le')
    end_method = '连续低于终点阈值'
    if end_index is None:
        valid_after_peak = np.flatnonzero(np.isfinite(rates[end_search_start:]))
        if len(valid_after_peak) == 0:
            return None
        valid_after_peak = valid_after_peak + end_search_start
        end_index = int(valid_after_peak[np.nanargmin(rates[valid_after_peak])])
        end_method = '峰后最低点回退'
    if end_index <= peak_index:
        return None
    return {'STATE': str(data.loc[0,
                'STATE']),
        'WAVE_START_DATE': pd.Timestamp(data.loc[onset_index,
                'DATE']),
        'WAVE_PEAK_DATE': pd.Timestamp(data.loc[peak_index,
                'DATE']),
        'WAVE_END_DATE': pd.Timestamp(data.loc[end_index,
                'DATE']),
        'STATE_PEAK_RATE': peak_rate,
        'STATE_ONSET_THRESHOLD': onset_threshold,
        'STATE_END_THRESHOLD': end_threshold,
        'STATE_ONSET_LEFT_CENSORED': left_censored,
        'STATE_WAVE_END_METHOD': end_method}

def county_detect_state_waves(state_daily: pd.DataFrame, valid_info: pd.DataFrame) -> pd.DataFrame:
    county_counts = valid_info.groupby('STATE')['FIPS'].nunique()
    valid_states = set(county_counts.loc[county_counts.ge(county_MIN_COUNTIES)].index)
    records: List[Dict[str, object]] = []
    for state, group in state_daily.loc[state_daily['STATE'].isin(valid_states)].groupby('STATE'):
        result = county_detect_one_state_wave(group)
        if result is not None:
            result['N_VALID_COUNTIES'] = int(county_counts[state])
            records.append(result)
    waves = pd.DataFrame(records)
    if len(waves) < 8:
        raise RuntimeError(f'成功识别共同波期的州只有{len(waves)}个。')
    waves = waves.sort_values('STATE').reset_index(drop=True)
    waves.to_csv(county_STATE_WAVE_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return waves

def county_extract_one_county_metrics(county_data: pd.DataFrame,
    wave_start: pd.Timestamp,
    wave_end: pd.Timestamp) -> Optional[Dict[str,
        object]]:
    data = county_data.loc[county_data['DATE'].between(wave_start,
            wave_end,
            inclusive='both')].sort_values('DATE').reset_index(drop=True)
    if len(data) < 30:
        return None
    rates = data['COUNTY_RATE_MA7'].to_numpy(dtype=float)
    valid_fraction = float(np.isfinite(rates).mean())
    if valid_fraction < county_MIN_METRIC_COVERAGE:
        return None
    valid_indices = np.flatnonzero(np.isfinite(rates))
    if len(valid_indices) < 20:
        return None
    peak_index = int(valid_indices[np.nanargmax(rates[valid_indices])])
    peak_rate = float(rates[peak_index])
    if not np.isfinite(peak_rate) or peak_rate <= 0:
        return None
    onset_threshold = max(county_COUNTY_MIN_ONSET_RATE_DAILY,
        county_COUNTY_ONSET_FRACTION_OF_PEAK * peak_rate)
    onset_index = county_first_consecutive_index(rates,
        start_index=0,
        end_index=peak_index,
        threshold=onset_threshold,
        consecutive_days=county_COUNTY_ONSET_CONSECUTIVE_DAYS,
        relation='ge')
    if onset_index is None:
        onset_candidates = np.flatnonzero(np.isfinite(rates[:peak_index + 1]) & (rates[:peak_index + 1] >= onset_threshold))
        if len(onset_candidates) == 0:
            onset_index = None
        else:
            onset_index = int(onset_candidates[0])
    first_valid_index = int(valid_indices[0])
    onset_left_censored = bool(onset_index is not None and onset_index <= first_valid_index and (rates[onset_index] >= onset_threshold))
    end_threshold = max(county_COUNTY_MIN_ONSET_RATE_DAILY, county_COUNTY_END_FRACTION_OF_PEAK * peak_rate)
    end_search_start = min(peak_index + county_COUNTY_MIN_DAYS_AFTER_PEAK, len(rates) - 1)
    end_index = county_first_consecutive_index(rates,
        start_index=end_search_start,
        end_index=len(rates) - 1,
        threshold=end_threshold,
        consecutive_days=county_COUNTY_END_CONSECUTIVE_DAYS,
        relation='le')
    end_right_censored = end_index is None
    onset_date = pd.Timestamp(data.loc[onset_index, 'DATE']) if onset_index is not None else pd.NaT
    peak_date = pd.Timestamp(data.loc[peak_index, 'DATE'])
    end_date = pd.Timestamp(data.loc[end_index, 'DATE']) if end_index is not None else pd.NaT
    if onset_index is not None and (not onset_left_censored) and (peak_index > onset_index):
        growth_rate = county_fit_log_slope_per_week(rates[onset_index:peak_index + 1], county_MIN_GROWTH_DAYS)
    else:
        growth_rate = np.nan
    if end_index is not None and end_index > peak_index:
        decline_slope = county_fit_log_slope_per_week(rates[peak_index:end_index + 1],
            county_MIN_DECLINE_DAYS)
        decline_rate = -decline_slope if np.isfinite(decline_slope) else np.nan
    else:
        decline_rate = np.nan
    auc_rate = float(np.nansum(rates))
    return {'STATE': str(data.loc[0,
                'STATE']),
        'FIPS': str(data.loc[0,
                'FIPS']),
        'COUNTY_NAME': str(data.loc[0,
                'COUNTY_NAME']) if 'COUNTY_NAME' in data.columns else '',
        'POPULATION': float(data.loc[0,
                'POPULATION']),
        'SVI': float(data.loc[0,
                'SVI']),
        'VALID_RATE_FRACTION_IN_WAVE': valid_fraction,
        'COUNTY_ONSET_DATE': onset_date,
        'COUNTY_PEAK_DATE': peak_date,
        'COUNTY_END_DATE': end_date,
        'ONSET_LEFT_CENSORED': onset_left_censored,
        'END_RIGHT_CENSORED': end_right_censored,
        'ONSET_THRESHOLD': onset_threshold,
        'END_THRESHOLD': end_threshold,
        'PEAK_RATE_PER_100K_DAY': peak_rate,
        'EARLY_LOG_GROWTH_PER_WEEK': growth_rate,
        'DECLINE_RATE_PER_WEEK': decline_rate,
        'AUC_RATE_PER_100K': auc_rate}

def county_build_county_metrics(panel: pd.DataFrame, state_waves: pd.DataFrame) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    wave_index = state_waves.set_index('STATE')
    for state, state_panel in panel.loc[panel['STATE'].isin(wave_index.index)].groupby('STATE'):
        wave = wave_index.loc[state]
        wave_start = pd.Timestamp(wave['WAVE_START_DATE'])
        wave_end = pd.Timestamp(wave['WAVE_END_DATE'])
        print(f'提取{state}县级指标：{wave_start.date()}—{wave_end.date()}')
        for _, county_data in state_panel.groupby('FIPS'):
            result = county_extract_one_county_metrics(county_data, wave_start, wave_end)
            if result is not None:
                result['STATE_WAVE_START_DATE'] = wave_start
                result['STATE_WAVE_PEAK_DATE'] = pd.Timestamp(wave['WAVE_PEAK_DATE'])
                result['STATE_WAVE_END_DATE'] = wave_end
                records.append(result)
    county_metrics = pd.DataFrame(records)
    if county_metrics.empty:
        raise RuntimeError('没有成功提取任何县级疫情指标。')
    county_metrics.to_csv(county_COUNTY_METRICS_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return county_metrics

def county_assign_svi_quintiles(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    if len(result) < 5:
        result['SVI_GROUP'] = pd.NA
        return result
    rank = result['SVI'].rank(method='first')
    result['SVI_GROUP'] = pd.qcut(rank, q=5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5']).astype('string')
    return result

def county_q5_q1_gap(data: pd.DataFrame, column: str) -> float:
    valid = data[['SVI_GROUP', column]].dropna()
    q1 = valid.loc[valid['SVI_GROUP'].eq('Q1'), column]
    q5 = valid.loc[valid['SVI_GROUP'].eq('Q5'), column]
    if len(q1) < 2 or len(q5) < 2:
        return np.nan
    return float(q5.median() - q1.median())

def county_build_state_heterogeneity_metrics(valid_info: pd.DataFrame,
    county_metrics: pd.DataFrame,
    state_waves: pd.DataFrame) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    wave_index = state_waves.set_index('STATE')
    for state in sorted(set(valid_info['STATE']) & set(wave_index.index)):
        state_info = valid_info.loc[valid_info['STATE'].eq(state)].copy()
        n_counties = int(state_info['FIPS'].nunique())
        if n_counties < county_MIN_COUNTIES:
            continue
        metrics = county_metrics.loc[county_metrics['STATE'].eq(state)].copy()
        metrics = county_assign_svi_quintiles(metrics)
        svi_values = state_info['SVI'].to_numpy(dtype=float)
        populations = state_info['POPULATION'].to_numpy(dtype=float)
        record: Dict[str,
            object] = {'STATE': state,
            'N_VALID_COUNTIES': n_counties,
            'N_COUNTIES_WITH_METRICS': int(metrics['FIPS'].nunique()),
            'METRIC_COUNTY_COVERAGE': metrics['FIPS'].nunique() / n_counties,
            'SVI_MEAN': float(np.nanmean(svi_values)),
            'SVI_STD': float(np.nanstd(svi_values,
                    ddof=1)),
            'SVI_IQR': float(np.nanquantile(svi_values,
                    0.75) - np.nanquantile(svi_values,
                    0.25)),
            'SVI_WEIGHTED_MEAN': county_weighted_mean(svi_values,
                populations),
            'SVI_WEIGHTED_STD': county_weighted_std(svi_values,
                populations),
            'TOTAL_POPULATION': float(np.nansum(populations)),
            'STATE_WAVE_START_DATE': wave_index.loc[state,
                'WAVE_START_DATE'],
            'STATE_WAVE_PEAK_DATE': wave_index.loc[state,
                'WAVE_PEAK_DATE'],
            'STATE_WAVE_END_DATE': wave_index.loc[state,
                'WAVE_END_DATE']}
        if 'POP_DENSITY_KM2' in state_info.columns:
            record['POP_DENSITY_KM2_MEAN'] = county_weighted_mean(state_info['POP_DENSITY_KM2'].to_numpy(dtype=float),
                populations)
        onset = metrics.loc[metrics['COUNTY_ONSET_DATE'].notna() & ~metrics['ONSET_LEFT_CENSORED'].fillna(True)].copy()
        onset_count = len(onset)
        record['N_COUNTIES_ONSET'] = onset_count
        if county_enough_metric_count(onset_count, n_counties):
            onset_days = (pd.to_datetime(onset['COUNTY_ONSET_DATE']) - pd.Timestamp(wave_index.loc[state,
                        'WAVE_START_DATE'])).dt.days.astype(float)
            record['COUNTY_ONSET_STD_DAYS'] = float(onset_days.std(ddof=1))
            record['COUNTY_ONSET_IQR_DAYS'] = float(onset_days.quantile(0.75) - onset_days.quantile(0.25))
            t10 = float(onset_days.quantile(0.1))
            t50 = float(onset_days.quantile(0.5))
            t90 = float(onset_days.quantile(0.9))
            record['T10_DAYS'] = t10
            record['T50_DAYS'] = t50
            record['T90_DAYS'] = t90
            record['T90_MINUS_T10_DAYS'] = t90 - t10
        else:
            record['COUNTY_ONSET_STD_DAYS'] = np.nan
            record['COUNTY_ONSET_IQR_DAYS'] = np.nan
            record['T10_DAYS'] = np.nan
            record['T50_DAYS'] = np.nan
            record['T90_DAYS'] = np.nan
            record['T90_MINUS_T10_DAYS'] = np.nan
        growth = metrics['EARLY_LOG_GROWTH_PER_WEEK'].dropna()
        record['N_COUNTIES_GROWTH'] = len(growth)
        record['COUNTY_GROWTH_STD'] = float(growth.std(ddof=1)) if county_enough_metric_count(len(growth),
            n_counties) else np.nan
        peak = metrics.loc[metrics['COUNTY_PEAK_DATE'].notna() & metrics['PEAK_RATE_PER_100K_DAY'].notna()].copy()
        peak_count = len(peak)
        record['N_COUNTIES_PEAK'] = peak_count
        if county_enough_metric_count(peak_count, n_counties):
            peak_days = (pd.to_datetime(peak['COUNTY_PEAK_DATE']) - pd.Timestamp(wave_index.loc[state,
                        'WAVE_START_DATE'])).dt.days.astype(float)
            peak_rates = peak['PEAK_RATE_PER_100K_DAY'].astype(float)
            peak_mean = float(peak_rates.mean())
            peak_std = float(peak_rates.std(ddof=1))
            record['COUNTY_PEAK_DATE_STD_DAYS'] = float(peak_days.std(ddof=1))
            record['COUNTY_PEAK_RATE_MEAN'] = peak_mean
            record['COUNTY_PEAK_RATE_STD'] = peak_std
            record['COUNTY_PEAK_RATE_CV'] = peak_std / peak_mean if peak_mean > 0 else np.nan
            record['COUNTY_PEAK_RATE_IQR'] = float(peak_rates.quantile(0.75) - peak_rates.quantile(0.25))
        else:
            record['COUNTY_PEAK_DATE_STD_DAYS'] = np.nan
            record['COUNTY_PEAK_RATE_MEAN'] = np.nan
            record['COUNTY_PEAK_RATE_STD'] = np.nan
            record['COUNTY_PEAK_RATE_CV'] = np.nan
            record['COUNTY_PEAK_RATE_IQR'] = np.nan
        end_data = metrics.loc[metrics['COUNTY_END_DATE'].notna() & ~metrics['END_RIGHT_CENSORED'].fillna(True)].copy()
        end_count = len(end_data)
        record['N_COUNTIES_END'] = end_count
        if county_enough_metric_count(end_count, n_counties):
            end_days = (pd.to_datetime(end_data['COUNTY_END_DATE']) - pd.Timestamp(wave_index.loc[state,
                        'WAVE_START_DATE'])).dt.days.astype(float)
            record['COUNTY_END_STD_DAYS'] = float(end_days.std(ddof=1))
            record['COUNTY_END_IQR_DAYS'] = float(end_days.quantile(0.75) - end_days.quantile(0.25))
        else:
            record['COUNTY_END_STD_DAYS'] = np.nan
            record['COUNTY_END_IQR_DAYS'] = np.nan
        decline = metrics['DECLINE_RATE_PER_WEEK'].dropna()
        record['N_COUNTIES_DECLINE'] = len(decline)
        record['COUNTY_DECLINE_STD'] = float(decline.std(ddof=1)) if county_enough_metric_count(len(decline),
            n_counties) else np.nan
        if 'SVI_GROUP' in metrics.columns:
            onset_gap_data = metrics.loc[metrics['COUNTY_ONSET_DATE'].notna() & ~metrics['ONSET_LEFT_CENSORED'].fillna(True)].copy()
            if not onset_gap_data.empty:
                onset_gap_data['ONSET_DAY'] = (pd.to_datetime(onset_gap_data['COUNTY_ONSET_DATE']) - pd.Timestamp(wave_index.loc[state,
                            'WAVE_START_DATE'])).dt.days
                record['Q5_Q1_ONSET_GAP_DAYS'] = county_q5_q1_gap(onset_gap_data, 'ONSET_DAY')
            else:
                record['Q5_Q1_ONSET_GAP_DAYS'] = np.nan
            record['Q5_Q1_GROWTH_GAP'] = county_q5_q1_gap(metrics, 'EARLY_LOG_GROWTH_PER_WEEK')
            record['Q5_Q1_PEAK_RATE_GAP'] = county_q5_q1_gap(metrics, 'PEAK_RATE_PER_100K_DAY')
            record['Q5_Q1_AUC_GAP'] = county_q5_q1_gap(metrics, 'AUC_RATE_PER_100K')
            end_gap_data = metrics.loc[metrics['COUNTY_END_DATE'].notna() & ~metrics['END_RIGHT_CENSORED'].fillna(True)].copy()
            if not end_gap_data.empty:
                end_gap_data['END_DAY'] = (pd.to_datetime(end_gap_data['COUNTY_END_DATE']) - pd.Timestamp(wave_index.loc[state,
                            'WAVE_START_DATE'])).dt.days
                record['Q5_Q1_END_GAP_DAYS'] = county_q5_q1_gap(end_gap_data, 'END_DAY')
            else:
                record['Q5_Q1_END_GAP_DAYS'] = np.nan
        records.append(record)
    state_metrics = pd.DataFrame(records)
    if len(state_metrics) < 8:
        raise RuntimeError(f'成功汇总州级指标的州只有{len(state_metrics)}个。')
    state_metrics = state_metrics.sort_values('SVI_STD').reset_index(drop=True)
    state_metrics.to_csv(county_STATE_METRICS_FILE,
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d',
        float_format='%.8f')
    return state_metrics


# metrics: 原流程的计算函数
metrics_CSV_DIR = Path()

def metrics_compute_date_std_days(values: Sequence[pd.Timestamp]) -> float:
    dates = pd.to_datetime(pd.Series(values), errors='coerce').dropna()
    if len(dates) < 2:
        return np.nan
    ordinal = (dates - pd.Timestamp('2021-06-15')).dt.days.to_numpy(dtype=float)
    if len(ordinal) < 2:
        return np.nan
    return float(np.std(ordinal, ddof=1))

def metrics_compute_bc_metrics() -> Tuple[pd.DataFrame, pd.DataFrame]:
    print('\n[1/4] 计算 B/C 指标（县级播种后与峰值后平均病例率）...')
    county_info, _ = bc_load_county_info()
    daily_cases = bc_load_daily_cases()
    panel, valid_info = bc_prepare_county_day_panel(county_info, daily_cases)
    config = cohort_UnifiedScreeningConfig(peak_search_start=bc_PEAK_SEARCH_START,
        peak_search_end=bc_PEAK_SEARCH_END,
        min_stage_counties=bc_MIN_COUNTIES,
        seed_min_increase_daily=bc_SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=bc_SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=bc_SEED_CONSECUTIVE_DAYS,
        early_start_day=bc_EARLY_START_DAY,
        early_end_day=bc_EARLY_END_DAY,
        late_start_day_after_peak=bc_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=bc_LATE_END_DAY_AFTER_PEAK)
    cohort = cohort_build_unified_state_cohort(panel=panel,
        valid_info=valid_info,
        rate_column='CASE_RATE_MA7',
        config=config)
    county_metrics = cohort.stage_county.rename(columns={'COMMON_EARLY_MEAN_RATE': bc_EARLY_METRIC_COL,
            'COMMON_LATE_MEAN_RATE': bc_LATE_METRIC_COL}).copy()
    state_metrics = bc_build_state_metrics(cohort.valid_info, county_metrics).copy()
    state_metrics.to_csv(metrics_CSV_DIR / '01_BC州级指标.csv', index=False, encoding='utf-8-sig')
    county_metrics.to_csv(metrics_CSV_DIR / '01_BC县级阶段指标.csv', index=False, encoding='utf-8-sig')
    seed_state_base = cohort.valid_info.groupby('STATE',
        as_index=False).agg(N_VALID_COUNTIES=('FIPS',
            'nunique'),
        SVI_MEAN=('SVI',
            'mean'),
        SVI_STD=('SVI',
            lambda s: s.std(ddof=1)))
    seed_records: List[Dict[str, object]] = []
    for state, group in county_metrics.groupby('STATE'):
        seed_std = metrics_compute_date_std_days(group['SEED_PROXY_DATE'])
        seed_records.append({'STATE': state,
                'N_SEED_COUNTIES': int(group['FIPS'].nunique()),
                'COUNTY_SEED_DATE_STD_DAYS': seed_std})
    seed_std_metrics = seed_state_base.merge(pd.DataFrame(seed_records),
        on='STATE',
        how='inner').dropna(subset=['COUNTY_SEED_DATE_STD_DAYS'])
    seed_std_metrics = seed_std_metrics.sort_values('SVI_STD').reset_index(drop=True)
    seed_std_metrics.to_csv(metrics_CSV_DIR / '01_县级播种日期标准差_州级汇总.csv', index=False, encoding='utf-8-sig')
    return (state_metrics, seed_std_metrics)

def metrics_compute_timing_metrics() -> pd.DataFrame:
    print('\n[2/4] 计算播种校正暴发时间指标...')
    county_info, _ = timing_load_county_info()
    daily_cases = timing_load_daily_cases()
    panel, valid_info = timing_prepare_county_day_panel(county_info, daily_cases)
    config = cohort_UnifiedScreeningConfig(peak_search_start=timing_PEAK_SEARCH_START,
        peak_search_end=timing_PEAK_SEARCH_END,
        min_stage_counties=timing_MIN_COUNTIES,
        seed_min_increase_daily=timing_SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=timing_SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=timing_SEED_CONSECUTIVE_DAYS,
        early_start_day=timing_COMMON_EARLY_START_DAY,
        early_end_day=timing_COMMON_EARLY_END_DAY,
        late_start_day_after_peak=timing_COMMON_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=timing_COMMON_LATE_END_DAY_AFTER_PEAK)
    cohort = cohort_build_unified_state_cohort(panel=panel,
        valid_info=valid_info,
        rate_column='CASE_RATE_MA7',
        config=config)
    state_svi, state_daily = timing_build_state_tables(cohort.valid_panel, cohort.valid_info)
    metrics = timing_build_state_metrics(state_svi, state_daily).copy()
    metrics.to_csv(metrics_CSV_DIR / '02_州级播种校正暴发指标.csv', index=False, encoding='utf-8-sig')
    return metrics

def metrics_compute_seedpeak_metrics() -> pd.DataFrame:
    print('\n[3/4] 计算州级播种代理日指标...')
    county_info, _ = peak_load_county_info()
    daily_cases, _ = peak_load_daily_cases()
    panel, valid_info = peak_prepare_county_day_panel(county_info, daily_cases)
    config = cohort_UnifiedScreeningConfig(peak_search_start=peak_PEAK_SEARCH_START,
        peak_search_end=peak_PEAK_SEARCH_END,
        min_stage_counties=peak_MIN_COUNTIES,
        seed_min_increase_daily=peak_BC_SEED_MIN_INCREASE_DAILY,
        seed_fraction_of_amplitude=peak_BC_SEED_FRACTION_OF_AMPLITUDE,
        seed_consecutive_days=peak_BC_SEED_CONSECUTIVE_DAYS,
        early_start_day=peak_BC_EARLY_START_DAY,
        early_end_day=peak_BC_EARLY_END_DAY,
        late_start_day_after_peak=peak_BC_LATE_START_DAY_AFTER_PEAK,
        late_end_day_after_peak=peak_BC_LATE_END_DAY_AFTER_PEAK)
    cohort = cohort_build_unified_state_cohort(panel=panel,
        valid_info=valid_info,
        rate_column='COUNTY_RATE_MA7',
        config=config)
    state_svi, state_daily = peak_build_state_tables(panel=cohort.valid_panel,
        info_valid=cohort.valid_info,
        common_state_summary=cohort.state_summary)
    metrics = peak_build_state_metrics(state_svi, state_daily).copy()
    metrics.to_csv(metrics_CSV_DIR / '03_州级播种峰值指标.csv', index=False, encoding='utf-8-sig')
    return metrics


# extra: 原流程的计算函数
extra_COUNTY_OUTBREAK_CONSECUTIVE_DAYS = 14

def extra__find_county_outbreak_date(county_data: pd.DataFrame,
    wave_start: pd.Timestamp,
    wave_end: pd.Timestamp,
    peak_date: pd.Timestamp,
    peak_rate: float) -> Tuple[pd.Timestamp,
    float,
    str]:
    """在县级共同波期内识别严格的县级暴发日。"""
    data = county_data.loc[county_data['DATE'].between(wave_start,
            wave_end,
            inclusive='both')].sort_values('DATE').reset_index(drop=True).copy()
    if data.empty or 'COUNTY_RATE_MA7' not in data.columns:
        return (pd.NaT, np.nan, '缺少县级病例率曲线')
    data['DATE'] = pd.to_datetime(data['DATE'], errors='coerce')
    rates = pd.to_numeric(data['COUNTY_RATE_MA7'], errors='coerce').to_numpy(dtype=float)
    peak_date = pd.Timestamp(peak_date)
    peak_matches = np.flatnonzero(data['DATE'].eq(peak_date).to_numpy())
    if len(peak_matches) == 0:
        return (pd.NaT, np.nan, '县级峰值日不在共同波期曲线中')
    peak_index = int(peak_matches[0])
    absolute_threshold = float(identity(county_COUNTY_MIN_ONSET_RATE_DAILY))
    fraction_of_peak = float(identity(county_COUNTY_ONSET_FRACTION_OF_PEAK))
    threshold = max(absolute_threshold, fraction_of_peak * float(peak_rate))
    finder = identity(county_first_consecutive_index)
    if callable(finder):
        outbreak_index = finder(rates,
            start_index=0,
            end_index=peak_index,
            threshold=threshold,
            consecutive_days=extra_COUNTY_OUTBREAK_CONSECUTIVE_DAYS,
            relation='ge')
    else:
        outbreak_index = None
        last_start = peak_index - extra_COUNTY_OUTBREAK_CONSECUTIVE_DAYS + 1
        for index in range(0, max(-1, last_start) + 1):
            segment = rates[index:index + extra_COUNTY_OUTBREAK_CONSECUTIVE_DAYS]
            if len(segment) == extra_COUNTY_OUTBREAK_CONSECUTIVE_DAYS and np.all(np.isfinite(segment)) and np.all(segment >= threshold):
                outbreak_index = index
                break
    if outbreak_index is None:
        return (pd.NaT, threshold, '未达到连续14天暴发阈值')
    outbreak_date = pd.Timestamp(data.loc[outbreak_index, 'DATE'])
    return (outbreak_date, threshold, '连续14天达到暴发阈值')

def identity(value):
    return value


def compute_county_intervals():
    print('[4/4] 计算县级暴发至峰值间隔...', flush=True)
    info, _ = county_load_county_info()
    daily, _ = county_load_daily_cases()
    panel, valid_info = county_build_county_day_panel(info, daily)
    cohort = cohort_build_unified_state_cohort(panel, valid_info, 'COUNTY_RATE_MA7',
                                              cohort_UnifiedScreeningConfig())
    state_daily = county_build_state_daily(cohort.valid_panel, cohort.valid_info)
    waves = county_detect_state_waves(state_daily, cohort.valid_info)
    metrics = county_build_county_metrics(cohort.valid_panel, waves)
    state_metrics = county_build_state_heterogeneity_metrics(cohort.valid_info, metrics, waves)

    wave_index = waves.set_index('STATE')
    county_curves = dict(tuple(cohort.valid_panel.groupby(['STATE', 'FIPS'])))
    for index, row in metrics.iterrows():
        state, fips = row['STATE'], row['FIPS']
        wave = wave_index.loc[state]
        peak_date = pd.to_datetime(row.get('COUNTY_PEAK_DATE'), errors='coerce')
        peak_rate = row.get('PEAK_RATE_PER_100K_DAY', np.nan)
        if pd.isna(peak_date) or not np.isfinite(peak_rate):
            continue
        date, threshold, method = extra__find_county_outbreak_date(
            county_curves[(state, fips)], pd.Timestamp(wave['WAVE_START_DATE']),
            pd.Timestamp(wave['WAVE_END_DATE']), peak_date, peak_rate)
        interval = (peak_date - date).days if pd.notna(date) else np.nan
        metrics.loc[index, 'COUNTY_OUTBREAK_DATE'] = date
        metrics.loc[index, 'COUNTY_OUTBREAK_THRESHOLD'] = threshold
        metrics.loc[index, 'COUNTY_OUTBREAK_METHOD'] = method
        metrics.loc[index, 'OUTBREAK_TO_PEAK_DAYS'] = interval if interval >= 0 else np.nan

    records = []
    for state, group in metrics.groupby('STATE'):
        match = state_metrics.loc[state_metrics['STATE'].eq(state)]
        if match.empty:
            continue
        total = int(match.iloc[0]['N_VALID_COUNTIES'])
        values = group['OUTBREAK_TO_PEAK_DAYS'].dropna()
        valid = county_enough_metric_count(len(values), total)
        records.append(dict(STATE=state, N_COUNTIES_OUTBREAK_TO_PEAK=len(values),
                            OUTBREAK_TO_PEAK_COVERAGE=len(values) / total,
                            COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS=values.mean() if valid else np.nan,
                            COUNTY_OUTBREAK_TO_PEAK_STD_DAYS=values.std(ddof=1) if valid else np.nan))
    return state_metrics.merge(pd.DataFrame(records), on='STATE', validate='one_to_one'), metrics


def configure_inputs(raw_dir, county_info, metrics_dir):
    # These variables are the path settings used by the integrated processing functions.
    global bc_COUNTY_INFO_FILE, bc_ALL_COVID_FILE, bc_YEARLY_COVID_FILES
    global timing_COUNTY_INFO_FILE, timing_ALL_COVID_FILE, timing_YEARLY_COVID_FILES
    global peak_COUNTY_INFO_FILE, peak_ALL_COVID_FILE, peak_YEARLY_COVID_FILES
    global county_COUNTY_INFO_FILE, county_COVID_FILE_CANDIDATES
    global bc_FORCE_SVI_COLUMN, timing_FORCE_SVI_COLUMN, peak_FORCE_SVI_COLUMN, county_FORCE_SVI_COLUMN
    global metrics_CSV_DIR

    bc_COUNTY_INFO_FILE = timing_COUNTY_INFO_FILE = peak_COUNTY_INFO_FILE = county_COUNTY_INFO_FILE = county_info
    bc_ALL_COVID_FILE = timing_ALL_COVID_FILE = peak_ALL_COVID_FILE = raw_dir / 'us-counties.csv'
    yearly = [raw_dir / f'us-counties-{year}.csv' for year in range(2020, 2024)]
    bc_YEARLY_COVID_FILES = timing_YEARLY_COVID_FILES = peak_YEARLY_COVID_FILES = yearly
    county_COVID_FILE_CANDIDATES = [raw_dir / 'us-counties.csv', raw_dir / 'us-counties-2021.csv']
    bc_FORCE_SVI_COLUMN = timing_FORCE_SVI_COLUMN = peak_FORCE_SVI_COLUMN = county_FORCE_SVI_COLUMN = 'SVI_TOTAL'
    metrics_CSV_DIR = metrics_dir
    for prefix in ('bc', 'timing', 'peak', 'county'):
        globals()[prefix + '_OUTPUT_DIR'] = metrics_dir
    for key, value in list(globals().items()):
        if isinstance(value, Path) and key.startswith(('bc_', 'timing_', 'peak_', 'county_')) and key.endswith(('_CSV', '_FILE')) and value.parent == Path('.'):
            globals()[key] = metrics_dir / value.name


def find_default_raw_dir():
    return _COUNTRY_DIR / "data/raw/daily"



# 绘图样式及函数沿用原二维图脚本。
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.linewidth"] = 1.0


def mix_with_white(color: str, amount: float):
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb * (1 - amount) + np.ones(3) * amount)


def darken_color(color: str, amount: float):
    """在保持原色相的前提下压低亮度，用作色带的最深端。"""
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb * (1 - amount))


def make_stronger_cmap(base_color: str, name: str):
    """同一色系内从近白色连续过渡到最深色，最大化数值区分度。"""
    c1 = mix_with_white(base_color, 0.97)
    c2 = mix_with_white(base_color, 0.82)
    c3 = mix_with_white(base_color, 0.58)
    c4 = mix_with_white(base_color, 0.30)
    c5 = mcolors.to_rgb(base_color)
    c6 = darken_color(base_color, 0.42)
    return mcolors.LinearSegmentedColormap.from_list(
        name,
        [c1, c2, c3, c4, c5, c6],
        N=256,
    )


COLOR_CONFIG = {
    "delta_t_os": {
        "base_color": "#E1A116",
        "title": r"(a) $\Delta T_{O-S}$ (days)",
        "cbar_label": r"$\Delta T_{O-S}$ (days)",
        "filename": "01_a_二维图_ΔT_O-S",
        "cbar_ticks": [0.0, 13.0, 26.0],
    },
    "delta_t_po_county": {
        "base_color": "#D84A3A",
        "title": r"(b) $\overline{\Delta T^{\mathrm{county}}_{P-O}}$ (days)",
        "cbar_label": r"$\overline{\Delta T^{\mathrm{county}}_{P-O}}$ (days)",
        "filename": "02_b_二维图_县级暴发至峰值时间均值",
        "cbar_ticks": [30.0, 75.0, 120.0],
    },
    "cr_s": {
        "base_color": "#33A05A",
        "title": r"(c) $\overline{\mathrm{CR}_S}$",
        "cbar_label": r"$\overline{\mathrm{CR}_S}$",
        "filename": "03_c_二维图_CR_S",
        "cbar_ticks": [5.0, 45.0, 85.0],
    },
    "cr_p_ratio": {
        "base_color": "#B33939",
        "title": r"(d) $\overline{\mathrm{CR}_P}/\mathrm{CR}_{\mathrm{peak}}$",
        "cbar_label": r"$\overline{\mathrm{CR}_P}/\mathrm{CR}_{\mathrm{peak}}$",
        "filename": "04_d_二维图_CR_P_over_CRpeak",
        "cbar_ticks": [0.3, 0.9, 1.5],#0.3，0.9，1.5
    },
}


# ============================================================
# 8. 响应面拟合
# ============================================================
def fit_quadratic_surface(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    X = np.column_stack([
        np.ones_like(x),
        x,
        y,
        x**2,
        x * y,
        y**2,
    ])
    beta, *_ = np.linalg.lstsq(X, z, rcond=None)
    return beta


def predict_quadratic_surface(beta, xg: np.ndarray, yg: np.ndarray):
    return (
        beta[0]
        + beta[1] * xg
        + beta[2] * yg
        + beta[3] * xg**2
        + beta[4] * xg * yg
        + beta[5] * yg**2
    )


# ============================================================
# 9. 数据准备
# ============================================================
def get_limits(values: np.ndarray, pad_ratio: float = 0.03):
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if vmax <= vmin:
        return vmin - 1, vmax + 1
    pad = (vmax - vmin) * pad_ratio
    return vmin - pad, vmax + pad


def build_dataframe(spec) -> pd.DataFrame:
    data = spec.data.copy()
    needed = ["STATE", "SVI_MEAN", "SVI_STD", spec.y_col]
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise RuntimeError(f"规格缺少所需字段：{missing}")

    df = (
        data[needed]
        .dropna()
        .copy()
        .rename(columns={spec.y_col: "VALUE"})
    )
    df["STATE"] = df["STATE"].astype(str)
    return df


# ============================================================
# 10. 风格参数
# ============================================================
POINT_SIZE = 180
POINT_EDGE_WIDTH = 0.65
STATE_FONTSIZE_SINGLE = 15.0
STATE_FONTSIZE_GROUP = 10.0
STATE_OFFSET = (2, 2)
BOX_ASPECT = 1.0

# 固定：白色等值线 = 5条
N_CONTOUR_LINES = 5

# 固定主刻度
X_MAJOR_TICKS = [0.2, 0.5, 0.8]
Y_MAJOR_TICKS = [0.1, 0.2, 0.3]

# 每个主刻度区间只保留1个小刻度
X_MINOR_TICKS = [(X_MAJOR_TICKS[i] + X_MAJOR_TICKS[i + 1]) / 2 for i in range(len(X_MAJOR_TICKS) - 1)]
Y_MINOR_TICKS = [(Y_MAJOR_TICKS[i] + Y_MAJOR_TICKS[i + 1]) / 2 for i in range(len(Y_MAJOR_TICKS) - 1)]


# ============================================================
# 11. 绘图函数
# ============================================================
def add_panel(
    ax,
    df: pd.DataFrame,
    title: str,
    cbar_label: str,
    base_color: str,
    cbar_ticks,
    shared_limits,
    state_fontsize: float,
):
    x = df["SVI_MEAN"].to_numpy(dtype=float)
    y = df["SVI_STD"].to_numpy(dtype=float)
    z = df["VALUE"].to_numpy(dtype=float)

    # 背景与节点共用同一色带：低值近白，高值为该色系最深颜色。
    point_cmap = make_stronger_cmap(base_color, f"point_cmap_{title}")

    # 散点及其 colorbar 保持原先手工设定的范围和刻度。
    cbar_ticks = np.asarray(cbar_ticks, dtype=float)
    point_zmin = float(cbar_ticks[0])
    point_zmax = float(cbar_ticks[-1])
    # 不对 z 做 Min-Max、Z-score 等数值归一化；节点直接使用原始值绘色。

    # 背景与散点使用完全相同的原始数值范围和同一套配色。
    background_zmin = point_zmin
    background_zmax = point_zmax

    xmin, xmax, ymin, ymax = shared_limits

    beta = fit_quadratic_surface(x, y, z)

    # 提高网格分辨率，保证背景更平滑
    gx = np.linspace(xmin, xmax, 500)
    gy = np.linspace(ymin, ymax, 500)
    Xg, Yg = np.meshgrid(gx, gy)
    Zg = predict_quadratic_surface(beta, Xg, Yg)
    # 背景拟合值截断到与散点相同的 colorbar 范围。
    Zg_display = np.clip(Zg, background_zmin, background_zmax)

    # --------------------------------------------------------
    # 背景：改为 imshow，去掉 contourf 放大后的细线感
    # --------------------------------------------------------
    ax.imshow(
        Zg_display,
        extent=[xmin, xmax, ymin, ymax],
        origin="lower",
        cmap=point_cmap,
        vmin=background_zmin,
        vmax=background_zmax,
        interpolation="bicubic",
        alpha=0.98,
        aspect="auto",
        zorder=0,
    )

    # --------------------------------------------------------
    # 白色等值线：保证图内实际显示 5 条
    #
    # 注意：
    # 背景与散点采用相同固定范围，但二维预测面在当前绘图区内
    # 未必覆盖色标范围的全部端点。若直接按色标范围取5级，
    # 某些 level 仍可能不与预测面相交，因此视觉上可能只出现2~3条。
    #
    # 这里改为：
    # 1) 背景和散点 colorbar 使用相同范围与刻度；
    # 2) 等值线单独根据“当前绘图区内预测面的实际范围”确定；
    # 3) 在实际最小/最大值之间取 7 个点，去掉两端极值，
    #    保留中间 5 个内部 level。
    # 这样可以避免极值等值线贴在图边界上，并确保图内有5条主等值线。
    # --------------------------------------------------------
    surface_min = float(np.nanmin(Zg_display))
    surface_max = float(np.nanmax(Zg_display))

    if surface_max > surface_min:
        contour_levels = np.linspace(
            surface_min,
            surface_max,
            N_CONTOUR_LINES + 2
        )[1:-1]
    else:
        contour_levels = np.array([surface_min])

    ax.contour(
        Xg, Yg, Zg_display,
        levels=contour_levels,
        colors="white",
        linewidths=1.05,
        alpha=0.88,
        zorder=1,
    )

    # 实际散点
    sc = ax.scatter(
        x, y,
        c=z,
        cmap=point_cmap,
        vmin=point_zmin,
        vmax=point_zmax,
        s=POINT_SIZE,
        edgecolors="black",
        linewidths=POINT_EDGE_WIDTH,
        alpha=0.98,
        zorder=3,
    )

    # 州缩写
    for _, row in df.iterrows():
        ax.annotate(
            row["STATE"],
            (float(row["SVI_MEAN"]), float(row["SVI_STD"])),
            xytext=STATE_OFFSET,
            textcoords="offset points",
            fontsize=state_fontsize,
            color="black",
            ha="left",
            va="bottom",
            clip_on=True,
            zorder=4,
        )

    # 坐标范围（已含3%空余）
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # 坐标轴标签与标题
    ax.set_xlabel("Mean SVI", fontsize=13)
    ax.set_ylabel("SD(SVI)", fontsize=13)
    ax.set_title(title, fontsize=15, pad=8)

    # 主刻度固定
    ax.xaxis.set_major_locator(FixedLocator(X_MAJOR_TICKS))
    ax.yaxis.set_major_locator(FixedLocator(Y_MAJOR_TICKS))

    # 小刻度：每个主刻度区间只保留一个
    ax.xaxis.set_minor_locator(FixedLocator(X_MINOR_TICKS))
    ax.yaxis.set_minor_locator(FixedLocator(Y_MINOR_TICKS))

    # 刻度线只保留左侧和下侧
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        bottom=True,
        left=True,
        top=False,
        right=False,
        length=4,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        bottom=True,
        left=True,
        top=False,
        right=False,
        length=2.5,
    )

    ax.set_box_aspect(BOX_ASPECT)
    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    return sc


def add_colorbar(fig, ax, mappable, label: str, ticks):
    ticks = [float(v) for v in ticks]
    cbar = fig.colorbar(
        mappable,
        ax=ax,
        pad=0.02,
        fraction=0.046,
        shrink=0.94,
        ticks=ticks,
    )
    cbar.set_label(label, fontsize=12, rotation=90, labelpad=8)
    cbar.ax.tick_params(labelsize=10, direction="in", length=3)
    cbar.set_ticks(ticks)

    labels = []
    for value in ticks:
        if abs(value - round(value)) < 1e-10:
            labels.append(str(int(round(value))))
        else:
            labels.append(f"{value:g}")
    cbar.set_ticklabels(labels)
    cbar.outline.set_linewidth(0.8)
    return cbar


def save_standalone_colormap(
    out_base: Path,
    base_color: str,
    label: str,
    ticks,
):
    """把每个指标共用的竖直 colorbar 单独保存为 PNG 和 PDF。"""
    ticks = [float(v) for v in ticks]
    cmap = make_stronger_cmap(base_color, f"standalone_cmap_{out_base.name}")
    mappable = ScalarMappable(cmap=cmap)
    mappable.set_clim(ticks[0], ticks[-1])
    mappable.set_array([])

    fig = plt.figure(figsize=(1.65, 4.8))
    cax = fig.add_axes([0.18, 0.08, 0.24, 0.84])
    cbar = fig.colorbar(
        mappable,
        cax=cax,
        orientation="vertical",
        ticks=ticks,
    )
    cbar.set_label(label, fontsize=12, rotation=90, labelpad=8)
    cbar.ax.tick_params(labelsize=10, direction="in", length=3)
    cbar.set_ticklabels([
        str(int(round(value)))
        if abs(value - round(value)) < 1e-10
        else f"{value:g}"
        for value in ticks
    ])
    cbar.outline.set_linewidth(0.8)
    fig.savefig(out_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_single_plot(
    df,
    out_base: Path,
    title: str,
    cbar_label: str,
    base_color: str,
    cbar_ticks,
    shared_limits,
):
    fig, ax = plt.subplots(figsize=(6.1, 5.25))
    sc = add_panel(
        ax,
        df,
        title,
        cbar_label,
        base_color,
        cbar_ticks,
        shared_limits,
        STATE_FONTSIZE_SINGLE,
    )
    add_colorbar(fig, ax, sc, cbar_label, cbar_ticks)
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=600)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def save_group_figure(group_data: List[Tuple[pd.DataFrame, Dict]], shared_limits):
    fig, axes = plt.subplots(
        2, 2, figsize=(13.2, 10.0),
        sharex=True, sharey=True
    )
    axes = axes.ravel()

    for ax, (df, conf) in zip(axes, group_data):
        sc = add_panel(
            ax,
            df,
            conf["title"],
            conf["cbar_label"],
            conf["base_color"],
            conf["cbar_ticks"],
            shared_limits,
            STATE_FONTSIZE_GROUP,
        )
        add_colorbar(fig, ax, sc, conf["cbar_label"], conf["cbar_ticks"])

    fig.tight_layout()
    out_base = OUTPUT_DIR / "00_2x2_四个二维SVI预测背景图_组合图"
    fig.savefig(out_base.with_suffix(".png"), dpi=600)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def render_figures(target_specs):
    # 先准备四张图的数据，然后统一确定共同坐标范围
    prepared = {}
    all_x = []
    all_y = []

    for key in ["delta_t_os", "delta_t_po_county", "cr_s", "cr_p_ratio"]:
        spec = target_specs[key]
        df = build_dataframe(spec)
        prepared[key] = (spec, df)
        all_x.extend(df["SVI_MEAN"].to_numpy(dtype=float))
        all_y.extend(df["SVI_STD"].to_numpy(dtype=float))

    all_x = np.asarray(all_x, dtype=float)
    all_y = np.asarray(all_y, dtype=float)

    # 坐标范围必须同时覆盖：
    # 1) 四幅图中的全部真实节点；
    # 2) 用户指定的三个主刻度。
    # 在二者合并后的共同范围两端再各增加 3% 留白。
    # 这样既不会裁掉边缘节点，也不会因为数据下限略高于 0.1
    # 而导致 Y=0.1 主刻度落在坐标范围之外。
    x_values_for_limits = np.concatenate([
        all_x,
        np.asarray(X_MAJOR_TICKS, dtype=float),
    ])
    y_values_for_limits = np.concatenate([
        all_y,
        np.asarray(Y_MAJOR_TICKS, dtype=float),
    ])

    common_xmin, common_xmax = get_limits(x_values_for_limits, 0.03)
    common_ymin, common_ymax = get_limits(y_values_for_limits, 0.03)
    shared_limits = (common_xmin, common_xmax, common_ymin, common_ymax)

    print(
        "四图共同坐标范围：\n"
        f"  Mean SVI: {common_xmin:.6f} ~ {common_xmax:.6f}\n"
        f"  SD(SVI):  {common_ymin:.6f} ~ {common_ymax:.6f}"
    )

    group_data = []
    manifest_lines = [
        "四个二维SVI预测背景图（最终定制版）",
        "=" * 88,
        "",
        "统一设定：",
        "1. 白色等值线固定为 5 条；",
        "2. 背景改为 imshow 平滑显示，去掉放大后的细线感；",
        "3. 四张图坐标范围完全一致；",
        f"   Mean SVI = [{common_xmin:.8f}, {common_xmax:.8f}]",
        f"   SD(SVI)  = [{common_ymin:.8f}, {common_ymax:.8f}]",
        "4. X轴主刻度 = 0.2, 0.5, 0.8；",
        "5. Y轴主刻度 = 0.1, 0.2, 0.3；",
        "6. 主刻度之间只保留 1 个小刻度；",
        "7. 刻度线只保留左侧和下侧；",
        "8. 每个 colorbar 保持 3 个主刻度。",
        "9. 每个子图背景与该图节点使用相同色系；",
        "10. 节点与背景均从低值近白连续过渡到高值最深色；",
        "11. 每幅图的背景与散点 colorbar 使用相同数值范围和刻度。",
        "12. 指标直接使用原始数值绘色，不进行数据归一化。",
        "13. 图中只保留右侧竖直 colorbar；四条 colorbar 另存为独立 PNG/PDF。",
        "",
    ]

    for key in ["delta_t_os", "delta_t_po_county", "cr_s", "cr_p_ratio"]:
        spec, df = prepared[key]
        conf = COLOR_CONFIG[key]

        out_base = OUTPUT_DIR / conf["filename"]
        save_single_plot(
            df=df,
            out_base=out_base,
            title=conf["title"],
            cbar_label=conf["cbar_label"],
            base_color=conf["base_color"],
            cbar_ticks=conf["cbar_ticks"],
            shared_limits=shared_limits,
        )

        colormap_out_base = COLORMAP_DIR / f"{conf['filename']}_Colorbar"
        save_standalone_colormap(
            out_base=colormap_out_base,
            base_color=conf["base_color"],
            label=conf["cbar_label"],
            ticks=conf["cbar_ticks"],
        )

        group_data.append((df, conf))

        manifest_lines.extend([
            f"[{key}]",
            f"标题：{conf['title']}",
            f"原始Y字段：{spec.y_col}",
            f"有效州数：{len(df)}",
            f"Colorbar主刻度：{conf['cbar_ticks']}",
            f"PNG：{out_base.with_suffix('.png')}",
            f"PDF：{out_base.with_suffix('.pdf')}",
            f"独立Colorbar PNG：{colormap_out_base.with_suffix('.png')}",
            f"独立Colorbar PDF：{colormap_out_base.with_suffix('.pdf')}",
            "",
        ])

        print(f"[完成] {out_base.name}")

    save_group_figure(group_data, shared_limits)

    manifest_lines.extend([
        "组合图：",
        f"PNG：{(OUTPUT_DIR / '00_2x2_四个二维SVI预测背景图_组合图').with_suffix('.png')}",
        f"PDF：{(OUTPUT_DIR / '00_2x2_四个二维SVI预测背景图_组合图').with_suffix('.pdf')}",
        "",
    ])

    (OUTPUT_DIR / "00_四图说明.txt").write_text(
        "\n".join(manifest_lines),
        encoding="utf-8-sig",
    )

    print("=" * 88)
    print("四张二维图 + 一张2×2组合图已完成。")
    print("白色等值线固定为 5 条。")
    print("背景已改为平滑显示，不再有放大后的细线感。")
    print("每个子图的背景已与节点使用相同色系，并增强浅色到深色的区分度。")
    print("每幅图的背景与散点 colorbar 已使用相同数值范围和刻度。")
    print("所有指标均直接使用原始数值绘色，未进行数据归一化。")
    print("主刻度、小刻度与坐标范围均已按要求固定。")
    print("图中只保留右侧 colorbar；四条 colorbar 已分别另存为 PNG/PDF。")
    print("输出目录：", OUTPUT_DIR)
    print("=" * 88)

def main():
    global OUTPUT_DIR, WORK_DIR, COLORMAP_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=find_default_raw_dir())
    parser.add_argument('--county-info', type=Path)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / '四个二维SVI预测背景图_原始日数据独立版输出')
    args = parser.parse_args()
    county_info = args.county_info or _COUNTRY_DIR / 'data/plot_inputs/COUNTY_INFO.csv'
    if args.county_info is None and not county_info.is_file():
        county_info = args.raw_dir.parent.parent / '03_绘图输入/COUNTY_INFO.csv'
    if not county_info.is_file():
        raise FileNotFoundError(f'找不到县级信息表 {county_info}；可用 --county-info 指定')
    if not args.raw_dir.is_dir():
        raise FileNotFoundError(f'找不到日疫情目录 {args.raw_dir}')

    OUTPUT_DIR = args.output_dir.resolve()
    WORK_DIR = OUTPUT_DIR / '00_运行检查与中间文件'
    COLORMAP_DIR = OUTPUT_DIR / '05_四个Colorbar单独文件'
    for directory in (OUTPUT_DIR, WORK_DIR, COLORMAP_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    configure_inputs(args.raw_dir, county_info, WORK_DIR)
    print(f'县级信息表 {county_info}\n日病例目录 {args.raw_dir}', flush=True)
    bc, _ = metrics_compute_bc_metrics()
    timing = metrics_compute_timing_metrics()
    peak = metrics_compute_seedpeak_metrics()
    county, county_detail = compute_county_intervals()
    county.to_csv(WORK_DIR / '00_县级暴发至峰值州级汇总.csv', index=False,
                  encoding='utf-8-sig', float_format='%.8f')
    county_detail.to_csv(WORK_DIR / '00_县级暴发至峰值明细.csv', index=False,
                         encoding='utf-8-sig', date_format='%Y-%m-%d')

    specs = {
        'delta_t_os': SimpleNamespace(data=timing, y_col='OUTBREAK_DELAY_FROM_SEED_DAYS'),
        'delta_t_po_county': SimpleNamespace(data=county, y_col='COUNTY_OUTBREAK_TO_PEAK_MEAN_DAYS'),
        'cr_s': SimpleNamespace(data=bc, y_col='EARLY_MEAN_RATE_SEED_PLUS_0_27'),
        'cr_p_ratio': SimpleNamespace(data=peak, y_col='POST_PEAK_RELATIVE_LEVEL'),
    }
    parameters = {
        'county_info': str(county_info.resolve()),
        'daily_cases': str(args.raw_dir.resolve()),
        'analysis_period': [str(bc_DATA_START.date()), str(bc_DATA_END.date())],
        'peak_search_period': [str(bc_PEAK_SEARCH_START.date()), str(bc_PEAK_SEARCH_END.date())],
        'svi_column': 'SVI_TOTAL', 'population_column': 'POPULATION_2019',
        'negative_daily_cases': bc_NEGATIVE_DAILY_CASE_POLICY,
        'rolling_days': bc_MOVING_AVERAGE_DAYS, 'rolling_centered': bc_ROLLING_CENTERED,
        'rolling_min_periods': bc_ROLLING_MIN_PERIODS,
        'minimum_daily_coverage': bc_MIN_COUNTY_VALID_DAY_FRACTION,
        'minimum_stage_complete_counties': bc_MIN_COUNTIES,
        'county_outbreak_consecutive_days': extra_COUNTY_OUTBREAK_CONSECUTIVE_DAYS,
        'post_peak_window': [peak_POST_PEAK_START_DAY, peak_POST_PEAK_END_DAY],
        'state_counts': {},
        'response_surface': ['1', 'SVI_MEAN', 'SVI_STD', 'SVI_MEAN^2', 'SVI_MEAN*SVI_STD', 'SVI_STD^2'],
    }
    for key, spec in specs.items():
        data = build_dataframe(spec)
        data.to_csv(WORK_DIR / f'{COLOR_CONFIG[key]["filename"]}_绘图数据.csv',
                    index=False, encoding='utf-8-sig', float_format='%.12g')
        parameters['state_counts'][key] = len(data)
    (WORK_DIR / '分析参数.json').write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding='utf-8')
    render_figures(specs)
    print(f'输出完成 {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
