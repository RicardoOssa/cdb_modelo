#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hybrid_rul_pipeline.py

Pipeline híbrido baseline + ML para estimar N_EOL (y RUL) a partir de:
 - tabla ciclos: cycles_csv (columns: data_experiment, Cycle_Index, Capacity OR SOH, C_rate(optional), DOD(optional))
 - tabla metadata: meta_csv (columns: data_experiment, c_nominal, C_rate, DOD, T)
Uses given FG formula as baseline, calibrates per-experiment multiplier m_i,
trains XGBoost on early-features to predict correction to baseline N_EOL,
and produces bootstrap intervals.

Author: Generated for user
"""

import os
import sys
import math
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import warnings
warnings.filterwarnings("ignore")

# try import xgboost
try:
    import xgboost as xgb
except Exception:
    xgb = None
    print("Warning: xgboost not found. Install xgboost for best performance (pip install xgboost). Using RandomForest fallback.")
    from sklearn.ensemble import RandomForestRegressor

# ---------------------------
# Configuration / hyperparams
# ---------------------------
SOH_EOL = 0.80         # threshold to define EOL (as fraction of nominal capacity)
EPSILON = 0.7792       # given epsilon
# FG formula parameters (use the values you provided)
FG_coef = -2.364871e-09
FG_alpha = 1.4304    # exponent for DOD
FG_beta  = -0.6402   # exponent for C_rate
FG_gamma = 1.1970    # exponent for T (assumed in °C in your formula)
# If your T is in K, adapt FG_gamma accordingly (the user indicated T used in eq).
# NOTE: FG sign negative expected to reduce capacity over cycles.

N_CALIB = 8          # number of initial cycles to compute multiplicative calibration m_i
N_FEAT  = 8          # number of cycles to extract early features
N_BOOT  = 200        # bootstrap repetitions for intervals
RANDOM_STATE = 42

# ---------------------------
# Utils
# ---------------------------
def parse_list_column(col):
    """Convert '1,2,3' or list/ndarray to numpy array floats. Handles NaN."""
    if pd.isna(col):
        return np.array([], dtype=float)
    if isinstance(col, str):
        parts = [p.strip() for p in col.split(",") if p.strip()!='']
        try:
            return np.array([float(x) for x in parts], dtype=float)
        except:
            return np.array([], dtype=float)
    if isinstance(col, (list, np.ndarray, pd.Series)):
        try:
            return np.array(col, dtype=float)
        except:
            return np.array([], dtype=float)
    return np.array([], dtype=float)

def compute_FG(dod, c_rate, T):
    """Compute FG using provided multiplicative formula.
       Assumes T is in same units as used to fit the formula (likely °C in your notes)."""
    # avoid zero issues
    dod_v = max(float(dod), 1e-9)
    cr_v  = max(float(c_rate), 1e-9)
    T_v   = float(T)
    FG = FG_coef * (dod_v ** FG_alpha) * (cr_v ** FG_beta) * (T_v ** FG_gamma)
    return float(FG)

def compute_baseline_capacity(C0, FG, epsilon, cycles):
    """Compute baseline capacity vector for cycles array (1-d array of cycle indices)."""
    # baseline: C(t) = C0 + epsilon * FG * t  (linear with cycle)
    return C0 + epsilon * FG * cycles

def estimate_multiplier_m(C_obs_early, C_base_early):
    """Estimate multiplicative m to align baseline to observed early cycles:
       minimize sum (C_obs - m * C_base)^2 => closed form m = (C_base·C_obs)/(C_base·C_base)"""
    denom = np.sum(C_base_early * C_base_early)
    if denom <= 0:
        return 1.0
    m = np.sum(C_base_early * C_obs_early) / denom
    return float(m)

def solve_N_from_linear_baseline(C0, epsilon, FG, C_EOL):
    """Analytical solve for N such that C0 + epsilon*FG*N = C_EOL.
       Return NaN if impossible (denom zero or sign mismatch)."""
    denom = epsilon * FG
    if abs(denom) < 1e-12:
        return np.nan
    N = (C_EOL - C0) / denom
    # we expect N positive; if negative, return NaN
    if N <= 0:
        return np.nan
    return float(N)

def extract_early_features(df_group, n_early=N_FEAT):
    """Given cycles of a single experiment (sorted by Cycle_Index), return feature vector (list)."""
    g = df_group.sort_values('Cycle_Index')
    first_n = g.iloc[:min(len(g), n_early)]
    cycles = first_n['Cycle_Index'].values.astype(float)
    soh = first_n['SOH'].values.astype(float)
    # early slope of SOH vs cycles (linear fit)
    if len(cycles) >= 2:
        slope = np.polyfit(cycles, soh, 1)[0]
    else:
        slope = 0.0
    delta = float(soh[-1] - soh[0]) if len(soh) >= 1 else 0.0
    mean_soh = float(np.mean(soh)) if len(soh) > 0 else 0.0
    std_soh = float(np.std(soh)) if len(soh) > 0 else 0.0
    # current/voltage features if present
    mean_I = 0.0
    std_I  = 0.0
    if 'Current' in df_group.columns:
        # try to compute mean current across early cycles if Current stored as list-string
        Is = []
        for arr in first_n['Current'].values:
            a = parse_list_column(arr)
            if a.size>0:
                Is.append(np.mean(a))
        if len(Is)>0:
            mean_I = float(np.mean(Is))
            std_I  = float(np.std(Is))
    return {
        'early_slope_soh': slope,
        'early_delta_soh': delta,
        'early_mean_soh': mean_soh,
        'early_std_soh': std_soh,
        'early_mean_I': mean_I,
        'early_std_I': std_I,
        'n_early': len(first_n)
    }

# ---------------------------
# Main pipeline
# ---------------------------
def run_pipeline(cycles_csv, meta_csv, out_dir="./results", verbose=True):
    np.random.seed(RANDOM_STATE)

    os.makedirs(out_dir, exist_ok=True)

    # ---------------- Load data ----------------
    cycles = pd.read_csv(cycles_csv)
    meta = pd.read_csv(meta_csv) if meta_csv is not None else pd.DataFrame()

    # Standardize column names expectation
    # Expected columns: data_experiment, Cycle_Index, Capacity OR SOH, maybe Current, and meta must include c_nominal, C_rate, DOD, T
    if 'data_experiment' not in cycles.columns:
        # try alternative
        if 'id_bateria' in cycles.columns:
            cycles = cycles.rename(columns={'id_bateria':'data_experiment'})
        else:
            raise ValueError("cycles CSV must contain 'data_experiment' column (or id_bateria).")
    if 'Cycle_Index' not in cycles.columns:
        raise ValueError("cycles CSV must contain 'Cycle_Index' column.")
    # If capacity present, use c_nominal to compute SOH
    if 'SOH' not in cycles.columns:
        if 'Capacity' in cycles.columns and 'c_nominal' in meta.columns:
            cycles = cycles.merge(meta[['data_experiment','c_nominal']], on='data_experiment', how='left')
            cycles['SOH'] = cycles['Capacity'] / cycles['c_nominal']
            if verbose: print("Computed SOH from Capacity / c_nominal.")
        else:
            raise ValueError("Provide 'SOH' in cycles or 'Capacity' + meta with 'c_nominal'.")

    # Merge meta info per experiment into cycles
    if not meta.empty:
        cycles = cycles.merge(meta, on='data_experiment', how='left', suffixes=('','_meta'))

    # If T not present, set a default (user said fixed T)
    if 'T' not in cycles.columns:
        # if meta has a temperature column named Temperatura or temp
        if 'Temperatura' in cycles.columns:
            cycles['T'] = cycles['Temperatura']
        elif 'temp' in cycles.columns:
            cycles['T'] = cycles['temp']
        else:
            # default fixed temp (example 30°C)
            cycles['T'] = 30.0
            if verbose: print("No temperature column found; using default T=30.0 °C (please confirm correct units).")

    # If C_rate or DOD missing, try to use meta or fill with 1.0
    if 'C_rate' not in cycles.columns:
        if 'C_rate' in meta.columns:
            cycles = cycles.merge(meta[['data_experiment','C_rate']], on='data_experiment', how='left')
        else:
            cycles['C_rate'] = 1.0
            if verbose: print("No C_rate found; filling with 1.0")

    if 'DOD' not in cycles.columns:
        if 'DOD' in meta.columns:
            cycles = cycles.merge(meta[['data_experiment','DOD']], on='data_experiment', how='left')
        else:
            cycles['DOD'] = 100.0  # assume full depth if absent
            if verbose: print("No DOD found; filling with 100.0")

    # Convert types
    cycles['Cycle_Index'] = cycles['Cycle_Index'].astype(int)
    cycles['SOH'] = cycles['SOH'].astype(float)

    # ---------------- Compute baseline FG and baseline capacity per experiment ---------------
    experiments = []
    for exp, g in cycles.groupby('data_experiment'):
        # Compute C0 as mean of first 1..3 cycles or first available
        g_sorted = g.sort_values('Cycle_Index')
        first_window = g_sorted.iloc[:min(3, len(g_sorted))]
        C0 = float(np.mean(first_window['SOH'].values))
        # For meta values, take first non-null
        dod = float(g_sorted['DOD'].iloc[0]) if 'DOD' in g_sorted.columns else 100.0
        cr  = float(g_sorted['C_rate'].iloc[0]) if 'C_rate' in g_sorted.columns else 1.0
        T   = float(g_sorted['T'].iloc[0]) if 'T' in g_sorted.columns else 30.0
        FG = compute_FG(dod, cr, T)
        # baseline per cycle
        cycles_arr = g_sorted['Cycle_Index'].values.astype(float)
        base_caps = compute_baseline_capacity(C0, FG, EPSILON, cycles_arr)
        # store in cycles df
        cycles.loc[g_sorted.index, 'C0'] = C0
        cycles.loc[g_sorted.index, 'FG'] = FG
        cycles.loc[g_sorted.index, 'C_base'] = base_caps
        experiments.append(exp)

    if verbose: print(f"Processed baseline for {len(experiments)} experiments.")

    # ---------------- Determine EOL observed (if any) and compute baseline N_est per experiment ---------------
    exp_summary = []
    for exp, g in cycles.groupby('data_experiment'):
        g_sorted = g.sort_values('Cycle_Index')
        # check if reached EOL
        reached = g_sorted[g_sorted['SOH'] <= SOH_EOL]
        if len(reached) > 0:
            EOL_cycle = int(reached['Cycle_Index'].iloc[0])
            event = 1
            observed_EOL = EOL_cycle
        else:
            observed_EOL = int(g_sorted['Cycle_Index'].max())
            event = 0
        # compute baseline N_est analytic from formula (using C0 and FG)
        C0 = float(g_sorted['C0'].iloc[0])
        FG = float(g_sorted['FG'].iloc[0])
        N_base = solve_N_from_linear_baseline(C0, EPSILON, FG, SOH_EOL)
        # if N_base nan or less than current max observed, still keep but mark
        exp_summary.append({
            'data_experiment': exp,
            'observed_EOL_cycle': observed_EOL,
            'event': event,
            'C0': C0,
            'FG': FG,
            'N_base': N_base,
            'max_cycle_observed': int(g_sorted['Cycle_Index'].max())
        })

    exp_df = pd.DataFrame(exp_summary)

    # ---------------- Calibrate multiplicative m_i using first N_CALIB cycles ----------------
    m_list = {}
    for exp, g in cycles.groupby('data_experiment'):
        g_sorted = g.sort_values('Cycle_Index')
        calib = g_sorted.iloc[:min(N_CALIB, len(g_sorted))]
        if len(calib) >= 1:
            C_obs_early = calib['SOH'].values.astype(float)
            C_base_early = calib['C_base'].values.astype(float)
            m = estimate_multiplier_m(C_obs_early, C_base_early)
        else:
            m = 1.0
        m_list[exp] = m
    exp_df['m_i'] = exp_df['data_experiment'].map(m_list)

    # Add calibrated baseline N_est (using m_i)
    def compute_N_base_with_m(row):
        # solve for N in m*C0 + m*epsilon*FG*N = SOH_EOL  -> N = (SOH_EOL - m*C0)/(m*epsilon*FG)
        m = row['m_i']; C0 = row['C0']; FG = row['FG']
        denom = m * EPSILON * FG
        if abs(denom) < 1e-12:
            return np.nan
        N = (SOH_EOL - m*C0) / denom
        return float(N) if N>0 else np.nan

    exp_df['N_base_m'] = exp_df.apply(compute_N_base_with_m, axis=1)

    # ---------------- Prepare training data for ML regressor ----------------
    # We will train regressor to predict correction = (observed_EOL - N_base_m) for experiments that reached EOL (event==1)
    train_rows = []
    for exp, g in cycles.groupby('data_experiment'):
        s = exp_df[exp_df['data_experiment']==exp].iloc[0]
        if s['event'] == 1 and not np.isnan(s['N_base_m']):
            # compute true N_EOL (observed) minus baseline
            true_N = s['observed_EOL_cycle']
            baseN = s['N_base_m']
            target = float(true_N - baseN)
            # extract early features
            feats = extract_early_features(g, n_early=N_FEAT)
            # add meta features
            feats['C_rate'] = float(g['C_rate'].iloc[0]) if 'C_rate' in g.columns else 1.0
            feats['DOD'] = float(g['DOD'].iloc[0]) if 'DOD' in g.columns else 100.0
            feats['FG'] = float(g['C_base'].iloc[0] - s['C0']) / max(1.0, np.mean(g['Cycle_Index'])) if 'C_base' in g.columns else s['FG']
            feats['m_i'] = float(s['m_i'])
            feats['N_base_m'] = float(baseN)
            feats['true_N'] = float(true_N)
            feats['data_experiment'] = exp
            train_rows.append(feats)
    train_df = pd.DataFrame(train_rows)
    if train_df.shape[0] == 0:
        print("Warning: No experiments reached EOL --- cannot train residual regressor. The pipeline will output baseline estimates only.")
    else:
        # features X and target y
        feature_cols = [c for c in train_df.columns if c not in ['data_experiment','true_N']]
        X = train_df[feature_cols].values
        y = (train_df['true_N'].values - train_df['N_base_m'].values).astype(float)

        # Model: XGBoost if available else RandomForest
        if xgb is not None:
            model = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=RANDOM_STATE)
        else:
            model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)

        # GroupKFold CV by experiment
        groups = train_df['data_experiment'].values
        gkf = GroupKFold(n_splits=min(5, len(train_df)))
        maes = []
        for tr_idx, val_idx in gkf.split(X, y, groups):
            model.fit(X[tr_idx], y[tr_idx])
            ypred = model.predict(X[val_idx])
            maes.append(mean_absolute_error(y[val_idx], ypred))
        if verbose: print(f"Residual regressor CV MAE: {np.mean(maes):.3f} (std {np.std(maes):.3f})")

        # fit on all training data
        model.fit(X, y)
        joblib.dump(model, os.path.join(out_dir, "residual_regressor.pkl"))
        if verbose: print("Saved residual regressor.")

    # ---------------- Apply correction to all experiments ----------------
    results = []
    for exp, g in cycles.groupby('data_experiment'):
        s = exp_df[exp_df['data_experiment']==exp].iloc[0]
        # baseline N (with m)
        N_base_m = float(s['N_base_m']) if not math.isnan(s['N_base_m']) else np.nan
        # build features to predict correction for this exp
        feats = extract_early_features(g, n_early=N_FEAT)
        feats['C_rate'] = float(g['C_rate'].iloc[0])
        feats['DOD'] = float(g['DOD'].iloc[0])
        feats['FG'] = float(g['FG'].iloc[0])
        feats['m_i'] = float(s['m_i'])
        feats['N_base_m'] = N_base_m if not math.isnan(N_base_m) else 0.0
        Xpred = np.array([feats[c] for c in feature_cols]) if train_df.shape[0] > 0 else None
        corr = 0.0
        if train_df.shape[0] > 0:
            corr = float(model.predict(Xpred.reshape(1,-1))[0])
        N_corrected = N_base_m + corr if not math.isnan(N_base_m) else np.nan
        # Clip to at least max observed
        max_obs = int(g['Cycle_Index'].max())
        if not np.isnan(N_corrected):
            if N_corrected < max_obs:
                N_corrected = float(max_obs)
        # store
        results.append({
            'data_experiment': exp,
            'N_base_m': N_base_m,
            'corr_pred': corr,
            'N_corrected': N_corrected,
            'observed_EOL_cycle': int(s['observed_EOL_cycle']),
            'event': int(s['event']),
            'm_i': float(s['m_i']),
            'FG': float(s['FG'])
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(out_dir, "experiments_rul_estimates.csv"), index=False)
    if verbose: print(f"Saved experiments_rul_estimates.csv ({results_df.shape[0]} rows).")

    # ---------------- Bootstrap uncertainty for corrected N estimates ----------------
    # We bootstrap by sampling training experiments (with replacement), refitting model, predicting correction per experiment.
    if train_df.shape[0] > 0:
        exp_list = results_df['data_experiment'].values
        boot_preds = defaultdict(list)
        for b in range(N_BOOT):
            # sample experiments from train_df with replacement
            sample_idx = np.random.choice(len(train_df), size=len(train_df), replace=True)
            Xb = train_df[feature_cols].values[sample_idx]
            yb = (train_df['true_N'].values - train_df['N_base_m'].values)[sample_idx]
            # fit model copy
            if xgb is not None:
                mb = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=RANDOM_STATE+b)
            else:
                mb = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE+b)
            try:
                mb.fit(Xb, yb)
            except Exception:
                continue
            # predict correction for all experiments
            for exp in exp_list:
                g = cycles[cycles['data_experiment']==exp]
                feats = extract_early_features(g, n_early=N_FEAT)
                feats['C_rate'] = float(g['C_rate'].iloc[0])
                feats['DOD'] = float(g['DOD'].iloc[0])
                feats['FG'] = float(g['FG'].iloc[0])
                feats['m_i'] = float(m_list[exp])
                feats['N_base_m'] = float(results_df[results_df['data_experiment']==exp]['N_base_m'].values[0] or 0.0)
                Xp = np.array([feats[c] for c in feature_cols]).reshape(1,-1)
                try:
                    corrb = float(mb.predict(Xp)[0])
                except Exception:
                    corrb = 0.0
                baseN = results_df.loc[results_df['data_experiment']==exp, 'N_base_m'].values[0]
                Ncb = baseN + corrb if not np.isnan(baseN) else np.nan
                boot_preds[exp].append(Ncb)
        # aggregate percentiles
        lo_list, med_list, hi_list = [], [], []
        for exp in exp_list:
            arr = np.array([v for v in boot_preds[exp] if (v is not None and not np.isnan(v))])
            if arr.size > 0:
                lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
            else:
                lo, med, hi = (np.nan, results_df.loc[results_df['data_experiment']==exp, 'N_corrected'].values[0], np.nan)
            lo_list.append(lo); med_list.append(med); hi_list.append(hi)
        results_df['N_lo'] = lo_list
        results_df['N_med_boot'] = med_list
        results_df['N_hi'] = hi_list
        results_df.to_csv(os.path.join(out_dir, "experiments_rul_estimates_with_bootstrap.csv"), index=False)
        if verbose: print(f"Saved experiments_rul_estimates_with_bootstrap.csv")
    else:
        if verbose: print("Skipping bootstrap: no training data for residual regressor.")

    # ---------------- Per-cycle RUL estimates (attach to cycles) ----------------
    # For each cycle row, compute RUL_est = N_corrected - Cycle_Index
    cycles_out = cycles.copy()
    cycles_out = cycles_out.merge(results_df[['data_experiment','N_corrected','N_med_boot']], on='data_experiment', how='left')
    cycles_out['RUL_est'] = cycles_out['N_corrected'] - cycles_out['Cycle_Index']
    cycles_out['RUL_est_boot_med'] = cycles_out['N_med_boot'] - cycles_out['Cycle_Index']
    cycles_out['RUL_est'] = cycles_out['RUL_est'].clip(lower=0)
    cycles_out['RUL_est_boot_med'] = cycles_out['RUL_est_boot_med'].clip(lower=0)
    cycles_out.to_csv(os.path.join(out_dir, "cycles_with_rul_estimates.csv"), index=False)
    if verbose: print("Saved cycles_with_rul_estimates.csv")

    print("Pipeline finished.")

# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles_csv", type=str, required=True, help="CSV with cycles data (data_experiment, Cycle_Index, SOH or Capacity, ...)")
    parser.add_argument("--meta_csv", type=str, required=True, help="CSV with metadata per experiment (data_experiment, c_nominal, C_rate, DOD, T)")
    parser.add_argument("--out_dir", type=str, default="./results", help="output directory")
    parser.add_argument("--n_boot", type=int, default=N_BOOT, help="bootstrap repetitions")
    args = parser.parse_args()
    N_BOOT = args.n_boot
    run_pipeline(args.cycles_csv, args.meta_csv, out_dir=args.out_dir, verbose=True)
