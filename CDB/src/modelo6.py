#!/usr/bin/env python3
# hybrid_full_nonlin_ensemble_saved.py
"""
Versión del híbrido que guarda los artefactos necesarios para validación posterior.
"""

import os, argparse, math, warnings, json, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from tqdm import tqdm
import joblib, matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from scipy.linalg import lstsq
from sklearn.linear_model import HuberRegressor

try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:
    from sklearn.ensemble import RandomForestRegressor
    _HAS_XGB = False

# ---------------- user params ----------------
EPSILON = 0.7792
FG_COEF = -2.364871e-9
FG_ALPHA = 1.4304
FG_BETA  = -0.6402
FG_GAMMA = 1.1970
SOH_EOL_DEFAULT = None
N_EARLY = 4
MIN_K_POINTS = 3
DEFAULT_N_MODELS = 40
DEFAULT_N_BOOT = 40
RANDOM_SEED = 42

# ---------------- utils ----------------
def compute_FG(dod,C_rate,Tc):
    return float(FG_COEF * (max(float(dod),1e-9) ** FG_ALPHA) * (max(float(C_rate),1e-9) ** FG_BETA) * (float(Tc) ** FG_GAMMA))

def fit_local_linear_k(t, C, epsilon=1.35):
    """
    Ajuste lineal robusto usando HuberRegressor
    C(t) = C0 - k*t
    """

    if len(t) < MIN_K_POINTS:
        return (np.nan, np.nan)

    try:
        t = np.asarray(t, dtype=float).reshape(-1, 1)
        C = np.asarray(C, dtype=float)

        model = HuberRegressor(
            epsilon=epsilon,      # parámetro robustez
            alpha=0.0,            # sin regularización
            fit_intercept=True,
            max_iter=100
        )

        model.fit(t, C)

        slope = model.coef_[0]
        intercept = model.intercept_

        C0 = float(intercept)
        k = float(-slope)

        if not np.isfinite(k) or k <= 0:
            return (C0, np.nan)

        return (C0, k)

    except Exception:
        return (np.nan, np.nan)

def extract_early_features(g, n_early=N_EARLY):
    g = g.sort_values('Cycle_Index')
    head = g.iloc[:min(len(g), n_early)]
    t = head['Cycle_Index'].values.astype(float)
    soh = head['SOH'].values.astype(float)
    slope = float(np.polyfit(t, soh, 1)[0]) if len(t)>=2 else 0.0
    delta = float(soh[-1]-soh[0]) if len(soh)>0 else 0.0
    mean_soh = float(np.mean(soh)) if len(soh)>0 else np.nan
    std_soh = float(np.std(soh)) if len(soh)>0 else np.nan
    return {'early_slope':slope, 'early_delta':delta, 'early_mean_soh':mean_soh, 'early_std_soh':std_soh, 'n_early':len(head)}

def solve_N_from_k_C0(C0,k,soh_eol):
    if not np.isfinite(k) or k<=0: return np.nan
    N = (soh_eol - C0)/(-k)
    return float(N) if (np.isfinite(N) and N>0) else np.nan

# ---------------- main pipeline ----------------
def run(data_csv, outdir='./results', n_models=DEFAULT_N_MODELS, n_boot=DEFAULT_N_BOOT, seed=RANDOM_SEED, soh_eol=None):
    np.random.seed(seed)
    os.makedirs(outdir, exist_ok=True)
    models_dir = os.path.join(outdir, 'models')
    figs_dir = os.path.join(outdir, 'figures')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)

    # logging
    log_lines = []
    def log(s, print_it=True):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {s}"
        log_lines.append(line)
        if print_it: print(line)
    log("Loading data " + data_csv)

    df = pd.read_csv(data_csv)

    # --- per-experiment baseline, local k, early features
    exp_rows=[]; feat_rows=[]
    for exp,g in df.groupby('id'):
        g = g.sort_values('Cycle_Index')
        C0_local, k_local = fit_local_linear_k(g['Cycle_Index'].values, g['SOH'].values)
        DOD = float(g['DOD'].iloc[0]); Cr = float(g['C_rate'].iloc[0]); T = float(g['Temperatura'].iloc[0])
        FG = compute_FG(DOD, Cr, T)
        k_base = -EPSILON * FG
        ef = extract_early_features(g, n_early=N_EARLY)
        exp_rows.append({'id':exp,'C0_local':C0_local,'k_local':k_local,'k_base':k_base,'C_rate':Cr,'DOD':DOD,'Temperatura':T,'FG':FG,'n_obs':len(g)})
        ef.update({'id':exp}); feat_rows.append(ef)

    exp_df = pd.DataFrame(exp_rows)
    feats_df = pd.DataFrame(feat_rows).set_index('id')
    exp_df = exp_df.merge(feats_df.reset_index(), on='id', how='left')
    exp_df['absFG'] = np.abs(exp_df['FG']) + 1e-30
    exp_df['log_absFG'] = np.log(exp_df['absFG'])
    exp_df['log_Crate'] = np.log(exp_df['C_rate'] + 1e-9)
    exp_df['log_DOD'] = np.log(exp_df['DOD'] + 1e-9)
    exp_df.to_csv(os.path.join(outdir,'experiments_k_estimates.csv'), index=False)
    log("Saved experiments_k_estimates.csv")

    # ---------- Component A setup ----------
    feature_exp = ['log_absFG','log_Crate','log_DOD','early_slope','early_delta','early_mean_soh','n_early']
    train_exp = exp_df[exp_df['k_local'].notnull() & (exp_df['k_local']>0) & (exp_df['k_base']>0)].copy()
    imputer_exp = SimpleImputer(strategy='median')
    if train_exp.shape[0] >= 3:
        train_exp['r_local'] = train_exp['k_local'] / train_exp['k_base']
        train_exp = train_exp[train_exp['r_local']>0]
        Xexp = imputer_exp.fit_transform(train_exp[feature_exp].values)
        yexp = np.log(train_exp['r_local'].values)
    else:
        imputer_exp.fit(exp_df[feature_exp].fillna(0).values)
        Xexp = None; yexp = None
        log("Warning: too few exp with k_local -> Component A fallback to r=1 mostly")

    # SAVE: save imputer_exp and feature list
    joblib.dump(imputer_exp, os.path.join(models_dir, "imputer_exp.joblib"))
    joblib.dump(feature_exp, os.path.join(models_dir, "feature_exp.joblib"))
    log("Saved imputer_exp and feature_exp list.")

    # ---------- Component B setup ----------
    df = df.merge(exp_df[['id','C0_local','k_base']], on='id', how='left')
    df['C_base'] = df['C0_local'] - df['k_base'] * df['Cycle_Index']
    df['residual_base'] = df['SOH'] - df['C_base']
    df['cycle'] = df['Cycle_Index'].astype(float)
    df['cycle_sq'] = df['cycle']**2
    df['cycle_sqrt'] = np.sqrt(df['cycle'] + 1e-9)
    df = df.merge(exp_df[['id'] + feature_exp + ['k_local','k_base','C0_local']], on='id', how='left')
    feature_cycle = ['cycle','cycle_sq','cycle_sqrt','log_absFG','log_Crate','log_DOD','early_slope','early_delta','early_mean_soh','n_early']
    imputer_cycle = SimpleImputer(strategy='median')
    X_cycle_all = imputer_cycle.fit_transform(df[feature_cycle].fillna(0).values)
    y_cycle_all = df['residual_base'].values
    joblib.dump(imputer_cycle, os.path.join(models_dir, "imputer_cycle.joblib"))
    joblib.dump(feature_cycle, os.path.join(models_dir, "feature_cycle.joblib"))
    log("Saved imputer_cycle and feature_cycle list.")

    if len(y_cycle_all) < 10:
        log("Too few cycles to train residual model; skipping component B.")
        X_cycle_all = None

    # ---------- Ensemble + Bootstrap (save each trained A as ensemble member) ----------
    seeds = [int(seed + i*11) for i in range(n_models)]
    ensemble_results = {exp: [] for exp in exp_df['id'].values}
    models_meta = []
    saved_ensemble_files = []
    for b in tqdm(range(n_boot), desc="bootstraps"):
        exps = exp_df['id'].values
        samp_exps = np.random.choice(exps, size=len(exps), replace=True)
        # train compA if possible
        trained_A = None
        if Xexp is not None and yexp is not None and len(train_exp)>0:
            train_mask = train_exp['id'].isin(samp_exps)
            Xb = imputer_exp.transform(train_exp[train_mask][feature_exp].values)
            yb = np.log(train_exp[train_mask]['r_local'].values)
            if len(yb) >= 3:
                if _HAS_XGB:
                    mA = xgb.XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05, random_state=seed + b, verbosity=0)
                else:
                    from sklearn.ensemble import RandomForestRegressor
                    mA = RandomForestRegressor(n_estimators=250, random_state=seed + b)
                try:
                    mA.fit(Xb, yb)
                    trained_A = mA
                    # SAVE ensemble member
                    fname = os.path.join(models_dir, f"ensemble_model_A_boot_{b}.joblib")
                    joblib.dump(mA, fname)
                    saved_ensemble_files.append(fname)
                except Exception as e:
                    log(f"Bootstrap {b} compA fit failed: {e}")
                    trained_A = None

        # train compB if possible (we choose NOT to save each compB to avoid many files; final compB will be saved later)
        trained_B = None
        if X_cycle_all is not None:
            mask = df['id'].isin(samp_exps)
            Xb_cycle = imputer_cycle.transform(df.loc[mask, feature_cycle].fillna(0).values)
            yb_cycle = df.loc[mask, 'residual_base'].values
            if len(yb_cycle) >= 20:
                if _HAS_XGB:
                    mB = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.03, random_state=seed + b, verbosity=0)
                else:
                    from sklearn.ensemble import RandomForestRegressor
                    mB = RandomForestRegressor(n_estimators=300, random_state=seed + b)
                try:
                    mB.fit(Xb_cycle, yb_cycle)
                    trained_B = mB
                except Exception as e:
                    log(f"Bootstrap {b} compB fit failed: {e}")
                    trained_B = None

        # predict r for all exp or fallback 1
        if trained_A is not None:
            X_exp_all = imputer_exp.transform(exp_df[feature_exp].fillna(0).values)
            logr_pred_all = trained_A.predict(X_exp_all)
            r_pred_all = np.exp(logr_pred_all)
        else:
            r_pred_all = np.ones(len(exp_df))

        k_pred_base = r_pred_all * exp_df['k_base'].values

        if trained_B is not None:
            X_cycle_pred = imputer_cycle.transform(df[feature_cycle].fillna(0).values)
            resid_pred_all = trained_B.predict(X_cycle_pred)
        else:
            resid_pred_all = np.zeros(len(df))

        for idx, exp in enumerate(exp_df['id'].values):
            k_samp = float(k_pred_base[idx]) if np.isfinite(k_pred_base[idx]) else np.nan
            ensemble_results[exp].append({'k': k_samp})

        models_meta.append({'bootstrap': b, 'trained_A': trained_A is not None, 'trained_B': trained_B is not None})

    # SAVE meta list of ensemble files
    joblib.dump(saved_ensemble_files, os.path.join(models_dir, "ensemble_files_list.joblib"))
    joblib.dump(models_meta, os.path.join(models_dir, "models_meta.joblib"))
    log(f"Saved ensemble member filenames ({len(saved_ensemble_files)}) and models_meta.joblib")

    # Aggregate ensemble_results
    rows=[]
    for exp in exp_df['id'].values:
        ks = np.array([e['k'] for e in ensemble_results[exp] if np.isfinite(e['k']) and e['k']>0.0])
        if ks.size == 0:
            ks = np.array([exp_df.loc[exp_df['id']==exp,'k_base'].values[0]])
        k_lo, k_med, k_hi = np.nanpercentile(ks, [2.5,50,97.5])
        C0 = float(exp_df.loc[exp_df['id']==exp,'C0_local'].values[0])
        if soh_eol is not None:
            N_samp = np.array([solve_N_from_k_C0(C0, kv, soh_eol) for kv in ks])
            N_valid = N_samp[np.isfinite(N_samp)]
            if N_valid.size>0:
                N_lo, N_med, N_hi = np.nanpercentile(N_valid, [2.5,50,97.5])
            else:
                N_lo=N_med=N_hi=np.nan
        else:
            N_lo=N_med=N_hi=np.nan
        rows.append({'id':exp,'k_lo':k_lo,'k_med':k_med,'k_hi':k_hi,'N_lo':N_lo,'N_med':N_med,'N_hi':N_hi})
    res_df = pd.DataFrame(rows); res_df.to_csv(os.path.join(outdir,'experiments_ensemble_full.csv'), index=False)
    log("Saved experiments_ensemble_full.csv")

    # Re-train and save final compA on full exp_df if possible
    compA_final = None
    train_exp_full = exp_df[exp_df['k_local'].notnull() & (exp_df['k_local']>0) & (exp_df['k_base']>0)].copy()
    if train_exp_full.shape[0] >= 3:
        train_exp_full['r_local'] = train_exp_full['k_local'] / train_exp_full['k_base']
        train_exp_full = train_exp_full[train_exp_full['r_local']>0]
        Xexp_full = imputer_exp.transform(train_exp_full[feature_exp].fillna(0).values)
        yexp_full = np.log(train_exp_full['r_local'].values)
        if _HAS_XGB:
            compA_final = xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.03, verbosity=0)
        else:
            from sklearn.ensemble import RandomForestRegressor
            compA_final = RandomForestRegressor(n_estimators=300)
        compA_final.fit(Xexp_full, yexp_full)
        joblib.dump(compA_final, os.path.join(models_dir,'final_compA_model.joblib'))
        log("Saved final_compA_model.joblib")
    else:
        log("Not enough data to train final compA.")

    # Re-train final compB on full cycles if any trained_B existed
    trained_B_any = any(m['trained_B'] for m in models_meta)
    finalB = None
    if trained_B_any and len(y_cycle_all) >= 20:
        if _HAS_XGB:
            finalB = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.03, verbosity=0)
        else:
            from sklearn.ensemble import RandomForestRegressor
            finalB = RandomForestRegressor(n_estimators=300)
        Xfull = imputer_cycle.transform(df[feature_cycle].fillna(0).values)
        finalB.fit(Xfull, df['residual_base'].values)
        joblib.dump(finalB, os.path.join(models_dir,'final_residual_model.joblib'))
        log("Saved final_residual_model.joblib")
    else:
        log("No final residual model saved (no trained_B or insufficient data).")

    # Save models metadata (files, FG params, EPSILON)
    meta = {
        'created_at': time.strftime("%Y-%m-%d %H:%M:%S"),
        'n_boot': n_boot,
        'n_models': n_models,
        'ensemble_files': saved_ensemble_files,
        'final_compA_file': os.path.join(models_dir,'final_compA_model.joblib') if compA_final is not None else None,
        'final_residual_file': os.path.join(models_dir,'final_residual_model.joblib') if finalB is not None else None,
        'imputer_exp': os.path.join(models_dir,'imputer_exp.joblib'),
        'imputer_cycle': os.path.join(models_dir,'imputer_cycle.joblib'),
        'feature_exp': os.path.join(models_dir,'feature_exp.joblib'),
        'feature_cycle': os.path.join(models_dir,'feature_cycle.joblib'),
        'EPSILON': EPSILON,
        'FG_COEF': FG_COEF,
        'FG_ALPHA': FG_ALPHA,
        'FG_BETA': FG_BETA,
        'FG_GAMMA': FG_GAMMA,
        'soh_eol': soh_eol,
        'seed': seed
    }
    joblib.dump(meta, os.path.join(models_dir,'models_meta_full.joblib'))
    log("Saved models_meta_full.joblib")

    # save training log
    with open(os.path.join(models_dir,'training_log.txt'), 'w') as f:
        f.write("\n".join(log_lines))
    log("Saved training_log.txt")

    # --- plotting (same as before) ---
    for exp in exp_df['id'].values:
        g = df[df['id']==exp].sort_values('Cycle_Index')
        C0 = float(exp_df.loc[exp_df['id']==exp,'C0_local'].values[0])
        max_obs = int(g['Cycle_Index'].max())
        tgrid = np.arange(0, max_obs + 200)
        ks = np.array([e['k'] for e in ensemble_results[exp] if np.isfinite(e['k']) and e['k']>0.0])
        if ks.size == 0:
            ks = np.array([exp_df.loc[exp_df['id']==exp,'k_base'].values[0]])
        resid_grid = np.zeros_like(tgrid, dtype=float)
        Cpred_arr = np.array([C0 - k * tgrid + resid_grid for k in ks])
        C_med = np.nanmedian(Cpred_arr, axis=0)
        C_lo = np.nanpercentile(Cpred_arr, 2.5, axis=0)
        C_hi = np.nanpercentile(Cpred_arr, 97.5, axis=0)
        plt.figure(figsize=(8,4))
        plt.plot(g['Cycle_Index'], g['SOH'].values, 'o', label='Observed')
        plt.plot(tgrid, C_med, '-', label='Pred median')
        plt.fill_between(tgrid, C_lo, C_hi, alpha=0.3, label='95% CI')
        if soh_eol is not None:
            plt.axhline(soh_eol, color='r', linestyle='--', label=f"EOL={soh_eol}")
        plt.title(f"Exp {exp}")
        plt.xlabel("Cycle"); plt.ylabel("SOH")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(figs_dir, f"traj_{exp}.png"))
        plt.close()

    print("Done. Results in:", outdir)

# ---------------- CLI ----------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--outdir", default="./results")
    p.add_argument("--n_models", type=int, default=DEFAULT_N_MODELS)
    p.add_argument("--n_boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--soh_eol", type=float, default=None)
    args = p.parse_args()
    run(args.data, args.outdir, n_models=args.n_models, n_boot=args.n_boot, seed=args.seed, soh_eol=args.soh_eol)
