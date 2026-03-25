#!/usr/bin/env python3
"""
Дипломная работа: PINN vs ML для прогнозирования остаточных напряжений и деформаций
===================================================================================
Полный pipeline для запуска на Google Colab (GPU T4) или локально.

Использование на Colab:
    !python colab_runner.py               # quick test (~10 мин, 5 trials)
    !python colab_runner.py --full        # полный запуск (~3ч, 45 trials)

Использование локально:
    python scripts/colab_runner.py --data-dir ./data --out-dir ./results --quick
"""

import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # headless — сохраняем PNG вместо показа
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import (
    explained_variance_score, mean_squared_error,
    mean_absolute_error, median_absolute_error,
    r2_score, max_error,
)
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")

# ─── Globals ──────────────────────────────────────────────────────────────────
SEED     = 42
N_R      = 20
COMP_STRESS = ["σ_rr", "σ_θθ", "σ_zz"]
COMP_STRAIN = ["ε_rr", "ε_θθ", "ε_zz"]
SMOOTH_ACTS = {"tanh": nn.Tanh(), "softplus": nn.Softplus(), "selu": nn.SELU()}


# ═══════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════

def is_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def setup_colab_drive(drive_folder="PINN_diploma"):
    """Монтирует Google Drive и возвращает путь к папке с данными."""
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive", force_remount=False)
    base = f"/content/drive/MyDrive/{drive_folder}"
    os.makedirs(base, exist_ok=True)
    return base


def get_device():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {dev}")
    if dev.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    return dev


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


R_GRID = np.linspace(0.0, 1.0, N_R, dtype=np.float32)


def build_flat_dataset(X_raw, y_raw, n_r=20):
    """(3, N, 5) + (3, N, 20) → X_flat (N*n_r, 6), y_flat (N*n_r, 3)"""
    n_cases = X_raw.shape[1]
    r_grid  = np.linspace(0.0, 1.0, n_r, dtype=np.float32)
    proc    = X_raw[0].astype(np.float32)
    proc_rep = np.repeat(proc, n_r, axis=0)
    r_rep    = np.tile(r_grid, n_cases)[:, None]
    X_flat   = np.hstack([proc_rep, r_rep])
    y_flat   = np.hstack([y_raw[i].reshape(-1, 1).astype(np.float32) for i in range(3)])
    return X_flat, y_flat, proc


# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def split_by_cases(X_flat, y_flat, n_r=20, test_frac=0.15, n_splits=2, seed=42):
    n_cases = len(X_flat) // n_r
    idx = np.arange(n_cases)
    idx_main, idx_test = train_test_split(idx, test_size=test_frac, random_state=seed)

    def flatten_idx(idxs):
        rows = np.concatenate([np.arange(i * n_r, (i + 1) * n_r) for i in idxs])
        return X_flat[rows], y_flat[rows]

    X_test, y_test = flatten_idx(idx_test)
    folds = []
    if n_splits > 1:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for ti, vi in kf.split(idx_main):
            X_tr, y_tr = flatten_idx(idx_main[ti])
            X_vl, y_vl = flatten_idx(idx_main[vi])
            folds.append((X_tr, y_tr, X_vl, y_vl))
    else:
        X_tr, y_tr = flatten_idx(idx_main)
        folds.append((X_tr, y_tr, X_test, y_test))
    return X_test, y_test, folds


def clean_arrays(X, y):
    mask = np.isfinite(X).all(1) & np.isfinite(y).all(1)
    return X[mask], y[mask]


# ── Von Mises ────────────────────────────────────────────────────────────────

def von_mises_stress(s):
    """σ_vm = √(½·((σ_rr−σ_θθ)²+(σ_θθ−σ_zz)²+(σ_zz−σ_rr)²))"""
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1])**2 +
                          (s[:, 1] - s[:, 2])**2 +
                          (s[:, 2] - s[:, 0])**2))


def von_mises_strain(e):
    """ε_vm = √(2/3·(ε_rr²+ε_θθ²+ε_zz²))"""
    return np.sqrt(2.0 / 3.0 * np.sum(e**2, axis=1))


# ── Metrics ──────────────────────────────────────────────────────────────────

def smape(y_true, y_pred, eps=1e-8):
    """Symmetric Mean Absolute Percentage Error (zero-safe)."""
    num = np.abs(y_true - y_pred)
    den = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(2.0 * num / den))


def compute_metrics(y_true, y_pred, comp_names, vm_func):
    res = {}
    for i, c in enumerate(comp_names):
        res[f"RMSE_{c}"] = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        res[f"R²_{c}"]   = r2_score(y_true[:, i], y_pred[:, i])
        res[f"SMAPE_{c}"] = smape(y_true[:, i], y_pred[:, i])
    yf, pf = y_true.ravel(), y_pred.ravel()
    res["RMSE_all"]  = np.sqrt(mean_squared_error(yf, pf))
    res["R²_all"]    = r2_score(yf, pf)
    res["MaxError"]  = max_error(yf, pf)
    res["SMAPE_all"] = smape(yf, pf)
    vt, vp = vm_func(y_true), vm_func(y_pred)
    res["VM_RMSE"] = np.sqrt(mean_squared_error(vt, vp))
    res["VM_R²"]   = r2_score(vt, vp)
    return res


def print_metrics(res, title=""):
    print(f"\n{'═' * 60}\n  {title}\n{'═' * 60}")
    for k, v in res.items():
        fmt = f"{v:+.6f}" if "R²" in k else f"{v:.6f}"
        print(f"  {k:<22}: {fmt}")


# ── Scaler ───────────────────────────────────────────────────────────────────

class ZScoreScaler:
    def fit(self, y):
        self.mean_ = y.mean(0, keepdims=True).astype(np.float32)
        self.std_  = y.std(0, keepdims=True).astype(np.float32)
        self.std_[self.std_ < 1e-10] = 1.0
        return self

    def transform(self, y):
        return (y - self.mean_) / self.std_

    def inverse(self, y_sc):
        return y_sc * self.std_ + self.mean_

    def to_torch(self, dev):
        return (torch.FloatTensor(self.mean_).to(dev),
                torch.FloatTensor(self.std_).to(dev))


# ═══════════════════════════════════════════════════════════════════════════════
#  MODELS
# ═══════════════════════════════════════════════════════════════════════════════

# ── GBR ──────────────────────────────────────────────────────────────────────

def train_gbr(X_flat, y_flat, comp_names, vm_func, label, seed=42):
    X_test, y_test, folds = split_by_cases(X_flat, y_flat, n_splits=1, seed=seed)
    X_tr, y_tr = folds[0][0], folds[0][1]

    print(f"\n{'=' * 60}\n  GBR — {label}\n{'=' * 60}")
    y_pred = np.zeros_like(y_test)
    t0 = time.time()
    for i, c in enumerate(comp_names):
        gbr = GradientBoostingRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, random_state=seed)
        gbr.fit(X_tr, y_tr[:, i])
        y_pred[:, i] = gbr.predict(X_test)
        print(f"  {c}: R²={r2_score(y_test[:, i], y_pred[:, i]):+.4f}")
    dt = time.time() - t0

    m = compute_metrics(y_test, y_pred, comp_names, vm_func)
    m["train_time_s"] = dt
    print(f"  → R²_all={m['R²_all']:+.4f}  VM_R²={m['VM_R²']:+.4f}  [{dt:.0f}s]")
    return y_pred, m, X_test, y_test


# ── MLP Network ─────────────────────────────────────────────────────────────

class MLPBaseline(nn.Module):
    def __init__(self, layer_sizes, activation="relu"):
        super().__init__()
        act_map = {"relu": nn.ReLU(), "tanh": nn.Tanh(),
                   "selu": nn.SELU(), "softplus": nn.Softplus()}
        act_fn = act_map.get(activation, nn.ReLU())
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(act_fn)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp_optuna(X_flat, y_flat, comp_names, vm_func, label,
                     n_trials=35, n_splits=2, seed=42, device=None):
    if device is None:
        device = get_device()
    X_test, y_test, folds = split_by_cases(X_flat, y_flat, n_splits=n_splits, seed=seed)
    n_out = y_flat.shape[1]
    print(f"\n{'=' * 60}\n  MLP + Optuna — {label} ({n_trials} trials)\n{'=' * 60}")

    def objective(trial):
        k = trial.suggest_int("n_layers", 2, 7)
        units = [trial.suggest_int(f"u{i}", 48, 220) for i in range(k)]
        act = trial.suggest_categorical("act", ["relu", "tanh", "selu"])
        lr = trial.suggest_float("lr", 1e-4, 2e-3, log=True)
        bs = trial.suggest_categorical("bs", [512, 2048])
        ep = trial.suggest_int("ep", 150, 450)

        worst = 0
        for Xt, yt, Xv, yv in folds:
            Xt, yt = clean_arrays(Xt, yt)
            Xv, yv = clean_arrays(Xv, yv)
            sc = ZScoreScaler().fit(yt)
            Xt_t = torch.FloatTensor(Xt).to(device)
            yt_t = torch.FloatTensor(sc.transform(yt)).to(device)
            Xv_t = torch.FloatTensor(Xv).to(device)
            yv_t = torch.FloatTensor(sc.transform(yv)).to(device)
            mx = Xt_t.mean(0, keepdim=True)
            sx = Xt_t.std(0, keepdim=True); sx[sx == 0] = 1
            Xts = (Xt_t - mx) / sx
            Xvs = (Xv_t - mx) / sx

            model = MLPBaseline([Xt.shape[1]] + units + [n_out], act).to(device)
            opt_m = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            crit = nn.MSELoss()
            loader = DataLoader(TensorDataset(Xts, yt_t), batch_size=bs, shuffle=True)

            bv = 1e9; pat = 0
            for _ in range(ep):
                model.train()
                for Xb, yb in loader:
                    opt_m.zero_grad()
                    crit(model(Xb), yb).backward()
                    opt_m.step()
                model.eval()
                with torch.no_grad():
                    vl = crit(model(Xvs), yv_t).item()
                if vl < bv:
                    bv = vl; pat = 0
                else:
                    pat += 1
                    if pat >= 15:
                        break
            model.eval()
            with torch.no_grad():
                pred = sc.inverse(model(Xvs).cpu().numpy())
            worst = max(worst, np.sqrt(mean_squared_error(yv, pred)))
        return worst

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    bp = study.best_params
    print(f"  Best params: {bp}")

    # ── Final train ──
    X_tr, y_tr = folds[0][0], folds[0][1]
    X_tr, y_tr = clean_arrays(X_tr, y_tr)
    X_test, y_test = clean_arrays(X_test, y_test)
    sc = ZScoreScaler().fit(y_tr)

    Xtr = torch.FloatTensor(X_tr).to(device)
    ytr = torch.FloatTensor(sc.transform(y_tr)).to(device)
    Xte = torch.FloatTensor(X_test).to(device)
    yte = torch.FloatTensor(sc.transform(y_test)).to(device)
    mx = Xtr.mean(0, keepdim=True)
    sx = Xtr.std(0, keepdim=True); sx[sx == 0] = 1
    Xtr_s = (Xtr - mx) / sx
    Xte_s = (Xte - mx) / sx

    k = bp["n_layers"]; units = [bp[f"u{i}"] for i in range(k)]
    model = MLPBaseline([X_tr.shape[1]] + units + [n_out], bp["act"]).to(device)
    opt_m = optim.AdamW(model.parameters(), lr=bp["lr"], weight_decay=1e-4)
    crit = nn.MSELoss()
    loader = DataLoader(TensorDataset(Xtr_s, ytr), batch_size=bp["bs"], shuffle=True)

    t0 = time.time()
    hist = {"train": [], "test": []}
    bv = 1e9; pat = 0; bst = None
    for epoch in range(bp["ep"]):
        model.train()
        for Xb, yb in loader:
            opt_m.zero_grad()
            crit(model(Xb), yb).backward()
            opt_m.step()
        model.eval()
        with torch.no_grad():
            trl = crit(model(Xtr_s), ytr).item()
            tel = crit(model(Xte_s), yte).item()
        hist["train"].append(trl)
        hist["test"].append(tel)
        if tel < bv:
            bv = tel; pat = 0
            bst = {k_: v.clone() for k_, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 25:
                print(f"  Early stop ep {epoch}")
                break
    dt = time.time() - t0
    if bst:
        model.load_state_dict(bst)
    model.eval()
    with torch.no_grad():
        pred = sc.inverse(model(Xte_s).cpu().numpy())

    m = compute_metrics(y_test, pred, comp_names, vm_func)
    m["train_time_s"] = dt
    print_metrics(m, f"MLP {label} — Test")
    return model, pred, m, X_test, y_test, hist, bp


# ── PINN Network ─────────────────────────────────────────────────────────────

class PINNNetwork(nn.Module):
    def __init__(self, layer_sizes, activation="tanh"):
        super().__init__()
        act_fn = SMOOTH_ACTS[activation]
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(act_fn)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════════════════
#  PHYSICS LOSSES — STRESS
# ═══════════════════════════════════════════════════════════════════════════════

def stress_equilibrium_loss(model, X_std, ym, ys, mx, sx):
    """dσ_rr/dr + (σ_rr − σ_θθ)/r = 0"""
    p = X_std[:, :-1].detach()
    r = X_std[:, -1:].detach().requires_grad_(True)
    X_in = torch.cat([p, r], dim=1)

    sig_sc = model(X_in)
    sig = sig_sc * ys + ym

    ds = torch.autograd.grad(
        sig_sc[:, 0], r, torch.ones_like(sig_sc[:, 0]),
        create_graph=True)[0].squeeze(-1)
    ds_phys = (ys[0, 0] / sx[0, -1]) * ds

    r_phys = r.squeeze(-1) * sx[0, -1] + mx[0, -1]
    mask = r_phys > 0.02
    if mask.sum() < 2:
        return torch.tensor(0.0, device=X_std.device)

    residual = ds_phys[mask] + (sig[:, 0][mask] - sig[:, 1][mask]) / r_phys[mask]
    sc2 = (ys[0]**2).mean().item() + 1e-12
    return torch.mean(residual**2) / sc2


def stress_bc_loss(model, X_std, ym, ys, mx, sx):
    """σ_rr(r=1) = 0"""
    r_phys = X_std[:, -1] * sx[0, -1] + mx[0, -1]
    mask = r_phys > 0.98
    if mask.sum() < 1:
        return torch.tensor(0.0, device=X_std.device)
    sig = model(X_std[mask]) * ys + ym
    sc2 = (ys[0]**2).mean().item() + 1e-12
    return torch.mean(sig[:, 0]**2) / sc2


def stress_self_eq_loss(model, X_std, ym, ys, mx, sx, n_r=20):
    """∫₀¹ σ_zz·r dr = 0"""
    r_phys = X_std[:, -1] * sx[0, -1] + mx[0, -1]
    sig = model(X_std) * ys + ym
    sig_zz = sig[:, 2]
    N = sig_zz.shape[0]
    n_full = (N // n_r) * n_r
    if n_full < n_r:
        return torch.tensor(0.0, device=X_std.device)
    sig_g = sig_zz[:n_full].reshape(-1, n_r)
    r_g = r_phys[:n_full].reshape(-1, n_r)
    integ = sig_g * r_g
    dr = r_g[:, 1:] - r_g[:, :-1]
    trap = 0.5 * (integ[:, :-1] + integ[:, 1:]) * dr
    sc2 = (ys[0]**2).mean().item() + 1e-12
    return torch.mean(trap.sum(dim=1)**2) / sc2


def stress_physics_loss(model, X_std, ym, ys, mx, sx):
    L_eq = stress_equilibrium_loss(model, X_std, ym, ys, mx, sx)
    L_bc = stress_bc_loss(model, X_std, ym, ys, mx, sx)
    L_se = stress_self_eq_loss(model, X_std, ym, ys, mx, sx)
    return L_eq + 0.5 * L_bc + 0.3 * L_se


# ═══════════════════════════════════════════════════════════════════════════════
#  PHYSICS LOSSES — STRAIN
# ═══════════════════════════════════════════════════════════════════════════════

def strain_incompressibility_loss(model, X_std, ym, ys, mx, sx):
    """ε_rr + ε_θθ + ε_zz = 0"""
    eps = model(X_std) * ys + ym
    vol = eps.sum(dim=1)
    sc2 = (ys[0]**2).mean().item() + 1e-12
    return torch.mean(vol**2) / sc2


def strain_kinematic_loss(model, X_std, ym, ys, mx, sx):
    """ε_r − ε_θ = r · dε_θ/dr  (Saint-Venant)"""
    p = X_std[:, :-1].detach()
    r = X_std[:, -1:].detach().requires_grad_(True)
    X_in = torch.cat([p, r], dim=1)

    eps_sc = model(X_in)
    eps = eps_sc * ys + ym

    de_tt = torch.autograd.grad(
        eps_sc[:, 1], r, torch.ones_like(eps_sc[:, 1]),
        create_graph=True)[0].squeeze(-1)
    de_tt_phys = (ys[0, 1] / sx[0, -1]) * de_tt

    r_phys = r.squeeze(-1) * sx[0, -1] + mx[0, -1]
    mask = r_phys > 0.02
    if mask.sum() < 2:
        return torch.tensor(0.0, device=X_std.device)

    residual = eps[:, 0][mask] - eps[:, 1][mask] - r_phys[mask] * de_tt_phys[mask]
    sc2 = (ys[0]**2).mean().item() + 1e-12
    return torch.mean(residual**2) / sc2


def strain_physics_loss(model, X_std, ym, ys, mx, sx):
    L_inc = strain_incompressibility_loss(model, X_std, ym, ys, mx, sx)
    L_kin = strain_kinematic_loss(model, X_std, ym, ys, mx, sx)
    return L_inc + L_kin


# ═══════════════════════════════════════════════════════════════════════════════
#  PINN + OPTUNA TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_pinn_optuna(X_flat, y_flat, comp_names, vm_func,
                      phys_loss_fn, label,
                      n_trials=40, n_splits=2, seed=42, device=None):
    if device is None:
        device = get_device()
    X_test, y_test, folds = split_by_cases(X_flat, y_flat, n_splits=n_splits, seed=seed)
    n_out = y_flat.shape[1]
    print(f"\n{'=' * 60}\n  PINN + Optuna — {label} ({n_trials} trials)\n{'=' * 60}")

    def objective(trial):
        k = trial.suggest_int("n_layers", 3, 7)
        units = [trial.suggest_int(f"u{i}", 48, 220) for i in range(k)]
        act = trial.suggest_categorical("act", list(SMOOTH_ACTS.keys()))
        lr = trial.suggest_float("lr", 5e-5, 2e-3, log=True)
        bs = trial.suggest_categorical("bs", [512, 2048])
        ep = trial.suggest_int("ep", 200, 500)
        lp = trial.suggest_float("lp", 1e-4, 30.0, log=True)
        clip = trial.suggest_float("clip", 0.5, 4.0)

        worst = 0
        for Xt, yt, Xv, yv in folds:
            Xt, yt = clean_arrays(Xt, yt)
            Xv, yv = clean_arrays(Xv, yv)
            sc = ZScoreScaler().fit(yt)
            Xt_t = torch.FloatTensor(Xt).to(device)
            yt_t = torch.FloatTensor(sc.transform(yt)).to(device)
            Xv_t = torch.FloatTensor(Xv).to(device)
            yv_t = torch.FloatTensor(sc.transform(yv)).to(device)
            mx = Xt_t.mean(0, keepdim=True)
            sx = Xt_t.std(0, keepdim=True); sx[sx == 0] = 1
            Xts = (Xt_t - mx) / sx
            Xvs = (Xv_t - mx) / sx
            ym, ys = sc.to_torch(device)

            model = PINNNetwork([Xt.shape[1]] + units + [n_out], act).to(device)
            opt_m = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            crit = nn.MSELoss()
            loader = DataLoader(TensorDataset(Xts, yt_t), batch_size=bs, shuffle=True)

            bv = 1e9; pat = 0
            for _ in range(ep):
                model.train()
                for Xb, yb in loader:
                    opt_m.zero_grad()
                    loss = crit(model(Xb), yb) + lp * phys_loss_fn(model, Xb, ym, ys, mx, sx)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    opt_m.step()
                model.eval()
                with torch.no_grad():
                    vl = crit(model(Xvs), yv_t).item()
                if vl < bv:
                    bv = vl; pat = 0
                else:
                    pat += 1
                    if pat >= 18:
                        break
            model.eval()
            with torch.no_grad():
                pred = sc.inverse(model(Xvs).cpu().numpy())
            worst = max(worst, np.sqrt(mean_squared_error(yv, pred)))
        return worst

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    bp = study.best_params
    print(f"  Best params: {bp}")

    # ── Final train ──
    X_tr, y_tr = folds[0][0], folds[0][1]
    X_tr, y_tr = clean_arrays(X_tr, y_tr)
    X_test, y_test = clean_arrays(X_test, y_test)
    sc = ZScoreScaler().fit(y_tr)
    Xtr = torch.FloatTensor(X_tr).to(device)
    ytr = torch.FloatTensor(sc.transform(y_tr)).to(device)
    Xte = torch.FloatTensor(X_test).to(device)
    yte = torch.FloatTensor(sc.transform(y_test)).to(device)
    mx = Xtr.mean(0, keepdim=True)
    sx = Xtr.std(0, keepdim=True); sx[sx == 0] = 1
    Xtr_s = (Xtr - mx) / sx
    Xte_s = (Xte - mx) / sx
    ym, ys = sc.to_torch(device)

    k = bp["n_layers"]; units = [bp[f"u{i}"] for i in range(k)]
    lp = bp["lp"]; clip = bp.get("clip", 2.0)
    model = PINNNetwork([X_tr.shape[1]] + units + [n_out], bp["act"]).to(device)
    opt_m = optim.AdamW(model.parameters(), lr=bp["lr"], weight_decay=1e-4)
    crit = nn.MSELoss()
    loader = DataLoader(TensorDataset(Xtr_s, ytr), batch_size=bp["bs"], shuffle=True)

    t0 = time.time()
    hist = {"train": [], "test": [], "phys": []}
    bv = 1e9; pat = 0; bst = None
    for epoch in range(bp["ep"]):
        model.train()
        for Xb, yb in loader:
            opt_m.zero_grad()
            loss = crit(model(Xb), yb) + lp * phys_loss_fn(model, Xb, ym, ys, mx, sx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt_m.step()
        model.eval()
        with torch.no_grad():
            trl = crit(model(Xtr_s), ytr).item()
            tel = crit(model(Xte_s), yte).item()
        pl = phys_loss_fn(model, Xtr_s, ym, ys, mx, sx).item()
        hist["train"].append(trl)
        hist["test"].append(tel)
        hist["phys"].append(pl)

        if epoch % 40 == 0:
            with torch.no_grad():
                ptmp = sc.inverse(model(Xte_s).cpu().numpy())
            r2s = [r2_score(y_test[:, i], ptmp[:, i]) for i in range(n_out)]
            print(f"  Ep {epoch:3d} | Tr {trl:.5f} Te {tel:.5f} Ph {pl:.4f} | "
                  f"R²=[{','.join(f'{r:+.3f}' for r in r2s)}]")

        if tel < bv:
            bv = tel; pat = 0
            bst = {k_: v.clone() for k_, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 28:
                print(f"  Early stop ep {epoch}")
                break

    dt = time.time() - t0
    if bst:
        model.load_state_dict(bst)
    model.eval()
    with torch.no_grad():
        pred = sc.inverse(model(Xte_s).cpu().numpy())
    m = compute_metrics(y_test, pred, comp_names, vm_func)
    m["train_time_s"] = dt
    m["lambda_physics"] = lp
    print_metrics(m, f"PINN {label} — Test")
    return model, pred, m, X_test, y_test, hist, bp


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def plot_profiles(y_test, preds, X_test, comp_names, title_pfx,
                  n_show=6, n_r=20, save_dir=None):
    colors = {"FEM": "black", "GBR": "tab:green", "MLP": "tab:orange", "PINN": "tab:blue"}
    markers = {"FEM": "o", "GBR": "^", "MLP": "s", "PINN": "D"}
    n_te = len(y_test) // n_r
    rng = np.random.default_rng(42)
    show = rng.choice(n_te, min(n_show, n_te), replace=False)

    for ci, comp in enumerate(comp_names):
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for i, ki in enumerate(show[:6]):
            ax = axes.flat[i]
            sl = slice(ki * n_r, (ki + 1) * n_r)
            r = X_test[sl, -1]
            ax.plot(r, y_test[sl, ci], "o-", color="black", ms=5, lw=1.5,
                    label="FEM", zorder=5)
            for nm, pr in preds.items():
                ax.plot(r, pr[sl, ci], markers[nm] + "--", color=colors[nm],
                        ms=4, lw=1.5, label=nm, alpha=0.8)
            r2 = r2_score(y_test[sl, ci], list(preds.values())[-1][sl, ci])
            ax.set_title(f"Case #{ki}  R²(PINN)={r2:+.4f}", fontsize=10)
            ax.set_xlabel("r/R")
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.legend(fontsize=8)
        plt.suptitle(f"{title_pfx}{comp}", fontsize=14)
        plt.tight_layout()
        if save_dir:
            fname = f"profile_{title_pfx.strip().lower()}_{comp.replace('/', '_')}.png"
            fig.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_scatter(y_test, preds, comp_names, title_pfx, save_dir=None):
    n_m = len(preds)
    n_c = len(comp_names)
    fig, axes = plt.subplots(n_c, n_m, figsize=(6 * n_m, 5 * n_c))
    if n_c == 1:
        axes = axes[None, :]
    for ci, comp in enumerate(comp_names):
        for mi, (nm, pr) in enumerate(preds.items()):
            ax = axes[ci, mi]
            ax.scatter(y_test[:, ci], pr[:, ci], s=2, alpha=0.3)
            lo = min(y_test[:, ci].min(), pr[:, ci].min())
            hi = max(y_test[:, ci].max(), pr[:, ci].max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            r2 = r2_score(y_test[:, ci], pr[:, ci])
            ax.set_title(f"{nm}: {comp}  R²={r2:+.4f}", fontsize=10)
            ax.set_xlabel("FEM")
            ax.set_ylabel("Predicted")
            ax.grid(True, alpha=0.3)
    plt.suptitle(f"{title_pfx}Scatter", fontsize=14)
    plt.tight_layout()
    if save_dir:
        fname = f"scatter_{title_pfx.strip().lower().replace(' ', '_')}.png"
        fig.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(hist, title, save_dir=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    axes[0].plot(hist["train"], label="Train", color="steelblue")
    axes[0].plot(hist["test"], label="Test", color="tomato")
    axes[0].set(xlabel="Epoch", ylabel="MSE", title="Data Loss", yscale="log")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist["phys"], color="seagreen")
    axes[1].set(xlabel="Epoch", ylabel="Loss", title="Physics Loss", yscale="log")
    axes[1].grid(True, alpha=0.3)

    gap = np.array(hist["test"]) - np.array(hist["train"])
    axes[2].plot(gap, color="darkorange")
    axes[2].axhline(0, color="gray", ls="--", lw=1)
    axes[2].set(xlabel="Epoch", ylabel="Test−Train", title="Generalisation Gap")
    axes[2].grid(True, alpha=0.3)
    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    if save_dir:
        fname = f"history_{title.lower().replace(' ', '_').replace('—', '')}.png"
        fig.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  PHYSICAL VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_physical_validation(X_te_s, y_te_s, stress_preds,
                            X_te_e, y_te_e, strain_preds):
    print(f"\n{'═' * 60}")
    print("  STRESS: σ_rr(r=1) BC check")
    print("═" * 60)
    mask_s = X_te_s[:, -1] > 0.98
    for nm, pr in [("FEM", y_te_s)] + list(stress_preds.items()):
        print(f"  {nm:5s}: |σ_rr(r≈1)| mean = {np.abs(pr[mask_s, 0]).mean():.3f} МПа")

    print(f"\n{'═' * 60}")
    print("  STRAIN: incompressibility check")
    print("═" * 60)
    for nm, pr in [("FEM", y_te_e)] + list(strain_preds.items()):
        print(f"  {nm:5s}: |ε_rr+ε_θθ+ε_zz| mean = {np.abs(pr.sum(1)).mean():.2e}")

    print(f"\n{'═' * 60}")
    print("  VON MISES — STRESS")
    print("═" * 60)
    vm_s = von_mises_stress(y_te_s)
    for nm, pr in stress_preds.items():
        vp = von_mises_stress(pr)
        print(f"  {nm:5s}: RMSE={np.sqrt(mean_squared_error(vm_s, vp)):.3f}  "
              f"R²={r2_score(vm_s, vp):+.4f}")

    print(f"\n{'═' * 60}")
    print("  VON MISES — STRAIN")
    print("═" * 60)
    vm_e = von_mises_strain(y_te_e)
    for nm, pr in strain_preds.items():
        vp = von_mises_strain(pr)
        print(f"  {nm:5s}: RMSE={np.sqrt(mean_squared_error(vm_e, vp)):.6f}  "
              f"R²={r2_score(vm_e, vp):+.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  SAVE RESULTS
# ═══════════════════════════════════════════════════════════════════════════════

def save_results(out_dir, stress_metrics, strain_metrics,
                 stress_bp_mlp, stress_bp_pinn,
                 strain_bp_mlp, strain_bp_pinn,
                 mlp_stress_model, pinn_stress_model,
                 mlp_strain_model, pinn_strain_model):
    """Сохраняет все результаты в структурированные директории."""
    dirs = {
        "metrics":     os.path.join(out_dir, "metrics"),
        "configs":     os.path.join(out_dir, "..", "configs"),
        "checkpoints": os.path.join(out_dir, "checkpoints"),
        "figures":     os.path.join(out_dir, "figures"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # ── Metrics CSV ──
    for name, metrics_dict in [("stress", stress_metrics), ("strain", strain_metrics)]:
        rows = []
        for model_name, m in metrics_dict.items():
            row = {"Model": model_name}
            row.update(m)
            rows.append(row)
        df = pd.DataFrame(rows).set_index("Model")
        path = os.path.join(dirs["metrics"], f"comparison_{name}.csv")
        df.to_csv(path)
        print(f"  ✓ Saved {path}")

    # ── Best params JSON ──
    params_map = {
        "best_params_stress_mlp.json":  stress_bp_mlp,
        "best_params_stress_pinn.json": stress_bp_pinn,
        "best_params_strain_mlp.json":  strain_bp_mlp,
        "best_params_strain_pinn.json": strain_bp_pinn,
    }
    for fname, params in params_map.items():
        path = os.path.join(dirs["configs"], fname)
        # Convert numpy types to Python types for JSON serialization
        clean = {}
        for k, v in params.items():
            if isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean[k] = float(v)
            else:
                clean[k] = v
        with open(path, "w") as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)
        print(f"  ✓ Saved {path}")

    # ── Model checkpoints ──
    ckpts = {
        "mlp_stress.pt":  mlp_stress_model,
        "pinn_stress.pt": pinn_stress_model,
        "mlp_strain.pt":  mlp_strain_model,
        "pinn_strain.pt": pinn_strain_model,
    }
    for fname, model in ckpts.items():
        path = os.path.join(dirs["checkpoints"], fname)
        torch.save(model.state_dict(), path)
        print(f"  ✓ Saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def comparison_table(metrics_dict, comp_names, title):
    rows = []
    for name, m in metrics_dict.items():
        row = {"Model": name}
        for c in comp_names:
            row[f"R²_{c}"] = f"{m.get(f'R²_{c}', 0):+.4f}"
            row[f"RMSE_{c}"] = f"{m.get(f'RMSE_{c}', 0):.4f}"
            row[f"SMAPE_{c}"] = f"{m.get(f'SMAPE_{c}', 0):.4f}"
        row["R²_all"] = f"{m['R²_all']:+.4f}"
        row["VM_R²"] = f"{m['VM_R²']:+.4f}"
        row["MaxErr"] = f"{m['MaxError']:.2f}"
        row["SMAPE_all"] = f"{m['SMAPE_all']:.4f}"
        row["Time(s)"] = f"{m.get('train_time_s', 0):.0f}"
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Model")
    print(f"\n{'═' * 80}\n  {title}\n{'═' * 80}")
    print(df.to_string())
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PINN vs ML pipeline for wire drawing residual stresses/strains")
    parser.add_argument("--data-dir", default=None,
                        help="Path to pickle files (default: auto-detect)")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory for results (default: auto-detect)")
    parser.add_argument("--drive-folder", default="PINN_diploma",
                        help="Google Drive folder name (Colab only)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 5 MLP trials, 5 PINN trials")
    parser.add_argument("--full", action="store_true",
                        help="Full run: 35 MLP trials, 45 PINN trials")
    parser.add_argument("--mlp-trials", type=int, default=None,
                        help="Override number of MLP Optuna trials")
    parser.add_argument("--pinn-trials", type=int, default=None,
                        help="Override number of PINN Optuna trials")
    args = parser.parse_args()

    # ── Determine trial counts ──
    if args.quick:
        n_mlp_trials = 5
        n_pinn_trials = 5
    elif args.full:
        n_mlp_trials = 35
        n_pinn_trials = 45
    else:
        n_mlp_trials = 15
        n_pinn_trials = 20

    if args.mlp_trials is not None:
        n_mlp_trials = args.mlp_trials
    if args.pinn_trials is not None:
        n_pinn_trials = args.pinn_trials

    # ── Auto-detect environment ──
    ON_COLAB = is_colab()
    print(f"{'🌐 Google Colab' if ON_COLAB else '💻 Local'} environment detected")

    if args.data_dir:
        data_dir = args.data_dir
    elif ON_COLAB:
        drive_base = setup_colab_drive(args.drive_folder)
        data_dir = os.path.join(drive_base, "data")
        if not os.path.exists(data_dir):
            # Try /content/ (direct upload)
            data_dir = "/content/"
            print(f"  ⚠ Drive data folder not found, trying {data_dir}")
    else:
        # Local: look for data/ relative to script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(script_dir, "..", "data")
        if not os.path.isdir(data_dir):
            data_dir = "./data"

    if args.out_dir:
        out_dir = args.out_dir
    elif ON_COLAB:
        drive_base = f"/content/drive/MyDrive/{args.drive_folder}"
        out_dir = os.path.join(drive_base, "results")
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        out_dir = os.path.join(script_dir, "..", "results")

    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    DEVICE = get_device()
    print(f"📂 Data: {os.path.abspath(data_dir)}")
    print(f"📁 Output: {os.path.abspath(out_dir)}")
    print(f"🔬 Trials: MLP={n_mlp_trials}, PINN={n_pinn_trials}")

    # ═══════ 1. LOAD DATA ═══════
    t_start = time.time()
    print("\n" + "═" * 60)
    print("  LOADING DATA")
    print("═" * 60)

    files = {
        "X_stress": "X_stress_components_components_pinn.pkl",
        "X_strain": "X_strain_components_components_pinn.pkl",
        "y_stress": "y_stress_components_components_pinn.pkl",
        "y_strain": "y_strain_components_components_pinn.pkl",
    }
    data = {}
    for key, fname in files.items():
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            print(f"  ❌ File not found: {path}")
            sys.exit(1)
        data[key] = np.asarray(load_pickle(path))
        print(f"  ✓ {key}: {data[key].shape}")

    X_stress, X_strain = data["X_stress"], data["X_strain"]
    y_stress, y_strain = data["y_stress"], data["y_strain"]

    X_sf, y_sf, proc_params = build_flat_dataset(X_stress, y_stress)
    X_ef, y_ef, _           = build_flat_dataset(X_strain, y_strain)
    print(f"\n  Stress flat: X {X_sf.shape}, y {y_sf.shape}")
    print(f"  Strain flat: X {X_ef.shape}, y {y_ef.shape}")

    # Quick FEM validation
    vol = y_ef.sum(axis=1)
    print(f"\n  ✓ Incompressibility (FEM): |ε_rr+ε_θθ+ε_zz| mean={np.abs(vol).mean():.2e}")
    print(f"  ✓ BC (FEM): σ_rr(r=1) mean={y_sf[N_R-1::N_R, 0].mean():.2f} МПа")

    # ═══════ 2. GBR BASELINE ═══════
    gbr_stress_pred, gbr_stress_m, X_te_s, y_te_s = train_gbr(
        X_sf, y_sf, COMP_STRESS, von_mises_stress, "STRESS")
    gbr_strain_pred, gbr_strain_m, X_te_e, y_te_e = train_gbr(
        X_ef, y_ef, COMP_STRAIN, von_mises_strain, "STRAIN")

    # ═══════ 3. MLP + OPTUNA ═══════
    (mlp_stress_model, mlp_stress_pred, mlp_stress_m,
     _, _, mlp_stress_hist, mlp_stress_bp) = train_mlp_optuna(
        X_sf, y_sf, COMP_STRESS, von_mises_stress, "STRESS",
        n_trials=n_mlp_trials, device=DEVICE)

    (mlp_strain_model, mlp_strain_pred, mlp_strain_m,
     _, _, mlp_strain_hist, mlp_strain_bp) = train_mlp_optuna(
        X_ef, y_ef, COMP_STRAIN, von_mises_strain, "STRAIN",
        n_trials=n_mlp_trials, device=DEVICE)

    # ═══════ 4. PINN + OPTUNA ═══════
    (pinn_stress_model, pinn_stress_pred, pinn_stress_m,
     _, _, pinn_stress_hist, pinn_stress_bp) = train_pinn_optuna(
        X_sf, y_sf, COMP_STRESS, von_mises_stress,
        stress_physics_loss, "STRESS",
        n_trials=n_pinn_trials, device=DEVICE)

    (pinn_strain_model, pinn_strain_pred, pinn_strain_m,
     _, _, pinn_strain_hist, pinn_strain_bp) = train_pinn_optuna(
        X_ef, y_ef, COMP_STRAIN, von_mises_strain,
        strain_physics_loss, "STRAIN",
        n_trials=n_pinn_trials, device=DEVICE)

    # ═══════ 5. COMPARISON TABLES ═══════
    stress_metrics = {"GBR": gbr_stress_m, "MLP": mlp_stress_m, "PINN": pinn_stress_m}
    strain_metrics = {"GBR": gbr_strain_m, "MLP": mlp_strain_m, "PINN": pinn_strain_m}

    comparison_table(stress_metrics, COMP_STRESS, "STRESS — Comparison")
    comparison_table(strain_metrics, COMP_STRAIN, "STRAIN — Comparison")

    # ═══════ 6. VISUALIZATION ═══════
    print(f"\n📊 Saving plots to {fig_dir}")

    stress_preds = {"GBR": gbr_stress_pred, "MLP": mlp_stress_pred, "PINN": pinn_stress_pred}
    strain_preds = {"GBR": gbr_strain_pred, "MLP": mlp_strain_pred, "PINN": pinn_strain_pred}

    plot_profiles(y_te_s, stress_preds, X_te_s, COMP_STRESS, "STRESS: ", save_dir=fig_dir)
    plot_profiles(y_te_e, strain_preds, X_te_e, COMP_STRAIN, "STRAIN: ", save_dir=fig_dir)

    plot_scatter(y_te_s, stress_preds, COMP_STRESS, "STRESS: ", save_dir=fig_dir)
    plot_scatter(y_te_e, strain_preds, COMP_STRAIN, "STRAIN: ", save_dir=fig_dir)

    plot_history(pinn_stress_hist, "PINN Stress — Training", save_dir=fig_dir)
    plot_history(pinn_strain_hist, "PINN Strain — Training", save_dir=fig_dir)

    # ═══════ 7. PHYSICAL VALIDATION ═══════
    run_physical_validation(X_te_s, y_te_s, stress_preds,
                            X_te_e, y_te_e, strain_preds)

    # ═══════ 8. SAVE ALL RESULTS ═══════
    print(f"\n💾 Saving results...")
    save_results(
        out_dir, stress_metrics, strain_metrics,
        mlp_stress_bp, pinn_stress_bp,
        mlp_strain_bp, pinn_strain_bp,
        mlp_stress_model, pinn_stress_model,
        mlp_strain_model, pinn_strain_model,
    )

    dt_total = time.time() - t_start
    print(f"\n{'═' * 60}")
    print(f"  ✅ PIPELINE COMPLETE — {dt_total / 60:.1f} min")
    print(f"  📁 Results: {os.path.abspath(out_dir)}")
    print(f"{'═' * 60}")


if __name__ == "__main__":
    main()
