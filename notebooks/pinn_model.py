"""
PINN surrogate for residual stress in axisymmetric wire drawing.

New data format (Abaqus export, 4 components × 2035 sets × 20 r-points):
    X_stress : (4, 2035, 5)   — process params; all 4 planes identical
    y_stress : (4, 2035, 20)  — [σ_rr, σ_θθ, σ_zz, τ_rz] radial profiles

Input  X : (N, 6)   [p1..p5, r ∈ [0,1]]
Output y : (N, 4)   [σ_rr, σ_θθ, σ_zz, τ_rz]  — all four with real FEM data

Equilibrium (axisymmetric, z-independent):
    Eq1:  ∂σ_rr/∂r + (σ_rr − σ_θθ)/r = 0
    Eq2:  ∂τ_rz/∂r + τ_rz / r         = 0

BC:  σ_rr(r=1) = 0

Loss = L_data + λ_phys · L_equil + λ_bc · L_bc + λ_profile · L_profile
    L_data    : standard MSE across all (N, 4) points
    L_equil   : equilibrium residuals (Eq1 + Eq2), log1p normalised
    L_bc      : σ_rr(r=1) = 0
    L_profile : profile-shape residual — penalises mismatch in the
                centred radial profile and its first derivative along r.
                Forces the network to learn SHAPE not just mean level.

Von Mises — VALIDATION ONLY, not in loss.

Public API (unchanged):
    build_stress_dataset(X_stress, y_stress) → X_pinn, y_pinn, r_grid, proc
    do_optuna_pinn(X, y, ...)                → best_params, X_test, y_test, best_val
    test_best_model_pinn(X, y, best_params)  → model, metrics, mean_X, std_X, scaler, history
    predict_with_pinn(model, X, ...)         → {"sigma": (N,4), "von_mises": (N,)}
"""

import numpy as np
import pandas as pd
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import (
    explained_variance_score, mean_squared_error,
    mean_absolute_error, median_absolute_error,
    r2_score, max_error,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
STRESS_COMPONENTS = ["sigma_rr", "sigma_tt", "sigma_zz", "tau_rz"]
N_R = 20   # radial points per parameter set


# ─────────────────────────────────────────────────────────────────────────────
# Data builder
# ─────────────────────────────────────────────────────────────────────────────

def build_stress_dataset(X_stress: np.ndarray, y_stress: np.ndarray,
                          n_r: int = 20):
    """
    Convert (4, N_sets, 5) / (4, N_sets, 20) to flat PINN arrays.

    X_stress : (4, N_sets, 5)  — process params (planes identical)
    y_stress : (4, N_sets, 20) — [σ_rr, σ_θθ, σ_zz, τ_rz] radial profiles

    Returns
    -------
    X_pinn : (N_sets*n_r, 6)   [p1..p5, r]
    y_pinn : (N_sets*n_r, 4)   [σ_rr, σ_θθ, σ_zz, τ_rz]
    r_grid : (n_r,)
    proc   : (N_sets, 5)       process params for FEM comparison
    """
    assert y_stress.shape[0] == 4, "y_stress dim 0 must be 4 (σ_rr,σ_θθ,σ_zz,τ_rz)"
    n_sets = X_stress.shape[1]
    r_grid = np.linspace(0.0, 1.0, n_r, dtype=np.float32)
    proc   = X_stress[0].astype(np.float32)          # (N_sets, 5)

    proc_rep = np.repeat(proc, n_r, axis=0)           # (N_sets*n_r, 5)
    r_rep    = np.tile(r_grid, n_sets)[:, None]       # (N_sets*n_r, 1)
    X_pinn   = np.hstack([proc_rep, r_rep])           # (N_sets*n_r, 6)

    # Correct component mapping (verified from Abaqus FEM export + BC check):
    #   y_stress dim 0:  0=stress_11  1=stress_22  2=stress_33  3=stress_12
    #   Physical meaning (confirmed by BC at r=1 ≈ 0):
    #     stress_33 (plane 2) → σ_rr  (radial,  ≈ 0 at outer surface)
    #     stress_11 (plane 0) → σ_θθ  (hoop,    tensile at outer surface ~+144 MPa)
    #     stress_22 (plane 1) → σ_zz  (axial,   tensile at outer surface  ~+98 MPa)
    #     stress_12 (plane 3) → τ_rz  (shear,   ≈ 0 at outer surface)
    # PINN output order: [σ_rr, σ_θθ, σ_zz, τ_rz]
    PLANE_ORDER = [2, 0, 1, 3]   # data plane index for each PINN output

    y_pinn = np.stack([
        y_stress[PLANE_ORDER[i]].reshape(-1) for i in range(4)
    ], axis=1).astype(np.float32)

    print(f"X_pinn : {X_pinn.shape}   [p1..p5, r]")
    print(f"y_pinn : {y_pinn.shape}   [σ_rr, σ_θθ, σ_zz, τ_rz]")
    print(f"Mapping: stress_33→σ_rr | stress_11→σ_θθ | stress_22→σ_zz | stress_12→τ_rz")
    print("\nДиапазоны y (все реальные FEM данные):")
    for i, lbl in enumerate(STRESS_COMPONENTS):
        print(f"  {lbl:10s}: [{y_pinn[:,i].min():9.3f},  {y_pinn[:,i].max():9.3f}]"
              f"  mean_abs={np.abs(y_pinn[:,i]).mean():.2f}")
    print("\nBC проверка (r=1 = последний r-индекс):")
    for col, lbl in [(0, "σ_rr"), (3, "τ_rz")]:
        at_r1 = y_pinn[n_r-1::n_r, col]
        print(f"  {lbl} at r=1: mean={at_r1.mean():.3f}  max={at_r1.max():.3f}  (должно быть ≈ 0)")
    return X_pinn, y_pinn, r_grid, proc


# ─────────────────────────────────────────────────────────────────────────────
# Group-aware split  (all 20 r-points of one parameter set stay together)
# ─────────────────────────────────────────────────────────────────────────────

def _split_cv(X, y, n_splits=3, test_size=0.15, random_state=42):
    n_sets = len(X) // N_R
    rng    = np.random.default_rng(random_state)
    idx    = np.arange(n_sets)
    n_test = max(1, int(n_sets * test_size))
    test_sets  = rng.choice(idx, size=n_test, replace=False)
    train_sets = np.setdiff1d(idx, test_sets)

    def rows(sets):
        r = np.concatenate([np.arange(s*N_R, (s+1)*N_R) for s in sets])
        return X[r], y[r]

    X_test, y_test = rows(test_sets)
    X_main, y_main = rows(train_sets)

    if n_splits == 1:
        return X_test, y_test, [X_test], [y_test], [X_main], [y_main]

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    tr_X, tr_y, vl_X, vl_y = [], [], [], []
    for ti, vi in kf.split(train_sets):
        Xtr, ytr = rows(train_sets[ti])
        Xvl, yvl = rows(train_sets[vi])
        tr_X.append(Xtr); tr_y.append(ytr)
        vl_X.append(Xvl); vl_y.append(yvl)

    return X_test, y_test, vl_X, vl_y, tr_X, tr_y


def _clean(X, y):
    mask = np.isfinite(X).all(1) & np.isfinite(y).all(1)
    return X[mask], y[mask]


def _choose_worst(errors):
    return errors[np.argmax(errors[:, -1])]


# ─────────────────────────────────────────────────────────────────────────────
# Von Mises  (validation only)
# ─────────────────────────────────────────────────────────────────────────────

def von_mises_stress(sigma: np.ndarray) -> np.ndarray:
    s_rr, s_tt, s_zz, tau = (sigma[:, i] for i in range(4))
    dev = 0.5 * ((s_rr-s_tt)**2 + (s_tt-s_zz)**2 + (s_zz-s_rr)**2)
    return np.sqrt(np.maximum(dev + 3.0*tau**2, 0.0))


# ─────────────────────────────────────────────────────────────────────────────
# Scoring — all 4 components equally weighted (τ_rz now real FEM data)
# ─────────────────────────────────────────────────────────────────────────────

def cuml_scorer_pinn(y_true, y_pred, model, X_train):
    """Returns array(10,): [evs, medae, mse, mae, r2, maxerr, aic, bic, rmse_macro, vm_r2]"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        return np.array([0,1e6,1e6,1e6,0,1e6,1e6,1e6,1e6,0], dtype=float)

    # All 4 components now have real FEM data → equal weight in macro RMSE
    rmse_macro = float(np.mean([
        np.sqrt(mean_squared_error(y_true[:,i], y_pred[:,i]))
        for i in range(4)]))

    yf, pf = y_true.reshape(-1), y_pred.reshape(-1)
    evs   = explained_variance_score(yf, pf)
    medae = median_absolute_error(yf, pf)
    mse   = mean_squared_error(yf, pf)
    mae   = mean_absolute_error(yf, pf)
    r2    = r2_score(yf, pf)
    me    = max_error(yf, pf)
    n_par = sum(p.numel() for p in model.parameters())
    n     = max(len(X_train), 1)
    aic   = n * np.log(mse + 1e-12) + 2*n_par
    bic   = n * np.log(mse + 1e-12) + n_par*np.log(n + 1e-12)
    vm_r2 = r2_score(von_mises_stress(y_true), von_mises_stress(y_pred))
    return np.array([evs, medae, mse, mae, r2, me, aic, bic, rmse_macro, vm_r2])


# ─────────────────────────────────────────────────────────────────────────────
# Output scaler
# ─────────────────────────────────────────────────────────────────────────────

class OutputScaler:
    def __init__(self): self.mean_ = self.std_ = None

    def fit(self, y: np.ndarray):
        self.mean_ = y.mean(0, keepdims=True).astype(np.float32)
        self.std_  = y.std(0, keepdims=True).astype(np.float32)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, y):   return (y - self.mean_) / self.std_
    def inverse(self, y_sc):  return y_sc * self.std_ + self.mean_

    def to_torch(self, device):
        return (torch.FloatTensor(self.mean_).to(device),
                torch.FloatTensor(self.std_).to(device))


# ─────────────────────────────────────────────────────────────────────────────
# Network  — smooth activations only
# ─────────────────────────────────────────────────────────────────────────────

SMOOTH_ACTS = {"tanh": nn.Tanh, "selu": nn.SELU, "softplus": nn.Softplus}


class PINNNetwork(nn.Module):
    N_OUTPUTS = 4

    def __init__(self, layer_sizes, activation="tanh"):
        super().__init__()
        Act = SMOOTH_ACTS.get(activation, nn.Tanh)
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            if i < len(layer_sizes) - 2:
                layers.append(Act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Physics losses
# ─────────────────────────────────────────────────────────────────────────────

def _equilibrium_loss(model, X_std, r_col_idx, std_r, mean_r,
                      y_mean_t, y_std_t, eps=1e-6):
    """
    Eq1: ∂σ_rr/∂r + (σ_rr − σ_θθ)/r = 0
    Eq2: ∂τ_rz/∂r + τ_rz / r         = 0

    Physical units, log1p normalised (no hard clamp → no gradient kill).
    """
    left  = X_std[:, :r_col_idx].detach()
    r_std = X_std[:, r_col_idx:r_col_idx+1].detach().requires_grad_(True)
    right = X_std[:, r_col_idx+1:].detach()

    X_in    = torch.cat([left, r_std, right], dim=1)
    sig_sc  = model(X_in)
    sig_phys = sig_sc * y_std_t + y_mean_t

    s_rr = sig_phys[:, 0:1]; s_tt = sig_phys[:, 1:2]; tau = sig_phys[:, 3:4]

    def _dr(f):
        return torch.autograd.grad(f.sum(), r_std,
                                   create_graph=True, retain_graph=True)[0]

    d_srr_dr = _dr(s_rr) / (std_r + eps)
    d_tau_dr = _dr(tau)  / (std_r + eps)
    r_phys   = (r_std.detach() * std_r + mean_r).clamp(min=eps)

    res1 = d_srr_dr + (s_rr - s_tt) / r_phys
    res2 = d_tau_dr + tau / r_phys

    # Per-equation scaling: Eq1 involves σ_rr,σ_θθ → scale by σ_rr std;
    #                       Eq2 involves τ_rz        → scale by τ_rz std
    scale1 = float(y_std_t[0, 0].item()**2) + eps   # σ_rr
    scale2 = float(y_std_t[0, 3].item()**2) + eps   # τ_rz
    return torch.mean(
        torch.log1p(res1**2 / scale1) +
        torch.log1p(res2**2 / scale2))


def _bc_loss(model, X_bc_std, y_mean_t, y_std_t, eps=1e-6):
    """
    Traction-free outer surface (r = 1):
        σ_rr(r=1) = 0   [PINN output col 0]
        τ_rz(r=1) = 0   [PINN output col 3]

    Both confirmed near-zero in FEM data at outer surface.
    Scaled target: (0 − mean_i) / std_i  for each component.
    """
    pred   = model(X_bc_std)                              # (N, 4)
    bc_rr  = -y_mean_t[0, 0] / (y_std_t[0, 0] + eps)    # σ_rr scaled at 0
    bc_tau = -y_mean_t[0, 3] / (y_std_t[0, 3] + eps)    # τ_rz scaled at 0
    return (torch.mean((pred[:, 0] - bc_rr)  ** 2) +
            torch.mean((pred[:, 3] - bc_tau) ** 2))


def _build_bc(X_std, r_col_idx, r_outer_std):
    X_bc = X_std.clone(); X_bc[:, r_col_idx] = r_outer_std
    return X_bc


# ─────────────────────────────────────────────────────────────────────────────
# Profile residual loss  — key addition for new data format
# ─────────────────────────────────────────────────────────────────────────────

def _profile_residual_loss(pred_sc: torch.Tensor, target_sc: torch.Tensor,
                            n_pts: int = N_R) -> torch.Tensor:
    """
    Profile-shape data residual.

    For each parameter set (group of n_pts consecutive rows):
        1. Centred profile: penalise mismatch in (y - mean(y)) along r
           → forces the network to learn SHAPE, not just mean level
        2. First-difference gradient: penalise mismatch in Δy/Δr
           → forces the network to match the radial trend

    This is a DATA residual (uses FEM targets), not a physics constraint.
    It addresses the core failure mode: global MSE is minimised by
    predicting the mean level per parameter set, ignoring radial structure.

    Parameters
    ----------
    pred_sc   : (N, 4)  scaled predictions
    target_sc : (N, 4)  scaled FEM targets
    n_pts     : number of radial points per parameter set (N_R=20)
    """
    N, C = pred_sc.shape
    n_sets = N // n_pts
    if n_sets == 0:
        return pred_sc.new_zeros(1)

    N_use = n_sets * n_pts
    p = pred_sc[:N_use].reshape(n_sets, n_pts, C)    # (S, 20, 4)
    t = target_sc[:N_use].reshape(n_sets, n_pts, C)

    # 1) Centred profile: subtract mean over radial points
    p_c = p - p.mean(dim=1, keepdim=True)
    t_c = t - t.mean(dim=1, keepdim=True)
    l_centred = torch.mean((p_c - t_c) ** 2)

    # 2) First-difference gradient along r  (finite diff, no autograd needed)
    l_grad = torch.mean((torch.diff(p, dim=1) - torch.diff(t, dim=1)) ** 2)

    return l_centred + l_grad


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _make_opt(name, model, lr):
    if name == "Adam":  return optim.Adam(model.parameters(), lr=lr)
    if name == "LBFGS": return optim.LBFGS(model.parameters(), lr=lr,
                                            max_iter=20, history_size=10)
    return optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


def _train_epoch(model, optimizer, opt_name, loader,
                 X_tr_std, y_tr_sc,
                 r_col_idx, std_r, mean_r, r_outer_std,
                 lambda_phys, lambda_bc, lambda_profile,
                 y_mean_t, y_std_t, crit, grad_clip=1.0):
    model.train()
    if opt_name == "LBFGS":
        X_bc = _build_bc(X_tr_std, r_col_idx, r_outer_std)
        def closure():
            optimizer.zero_grad()
            pred = model(X_tr_std)
            l = (crit(pred, y_tr_sc)
                 + lambda_phys   * _equilibrium_loss(model, X_tr_std, r_col_idx,
                                                      std_r, mean_r, y_mean_t, y_std_t)
                 + lambda_bc     * _bc_loss(model, X_bc, y_mean_t, y_std_t)
                 + lambda_profile* _profile_residual_loss(pred, y_tr_sc))
            l.backward(); return l
        optimizer.step(closure)
    else:
        for Xb, yb in loader:
            Xb_bc = _build_bc(Xb, r_col_idx, r_outer_std)
            optimizer.zero_grad()
            pred     = model(Xb)
            l_data   = crit(pred, yb)
            l_phys   = lambda_phys    * _equilibrium_loss(model, Xb, r_col_idx,
                                                           std_r, mean_r, y_mean_t, y_std_t)
            l_bc     = lambda_bc      * _bc_loss(model, Xb_bc, y_mean_t, y_std_t)
            l_prof   = lambda_profile * _profile_residual_loss(pred, yb)
            loss     = l_data + l_phys + l_bc + l_prof
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()


# ─────────────────────────────────────────────────────────────────────────────
# Optuna
# ─────────────────────────────────────────────────────────────────────────────

def do_optuna_pinn(X, y, n_trials=50, r_col_idx=-1, **kwargs):
    n_splits  = kwargs.get("n_splits", 3)
    n_layers  = kwargs.get("n_layers", 8)
    n_neurons = kwargs.get("n_neurons", 256)
    n_feat    = X.shape[1]
    if r_col_idx < 0: r_col_idx = n_feat + r_col_idx

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    (cur_X_test, cur_y_test,
     val_list_X, val_list_y,
     train_list_X, train_list_y) = _split_cv(X, y, n_splits=n_splits)

    def objective(trial):
        k_lay   = trial.suggest_int("n_layers", 3, n_layers)
        units   = [trial.suggest_int(f"n_units_{i}", 32, n_neurons)
                   for i in range(k_lay)]
        act     = trial.suggest_categorical("activation", list(SMOOTH_ACTS))
        lr      = trial.suggest_float("learning_rate", 5e-5, 2e-3, log=True)
        bs      = trial.suggest_categorical("batch_size", [256, 1024, 4096])
        opt_nm  = trial.suggest_categorical("optimizer", ["Adam", "AdamW"])
        epochs  = trial.suggest_int("max_epochs", 200, 600)
        l_phys  = trial.suggest_float("lambda_physics", 1e-4, 0.5,  log=True)
        l_bc    = trial.suggest_float("lambda_bc",      0.1,  20.0, log=True)
        l_prof  = trial.suggest_float("lambda_profile", 1e-3, 1.0,  log=True)
        clip    = trial.suggest_float("grad_clip", 0.5, 5.0)

        errors = np.zeros((n_splits, 10))
        for si in range(n_splits):
            X_tr, y_tr = _clean(train_list_X[si], train_list_y[si])
            X_vl, y_vl = _clean(val_list_X[si],   val_list_y[si])

            scaler  = OutputScaler().fit(y_tr)
            y_tr_sc = scaler.transform(y_tr)

            Xtr = torch.FloatTensor(X_tr).to(device)
            ytr = torch.FloatTensor(y_tr_sc).to(device)
            Xvl = torch.FloatTensor(X_vl).to(device)
            yvl = torch.FloatTensor(scaler.transform(y_vl)).to(device)

            mx = Xtr.mean(0, keepdim=True)
            sx = Xtr.std(0, unbiased=False, keepdim=True); sx[sx==0] = 1.0
            std_r = sx[0, r_col_idx].item(); mean_r = mx[0, r_col_idx].item()
            r_out = (1.0 - mean_r) / (std_r + 1e-12)

            Xtr_std = (Xtr - mx) / sx; Xvl_std = (Xvl - mx) / sx
            y_mean_t, y_std_t = scaler.to_torch(device)

            layer_sizes = [X_tr.shape[1]] + units + [PINNNetwork.N_OUTPUTS]
            model     = PINNNetwork(layer_sizes, act).to(device)
            crit      = nn.MSELoss()
            optimizer = _make_opt(opt_nm, model, lr)
            loader    = DataLoader(TensorDataset(Xtr_std, ytr),
                                   batch_size=bs, shuffle=True)

            best_val = 1e9; pat = 0
            for _ in range(epochs):
                _train_epoch(model, optimizer, opt_nm, loader,
                             Xtr_std, ytr, r_col_idx,
                             std_r, mean_r, r_out,
                             l_phys, l_bc, l_prof,
                             y_mean_t, y_std_t, crit, clip)
                model.eval()
                with torch.no_grad():
                    vl = crit(model(Xvl_std), yvl).item()
                if vl < best_val: best_val = vl; pat = 0
                else:
                    pat += 1
                    if pat >= 20: break

            model.eval()
            with torch.no_grad():
                pred_sc = model(Xvl_std).cpu().numpy()
            pred = scaler.inverse(pred_sc)
            errors[si] = cuml_scorer_pinn(y_vl, pred, model, X_tr)

        w = _choose_worst(errors)
        return w[8] if pd.notnull(w[8]) else 1e6

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    print("Best params:", study.best_params)
    return study.best_params, cur_X_test, cur_y_test, study.best_value


# ─────────────────────────────────────────────────────────────────────────────
# Train best model
# ─────────────────────────────────────────────────────────────────────────────

def test_best_model_pinn(X, y, best_params, r_col_idx=-1, **kwargs):
    n_feat = X.shape[1]
    if r_col_idx < 0: r_col_idx = n_feat + r_col_idx
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    (X_test, y_test, _, _, tr_X, tr_y) = _split_cv(X, y, n_splits=1)
    X_tr, y_tr = _clean(tr_X[0], tr_y[0])
    X_te, y_te = _clean(X_test, y_test)

    scaler  = OutputScaler().fit(y_tr)
    y_tr_sc = scaler.transform(y_tr)

    Xtr = torch.FloatTensor(X_tr).to(device)
    ytr = torch.FloatTensor(y_tr_sc).to(device)
    Xte = torch.FloatTensor(X_te).to(device)
    yte_sc = torch.FloatTensor(scaler.transform(y_te)).to(device)

    mx = Xtr.mean(0, keepdim=True)
    sx = Xtr.std(0, unbiased=False, keepdim=True); sx[sx==0] = 1.0
    std_r = sx[0, r_col_idx].item(); mean_r = mx[0, r_col_idx].item()
    r_out = (1.0 - mean_r) / (std_r + 1e-12)

    Xtr_std = (Xtr - mx) / sx; Xte_std = (Xte - mx) / sx
    y_mean_t, y_std_t = scaler.to_torch(device)

    k_lay   = best_params["n_layers"]
    units   = [best_params[f"n_units_{i}"] for i in range(k_lay)]
    act     = best_params["activation"]
    bs      = best_params["batch_size"]
    lr      = best_params["learning_rate"]
    epochs  = best_params["max_epochs"]
    opt_nm  = best_params["optimizer"]
    l_phys  = best_params["lambda_physics"]
    l_bc    = best_params["lambda_bc"]
    l_prof  = best_params.get("lambda_profile", 0.1)
    clip    = best_params.get("grad_clip", 1.0)

    layer_sizes = [X_tr.shape[1]] + units + [PINNNetwork.N_OUTPUTS]
    model     = PINNNetwork(layer_sizes, act).to(device)
    crit      = nn.MSELoss()
    optimizer = _make_opt(opt_nm, model, lr)
    loader    = DataLoader(TensorDataset(Xtr_std, ytr), batch_size=bs, shuffle=True)

    best_val = 1e9; pat = 0; patience = 30; best_state = None
    train_losses, test_losses, phys_losses, prof_losses, vm_rmse_test = [], [], [], [], []

    for epoch in range(epochs):
        _train_epoch(model, optimizer, opt_nm, loader,
                     Xtr_std, ytr, r_col_idx,
                     std_r, mean_r, r_out,
                     l_phys, l_bc, l_prof,
                     y_mean_t, y_std_t, crit, clip)

        model.eval()
        with torch.no_grad():
            trl     = crit(model(Xtr_std), ytr).item()
            tel     = crit(model(Xte_std), yte_sc).item()
            pred_sc = model(Xte_std).cpu().numpy()
            pl_prof = _profile_residual_loss(
                model(Xte_std), yte_sc).item()

        pred = scaler.inverse(pred_sc)
        vm   = np.sqrt(mean_squared_error(
            von_mises_stress(y_te), von_mises_stress(pred)))

        model.train()
        with torch.enable_grad():
            pl = _equilibrium_loss(model, Xtr_std, r_col_idx,
                                   std_r, mean_r, y_mean_t, y_std_t).item()
        model.eval()

        train_losses.append(trl); test_losses.append(tel)
        phys_losses.append(pl);   prof_losses.append(pl_prof)
        vm_rmse_test.append(vm)

        if epoch % 20 == 0:
            r2s = [r2_score(y_te[:,i], pred[:,i]) for i in range(4)]
            print(f"Epoch {epoch:4d}/{epochs} | "
                  f"Train {trl:.4f}  Test {tel:.4f}  "
                  f"Phys {pl:.3e}  Profile {pl_prof:.4f} | "
                  f"R²=[{r2s[0]:+.3f},{r2s[1]:+.3f},{r2s[2]:+.3f},{r2s[3]:+.3f}]")

        if tel < best_val:
            best_val = tel; pat = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= patience:
                print(f"Early stopping at epoch {epoch}"); break

    if best_state: model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_sc = model(Xte_std).cpu().numpy()
    pred    = scaler.inverse(pred_sc)
    metrics = cuml_scorer_pinn(y_te, pred, model, X_tr)

    MNAMES = ["Explained Variance","Median AE","MSE","MAE","R²",
              "Max Error","AIC","BIC","RMSE (4 comp macro)","Von Mises R²"]
    print("\n── Test Metrics ─────────────────────────────────────")
    for n, v in zip(MNAMES, metrics): print(f"  {n:<26}: {v:.4f}")

    print("\n── Per-component RMSE & R² (все 4 с FEM данными) ───")
    for i, c in enumerate(STRESS_COMPONENTS):
        ri = np.sqrt(mean_squared_error(y_te[:,i], pred[:,i]))
        r2 = r2_score(y_te[:,i], pred[:,i])
        print(f"  {c:12s}:  RMSE={ri:8.3f}   R²={r2:+.4f}")

    vm_t = von_mises_stress(y_te); vm_p = von_mises_stress(pred)
    print(f"\n  {'Von Mises':12s}:  RMSE="
          f"{np.sqrt(mean_squared_error(vm_t,vm_p)):8.3f}   "
          f"R²={r2_score(vm_t,vm_p):+.4f}  ← validation only")

    return (model, metrics, mx, sx, scaler,
            {"train_losses": train_losses, "test_losses":  test_losses,
             "phys_losses":  phys_losses,  "prof_losses":  prof_losses,
             "vm_rmse_test": vm_rmse_test})


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def predict_with_pinn(model, X, mean_X, std_X, scaler_y):
    device = next(model.parameters()).device
    X_std  = (torch.FloatTensor(X).to(device) - mean_X) / std_X
    model.eval()
    with torch.no_grad():
        pred_sc = model(X_std).cpu().numpy()
    sigma = scaler_y.inverse(pred_sc)
    return {"sigma": sigma, "von_mises": von_mises_stress(sigma)}
