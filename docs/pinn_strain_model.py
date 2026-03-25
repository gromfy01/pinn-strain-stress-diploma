import numpy as np
import pandas as pd
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import (
    explained_variance_score, mean_squared_error,
    mean_absolute_error, median_absolute_error,
    r2_score, max_error,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
STRAIN_COMPONENTS = ["eps_r", "eps_theta", "eps_z", "gamma_rz"]


# ─────────────────────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────────────────────

def build_strain_dataset(X_strain, y_strain, n_r=20):
    """
    Convert raw pickled arrays to flat PINN dataset.

    Parameters
    ----------
    X_strain : np.ndarray (3, N_params, 5)
    y_strain : np.ndarray (3, N_params, 20)
                plane 0 = ε_r, plane 1 = ε_θ, plane 2 = ε_z

    Returns
    -------
    X_pinn  : (N_params * n_r, 6)   [p1..p5, r]
    y_pinn  : (N_params * n_r, 4)   [ε_r, ε_θ, ε_z, γ_rz=0]
    r_grid  : (n_r,)
    """
    n_params = X_strain.shape[1]
    r_grid   = np.linspace(0.0, 1.0, n_r, dtype=np.float32)

    proc     = X_strain[0].astype(np.float32)              # (N_params, 5)
    proc_rep = np.repeat(proc, n_r, axis=0)                # (N_params*n_r, 5)
    r_rep    = np.tile(r_grid, n_params)[:, None]          # (N_params*n_r, 1)
    X_pinn   = np.hstack([proc_rep, r_rep])                # (N_params*n_r, 6)

    e_r   = y_strain[0].reshape(-1, 1).astype(np.float32)
    e_tt  = y_strain[1].reshape(-1, 1).astype(np.float32)
    e_z   = y_strain[2].reshape(-1, 1).astype(np.float32)
    # γ_rz: no FEM data → zero target (weak prior; physics carries the signal)
    gamma = np.zeros_like(e_r)
    y_pinn = np.hstack([e_r, e_tt, e_z, gamma])           # (N_params*n_r, 4)

    return X_pinn, y_pinn, r_grid


# ─────────────────────────────────────────────────────────────────────────────
# Von Mises equivalent strain  (validation only)
# ─────────────────────────────────────────────────────────────────────────────

def von_mises_strain(eps: np.ndarray) -> np.ndarray:

    e_r, e_tt, e_z, g_rz = (eps[:, i] for i in range(4))
    return np.sqrt((2.0/3.0) * (e_r**2 + e_tt**2 + e_z**2 + 0.5*g_rz**2))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def split_transform_one_comp_cv(X, y, n_splits=3, test_size=0.15, random_state=42):
    X_main, X_test, y_main, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)
    if n_splits == 1:
        return X_test, y_test, [X_test], [y_test], [X_main], [y_main]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    tr_X, tr_y, vl_X, vl_y = [], [], [], []
    for ti, vi in kf.split(X_main):
        tr_X.append(X_main[ti]); tr_y.append(y_main[ti])
        vl_X.append(X_main[vi]); vl_y.append(y_main[vi])
    return X_test, y_test, vl_X, vl_y, tr_X, tr_y


def clean_input_array(X, y):
    mask = np.isfinite(X).all(1) & np.isfinite(y).all(1)
    return X[mask], y[mask]


def choose_worst(errors):
    return errors[np.argmax(errors[:, -1])]


# ─────────────────────────────────────────────────────────────────────────────
# Scoring  (only ε_r, ε_θ, ε_z have ground truth; γ_rz excluded from RMSE)
# ─────────────────────────────────────────────────────────────────────────────

def cuml_scorer_strain(y_true, y_pred, model, X_train):
    """
    Returns array(10,):
      [evs, medae, mse, mae, r2, max_err, aic, bic, rmse_macro, vm_r2]

    rmse_macro = mean RMSE over components 0..2 only (γ_rz has no ground truth).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        return np.array([0,1e6,1e6,1e6,0,1e6,1e6,1e6,1e6,0], dtype=float)

    # macro RMSE over ε_r, ε_θ, ε_z  (skip γ_rz col 3)
    rmse_per   = np.array([
        np.sqrt(mean_squared_error(y_true[:,i], y_pred[:,i]))
        for i in range(3)])
    rmse_macro = float(rmse_per.mean())

    yf, pf = y_true[:, :3].reshape(-1), y_pred[:, :3].reshape(-1)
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
    vm_r2 = r2_score(von_mises_strain(y_true), von_mises_strain(y_pred))

    return np.array([evs, medae, mse, mae, r2, me, aic, bic, rmse_macro, vm_r2])


# ─────────────────────────────────────────────────────────────────────────────
# Output scaler  (per-component z-score; γ_rz has std from data or fallback)
# ─────────────────────────────────────────────────────────────────────────────

class OutputScaler:
    def __init__(self):
        self.mean_ = None; self.std_ = None

    def fit(self, y: np.ndarray):
        self.mean_ = y.mean(0, keepdims=True).astype(np.float32)
        self.std_  = y.std(0, keepdims=True).astype(np.float32)
        # γ_rz column is all zeros → std=0 → use mean ε scale as fallback
        eps_scale = float(np.abs(y[:, :3]).mean()) + 1e-8
        self.std_[self.std_ < 1e-10] = eps_scale
        return self

    def transform(self, y):   return (y - self.mean_) / self.std_
    def inverse(self, y_sc):  return y_sc * self.std_ + self.mean_

    def to_torch(self, device):
        return (torch.FloatTensor(self.mean_).to(device),
                torch.FloatTensor(self.std_).to(device))


# ─────────────────────────────────────────────────────────────────────────────
# Network  — single model, 4 outputs, smooth activations only
# ─────────────────────────────────────────────────────────────────────────────

SMOOTH_ACTS = {
    "tanh":     nn.Tanh(),
    "softplus": nn.Softplus(),
    "selu":     nn.SELU(),
}


class StrainPINNNetwork(nn.Module):
    """[p1..p5, r] → [ε_r, ε_θ, ε_z, γ_rz]"""
    N_OUTPUTS = 4

    def __init__(self, layer_sizes, activation="tanh"):
        super().__init__()
        act_fn = SMOOTH_ACTS[activation]
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            if i < len(layer_sizes) - 2:
                layers.append(act_fn)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Physics loss — Saint-Venant compatibility via autograd
# ─────────────────────────────────────────────────────────────────────────────

def compute_physics_loss(model, X_std, r_col_idx,
                         std_r, mean_r,
                         y_mean_t, y_std_t,
                         lambda_compat=0.01,
                         lambda_axial=1.0,
                         eps=1e-6):

    # ── Separate r column and make it differentiable ─────────────────────────
    left  = X_std[:, :r_col_idx].detach()
    r_std = X_std[:, r_col_idx:r_col_idx+1].detach().requires_grad_(True)
    right = X_std[:, r_col_idx+1:].detach()

    inputs = torch.cat([left, r_std, right], dim=1)   # (N, n_feat)

    # ── Network forward → scaled outputs ─────────────────────────────────────
    eps_sc    = model(inputs)                          # (N, 4)

    # ── Convert to physical units ─────────────────────────────────────────────
    eps_phys  = eps_sc * y_std_t + y_mean_t            # (N, 4)

    eps_r_pred     = eps_phys[:, 0:1]   # ε_r
    eps_theta_pred = eps_phys[:, 1:2]   # ε_θ
    eps_z_pred     = eps_phys[:, 2:3]   # ε_z
    # gamma_rz_pred = eps_phys[:, 3:4]  # γ_rz — not used in compatibility eqs

    # ── Autograd: ∂ε_θ/∂r_std and ∂ε_z/∂r_std ───────────────────────────────
    def _grad(output):
        return torch.autograd.grad(
            outputs=output,
            inputs=r_std,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
        )[0]

    deps_theta_dr_std = _grad(eps_theta_pred)          # ∂ε_θ/∂r_std
    deps_z_dr_std     = _grad(eps_z_pred)              # ∂ε_z/∂r_std

    # ── Chain rule: ∂/∂r (physical) = ∂/∂r_std * (1/std_r) ──────────────────
    deps_theta_dr = deps_theta_dr_std / (std_r + eps)  # ∂ε_θ/∂r
    deps_z_dr     = deps_z_dr_std     / (std_r + eps)  # ∂ε_z/∂r

    # ── Physical r for the r·∂ε_θ/∂r term ────────────────────────────────────
    r_phys = (r_std.detach() * std_r + mean_r).clamp(min=eps)

    # ── Residuals ─────────────────────────────────────────────────────────────
    # Eq1: ε_θ + r·∂ε_θ/∂r − ε_r = 0
    residual_compat = eps_theta_pred + r_phys * deps_theta_dr - eps_r_pred

    # Eq2: ∂ε_z/∂r = 0
    residual_axial  = deps_z_dr

    # ── Normalise by ε scale to keep losses ≈ O(1) ───────────────────────────
    eps_scale_sq = float((y_std_t[0, :3]**2).mean().item()) + eps

    loss_compat = torch.mean(residual_compat**2) / eps_scale_sq
    loss_axial  = torch.mean(residual_axial**2)  / eps_scale_sq

    total = lambda_compat * loss_compat + lambda_axial * loss_axial
    return total, loss_compat.detach(), loss_axial.detach()


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_optimizer(name, model, lr):
    if name == "Adam":  return optim.Adam(model.parameters(), lr=lr)
    if name == "LBFGS": return optim.LBFGS(model.parameters(), lr=lr,
                                            max_iter=20, history_size=10)
    return optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


def _train_epoch(model, optimizer, opt_name, loader,
                 X_tr_std, y_tr_sc, r_col_idx,
                 std_r, mean_r,
                 lambda_compat, lambda_axial,
                 y_mean_t, y_std_t, criterion,
                 gamma_rz_weight=0.01,
                 grad_clip=1.0):
    """
    One training epoch.

    gamma_rz_weight : float
        Soft zero-mean prior on γ_rz output (since no FEM target exists).
        Prevents the 4th output from diverging during physics-only training.
    """
    model.train()

    if opt_name == "LBFGS":
        def closure():
            optimizer.zero_grad()
            pred_sc   = model(X_tr_std)
            l_data    = criterion(pred_sc, y_tr_sc)
            l_phys, _, _ = compute_physics_loss(
                model, X_tr_std, r_col_idx,
                std_r, mean_r, y_mean_t, y_std_t,
                lambda_compat, lambda_axial)
            # γ_rz zero-mean prior in physical space
            eps_phys = pred_sc * y_std_t + y_mean_t
            l_gamma  = gamma_rz_weight * torch.mean(eps_phys[:, 3]**2)
            loss     = l_data + l_phys + l_gamma
            loss.backward(); return loss
        optimizer.step(closure)

    else:
        for Xb, yb in loader:
            optimizer.zero_grad()

            pred_sc   = model(Xb)
            l_data    = criterion(pred_sc, yb)
            l_phys, _, _ = compute_physics_loss(
                model, Xb, r_col_idx,
                std_r, mean_r, y_mean_t, y_std_t,
                lambda_compat, lambda_axial)
            # γ_rz zero-mean prior
            eps_phys = pred_sc * y_std_t + y_mean_t
            l_gamma  = gamma_rz_weight * torch.mean(eps_phys[:, 3]**2)

            loss = l_data + l_phys + l_gamma
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()


# ─────────────────────────────────────────────────────────────────────────────
# Optuna
# ─────────────────────────────────────────────────────────────────────────────

def do_optuna_strain_pinn(X, y, n_trials=50, r_col_idx=-1, **kwargs):
    """
    Hyperparameter search.

    Parameters
    ----------
    X        : (N, 6)  [p1..p5, r]
    y        : (N, 4)  [ε_r, ε_θ, ε_z, γ_rz=0]
    n_trials : int
    r_col_idx: int  (default -1)

    Returns
    -------
    best_params, X_test, y_test, best_value
    """
    n_splits  = kwargs.get("n_splits", 3)
    n_layers  = kwargs.get("n_layers", 8)
    n_neurons = kwargs.get("n_neurons", 256)
    n_feat    = X.shape[1]
    if r_col_idx < 0: r_col_idx = n_feat + r_col_idx

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    (cur_X_test, cur_y_test,
     val_list_X, val_list_y,
     train_list_X, train_list_y) = split_transform_one_comp_cv(
        X, y, n_splits=n_splits)

    def objective(trial):
        k_lay          = trial.suggest_int("n_layers", 3, n_layers)
        units          = [trial.suggest_int(f"n_units_{i}", 32, n_neurons)
                          for i in range(k_lay)]
        act            = trial.suggest_categorical("activation",
                             list(SMOOTH_ACTS.keys()))
        lr             = trial.suggest_float("learning_rate", 5e-5, 2e-3, log=True)
        bs             = trial.suggest_categorical("batch_size", [256, 1024, 4096])
        opt_nm         = trial.suggest_categorical("optimizer", ["Adam", "AdamW"])
        epochs         = trial.suggest_int("max_epochs", 200, 600)
        # Eq2 (axial) holds well → allow larger λ
        l_axial        = trial.suggest_float("lambda_axial",   0.1, 50.0, log=True)
        # Eq1 (compat) holds poorly for plastic strains → keep small
        l_compat       = trial.suggest_float("lambda_compat",  1e-4, 0.1, log=True)
        clip           = trial.suggest_float("grad_clip", 0.5, 5.0)

        errors = np.zeros((n_splits, 10))
        for si in range(n_splits):
            X_tr, y_tr = train_list_X[si], train_list_y[si]
            X_vl, y_vl = val_list_X[si],   val_list_y[si]
            X_tr, y_tr = clean_input_array(X_tr, y_tr)
            X_vl, y_vl = clean_input_array(X_vl, y_vl)

            scaler  = OutputScaler().fit(y_tr)
            y_tr_sc = scaler.transform(y_tr)

            Xtr = torch.FloatTensor(X_tr).to(device)
            ytr = torch.FloatTensor(y_tr_sc).to(device)
            Xvl = torch.FloatTensor(X_vl).to(device)
            yvl = torch.FloatTensor(scaler.transform(y_vl)).to(device)

            mx = Xtr.mean(0, keepdim=True)
            sx = Xtr.std(0, unbiased=False, keepdim=True); sx[sx==0] = 1.0
            std_r  = sx[0, r_col_idx].item()
            mean_r = mx[0, r_col_idx].item()

            Xtr_std = (Xtr - mx) / sx
            Xvl_std = (Xvl - mx) / sx
            y_mean_t, y_std_t = scaler.to_torch(device)

            layer_sizes = [X_tr.shape[1]] + units + [StrainPINNNetwork.N_OUTPUTS]
            model     = StrainPINNNetwork(layer_sizes, act).to(device)
            crit      = nn.MSELoss()
            optimizer = _make_optimizer(opt_nm, model, lr)
            loader    = DataLoader(TensorDataset(Xtr_std, ytr),
                                   batch_size=bs, shuffle=True)

            best_val = float("inf"); pat = 0; patience = 20
            for _ in range(epochs):
                _train_epoch(model, optimizer, opt_nm, loader,
                             Xtr_std, ytr, r_col_idx,
                             std_r, mean_r, l_compat, l_axial,
                             y_mean_t, y_std_t, crit, grad_clip=clip)
                model.eval()
                with torch.no_grad():
                    vl = crit(model(Xvl_std), yvl).item()
                if vl < best_val: best_val = vl; pat = 0
                else:
                    pat += 1
                    if pat >= patience: break

            model.eval()
            with torch.no_grad():
                pred_sc = model(Xvl_std).cpu().numpy()
            pred = scaler.inverse(pred_sc)
            errors[si] = cuml_scorer_strain(y_vl, pred, model, X_tr)

        w = choose_worst(errors)
        return w[8] if pd.notnull(w[8]) else 1e6  # macro RMSE ε_r,ε_θ,ε_z

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    print("Best params:", study.best_params)
    return study.best_params, cur_X_test, cur_y_test, study.best_value


# ─────────────────────────────────────────────────────────────────────────────
# Train best model
# ─────────────────────────────────────────────────────────────────────────────

def test_best_model_strain_pinn(X, y, best_params, r_col_idx=-1):
    n_feat = X.shape[1]
    if r_col_idx < 0: r_col_idx = n_feat + r_col_idx

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    (X_test, y_test, _, _, tr_X, tr_y) = split_transform_one_comp_cv(
        X, y, n_splits=1)
    X_tr, y_tr = tr_X[0], tr_y[0]
    X_tr, y_tr = clean_input_array(X_tr, y_tr)
    X_test, y_test = clean_input_array(X_test, y_test)

    scaler  = OutputScaler().fit(y_tr)
    y_tr_sc = scaler.transform(y_tr)

    Xtr = torch.FloatTensor(X_tr).to(device)
    ytr = torch.FloatTensor(y_tr_sc).to(device)
    Xte = torch.FloatTensor(X_test).to(device)
    yte_sc = torch.FloatTensor(scaler.transform(y_test)).to(device)

    mx = Xtr.mean(0, keepdim=True)
    sx = Xtr.std(0, unbiased=False, keepdim=True); sx[sx==0] = 1.0
    std_r  = sx[0, r_col_idx].item()
    mean_r = mx[0, r_col_idx].item()

    Xtr_std = (Xtr - mx) / sx
    Xte_std = (Xte - mx) / sx
    y_mean_t, y_std_t = scaler.to_torch(device)

    act       = best_params["activation"]
    bs        = best_params["batch_size"]
    lr        = best_params["learning_rate"]
    epochs    = best_params["max_epochs"]
    opt_nm    = best_params["optimizer"]
    l_compat  = best_params["lambda_compat"]
    l_axial   = best_params["lambda_axial"]
    clip      = best_params.get("grad_clip", 1.0)
    k_lay     = best_params["n_layers"]
    units     = [best_params[f"n_units_{i}"] for i in range(k_lay)]

    layer_sizes = [X_tr.shape[1]] + units + [StrainPINNNetwork.N_OUTPUTS]
    model     = StrainPINNNetwork(layer_sizes, act).to(device)
    crit      = nn.MSELoss()
    optimizer = _make_optimizer(opt_nm, model, lr)
    loader    = DataLoader(TensorDataset(Xtr_std, ytr), batch_size=bs, shuffle=True)

    best_val = float("inf"); pat = 0; patience = 30; best_state = None
    train_losses, test_losses = [], []
    phys_compat, phys_axial, vm_rmse_test = [], [], []

    for epoch in range(epochs):
        _train_epoch(model, optimizer, opt_nm, loader,
                     Xtr_std, ytr, r_col_idx,
                     std_r, mean_r, l_compat, l_axial,
                     y_mean_t, y_std_t, crit, grad_clip=clip)

        model.eval()
        with torch.no_grad():
            trl     = crit(model(Xtr_std), ytr).item()
            tel     = crit(model(Xte_std), yte_sc).item()
            pred_sc = model(Xte_std).cpu().numpy()

        model.train()
        with torch.enable_grad():
            _, lc, la = compute_physics_loss(
                model, Xtr_std, r_col_idx,
                std_r, mean_r, y_mean_t, y_std_t,
                l_compat, l_axial)
        model.eval()

        pred = scaler.inverse(pred_sc)
        vm   = np.sqrt(mean_squared_error(
            von_mises_strain(y_test), von_mises_strain(pred)))

        train_losses.append(trl); test_losses.append(tel)
        phys_compat.append(lc.item()); phys_axial.append(la.item())
        vm_rmse_test.append(vm)

        if epoch % 20 == 0:
            r2s = [r2_score(y_test[:,i], pred[:,i]) for i in range(3)]
            print(f"Epoch {epoch:4d}/{epochs} | "
                  f"Train {trl:.5f}  Test {tel:.5f} | "
                  f"Compat {lc.item():.3e}  Axial {la.item():.3e} | "
                  f"R²=[{r2s[0]:+.3f},{r2s[1]:+.3f},{r2s[2]:+.3f}]")

        if tel < best_val:
            best_val = tel; pat = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state: model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_sc = model(Xte_std).cpu().numpy()
    pred    = scaler.inverse(pred_sc)
    metrics = cuml_scorer_strain(y_test, pred, model, X_tr)

    MNAMES = ["Explained Variance","Median AE","MSE","MAE","R²",
              "Max Error","AIC","BIC","RMSE (ε macro)","Von Mises ε R²"]
    print("\n── Test Metrics ─────────────────────────────────────────")
    for n, v in zip(MNAMES, metrics): print(f"  {n:<28}: {v:.6f}")

    print("\n── Per-component RMSE & R² ──────────────────────────────")
    for i, c in enumerate(STRAIN_COMPONENTS):
        ri = np.sqrt(mean_squared_error(y_test[:,i], pred[:,i]))
        r2 = r2_score(y_test[:,i], pred[:,i])
        tag = "  ← no FEM target" if i == 3 else ""
        print(f"  {c:12s}:  RMSE={ri:.6f}   R²={r2:+.4f}{tag}")

    vm_t = von_mises_strain(y_test); vm_p = von_mises_strain(pred)
    print(f"\n── Von Mises ε (validation) ─────────────────────────────")
    print(f"  RMSE={np.sqrt(mean_squared_error(vm_t,vm_p)):.6f}  "
          f"R²={r2_score(vm_t,vm_p):+.4f}")

    return (model, metrics, mx, sx, scaler,
            {"train_losses": train_losses,
             "test_losses":  test_losses,
             "phys_compat":  phys_compat,
             "phys_axial":   phys_axial,
             "vm_rmse_test": vm_rmse_test})


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def predict_with_strain_pinn(model, X, mean_X, std_X, scaler_y):
    """
    Returns dict:
        "eps"           : (N, 4)  [ε_r, ε_θ, ε_z, γ_rz]  physical units
        "von_mises"     : (N,)    ε_vm  (validation)
        "incomp"        : (N,)    ε_r+ε_θ+ε_z  (should be ≈ 0 for J2)
    """
    device = next(model.parameters()).device
    X_std  = (torch.FloatTensor(X).to(device) - mean_X) / std_X
    model.eval()
    with torch.no_grad():
        pred_sc = model(X_std).cpu().numpy()
    eps = scaler_y.inverse(pred_sc)
    return {
        "eps":       eps,
        "von_mises": von_mises_strain(eps),
        "incomp":    eps[:, :3].sum(axis=1),   # plastic incompressibility check
    }
