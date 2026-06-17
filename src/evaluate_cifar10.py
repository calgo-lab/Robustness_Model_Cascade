"""
evaluate_cifar10.py
=====================
Evaluation script for the CIFAR-10 cascade system.

    casc_acc      — cascade accuracy at the operating alpha threshold
    gain_%        — % accuracy gain of cascade over standalone acc_s
    defer%        — deferral rate at operating threshold (scalar)
    Δacc_s        — change in acc_s vs baseline
    Δgain         — change in gain_% vs baseline
    mFP-MS        — high-confidence wrong predictions kept by MS / N
    mFP-Casc      — residual error rate of the cascade at operating point
    acc_casc      — alias for casc_acc (for CSV compatibility)
    ms_cost       — standalone MS cost (S inference only, normalized)
    cascade_cost  — cascade cost (S inference + deferred L inference, normalized)
    n_correct     — number of correctly classified samples by MS
    n_incorrect   — number of incorrectly classified samples by MS
    N             — total test set size

CodeCarbon is tracked per stage (--codecarbon flag) at evaluation

"""

import csv
import random
import logging
import re
import pickle
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from src.models import SmallCNN, get_resnet18

try:
    import wandb
except ImportError:
    wandb = None

try:
    from codecarbon import EmissionsTracker
except ImportError:
    EmissionsTracker = None


_GPU_POWER_PATTERN = re.compile(r"Total GPU Power\s*:\s*([0-9.]+)\s*W")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize_stage_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "stage"


def _set_deterministic_run(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:
        # W3 FIX: log instead of silently swallowing
        log.warning("torch.use_deterministic_algorithms(True) unavailable: %s", exc)


class _CodeCarbonPowerCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.gpu_powers: list[float] = []

    def emit(self, record: logging.LogRecord) -> None:
        m = _GPU_POWER_PATTERN.search(record.getMessage())
        if m:
            self.gpu_powers.append(float(m.group(1)))


def _read_codecarbon_summary(csv_path: Path) -> dict[str, float]:
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    row = rows[-1]
    def _f(k):
        try:
            return float(row.get(k, 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return {
        "Total Energy (kWh)": _f("energy_consumed"),
        "Total CO2 (g)":      _f("emissions") * 1000.0,
        "GPU Avg Power (W)":  _f("gpu_power"),
        "CPU Avg Power (W)":  _f("cpu_power"),
        "CO2 Rate (g/s)":     _f("emissions_rate") * 1000.0,
        "Est. Runtime (min)": _f("duration") / 60.0,
    }


def _start_codecarbon_tracker(enabled, output_dir, project_name, output_file):
    if not enabled or EmissionsTracker is None:
        return None
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    t = EmissionsTracker(
        project_name=project_name,
        output_dir=output_dir,
        output_file=output_file,
        save_to_file=True,
        save_to_api=False,
        save_to_logger=False,
    )
    t.start()
    return t


def _stop_codecarbon_tracker(tracker, wandb_run, metric_prefix, output_path):
    if tracker is None:
        return None
    emissions_kg = tracker.stop()
    metrics = _read_codecarbon_summary(output_path) or {}
    metrics.setdefault("Total CO2 (g)",      float(emissions_kg) * 1000.0)
    metrics.setdefault("Total Energy (kWh)", 0.0)
    metrics.setdefault("GPU Avg Power (W)",  0.0)
    metrics.setdefault("CPU Avg Power (W)",  0.0)
    metrics.setdefault("CO2 Rate (g/s)",     0.0)
    metrics.setdefault("Est. Runtime (min)", 0.0)
    print(
        f"[{metric_prefix}] CodeCarbon: "
        f"energy={metrics['Total Energy (kWh)']:.6f} kWh | "
        f"co2={metrics['Total CO2 (g)']:.4f} g | "
        f"gpu_avg={metrics['GPU Avg Power (W)']:.1f} W | "
        f"cpu_avg={metrics['CPU Avg Power (W)']:.1f} W"
    )
    if wandb_run is not None:
        wandb_run.log({
            f"codecarbon/{metric_prefix}/total_energy_kwh": metrics["Total Energy (kWh)"],
            f"codecarbon/{metric_prefix}/total_co2_g":      metrics["Total CO2 (g)"],
            f"codecarbon/{metric_prefix}/gpu_avg_power_w":  metrics["GPU Avg Power (W)"],
            f"codecarbon/{metric_prefix}/cpu_avg_power_w":  metrics["CPU Avg Power (W)"],
            f"codecarbon/{metric_prefix}/co2_rate_g_per_s": metrics["CO2 Rate (g/s)"],
            f"codecarbon/{metric_prefix}/est_runtime_min":  metrics["Est. Runtime (min)"],
        })
        for k, v in metrics.items():
            wandb_run.summary[
                f"codecarbon/{metric_prefix}/{_sanitize_stage_name(k).lower()}"
            ] = float(v)
    return metrics


def _run_tracked_stage(stage_name, enabled, output_dir, project_name,
                       wandb_run, stage_fn):
    output_file = f"{_sanitize_stage_name(stage_name)}.csv"
    output_path = Path(output_dir) / output_file
    tracker = _start_codecarbon_tracker(enabled, output_dir, project_name, output_file)
    capture = _CodeCarbonPowerCapture()
    cc_log  = logging.getLogger("codecarbon")
    prev    = cc_log.level
    cc_log.setLevel(logging.INFO)
    cc_log.addHandler(capture)
    stage_error = result = None
    try:
        result = stage_fn()
    except Exception as exc:
        stage_error = exc
    finally:
        cc_log.removeHandler(capture)
        cc_log.setLevel(prev)
        metrics = _stop_codecarbon_tracker(tracker, wandb_run, stage_name, output_path)
    if stage_error is not None:
        raise stage_error
    if metrics is None:
        metrics = {}
    metrics["Stage"] = stage_name
    metrics["GPU Max Power (W)"] = (
        max(capture.gpu_powers) if capture.gpu_powers
        else metrics.get("GPU Avg Power (W)", 0.0)
    )
    return result, metrics


# ─────────────────────────────────────────────────────────────────────────────
# ML ACCURACY (standalone, tracked separately)
# ─────────────────────────────────────────────────────────────────────────────

def compute_accuracy(model, loader, device="cpu") -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(-1) == labels).sum().item()
            total   += labels.size(0)
    return float(correct / total) if total > 0 else 0.0



def collect_large_model_predictions(model_l, loader, device="cpu"):
    """
    Single forward pass over the full dataset for model_l.
    Returns (preds_l: np.ndarray, labels: np.ndarray, acc_l: float).
    Called ONCE in the ML tracked stage; the arrays are reused by every
    cascade stage so model_l.
    """
    model_l.eval()
    all_preds_l, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            all_preds_l.append(model_l(images).argmax(-1).cpu())
            all_labels.append(labels)
    preds_l = torch.cat(all_preds_l).numpy()
    labels  = torch.cat(all_labels).numpy()
    acc_l   = float((preds_l == labels).mean())
    return preds_l, labels, acc_l


def evaluate_ml_stage(model_l, val_loader, device="cpu", wandb_run=None):
    """
    Tracked ML stage: compute acc_l AND pre-collect model_l predictions.
    Returns dict with acc, preds_l, labels so cascade stages can reuse them.
    """
    preds_l, labels, acc_l = collect_large_model_predictions(model_l, val_loader, device)
    print(f"  ML → acc_l: {acc_l:.4f}")
    if wandb_run is not None:
        wandb_run.log({"eval/ml_acc": acc_l})
    return {"acc": acc_l, "preds_l": preds_l, "labels": labels, "acc_l": acc_l}


# ─────────────────────────────────────────────────────────────────────────────
# METRIC: Distributional Overlap (s_o)   — intentionally OUTSIDE tracked scope
# ─────────────────────────────────────────────────────────────────────────────

def compute_distributional_overlap(correct_confs, incorrect_confs, n_grid=1000):
    """
    Calculating the distribution overlap for the model cascade
    """
    from sklearn.neighbors import KernelDensity
    grid  = np.linspace(0, 1, n_grid).reshape(-1, 1)
    kde_c = KernelDensity(bandwidth=0.05, kernel="gaussian").fit(correct_confs.reshape(-1, 1))
    kde_i = KernelDensity(bandwidth=0.05, kernel="gaussian").fit(incorrect_confs.reshape(-1, 1))
    dens_c = np.exp(kde_c.score_samples(grid))
    dens_i = np.exp(kde_i.score_samples(grid))
    dens_c /= dens_c.sum() * (1 / n_grid)
    dens_i /= dens_i.sum() * (1 / n_grid)
    s_o = float(np.minimum(dens_c, dens_i).sum() * (1 / n_grid))
    return s_o, dens_c, dens_i, grid.flatten()


# ─────────────────────────────────────────────────────────────────────────────
# FIX #2 + FIX #3: single forward pass, reuse preds_l
# ─────────────────────────────────────────────────────────────────────────────

def compute_deferral_performance(model_s, precomputed_preds_l, precomputed_labels,
                                 loader, tau_values=None, device="cpu"):
    """

    Returns
    -------
    deferral_ratios  : np.ndarray (100,) sorted ascending
    sorted_taus      : np.ndarray (100,) tau values paired with deferral_ratios  ← NEW
    accs_real        : np.ndarray (100,)
    accs_rand        : np.ndarray (100,)
    accs_ideal       : np.ndarray (100,)
    s_d              : float
    acc_s            : float
    acc_l            : float
    correct_confs    : np.ndarray  ← from the same single pass
    incorrect_confs  : np.ndarray  ← from the same single pass
    """
    if tau_values is None:
        tau_values = np.linspace(0.0, 1.0, 100)

    model_s.eval()
    all_confs, all_preds_s = [], []

    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            probs  = torch.softmax(model_s(images), dim=-1)
            conf, pred = probs.max(dim=-1)
            all_confs.append(conf.cpu())
            all_preds_s.append(pred.cpu())

    all_confs   = torch.cat(all_confs).numpy()
    all_preds_s = torch.cat(all_preds_s).numpy()
    all_labels  = precomputed_labels          
    all_preds_l = precomputed_preds_l         

    acc_s = float((all_preds_s == all_labels).mean())
    acc_l = float((all_preds_l == all_labels).mean())

    #  Derive confidence arrays from this single pass
    correct_mask    = all_preds_s == all_labels
    correct_confs   = all_confs[correct_mask].astype(np.float32)
    incorrect_confs = all_confs[~correct_mask].astype(np.float32)

    # Sweep tau → deferral curve
    deferral_ratios, accs_real = [], []
    for tau in tau_values:
        defer_mask  = all_confs < tau
        joint_preds = all_preds_s.copy()
        joint_preds[defer_mask] = all_preds_l[defer_mask]
        deferral_ratios.append(float(defer_mask.mean()))
        accs_real.append(float((joint_preds == all_labels).mean()))

    deferral_ratios = np.array(deferral_ratios)
    accs_real       = np.array(accs_real)
    tau_arr         = np.array(tau_values)

    # Sort and carry tau_values alongside so indices stay aligned
    sort_idx        = np.argsort(deferral_ratios)
    deferral_ratios = deferral_ratios[sort_idx]
    accs_real       = accs_real[sort_idx]
    sorted_taus     = tau_arr[sort_idx]          # ← paired with deferral_ratios

    accs_rand  = acc_s + (acc_l - acc_s) * deferral_ratios
    error_rate = max(1 - acc_s, 1e-6)
    accs_ideal = np.where(
        deferral_ratios <= error_rate,
        acc_s + (acc_l - acc_s) / error_rate * deferral_ratios,
        acc_l,
    )
    accs_ideal = np.clip(accs_ideal, acc_s, acc_l)

    uniform_grid = np.linspace(0, 1, 500)
    real_i  = np.interp(uniform_grid, deferral_ratios, accs_real)
    rand_i  = np.interp(uniform_grid, deferral_ratios, accs_rand)
    ideal_i = np.interp(uniform_grid, deferral_ratios, accs_ideal)
    A_real  = np.trapezoid(np.maximum(real_i  - rand_i, 0), uniform_grid)
    A_ideal = np.trapezoid(np.maximum(ideal_i - rand_i, 0), uniform_grid)
    s_d = float(np.clip(A_real / A_ideal, 0.0, 1.0)) if A_ideal > 1e-8 else 0.0

    return (deferral_ratios, sorted_taus, accs_real, accs_rand,
            accs_ideal, s_d, acc_s, acc_l,
            correct_confs, incorrect_confs)


# ─────────────────────────────────────────────────────────────────────────────
# Compute_remaining_metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_missing_metrics(stage_key,
                            correct_confs, incorrect_confs,
                            deferral_ratios, sorted_taus, accs_real,
                            acc_s,
                            baseline_acc_s, baseline_gain_pct):
    """
        Computes the six metrics absent from the original eval script:

        casc_acc   — cascade accuracy at operating threshold
        gain_%     — (casc_acc - acc_s) / acc_s * 100
        defer%     — deferral ratio at operating threshold  (0–1)
        Δacc_s     — acc_s − baseline_acc_s
        Δgain      — gain_% − baseline_gain_%
        mFP-MS     — fraction of ALL samples: high-conf but wrong (kept by MS)
        mFP-Casc   — residual error of the cascade at op point (1 − casc_acc)
        n_correct  — len(correct_confs)
        n_incorrect— len(incorrect_confs)
        N          — total samples

    Parameters
    ----------
    stage_key       : "baseline" or float alpha (0.1 / 0.3 / 0.5 / 0.7 / 0.9)
    correct_confs   : confidence scores for MS-correct predictions
    incorrect_confs : confidence scores for MS-incorrect predictions
    deferral_ratios : x-axis of deferral curve (100 pts)
    accs_real       : realized cascade accuracy (100 pts, paired with deferral_ratios)
    acc_s           : standalone MS accuracy for this config
    grid_1000       : 1000-pt confidence threshold grid (from pkl)
    baseline_acc_s  : acc_s of the baseline config
    baseline_gain_pct : gain_% of the baseline config
    
    FIX #5: uses sorted_taus for operating-point lookup (not grid index).
    FIX #4: baseline Δacc_s and Δgain are forced to 0.0 explicitly.
    FIX #6: defer% stored as fraction (0–1) everywhere.
    """
    N           = len(correct_confs) + len(incorrect_confs)
    n_correct   = int(len(correct_confs))
    n_incorrect = int(len(incorrect_confs))

    # ── Operating point ───────────────────────────────────────────────────────
    if stage_key == "baseline":
        # W1 FIX: baseline op is r=0 (no deferral); cascade acc = acc_s
        # This is deterministic and meaningful.
        op_idx   = 0
        tau      = float(sorted_taus[op_idx])
        casc_acc = acc_s          # no deferral → cascade acc equals standalone acc_s
        defer_fraction = 0.0      # no deferral
    else:
        # FIX #5: look up by tau VALUE in sorted_taus (not by grid index)
        tau    = float(stage_key)
        op_idx = int(np.argmin(np.abs(sorted_taus - tau)))
        casc_acc       = float(accs_real[op_idx])
        defer_fraction = float(deferral_ratios[op_idx])   # FIX #6: store as 0–1 fraction

    # ── gain_% ────────────────────────────────────────────────────────────────
    gain_pct = (casc_acc - acc_s) / acc_s * 100.0 if acc_s > 0 else 0.0

    # ── FIX #4: delta metrics — baseline always 0.0 ───────────────────────────
    if stage_key == "baseline":
        delta_acc_s = 0.0
        delta_gain  = 0.0
    else:
        delta_acc_s = acc_s - baseline_acc_s
        delta_gain  = gain_pct - baseline_gain_pct

    # ── mFP-MS ────────────────────────────────────────────────────────────────
    # Wrong predictions kept by MS (conf ≥ tau) / N
    mfp_ms   = float(np.sum(incorrect_confs >= tau) / N) if N > 0 else 0.0

    # ── mFP-Casc ─────────────────────────────────────────────────────────────
    mfp_casc = 1.0 - casc_acc

    return {
        "casc_acc":    round(casc_acc,        6),
        "acc_casc":    round(casc_acc,        6),   # alias for CSV compatibility
        "gain_%":      round(gain_pct,        4),
        "defer%":      round(defer_fraction,  6),   # FIX #6: fraction 0–1
        "Δacc_s":      round(delta_acc_s,     6),
        "Δgain":       round(delta_gain,      4),
        "mFP-MS":      round(mfp_ms,          6),
        "mFP-Casc":    round(mfp_casc,        6),
        "n_correct":   n_correct,
        "n_incorrect": n_incorrect,
        "N":           N,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FIX #7 + FIX #8: cascade stage evaluation — clean signature, consistent return
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_cascade_stage(model_l,
                           precomputed_preds_l,
                           precomputed_labels,
                           val_loader,
                           stage_key,
                           num_classes=10,
                           device="cpu",
                           wandb_run=None,
                           baseline_acc_s=None,
                           baseline_gain_pct=None,
                           codecarbon_enabled=False,
                           codecarbon_output_dir="codecarbon",
                           codecarbon_project_name="Robustness_Cascade"):
    """
    
    FIX #7: returns (stage_name, results, cc_metrics) — consistent 3-tuple.
    FIX #8: no unused model_s_pretrained argument; loads checkpoint directly.
    FIX #2: model_s runs the dataset exactly once (inside _tracked_inference).
    FIX #3: precomputed_preds_l / precomputed_labels reused; model_l never runs here.
    """
    if stage_key == "baseline":
        stage_name   = "MS"
        checkpoint   = "models/model_s_pretrained.pth"
        wandb_prefix = "baseline"
    else:
        stage_name   = f"GK_alpha_{stage_key}"
        checkpoint   = f"models/model_s_gk_alpha{stage_key}.pth"
        wandb_prefix = f"alpha_{stage_key}"

    print(f"Evaluating {stage_name}...")
    model_s = SmallCNN(num_classes=num_classes).to(device)
    model_s.load_state_dict(torch.load(checkpoint, map_location=device))
    model_s.eval()

    # ── Tracked scope: model_s single forward pass + deferral sweep ───────────
    def _tracked_inference():
        return compute_deferral_performance(
            model_s,
            precomputed_preds_l,   # FIX #3
            precomputed_labels,    # FIX #3
            val_loader,
            device=device,
        )

    tracked_payload, cc_metrics = _run_tracked_stage(
        stage_name,
        codecarbon_enabled,
        codecarbon_output_dir,
        codecarbon_project_name,
        wandb_run,
        _tracked_inference,
    )

    (deferral_ratios, sorted_taus, accs_real, accs_rand, accs_ideal,
     s_d, acc_s, acc_l,
     correct_confs, incorrect_confs) = tracked_payload   # FIX #2: confs from same pass

    # ── s_o: KDE — intentionally outside tracked scope ( #1 not fixed) ────
    s_o, dens_c, dens_i, grid = compute_distributional_overlap(
        correct_confs, incorrect_confs)

    # ── Missing metrics ───────────────────────────────────────────────────────
    _base_acc_s  = baseline_acc_s   if baseline_acc_s   is not None else float(acc_s)
    _base_gain   = baseline_gain_pct if baseline_gain_pct is not None else 0.0

    missing = compute_missing_metrics(
        stage_key       = stage_key,
        correct_confs   = correct_confs,
        incorrect_confs = incorrect_confs,
        deferral_ratios = deferral_ratios,
        sorted_taus     = sorted_taus,     # FIX #5
        accs_real       = accs_real,
        acc_s           = float(acc_s),
        baseline_acc_s  = _base_acc_s,
        baseline_gain_pct = _base_gain,
    )

    results = {
        "s_o": s_o, "s_d": s_d, "acc_s": float(acc_s), "acc_l": float(acc_l),
        "correct_confs": correct_confs, "incorrect_confs": incorrect_confs,
        "dens_c": dens_c, "dens_i": dens_i, "grid": grid,
        "deferral_ratios": deferral_ratios,
        "sorted_taus":     sorted_taus,    # FIX #5: stored for reproducibility
        "accs_real": accs_real, "accs_rand": accs_rand, "accs_ideal": accs_ideal,
        **missing,
    }

    # FIX #6: defer% is a fraction; console shows percentage for readability
    print(f"  {stage_name} → s_o:{s_o:.4f} | s_d:{s_d:.4f} | acc_s:{acc_s:.4f} | "
          f"casc_acc:{missing['casc_acc']:.4f} | gain:{missing['gain_%']:.2f}% | "
          f"defer:{missing['defer%']*100:.2f}% | mFP-MS:{missing['mFP-MS']:.4f}")

    if wandb_run is not None:
        wandb_run.log({
            f"eval/{wandb_prefix}/s_o":            s_o,
            f"eval/{wandb_prefix}/s_d":            s_d,
            f"eval/{wandb_prefix}/acc_s":          float(acc_s),
            f"eval/{wandb_prefix}/acc_l":          float(acc_l),
            f"eval/{wandb_prefix}/casc_acc":       missing["casc_acc"],
            f"eval/{wandb_prefix}/gain_pct":       missing["gain_%"],
            f"eval/{wandb_prefix}/defer_fraction": missing["defer%"],   # FIX #6: fraction
            f"eval/{wandb_prefix}/delta_acc_s":    missing["Δacc_s"],
            f"eval/{wandb_prefix}/delta_gain":     missing["Δgain"],
            f"eval/{wandb_prefix}/mfp_ms":         missing["mFP-MS"],
            f"eval/{wandb_prefix}/mfp_casc":       missing["mFP-Casc"],
            f"eval/{wandb_prefix}/n_correct":      missing["n_correct"],
            f"eval/{wandb_prefix}/n_incorrect":    missing["n_incorrect"],
        })

    return stage_name, results, cc_metrics   # FIX #7: consistent 3-tuple


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-project",          type=str, default="Robustness_Cascade")
    parser.add_argument("--wandb-entity",           type=str, default=None)
    parser.add_argument("--wandb-name",             type=str, default=None)
    parser.add_argument("--wandb-mode",             type=str, default="online")
    parser.add_argument("--no-wandb",               action="store_true")
    parser.add_argument("--codecarbon",             action="store_true")
    parser.add_argument("--codecarbon-output-dir",  type=str, default="codecarbon")
    parser.add_argument("--codecarbon-project-name",type=str, default="Robustness_Cascade")
    parser.add_argument("--seed",                   type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _set_deterministic_run(args.seed)

    wandb_run = None
    if not args.no_wandb and wandb is not None:
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            mode=args.wandb_mode,
            config={"device": device, "alphas": [0.9, 0.7, 0.5, 0.3, 0.1],
                    "seed": args.seed},
        )

    codecarbon_enabled = args.codecarbon and EmissionsTracker is not None

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    test_set   = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform)
    # W2 FIX: restored num_workers=2
    val_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=2)

    model_l = get_resnet18(num_classes=10).to(device)
    model_l.load_state_dict(
        torch.load("models/model_l_pretrained.pth", map_location=device))
    model_l.eval()

    alphas = [0.9, 0.7, 0.5, 0.3, 0.1]
    results: dict              = {}
    stage_metrics_by_name: dict = {}

    # ── FIX #3: ML stage — collect model_l predictions ONCE ──────────────────
    ml_payload, ml_metrics = _run_tracked_stage(
        "ML", codecarbon_enabled,
        args.codecarbon_output_dir, args.codecarbon_project_name, wandb_run,
        lambda: evaluate_ml_stage(model_l, val_loader, device=device,
                                  wandb_run=wandb_run),
    )
    stage_metrics_by_name["ML"] = ml_metrics
    precomputed_preds_l  = ml_payload["preds_l"]   # reused by all cascade stages
    precomputed_labels   = ml_payload["labels"]    # reused by all cascade stages

    # ── Baseline ──────────────────────────────────────────────────────────────
    ms_name, ms_results, ms_metrics = evaluate_cascade_stage(
        model_l, precomputed_preds_l, precomputed_labels,
        val_loader, "baseline",
        num_classes=10, device=device, wandb_run=wandb_run,
        baseline_acc_s=None,      # FIX #4: self-reference → forces Δ = 0.0
        baseline_gain_pct=None,
        codecarbon_enabled=codecarbon_enabled,
        codecarbon_output_dir=args.codecarbon_output_dir,
        codecarbon_project_name=args.codecarbon_project_name,
    )
    results["baseline"]           = ms_results
    stage_metrics_by_name[ms_name] = ms_metrics

    # FIX #4: store true baseline references for alpha delta computation
    _base_acc_s  = ms_results["acc_s"]
    _base_gain   = ms_results["gain_%"]

    # ── Alpha stages ──────────────────────────────────────────────────────────
    for alpha in alphas:
        # FIX #7: consistent 3-tuple unpack; no lambda wrapping needed
        a_name, a_results, a_metrics = evaluate_cascade_stage(
            model_l, precomputed_preds_l, precomputed_labels,
            val_loader, alpha,
            num_classes=10, device=device, wandb_run=wandb_run,
            baseline_acc_s=_base_acc_s,
            baseline_gain_pct=_base_gain,
            codecarbon_enabled=codecarbon_enabled,
            codecarbon_output_dir=args.codecarbon_output_dir,
            codecarbon_project_name=args.codecarbon_project_name,
        )
        results[alpha]             = a_results
        stage_metrics_by_name[a_name] = a_metrics

    # ── Save pkl ──────────────────────────────────────────────────────────────
    with open("eval_results.pkl", "wb") as f:
        pickle.dump(results, f)
    print("\nSaved → eval_results.pkl")

    # ── W4 FIX: consolidated inference emission summary ───────────────────────
    print("\nCodeCarbon inference emission summary:")
    stage_order = ["MS", "GK_alpha_0.9", "GK_alpha_0.7", "GK_alpha_0.5",
                   "GK_alpha_0.3", "GK_alpha_0.1", "ML"]
    total_co2   = 0.0
    total_energy = 0.0
    print(f"  {'Stage':<16} {'CO2 (g)':>10}  {'Energy (kWh)':>13}")
    print("  " + "─" * 44)
    for sname in stage_order:
        if sname not in stage_metrics_by_name:
            continue
        row     = stage_metrics_by_name[sname]
        co2     = row.get("Total CO2 (g)", 0.0)
        energy  = row.get("Total Energy (kWh)", 0.0)
        total_co2    += co2
        total_energy += energy
        print(f"  {sname:<16} {co2:>10.4f}  {energy:>13.6f}")
    print("  " + "─" * 44)
    print(f"  {'TOTAL':<16} {total_co2:>10.4f}  {total_energy:>13.6f}")

    # ── WandB: full table + codecarbon table ──────────────────────────────────
    if wandb_run is not None:
        artifact = wandb.Artifact("eval_results", type="evaluation")
        artifact.add_file("eval_results.pkl")
        wandb_run.log_artifact(artifact)

        full_table = wandb.Table(columns=[
            "key", "s_o", "s_d", "acc_s", "acc_l",
            "casc_acc", "gain_%", "defer_fraction",   # FIX #6: renamed column
            "Δacc_s", "Δgain", "mFP-MS", "mFP-Casc",
            "n_correct", "n_incorrect", "N",
        ])
        for key in ["baseline"] + alphas:
            r = results[key]
            full_table.add_data(
                str(key), r["s_o"], r["s_d"], r["acc_s"], r["acc_l"],
                r["casc_acc"], r["gain_%"], r["defer%"],   # fraction
                r["Δacc_s"], r["Δgain"], r["mFP-MS"], r["mFP-Casc"],
                r["n_correct"], r["n_incorrect"], r["N"],
            )
        wandb_run.log({"eval/full_metrics_table": full_table})

        cc_table = wandb.Table(columns=[
            "Stage", "Total Energy (kWh)", "Total CO2 (g)",
            "GPU Avg Power (W)", "GPU Max Power (W)", "CPU Avg Power (W)",
            "CO2 Rate (g/s)", "Est. Runtime (min)",
        ])
        for sname in stage_order:
            if sname not in stage_metrics_by_name:
                continue
            row = stage_metrics_by_name[sname]
            cc_table.add_data(
                row.get("Stage", sname),
                row.get("Total Energy (kWh)", 0.0),
                row.get("Total CO2 (g)", 0.0),
                row.get("GPU Avg Power (W)", 0.0),
                row.get("GPU Max Power (W)", 0.0),
                row.get("CPU Avg Power (W)", 0.0),
                row.get("CO2 Rate (g/s)", 0.0),
                row.get("Est. Runtime (min)", 0.0),
            )
        wandb_run.log({"codecarbon/stage_metrics_table": cc_table})
        wandb_run.finish()

    # ── Console summary ───────────────────────────────────────────────────────
    print("\nFull metric summary:")
    print(f"{'Key':<12} {'s_o':>7} {'s_d':>7} {'acc_s':>7} {'casc_acc':>9} "
          f"{'gain_%':>7} {'defer%':>8} {'Δacc_s':>8} {'Δgain':>8} "
          f"{'mFP-MS':>8} {'mFP-Casc':>9}")
    print("─" * 100)
    for key in ["baseline"] + alphas:
        r = results[key]
        # FIX #6: multiply by 100 here only for display
        print(f"{str(key):<12} {r['s_o']:>7.4f} {r['s_d']:>7.4f} {r['acc_s']:>7.4f} "
              f"{r['casc_acc']:>9.4f} {r['gain_%']:>7.2f} {r['defer%']*100:>8.2f} "
              f"{r['Δacc_s']:>8.4f} {r['Δgain']:>8.2f} "
              f"{r['mFP-MS']:>8.4f} {r['mFP-Casc']:>9.4f}")
