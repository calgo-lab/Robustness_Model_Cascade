"""
src/utils.py
============
Shared helpers for Weights & Biases logging and CodeCarbon emissions tracking.

All scripts (train, evaluate, robustness) import from here instead of
duplicating these functions inline.

Public API
----------
log_wandb(wandb_run, data, step=None)
parse_alpha_values(value) -> list[float]
sanitize_stage_name(name) -> str
set_deterministic_run(seed)
start_codecarbon_tracker(enabled, output_dir, project_name, output_file=None)
stop_codecarbon_tracker(tracker, wandb_run, metric_prefix, output_path=None, step=None)
    -> dict  (keys: emissions_kg, Total CO2 (g), Total Energy (kWh), ...)
run_tracked_stage(stage_name, enabled, output_dir, project_name, wandb_run, stage_fn)
    -> (result, cc_metrics: dict | None)
    cc_metrics["emissions_kg"] gives the float used in stage_emissions lists.


Note:
    result, cc = run_tracked_stage(...)
    if cc is not None:
        stage_emissions.append(("name", cc["emissions_kg"]))

    cc = stop_codecarbon_tracker(tracker, wandb_run, "ms", step=N)
    emissions_kg = cc["emissions_kg"] if cc else None
"""

import csv
import logging
import random
import re
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

try:
    import wandb as _wandb
except ImportError:
    _wandb = None

try:
    from codecarbon import EmissionsTracker
except ImportError:
    EmissionsTracker = None


_GPU_POWER_PATTERN = re.compile(r"Total GPU Power\s*:\s*([0-9.]+)\s*W")
_log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# W&B
# ─────────────────────────────────────────────────────────────────────────────

def log_wandb(wandb_run: Any,
              data: dict[str, float],
              step: Optional[int] = None) -> None:
    """Log a dict of metrics to W&B if a run is active."""
    if wandb_run is not None:
        wandb_run.log(data, step=step)


# ─────────────────────────────────────────────────────────────────────────────
# GENERAL UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def parse_alpha_values(value: str) -> list[float]:
    """Parse a comma-separated string of floats into a list.

    Example:
        parse_alpha_values("0.9,0.7,0.5") -> [0.9, 0.7, 0.5]
    """
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def sanitize_stage_name(name: str) -> str:
    """Replace non-alphanumeric chars with underscores for safe file/key names."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "stage"


def set_deterministic_run(seed: int) -> None:
    """Seed all RNGs and enable cuDNN determinism for reproducible runs."""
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
        _log.warning("torch.use_deterministic_algorithms(True) unavailable: %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
# CODECARBON — internal helpers
# ─────────────────────────────────────────────────────────────────────────────

class _CodeCarbonPowerCapture(logging.Handler):
    """Logging handler that scrapes per-measurement GPU power from CodeCarbon logs."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.gpu_powers: list[float] = []

    def emit(self, record: logging.LogRecord) -> None:
        m = _GPU_POWER_PATTERN.search(record.getMessage())
        if m:
            self.gpu_powers.append(float(m.group(1)))


def _read_codecarbon_csv(csv_path: Path) -> dict[str, float]:
    """Parse the last row of a CodeCarbon CSV into a standardised metrics dict."""
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    row = rows[-1]

    def _f(k: str) -> float:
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


# ─────────────────────────────────────────────────────────────────────────────
# CODECARBON — public API
# ─────────────────────────────────────────────────────────────────────────────

def start_codecarbon_tracker(enabled: bool,
                             output_dir: str,
                             project_name: str,
                             output_file: Optional[str] = None) -> Any:
    """Start a CodeCarbon EmissionsTracker.

    Args:
        enabled     : if False (or codecarbon not installed), returns None.
        output_dir  : directory where the CSV is written.
        project_name: label for the tracker run.
        output_file : CSV filename (default: codecarbon auto-names it).

    Returns:
        A running EmissionsTracker, or None when disabled/unavailable.
    """
    if not enabled or EmissionsTracker is None:
        return None

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = dict(
        project_name=project_name,
        output_dir=output_dir,
        save_to_file=True,
        save_to_api=False,
        save_to_logger=False,
    )
    if output_file is not None:
        kwargs["output_file"] = output_file

    tracker = EmissionsTracker(**kwargs)
    tracker.start()
    return tracker


def stop_codecarbon_tracker(tracker: Any,
                            wandb_run: Any,
                            metric_prefix: str,
                            output_path: Optional[Path] = None,
                            step: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Stop a CodeCarbon tracker and return a metrics dict.

    Args:
        tracker      : object returned by start_codecarbon_tracker (may be None).
        wandb_run    : active W&B run, or None.
        metric_prefix: W&B key prefix, e.g. "ms" or "robustness_evaluation".
        output_path  : path to the CodeCarbon CSV for richer metrics (optional).
        step         : W&B step to attach the log to (optional).

    Returns:
        dict with keys: emissions_kg, Total CO2 (g), Total Energy (kWh),
                        GPU Avg Power (W), CPU Avg Power (W), CO2 Rate (g/s),
                        Est. Runtime (min).
        Returns None when tracker is None.
    """
    if tracker is None:
        return None

    emissions_kg: float = tracker.stop()

    # Prefer richer CSV data when available
    metrics: dict[str, Any] = {}
    if output_path is not None:
        metrics = _read_codecarbon_csv(output_path)

    metrics.setdefault("emissions_kg",        emissions_kg)
    metrics.setdefault("Total CO2 (g)",       emissions_kg * 1000.0)
    metrics.setdefault("Total Energy (kWh)",  0.0)
    metrics.setdefault("GPU Avg Power (W)",   0.0)
    metrics.setdefault("CPU Avg Power (W)",   0.0)
    metrics.setdefault("CO2 Rate (g/s)",      0.0)
    metrics.setdefault("Est. Runtime (min)",  0.0)

    print(
        f"[{metric_prefix}] CodeCarbon: "
        f"{emissions_kg:.6f} kg CO2e | "
        f"energy={metrics['Total Energy (kWh)']:.6f} kWh | "
        f"gpu_avg={metrics['GPU Avg Power (W)']:.1f} W | "
        f"cpu_avg={metrics['CPU Avg Power (W)']:.1f} W"
    )

    if wandb_run is not None:
        wandb_run.log(
            {
                f"codecarbon/{metric_prefix}/emissions_kg":      emissions_kg,
                f"codecarbon/{metric_prefix}/total_energy_kwh":  metrics["Total Energy (kWh)"],
                f"codecarbon/{metric_prefix}/total_co2_g":       metrics["Total CO2 (g)"],
                f"codecarbon/{metric_prefix}/gpu_avg_power_w":   metrics["GPU Avg Power (W)"],
                f"codecarbon/{metric_prefix}/cpu_avg_power_w":   metrics["CPU Avg Power (W)"],
                f"codecarbon/{metric_prefix}/co2_rate_g_per_s":  metrics["CO2 Rate (g/s)"],
                f"codecarbon/{metric_prefix}/est_runtime_min":   metrics["Est. Runtime (min)"],
            },
            step=step,
        )
        for k, v in metrics.items():
            wandb_run.summary[
                f"codecarbon/{metric_prefix}/{sanitize_stage_name(k).lower()}"
            ] = float(v) if isinstance(v, (int, float)) else v

    return metrics


def run_tracked_stage(stage_name: str,
                      enabled: bool,
                      output_dir: str,
                      project_name: str,
                      wandb_run: Any,
                      stage_fn: Callable) -> tuple[Any, Optional[dict[str, Any]]]:
    """Run a callable inside a CodeCarbon tracking scope.

    Attaches a log handler to capture per-measurement GPU power so that
    cc_metrics["GPU Max Power (W)"] is populated.

    Args:
        stage_name  : human-readable label used for the CSV filename and W&B prefix.
        enabled     : whether CodeCarbon tracking is active.
        output_dir  : directory for the CodeCarbon CSV output.
        project_name: CodeCarbon project label.
        wandb_run   : active W&B run, or None.
        stage_fn    : zero-argument callable whose return value is forwarded.

    Returns:
        (result, cc_metrics)
            result     — whatever stage_fn() returned.
            cc_metrics — dict from stop_codecarbon_tracker, or None when disabled.
                         Access cc_metrics["emissions_kg"] for the float total.
    """
    output_file = f"{sanitize_stage_name(stage_name)}.csv"
    output_path = Path(output_dir) / output_file

    tracker = start_codecarbon_tracker(
        enabled, output_dir, f"{project_name}-{stage_name}", output_file
    )

    # Attach power-capture handler to the CodeCarbon logger
    power_capture = _CodeCarbonPowerCapture()
    cc_log = logging.getLogger("codecarbon")
    prev_level = cc_log.level
    cc_log.setLevel(logging.INFO)
    cc_log.addHandler(power_capture)

    stage_error: Optional[BaseException] = None
    result: Any = None

    try:
        result = stage_fn()
    except Exception as exc:
        stage_error = exc
    finally:
        cc_log.removeHandler(power_capture)
        cc_log.setLevel(prev_level)
        cc_metrics = stop_codecarbon_tracker(
            tracker, wandb_run, stage_name, output_path
        )

    if stage_error is not None:
        raise stage_error

    if cc_metrics is not None:
        cc_metrics["Stage"] = stage_name
        cc_metrics["GPU Max Power (W)"] = (
            max(power_capture.gpu_powers)
            if power_capture.gpu_powers
            else cc_metrics.get("GPU Avg Power (W)", 0.0)
        )

    return result, cc_metrics
