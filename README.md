# Robustness Model Cascade

Accuracy and robustness of model cascades under data perturbations (CIFAR-10 and CIFAR-100).

This project examines the small to large model cascade behaviour on clean data and under ditribution shift.
In this repo we have two-model cascade: a small CNN (MS) acts as a fast first-pass classifier and defers uncertain predictions to a large ResNet-18 (ML). The small model is fine-tuned with a **Gatekeeper Loss** to become more confident when correct and less confident (deferral-friendly) when wrong.

---

## Project Structure

```
Robustness_Model_Cascade/
├── src/
│   ├── models.py              # SmallCNN + ResNet-18 for CIFAR-10
│   ├── models_cifar100.py      # SmallCNN + ResNet-18 for CIFAR-100
│   ├── gatekeeper_loss.py     # Gatekeeper loss (alpha trade-off)
│   ├── evaluate_cifar10.py    # Clean-set evaluation for CIFAR-10
│   └── evaluate_cifar100.py   # Clean-set evaluation for CIFAR-100
├── train_cifar10_wandb_cc.py  # Train MS + ML + Gatekeeper on CIFAR-10
├── train_cifar100_wandb_cc.py # Train MS + ML + Gatekeeper on CIFAR-100
├── robustness_cifar10c_wandb_cc.py   # Robustness eval on CIFAR-10-C (corruptions)
├── robustness_cifar10p_wandb_cc.py   # Robustness eval on CIFAR-10-P (perturbations)
├── robustness_cifar100c_wandb_cc.py  # Robustness eval on CIFAR-100-C (corruptions)
└── robustness_cifar100p_wandb_cc.py  # Robustness eval on CIFAR-100-P (perturbation)
```

## Data
Clean Data can be downloaded from 
- CIFAR- 10 and CIFAR-100 https://zenodo.org/records/10089977
---

<!-- ## Setup

```bash
uv venv          # create virtual env
uv pip install -r requirements.txt
``` -->

---

## Step 1 — Train the Cascade

### CIFAR-10

```bash
python train_cifar10_wandb_cc.py
```

### CIFAR-100

```bash
python train_cifar100_wandb_cc.py
```

**What this does:**
- Trains models on clean data i.e. without corruption. And saves the metric result.

**Checkpoints saved:**
```
model_s_pretrained.pth
model_l_pretrained.pth
model_s_gk_alpha0.1.pth
model_s_gk_alpha0.3.pth
...
```

---

## Step 2 — Evaluate on Clean Data

Move trained checkpoints into `models/`:
```
models/model_s_pretrained.pth
models/model_l_pretrained.pth
models/model_s_gk_alpha0.1.pth
...
```

### CIFAR-10

```bash
python src/evaluate_cifar10.py
```

### CIFAR-100

```bash
python src/evaluate_cifar100.py
```

Outputs a table with: `s_o`, `s_d`, `acc_s`, `casc_acc`, `gain_%`, `defer%`, `mFP-MS`, `mFP-Casc`.

---

## Step 3 — Evaluate on Corrupted Data

Download the corruption benchmarks first:

- **CIFAR-10-C**: https://zenodo.org/record/2535967 → extract to `./data/CIFAR-10-C/`
- **CIFAR-100-C**: https://zenodo.org/record/3555552 → extract to `./data/CIFAR-100-C/`
- **CIFAR-10-P / CIFAR-100-P**: same Zenodo pages

### CIFAR-10-C (19 corruptions × 5 severities)

```bash
python robustness_cifar10c_wandb_cc.py --data-dir ./data/CIFAR-10-C
```

### CIFAR-100-C

```bash
python robustness_cifar100c_wandb_cc.py --data-dir ./data/CIFAR-100-C
```

### CIFAR-10-P / CIFAR-100-P (perturbation sequences)

```bash
python robustness_cifar10p_wandb_cc.py
python robustness_cifar100p_wandb_cc.py
```

**Key options (robustness scripts):**

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | `./data/CIFAR-10-C` | Path to corruption dataset |
| `--alphas` | `0.9,0.7,0.5,0.3,0.1` | Alpha values to evaluate |
| `--tau-values` | `0.0,...,1.0` (11 pts) | Deferral threshold sweep |
| `--no-wandb` | off | Disable W&B logging |

**Outputs:** `rob_results.pkl` + plots:
- `plot_robustness_severity.png` — s_o, s_d, acc_s vs corruption severity
- `plot_heatmap_baseline.png` — accuracy heatmap (all corruptions × severities)
- `plot_cascade_accuracy_gain.png` — cascade accuracy and gain vs severity
- `plot_tau_accuracy_tradeoff.png` — tau sweep vs cascade accuracy
- `plot_

---

## Alpha Parameter

`alpha` controls the Gatekeeper trade-off:

| alpha | Behaviour |
|-------|-----------|
| `0.9` | High accuracy, weak deferral signal |
| `0.1` | Aggressive deferral, lower standalone accuracy |

---

```

## What Can Be Improved

1. **Missing `requirements.txt`** — no pinned dependencies; different torch versions may behave differently. Corrected
2. **Checkpoint path inconsistency** — training scripts save `.pth` files to the project root, but `evaluate_cifar10.py` loads them from `models/`. Moving checkpoints manually is error-prone; the train scripts should save directly to `models/`. Corrected
3. **Duplicate helper functions** — `_start_codecarbon_tracker`, `_stop_codecarbon_tracker`, and `_log_wandb` are copy-pasted across all four scripts. These belong in a shared `src/utils.py`.
4. **`models/__init__.py` is empty** — the `models/` directory is used only for checkpoint storage, but the package import `from models import SmallCNN` in `robustness_cifar10c_wandb_cc.py` will fail because `models/__init__.py` does not export anything and `SmallCNN` lives in `src/models.py`. The import at the top of that file needs to be `from src.models import SmallCNN, get_resnet18`.
5. **No `requirements.txt` or `setup.py`** — reproducing the environment requires manually reading the imports.
6. **Hardcoded alpha list in evaluate scripts** — `alphas = [0.9, 0.7, 0.5, 0.3, 0.1]` is hardcoded in `evaluate_cifar10.py`; it should be an `--alpha-values` CLI flag like the other scripts.
7. **No end-to-end runner script** — a single `run_all.sh` or `Makefile` would let a new user reproduce the full pipeline in one command.
