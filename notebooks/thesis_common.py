"""Shared setup for the three thesis-results notebooks.

`thesis_training_results.ipynb`, `thesis_synthetic_results.ipynb` and `thesis_real_results.ipynb`
all start with ``from thesis_common import *``. This module holds the paths, plot style,
figure saving, result caching, the test-set loader and the model / gradient helpers they share,
so each notebook only contains its own analyses.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError("project root not found")


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(PROJECT_ROOT))
from turbulens.models.checkpoint import load_member, preprocess_image, real_observation_normalization  # noqa: E402

# ----------------------------------------------------------------------------- paths
OUT = PROJECT_ROOT / "outputs"
RUN = OUT / "multitask" / "local_v2"
ENSEMBLE_ROOT = RUN / "ensemble"
HPA = RUN / "hyperparameter_analysis"
COMPARISON_ROOT = OUT / "comparison" / "local_v2"
INTERP_DIR = ENSEMBLE_ROOT / "interpretability" / "shared"
DATA = PROJECT_ROOT / "data" / "raw"
SPLITS = {"train": DATA / "flat_4param_128x128_100000_disjoint_train.h5",
          "validation": DATA / "flat_4param_128x128_20000_disjoint_val.h5",
          "test": DATA / "flat_4param_128x128_50000_disjoint_test.h5"}
FIG_ROOT = PROJECT_ROOT.parent / "cnn-turbulence-thesis" / "figures" / "thesis" / "results"
CACHE_DIR = OUT / "thesis_results_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MEMBER_DIRS = sorted(p for p in (ENSEMBLE_ROOT / "members").iterdir() if p.is_dir())
MEMBER_NAMES = [p.name for p in MEMBER_DIRS]

# ----------------------------------------------------------------------------- style
TARGETS = ["k_min", "k_max", "sigma", "beta"]
LABEL = {"k_min": r"$k_{\min}$", "k_max": r"$k_{\max}$", "sigma": r"$\sigma$", "beta": r"$\beta$"}
COLOR = {"k_min": "#4C72B0", "k_max": "#C44E52", "sigma": "#55A868", "beta": "#8172B2"}
RANGES = {"k_min": (1, 32), "k_max": (34, 64), "sigma": (0.01, 5), "beta": (-3, -1)}
MT_C, ST_C = "#4C72B0", "#DD8452"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K_SHELLS = np.arange(1, 64)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10, "savefig.bbox": "tight"})
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="IProgress not found")

FIG_DIR = FIG_ROOT  # set per notebook with use_figure_dir()


def use_figure_dir(name: str) -> Path:
    """Send this notebook's figures to FIG_ROOT/<name>/."""
    global FIG_DIR
    FIG_DIR = FIG_ROOT / name
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200)


def cached(name, fn):
    """Compute once, then load from CACHE_DIR/<name>.npz (delete the file to recompute)."""
    path = CACHE_DIR / f"{name}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    out = fn()
    np.savez_compressed(path, **out)
    return out


# ----------------------------------------------------------------------------- numerics
def r2(t, p):
    return 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)


def radial_profile(power):
    """Summed power per integer wavenumber shell k=1..N/2-1, for (..., N, N) arrays."""
    n = power.shape[-1]
    f = np.fft.fftfreq(n) * n
    kr = np.rint(np.hypot(*np.meshgrid(f, f, indexing="ij"))).astype(int)
    return np.stack([power[..., kr == k].sum(-1) for k in range(1, n // 2)], -1)


# ----------------------------------------------------------------------------- data
def load_predictions():
    """Multitask test/validation per-image predictions and the single-target test predictions."""
    pred = {s: pd.read_csv(ENSEMBLE_ROOT / "evaluation" / "predictions" / f"{s}_per_image_predictions.csv")
            for s in ("test", "validation")}
    st_pred = {t: pd.read_csv(OUT / f"single_{t}" / "local_v2" / "ensemble" / "evaluation" / "predictions"
                              / "test_per_image_predictions.csv") for t in TARGETS}
    return pred, st_pred


def load_params():
    """True parameters of every split."""
    out = {}
    for s, path in SPLITS.items():
        with h5py.File(path) as h5:
            out[s] = pd.DataFrame({t: h5["parameters"][t][:] for t in TARGETS})
    return out


def load_test_images(n=512, pool=4000):
    """First `n` test images (gradient analyses) and a `pool` of test images (galleries), with parameters."""
    with h5py.File(SPLITS["test"]) as h5:
        imgs = h5["images"][:pool]
        par = pd.DataFrame({t: h5["parameters"][t][:pool] for t in TARGETS})
    return imgs[:n], par.iloc[:n].reset_index(drop=True), imgs, par


# ----------------------------------------------------------------------------- models
def st_dirs(t):
    """Member directories of the single-target ensemble for target `t`."""
    return sorted(p for p in (OUT / f"single_{t}" / "local_v2" / "ensemble" / "members").iterdir() if p.is_dir())


def load_models(dirs):
    ms = [load_member(p) for p in dirs]
    for m in ms:
        m.model.to(DEVICE).eval()
    return ms


def to_device(models, device):
    for m in models:
        m.model.to(device)
    torch.cuda.empty_cache()


def prep(models, imgs):
    """Model inputs exactly as each ensemble was trained (channels / standardization differ per ensemble)."""
    m0 = models[0]
    return torch.tensor(np.stack([preprocess_image(im, m0.normalization, m0.model.in_channels, m0.input_standardization)[0]
                                  for im in imgs]))


def gradcam(model, x, head, layer):
    store = {}
    hook = layer.register_forward_hook(lambda mod, inp, out: store.__setitem__("a", out))
    out = model(x)[:, head]
    hook.remove()
    g, = torch.autograd.grad(out.sum(), store["a"])
    return F.relu((g.mean((2, 3), keepdim=True) * store["a"]).sum(1)).detach()


def ensemble_cam(models, x, head, layer_name="layer3", batch=32):
    """Grad-CAM of one head, averaged over ensemble members; native feature-map resolution."""
    cams = []
    for b in range(0, len(x), batch):
        xb = x[b:b + batch].to(DEVICE)
        cams.append((sum(gradcam(m.model, xb, head, getattr(m.model.backbone, layer_name)) for m in models) / len(models)).cpu())
    return torch.cat(cams).numpy()


def input_gradients(models, x, head, batch=16):
    """d(head output)/d(input), averaged over members, summed over the identical input channels."""
    out = []
    for b in range(0, len(x), batch):
        g = 0
        for m in models:
            xb = x[b:b + batch].to(DEVICE).requires_grad_(True)
            gb, = torch.autograd.grad(m.model(xb)[:, head].sum(), xb)
            g = g + gb.sum(1).cpu().numpy() / len(models)
        out.append(g)
    return np.concatenate(out)


__all__ = [n for n in dir() if not n.startswith("_")]
