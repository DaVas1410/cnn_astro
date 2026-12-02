# Notebook Index

Only the four active `turbulens`-era notebooks live here now. Everything earlier (data-generation
notebooks, the per-target k_min/k_max/sigma experiment tracks, and the full model-comparison
history) has moved to `archive/`, grouped by project stage — see `archive/README.md`.

| Notebook | Parameter(s) | Approach | Status | Key Result |
|----------|-------------|----------|--------|------------|
| [turbulens_user_walkthrough.ipynb](turbulens_user_walkthrough.ipynb) | k_min, k_max, sigma, beta | User tutorial of the turbulens package: load/inspect a FITS cube, classical estimators, pretrained multitask and single-target CNN ensembles, performance on held-out synthetic data, characteristics on real data (spread, range limits, --real-data), method comparison on the four GASS fields, saving results | `active` | Runs in about 1 min on CPU; on GASS the CNN gives sigma 0.22-0.73, k_max at the resolution limit, beta near the -3 range edge |
| [thesis_training_results.ipynb](thesis_training_results.ipynb) | k_min, k_max, sigma, beta | Thesis results I, training: data splits, 108-run grid search and hyperparameter importance, grid vs candidate retraining, member learning curves, members vs ensemble, multitask vs single-target. Figures -> `../cnn-turbulence-thesis/figures/thesis/results/training/` | `active` | Learning rate dominates the grid; ensembling lowers MAE 6-24%; single-target nets 17-44% lower MAE on k_min/k_max/sigma at ~5x cost, multitask better on beta |
| [thesis_synthetic_results.ipynb](thesis_synthetic_results.ipynb) | k_min, k_max, sigma, beta | Thesis results II, synthetic test images: performance, error degeneracies, classical FFT baseline, uncertainty calibration, PCA/CCA/UMAP representation, Grad-CAM, Fourier gradient x input attribution, first-layer kernels vs a physics filter bank. Figures -> `.../results/synthetic/`; gradient results cached in `outputs/thesis_results_cache/` | `active` | Test R2 0.9997/0.9795/0.9990/0.9203; CNN beats classical FFT on k_min/k_max; heads read the spectral band edges; conv1 kernels Gabor/Gaussian-derivative, retuned from ImageNet, never isotropic Delta-variance; intervals need 1.2-3.1x inflation |
| [thesis_real_results.ipynb](thesis_real_results.ipynb) | k_min, k_max, sigma, beta | Thesis results III, GASS HI: fields and line profiles, distance from the training data (spectra, pixel statistics, feature-space Mahalanobis), multitask / single-target / classical predictions, member spread, velocity-window scan, Grad-CAM and Fourier attribution on real maps. Figures -> `.../results/real/` | `active` | GASS spectra have no band edges (out of distribution) yet sit at the edge of the feature-space cloud (top 2-8%); k_max and beta pinned at range edges (bounds); sigma 0.2-0.7 consistent with each field's contrast and stable vs velocity window |

## Running the notebooks

The notebooks run on the project's uv environment:

```bash
uv sync --extra test --extra training --extra image --extra notebooks
uv run python -m ipykernel install --user --name turbulens --display-name "turbulens (uv)"   # once
uv run jupyter lab            # then pick the "turbulens (uv)" kernel
# headless: uv run jupyter nbconvert --to notebook --execute --inplace notebooks/thesis_training_results.ipynb
```

The three `thesis_*_results.ipynb` notebooks share paths, plot style and model/gradient helpers through `notebooks/thesis_common.py` (`from thesis_common import *`).
