# Stability-Driven Radiomics

Code for *Stability-Driven Radiomics Predicts Microvascular Invasion in Hepatocellular Carcinoma on Gadoxetic Acid-Enhanced Magnetic Resonance Imaging*.

**Software author** — Huiqin Wu

**Use [version 1.1](https://github.com/HuiqinWu/Stability-Driven-Radiomics/releases/tag/v1.1) for the four-predictor clinical–radiological model described in the manuscript.** The [Zenodo archive](https://doi.org/10.5281/zenodo.25489464) contains the same source code. Version 1.0 omitted nonsmooth tumor margin from this model.

This repository contains Python scripts for image augmentation, volume-of-interest (VOI) perturbation, radiomics feature extraction, feature selection, random forest training and external evaluation. The modeling scripts operate on feature tables. The image processing scripts operate on NIfTI files.

## Choose an analysis

| Analysis | Location |
| --- | --- |
| Gaussian noise and smoothing | `gaussian_noise.py`, `smooth.py` |
| Random affine mask perturbation and overlap measures | `generate_pseudo_mask.py`, `my_utils/` |
| Radiomics feature extraction | `features_extraction.py` |
| Baseline and augmentation models | `MVI_CV/baselines/` |
| Feature stability under VOI perturbation | `MVI_CV/feat_selection_icc/` |
| VOI perturbation combined with augmentation | `MVI_CV/perturbation_aug/` |
| Clinical reference model | `MVI_CV/clinic/` |
| Data loading, selection, tuning and evaluation | `MVI_CV/mvi_cv/` |

## Prepare the inputs

Install the dependencies in a Python environment with `python -m pip install -r requirements.txt`. The list reflects the packages imported by the scripts.

For image processing, set the local image paths, mask names and extraction settings in the scripts. Use a separate output filename for each phase and mask when calling `extract_features`. For example, to extract features from the original arterial-phase masks, run the following from the repository root with your local paths.

```python
from features_extraction import extract_features

extract_features(
    "images/Hunan/", "fill_mask.nii.gz", "A",
    "test.yaml", "features/Hunan/A/fill_mask.csv"
)
```

Create the output directory first. Each case directory should contain the corresponding image (e.g. `A.nii.gz`) and mask. Keep the case directory name consistent with the ID in the clinical table.

For radiomics modeling, supply the following paths relative to `--data-root`. Phase codes are `A` for the arterial phase, `P` for the portal venous phase and `Gd` for the hepatobiliary phase.

| Input | Contents |
| --- | --- |
| `clinic_HN.xlsx` | Development cohort with `patient` and binary `MVI` columns |
| `features/Hunan/<phase>/fill_mask.csv` | Development features, one row per patient |
| `clinic_ZS.xlsx` | External cohort with `patient` and binary `MVI` columns |
| `features/Zhongshan/<phase>/fill_mask.csv` | External features for evaluation |

Use globally unique patient identifiers. Each feature table must have an `ID` column and numeric feature columns. Perturbation and augmentation experiments read additional tables from the development cohort. See `VARIANTS` and `AUG` in [data.py](MVI_CV/mvi_cv/data.py) for filename conventions.

For the clinical–radiological model, place `clinic_HN.xlsx` and `clinic_ZS.xlsx` in `MVI_CV/clinic/`. Both files must include `patient`, `MVI`, `tumor_size`, `s4` (cirrhosis), `differentiation`, and `nonsmooth_margin`. Run `python MVI_CV/clinic/metrics_model.py` from the repository root.

## Run a model

Run these examples from the repository root. Replace `./data` with the directory containing the clinical tables and the `features` folder.

```bash
python MVI_CV/baselines/train_baseline.py --phase A --data-root ./data --output ./runs/baseline
python MVI_CV/feat_selection_icc/metrics_perturbation.py --phase A --method erode --data-root ./data --output ./runs/erosion
```

The first command trains the baseline model using the development cohort. The second trains and evaluates the arterial-phase model with erosion-based stability selection. For other perturbations, use `dilate`, `random` or `all`.

Training uses patient-level stratified five-fold splits. Feature selection and hyperparameter search use development data. In augmentation experiments, each training patient's variants stay within the training split. The metrics scripts evaluate the fitted models on the external cohort. To reuse a training run, pass its `plan.json` to the matching metrics script with `--plan`.

Each run writes fold-specific selections, fitted parameters and performance metrics. Model outputs can contain patient identifiers and labels. Keep patient data and run directories outside the public repository.

## Citation

Wu, Huiqin (2026). *Stability-Driven Radiomics* (version 1.1) [Software]. Zenodo. [10.5281/zenodo.25489464](https://doi.org/10.5281/zenodo.25489464).
