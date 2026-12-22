# Readiness to Train

**Discontinued · 22 December 2026**

This repository preserves the final research code and reported findings. No further experiments or cluster deployments are planned. The results below are historical. The archive checks did not retrain the models.

### Causal Modelling of Player Readiness to Train in Professional Football

A collaboration between **KU Leuven** and **OH Leuven** exploring whether causal machine learning can optimise daily training intensity decisions for professional football players.

[![License](https://img.shields.io/badge/license-proprietary-red.svg)](LICENSE)

---

## The Problem

In professional football, coaching staff make daily decisions about how hard each player should train. These decisions balance competing objectives: train too little and the player arrives at match day underprepared; train too hard and the player arrives fatigued or injured. The optimal training intensity depends on each player's current physiological state, their recent load history, and their position in the match cycle.

This project asks: **can we build a data-driven system that recommends the optimal training intensity for each player, each day, to maximise match-day performance?**

This is fundamentally a **causal** question. Coaches already adjust training based on player state (fresh players get harder sessions), which means naive correlations between training load and performance are confounded by the coach's selection behaviour. Disentangling the true effect of training from the coach's judgment requires causal inference methods.

---

## The Approach

We framed the problem as a **Dynamic Treatment Regime (DTR)** --- a sequential decision-making framework from causal inference where the "treatment" (training intensity) is prescribed daily based on evolving patient/player state. The project proceeded in three stages:

1. **Can we predict match performance?** (Experiment 1) --- First, we tested whether match-day performance is even predictable from training data. If not, it cannot serve as a causal optimisation target.

2. **Can we predict coaching decisions?** (Experiment 2) --- After match performance proved unpredictable, we pivoted: instead of optimising the outcome directly, we modelled the coaching staff's implicit load-assignment policy. If the model accurately predicts what an experienced coach would prescribe, it effectively encodes their expertise as a continuous *Readiness to Train* score.

3. **Can we predict player health transitions?** (Experiment 3) --- As an auxiliary experiment, we investigated whether next-day player status deterioration is predictable from morning state.

---

## Key Results

### Experiment 1: Match Intensity is Not Predictable

The best model (Ridge Regression) achieved R2 = 0.27 on raw match intensity --- but **permutation importance revealed this was entirely driven by Player ID** (some players consistently perform higher than others). A follow-up experiment on *personal deviation* (each player vs. their own baseline) showed **R2 near zero for all models**: no within-player signal exists.

> **Implication:** Match-day performance cannot serve as a causal target. Too many unobserved factors (tactics, opponent, psychology) intervene between training and match output.

### Experiment 2: Coaching Decisions Are Recoverable (R2 = 0.43)

The best model (**TabPFN, lag=3**) explains **43% of the variance** in coaching training intensity decisions (Pearson r = 0.66). The model works consistently: **20 of 22 test-set players** have positive per-player R2.

**Top predictive features:** Days Until Match (periodisation structure), GPS load history (Total Distance %), and heart rate metrics. This confirms that coaching decisions are systematic and driven by observable physiological signals.

> **Implication:** The model serves as a data-driven *Readiness to Train* proxy, encoding the coaching staff's collective expertise into a continuous score.

### Experiment 3: Status Decrease Prediction (AUC = 0.64)

Modest discriminative ability above random, but limited by severe class imbalance (~2% positive rate, only 18 events in test set).

---

## Data

The project uses **daily monitoring data** from OH Leuven covering **28 first-team players** over ~20 months (July 2024 -- February 2026). Four raw datasets are merged into a single analysis-ready file:

| Dataset | Rows | Players | Content |
|---------|------|---------|---------|
| Readiness_Data | 14,359 | 28 | Wellness z-scores, ACWR, GPS benchmarks, medical status |
| Raw_Data | 9,968 | 84 | Detailed GPS, heart rate, session metadata |
| Sessions | 1,206 | --- | Match day flags, session types |
| Games | 403 | 24 | High-intensity distance/efforts per ball-in-play |

**Processed dataset:** `data/processed/RTT.xlsx` (5,235 useful rows, 46 engineered features). Full variable documentation in `data/raw/Raw Data Dictionary.pdf` and `data/processed/RTT Data Dictionary.pdf`.

**Key engineered variables:**
- **Training Intensity** [0, 1): `tanh(harmonic_mean(TD%, HSD%, Dec%, Sprints%) / 100)` --- the coaching staff's daily load prescription
- **Match Intensity**: geometric mean of high-intensity distance and efforts per ball-in-play minute, scaled by playing time
- **Status Decrease**: binary indicator of next-day medical status worsening (~2% prevalence)

---

## Repository Structure

```
Readiness-To-Train/
├── data/                             # Local only, subject to the collaboration agreement
│   ├── raw/                          # Original xlsx + Raw Data Dictionary.pdf
│   └── processed/                    # RTT.xlsx + RTT Data Dictionary.pdf
│
├── notebooks/
│   ├── 0. Processed_Data_Quality     # Data quality checks
│   ├── 0. TI_Missingness_Analysis    # Training Intensity NaN analysis
│   ├── 1.1. Match Analysis           # Match-level EDA
│   ├── 1.2. Raw Data Visualisation   # EDA across all 4 raw datasets
│   ├── 1.3. Processed Data Visualisation  # EDA of processed RTT.xlsx
│   ├── 2.1. Experiment1              # Match Intensity prediction
│   ├── 2.2. Experiment2              # Training Intensity prediction
│   └── 2.3. Experiment3              # Status Decrease prediction
│
├── scripts/                          # Experiment runner scripts
│   ├── Experiment1.py
│   ├── Experiment2.py
│   └── Experiment3.py
│
├── src/
│   ├── data/                             # Local only, subject to the collaboration agreement
│   │   ├── data_preprocessing.py     # Multi-dataset merge & feature engineering
│   │   └── data_loader.py            # ML-ready dataset creation (lags, splits)
│   ├── methods/
│   │   └── DAG_Creator.py            # Causal DAG builder (player-specific)
│   ├── models/
│   │   ├── lin_reg.py                # Ridge Regression (Optuna HPO)
│   │   ├── log_reg.py                # Logistic Regression (Optuna HPO)
│   │   ├── xgboost.py                # XGBoost (GPU, early stopping)
│   │   ├── catboost.py               # CatBoost (GPU, native categoricals)
│   │   └── tabpfn.py                 # TabPFN v2 (in-context learning, GPU)
│   └── utils/
│       ├── generate_project_overview.py
│       ├── generate_project_results.py
│       ├── generate_visualizations.py
│       └── generate_raw_data_dict.py
│
├── images/DAGs/                      # 499 causal DAG visualizations (all players, all cycles)
├── Project Overview.pdf              # Problem statement & research design
├── Project Results.pdf               # Experimental findings & conclusions
├── requirements.txt                  # Original dependency ranges
└── requirements-windows.txt          # Versions present at closeout
```

---

## Models

| Model | Type | GPU | Strengths |
|-------|------|-----|-----------|
| **Ridge Regression** | Linear | No | Interpretable coefficients, fast, SHAP-compatible |
| **Logistic Regression** | Linear | No | Log-odds interpretation, balanced class weights |
| **XGBoost** | Tree ensemble | `device='cuda'` | High performance, SHAP TreeExplainer |
| **CatBoost** | Tree ensemble | `task_type='GPU'` | Native categorical handling, robust HPO |
| **TabPFN v2** | Transformer | `device='cuda'` | In-context learning, no iterative training, excels on small datasets |

---

## Inspecting the archive

Read [Project Overview](<Project Overview.pdf>) and [Project Results](<Project Results.pdf>) for the study design and reported findings. The eight notebooks retain their analysis cells in the original order. Executed copies, player-level distributions, input workbooks, dictionaries and operational notes are kept outside the published files. Do not publish notebook outputs or local data. Earlier revisions can contain generated content.

### Recorded environment

The Windows environment at closeout used 64-bit CPython 3.14.0 and PyTorch 2.11.0 with the CUDA 12.8 build. The pinned package list records the environment found at closeout. It does not establish which exact versions were used in every historical run. The original requirements file is retained for context.

For authorized offline inspection after dependency installation, use a dedicated environment outside the checkout. The following PowerShell commands assume uv and the recorded Python interpreter are installed. Start at the repository root with an unused environment path.

~~~powershell
$envDir = Join-Path $HOME 'Project Work\Readiness-To-Train\.venv'
$python = Join-Path $envDir 'Scripts\python.exe'
if (Test-Path -LiteralPath $envDir) { throw 'Existing environment. Verify its owner before use.' }
uv venv --python 3.14.0 --no-python-downloads $envDir
if ($LASTEXITCODE) { throw 'Environment creation failed' }
uv pip sync --python $python --link-mode copy --strict requirements-windows.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
uv pip check --python $python
if ($LASTEXITCODE) { throw 'Dependency validation failed' }
& $python -B -m unittest discover -s tests
~~~

### Historical workflow

The preprocessing and experiment scripts require authorized inputs and may overwrite local artifacts. A fresh clone lacks those inputs. Any future reproduction needs permission to use the data and any external model weights. Work on an isolated copy and keep the original reports intact.

1. Prepare the private workbooks following the layout above. The original preprocessing entry point is `src/data/data_preprocessing.py`.
2. The three historical entry points are `scripts/Experiment1.py`, `scripts/Experiment2.py` and `scripts/Experiment3.py`.
3. Inspect the notebooks in numerical order. Report and DAG generation utilities live in `src/utils/`. The pinned [VSC Library](vsc-library/README.md) provides reference material only. No cluster deployment was verified for this study.

---

## References

- Chakraborty & Moodie (2013). *Statistical Methods for Dynamic Treatment Regimes*. Springer.
- Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
- Gabbett (2016). The training-injury prevention paradox. *BJSM, 50*(5), 273-280.
- Hernan & Robins (2020). *Causal Inference: What If*. Chapman & Hall/CRC.
- Murphy (2003). Optimal dynamic treatment regimes. *JRSS-B, 65*(2), 331-355.
- Robins (1986). A new approach to causal inference in mortality studies. *Mathematical Modelling, 7*, 1393-1512.
- Wallace & Moodie (2015). Doubly-robust DTR estimation via weighted least squares. *Biometrics, 71*(3), 636-644.

---

*KU Leuven & OH Leuven*
