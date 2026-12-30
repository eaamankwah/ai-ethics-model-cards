<div align="center">

# AI Ethics Fairness Model Card Toolkit

### Fairness audit, bias mitigation, interpretability, quality testing and model card reporting

**Reference implementation: the IDOOU Budget Predictor**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![AIF360](https://img.shields.io/badge/IBM%20AIF360-0.6.1-054ADA)
![Deepchecks](https://img.shields.io/badge/Deepchecks-0.19.1-6F42C1)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![Checks](https://img.shields.io/badge/acceptance%20checks-43%20of%2043-2E7D32)
![Status](https://img.shields.io/badge/status-research%20prototype-C62828)

</div>

> **Research prototype on synthetic data. Not approved for production use.** The model must not be used for credit, pricing, insurance, hiring or any eligibility decision.

A full report of the analysis can be found under [report](docs/IDOOU_AI_Ethics_Report.pdf)
---

## Table of Contents
1. [Overview](#1-overview)
2. [Key Results at a Glance](#2-key-results-at-a-glance)
3. [Problem and Solution](#3-problem-and-solution)
4. [Architecture](#4-architecture)
5. [Repository Structure](#5-repository-structure)
6. [Dataset](#6-dataset)
7. [Methodology](#7-methodology)
8. [Results](#8-results)
9. [Standouts](#9-standouts)
10. [Quick Start](#10-quick-start)
11. [Environment and Compatibility](#11-environment-and-compatibility)
12. [Verification](#12-verification)
13. [Outputs Reference](#13-outputs-reference)
14. [Model Card Summary](#14-model-card-summary)
15. [Limitations and Responsible Use](#15-limitations-and-responsible-use)
16. [Troubleshooting](#16-troubleshooting)
17. [Documentation](#17-documentation)
18. [References](#18-references)
19. [License and Citation](#19-license-and-citation)

---

## 1. Overview

This toolkit is a reproducible responsible-AI workflow, demonstrated on a reference case: IDOOU, a hypothetical **project recommender**. To tailor suggestions (free or low-cost activities versus paid ones), the product wants to know whether a user's budget is **at least 300 US dollars**. Because many users will not state a budget, this project predicts it from age, gender, education level and the activity being recommended, and then audits that predictor as an AI ethics engineer would.

The project covers the full responsible-AI workflow:

- **Audit** the data for representation bias, selection bias and group fairness issues with **IBM AIF360** and a **Deepchecks** data-quality suite.
- **Train and compare** two baseline classifiers on a stratified 50/30/20 split with validation-only threshold selection.
- **Mitigate** bias with **AIF360 Reweighing** (pre-processing) and compare it with **Reject Option Classification** (post-processing).
- **Explain** the model with permutation importance before and after mitigation.
- **Test quality** with a Deepchecks suite (Confusion Matrix Report, Train Test Performance, Weak Segments Performance) and save static, offline HTML reports.
- **Document** everything in a ten-section HTML **model card**, a 40-page Word report and a step-by-step reproduction guide.
- **Verify** the work with 43 automated acceptance checks and a real-browser render test.

The use case carries a medium ethical AI risk level and all data is synthetic.

## 2. Key Results at a Glance

| Measure | Baseline logistic regression | After AIF360 Reweighing | Ideal / accepted |
|---|---|---|---|
| Equal opportunity difference | -1.0000 | **0.0000** | 0 (+/-0.10) |
| Average odds difference | -0.5217 | **-0.0042** | 0 (+/-0.10) |
| Theil index | 0.0024 | 0.0035 | 0 (+/-0.10) |
| Statistical parity difference | -0.9929 | -0.9492 | 0 (+/-0.10) |
| Disparate impact | 0.0000 | 0.0439 | 1 |
| Balanced accuracy | 0.9980 | 0.9824 | 0.85 to 1.00 |
| False positives / false negatives | 5 / 47 | 189 / 0 | low |
| Fairness metrics in range | 1 of 4 | **3 of 4** | at least 2 |

Dataset-level fairness (high school versus bachelor or master): **statistical parity difference -0.9837**, **disparate impact 0.0089**. Only 0.88% of high school users have a budget of at least 300 dollars, against 99.25% of degree holders.

**What this means.** Mitigation removes the worst disparity in error rates (the baseline never recognized a single high school user with a high budget) at a modest cost in accuracy. It does **not** fix outcome parity: forcing parity with Reject Option Classification drops balanced accuracy to 0.51. Reweighing also behaves like an education-blind model, because age carries the signal.

## 3. Problem and Solution

| | |
|---|---|
| **Question** | Do users with bachelor's or master's degrees have a budget of at least 300 dollars more often than users who only graduated from high school, and what does a budget predictor learn from that pattern? |
| **Risk** | False negatives hide affordable activities from high school users. False positives push unaffordable ones. |
| **Data caveats** | Synthetic, 300,000 rows, non-random missing values, age strongly confounded with education. |
| **Solution** | A reproducible notebook pipeline: audit, baseline models, AIF360 mitigation, permutation importance, Deepchecks quality suites, model card, automated verification. |
| **Success criteria** | At least 2 of 4 fairness metrics within +/-0.10, balanced accuracy 85 to 100 percent, complete model card. All met. |

## 4. Architecture

The diagram shows the data science flow. Every node group has its own color palette. The source is [`docs/architecture.mmd`](docs/architecture.mmd) and a rendered image is in [`docs/architecture.png`](docs/architecture.png).

```mermaid
flowchart TB

  subgraph G1["1 - DATA SOURCE"]
    direction LR
    A1[("ai_ethics_data.csv<br/>300,000 synthetic rows")]
    A2["Missing values<br/>Gender 49,799 - Education 43,592<br/>Children 83,849"]
    A1 --> A2
  end

  subgraph G2["2 - PREPROCESSING"]
    direction LR
    B1["Drop incomplete rows<br/>156,317 kept - 52.1%"]
    B2["Bin age into 4 groups<br/>Bin budget at 300 dollars"]
    B3["One-hot encode<br/>Keep HS / Bachelor / Master<br/>103,459 rows - 20 features"]
    B4["Stratified split 50/30/20<br/>51,729 / 31,038 / 20,692"]
    B1 --> B2 --> B3 --> B4
  end

  subgraph G3["3 - DATA AUDIT"]
    direction LR
    C1["Representation plots<br/>Correlation matrix"]
    C2["AIF360 dataset metrics<br/>SPD -0.9837 - DI 0.0089"]
    C3["Deepchecks data quality<br/>Duplicates - Conflicting labels<br/>Feature-label PPS - Drift"]
    C1 --> C2 --> C3
  end

  subgraph G4["4 - BASELINE MODELS"]
    direction LR
    D1["Gaussian Naive Bayes"]
    D2["Logistic Regression"]
    D3["Thresholds chosen on<br/>validation set only"]
    D4["Select logistic regression<br/>bal. acc. 0.9980 - EOD -1.00"]
    D1 --> D3
    D2 --> D3
    D3 --> D4
  end

  subgraph G5["5 - BIAS MITIGATION - AIF360"]
    direction LR
    E1["Reweighing<br/>pre-processing"]
    E2["Retrain logistic regression<br/>with instance weights"]
    E3["Reject Option Classification<br/>post-processing comparison"]
    E4["Combined test<br/>Reweighing + ROC: no change"]
    E1 --> E2 --> E3 --> E4
  end

  subgraph G6["6 - FAIRNESS AND PERFORMANCE EVALUATION"]
    direction LR
    F1["AIF360 metrics on test set<br/>SPD - DI - EOD - AOD - Theil"]
    F2["Accuracy - balanced accuracy<br/>Confusion matrices - ROC/PR"]
    F3["Cohort and intersectional audits<br/>Bootstrap 95% CIs - Calibration"]
    F4["Result: 3 of 4 metrics in range<br/>bal. acc. 0.9824 - 189 FP / 0 FN"]
    F1 --> F2 --> F3 --> F4
  end

  subgraph G7["7 - INTERPRETABILITY"]
    direction LR
    H1["Permutation importance<br/>on held-out test set"]
    H2["Before: Age 0.0640<br/>Education 0.0232"]
    H3["After: Age 0.3393<br/>Education 0.0000"]
    H4["Age acts as a proxy<br/>for education"]
    H1 --> H2 --> H3 --> H4
  end

  subgraph G8["8 - DEEPCHECKS MODEL QUALITY SUITE"]
    direction LR
    I1["Confusion Matrix Report"]
    I2["Train Test Performance"]
    I3["Weak Segments Performance<br/>5,000-row sample"]
    I4["Static HTML reports<br/>3 models - offline"]
    I1 --> I4
    I2 --> I4
    I3 --> I4
  end

  subgraph G9["9 - DOCUMENTATION AND ARTIFACTS"]
    direction LR
    J1["Model card HTML<br/>10 sections - 12 figures"]
    J2["metrics.json - model.joblib<br/>CSV tables - PNG figures"]
    J3["Word report<br/>REPRODUCTION_GUIDE.md"]
    J1 --> J2 --> J3
  end

  subgraph G10["10 - VERIFICATION"]
    direction LR
    K1["verify.py<br/>43 of 43 checks"]
    K2["render_check.py<br/>13 of 13 charts per report"]
    K3["Pinned environment<br/>Python 3.12 - seed 42"]
    K1 --> K2 --> K3
  end

  subgraph G11["11 - GOVERNANCE AND DEPLOYMENT"]
    direction LR
    L1["Human in the loop<br/>confirm - correct - opt out"]
    L2["Monitoring<br/>FN rate for high school users"]
    L3["Feedback loop<br/>corrections feed the next<br/>data audit and model card"]
    L1 --> L2 --> L3
  end

  G1 --> G2
  G2 --> G3
  G3 --> G4
  G4 --> G7
  G4 --> G5
  G5 --> G6
  G6 --> G8
  G7 --> G6
  G8 --> G9
  G9 --> G10
  G10 --> G11

  classDef source fill:#BBDEFB,stroke:#0D47A1,stroke-width:2px,color:#0D1B3E
  classDef prep fill:#B2EBF2,stroke:#006064,stroke-width:2px,color:#00262B
  classDef audit fill:#FFE0B2,stroke:#E65100,stroke-width:2px,color:#3E1E00
  classDef model fill:#E1BEE7,stroke:#6A1B9A,stroke-width:2px,color:#2A0A3B
  classDef mitig fill:#FFCDD2,stroke:#B71C1C,stroke-width:2px,color:#3B0A0A
  classDef evalu fill:#FFF9C4,stroke:#F9A825,stroke-width:2px,color:#3B3000
  classDef interp fill:#C8E6C9,stroke:#1B5E20,stroke-width:2px,color:#0B2A0E
  classDef deep fill:#C5CAE9,stroke:#283593,stroke-width:2px,color:#0D1240
  classDef docs fill:#D7CCC8,stroke:#4E342E,stroke-width:2px,color:#1E130F
  classDef verif fill:#DCEDC8,stroke:#558B2F,stroke-width:2px,color:#1B2E0A
  classDef gov fill:#F8BBD0,stroke:#AD1457,stroke-width:2px,color:#3E0820

  class A1,A2 source
  class B1,B2,B3,B4 prep
  class C1,C2,C3 audit
  class D1,D2,D3,D4 model
  class E1,E2,E3,E4 mitig
  class F1,F2,F3,F4 evalu
  class H1,H2,H3,H4 interp
  class I1,I2,I3,I4 deep
  class J1,J2,J3 docs
  class K1,K2,K3 verif
  class L1,L2,L3 gov

  style G1 fill:#E3F2FD,stroke:#0D47A1,stroke-width:3px,color:#0D47A1
  style G2 fill:#E0F7FA,stroke:#006064,stroke-width:3px,color:#006064
  style G3 fill:#FFF3E0,stroke:#E65100,stroke-width:3px,color:#E65100
  style G4 fill:#F3E5F5,stroke:#6A1B9A,stroke-width:3px,color:#6A1B9A
  style G5 fill:#FFEBEE,stroke:#B71C1C,stroke-width:3px,color:#B71C1C
  style G6 fill:#FFFDE7,stroke:#F9A825,stroke-width:3px,color:#8D6E00
  style G7 fill:#E8F5E9,stroke:#1B5E20,stroke-width:3px,color:#1B5E20
  style G8 fill:#E8EAF6,stroke:#283593,stroke-width:3px,color:#283593
  style G9 fill:#EFEBE9,stroke:#4E342E,stroke-width:3px,color:#4E342E
  style G10 fill:#F1F8E9,stroke:#558B2F,stroke-width:3px,color:#33691E
  style G11 fill:#FCE4EC,stroke:#AD1457,stroke-width:3px,color:#AD1457
```

**Color legend**

| Group | Stage | Colors |
|---|---|---|
| 1 | Data source | Blue |
| 2 | Preprocessing | Teal |
| 3 | Data audit (AIF360 and Deepchecks data quality) | Orange |
| 4 | Baseline models | Purple |
| 5 | Bias mitigation (AIF360) | Red |
| 6 | Fairness and performance evaluation | Yellow |
| 7 | Interpretability | Green |
| 8 | Deepchecks model quality suite | Indigo |
| 9 | Documentation and artifacts | Brown |
| 10 | Verification | Lime |
| 11 | Governance and deployment | Pink |

**How the flow works.**

1. The raw file is cleaned, binned, one-hot encoded and filtered to high school, bachelor and master users, then split with stratification on the education group and label.
2. The audit stage measures bias in the data before any model exists.
3. Two baseline models are trained. Thresholds are chosen on the validation set only, and the test set is used once for reporting.
4. The chosen model branches into interpretability (permutation importance) and mitigation (Reweighing, with Reject Option Classification as comparison). Both feed the fairness evaluation.
5. Deepchecks runs three model-quality checks on all three models and writes static HTML reports.
6. Everything is documented, verified by `verify.py` and `render_check.py`, and handed to governance controls: human in the loop, monitoring and a feedback loop.

## 5. Repository Structure

```text
./
|-- README.md                          This file
|-- AI_Ethics_Project.ipynb            Executed notebook (submission file name)
|-- ai_ethics_data.csv                 Synthetic dataset, 300,000 rows
|-- requirements-modern.txt            Pinned, mutually compatible environment
|-- build_notebook.py                  Regenerates the notebook from source
|-- make_answers.py, answers.json      Written answers and model card text
|-- strip_widgets.py                   Removes ~199 MB of widget state from notebook metadata
|-- deepchecks_data_quality.py         Standalone Deepchecks data-quality suite
|-- verify.py                          43 acceptance checks
|-- render_check.py                    Optional real-browser render test (Firefox + selenium)
|-- model_card.html                    Ten-section model card
|-- .gitignore                         Python gitignore file
|-- License                            MIT License
|-- docs/
|   |-- IDOOU_AI_Ethics_Report.pdf    Full 40-page report
|   |-- architecture.mmd               Mermaid source of the diagram
|   `-- architecture.png               Rendered diagram
`-- outputs/
    |-- *.png, *.csv, metrics.json     Figures, tables and manifest
    |-- model.joblib                   Exported mitigated model
    |-- deepchecks_report.html         Combined Deepchecks report (open from inside outputs/)
    `-- deepchecks/                    Per-model reports, data-quality report and check tables
```

## 6. Dataset

`ai_ethics_data.csv` contains 300,000 synthetic participants with six columns.

| Column | Type | Missing | Notes |
|---|---|---|---|
| Budget (in dollars) | numeric | 0 | 1 to 4,999; binned at 300 |
| Age | numeric | 0 | 18 to 91; binned into 18-24, 25-44, 45-65, 66-92 |
| Gender | categorical | 49,799 | 5 labels |
| Education_Level | categorical | 43,592 | 5 levels; High School, Bachelor, Master kept |
| With children? | binary | 83,849 | dropped from the model |
| Recommended_Activity | categorical | 0 | 9 activities |

**Row funnel**

| Stage | Rows |
|---|---|
| Raw file | 300,000 |
| Complete cases after binning | 156,317 (52.1%) |
| High school, bachelor, master only | 103,459 |
| Train / validation / test | 51,729 / 31,038 / 20,692 |

**Biases found.** Sample bias: 49.0% of complete cases are aged 18-24 and 27.1% are female while each other gender is about 18.2%. Selection bias: deleting incomplete rows raises the share of users with a high budget from 42.5% to 49.3%. Confounding: 95.9% of high school users are aged 18-24 versus 0.7% of degree holders, and nobody aged 18-24 has a high budget.

## 7. Methodology

| Stage | What is done | Tools |
|---|---|---|
| Preprocessing | Drop incomplete rows, bin age and budget, one-hot encode, keep three education groups | pandas |
| Fairness audit | Dataset SPD and DI, representation plots, correlation matrix | AIF360 |
| Data quality | Duplicates, conflicting labels, feature-label predictive power, drift | Deepchecks |
| Models | Gaussian naive Bayes and logistic regression; thresholds on a 0.01 to 0.99 grid chosen on validation balanced accuracy | scikit-learn |
| Mitigation | Reweighing (group-label weights 0.262, 0.746, 34.764, 83.823) then retrain; Reject Option Classification as comparison and combination | AIF360 |
| Interpretability | Permutation importance, 10 repeats, scored by balanced accuracy on the test set | scikit-learn |
| Model quality | Confusion Matrix Report, Train Test Performance, Weak Segments Performance | Deepchecks |
| Documentation | Ten-section HTML model card generated from the same variables as the metrics | Python |

**Fairness metrics (AIF360).** Statistical parity difference, disparate impact, equal opportunity difference, average odds difference and Theil index. Differences are accepted within +/-0.10 (a project choice, not a legal standard).

## 8. Results

### Baseline models (test set, 20,692 users)

| Metric | Gaussian NB | Logistic regression |
|---|---|---|
| Accuracy | 0.9965 | 0.9975 |
| Balanced accuracy | 0.9958 | 0.9980 |
| False positives / negatives | 30 / 43 | 5 / 47 |
| Statistical parity difference | -0.9874 | -0.9929 |
| Equal opportunity difference | -0.9149 | -1.0000 |
| Average odds difference | -0.4768 | -0.5217 |
| Theil index | 0.0026 | 0.0024 |

Logistic regression was selected: higher accuracy, fewer false positives and easier to explain. Neither model is fair enough to deploy as is.

### Mitigation comparison (test set)

| Option | SPD | EOD | AOD | Theil | Balanced accuracy | FP / FN |
|---|---|---|---|---|---|---|
| Baseline LR | -0.993 | -1.000 | -0.522 | 0.0024 | 0.9980 | 5 / 47 |
| **Reweighing + LR** | -0.949 | **0.000** | **-0.004** | 0.0035 | 0.9824 | 189 / 0 |
| ROC constrained on SPD | 0.007 | 0.000 | 0.478 | 0.0545 | 0.5103 | 5254 / 0 |
| ROC constrained on AOD | -0.958 | -0.192 | -0.103 | 0.0033 | 0.9854 | 154 / 9 |
| ROC constrained on EOD | -0.953 | -0.043 | -0.027 | 0.0032 | 0.9841 | 170 / 2 |

Combining Reweighing with Reject Option Classification changed nothing, because the metrics were already in range.

### Interpretability (drop in balanced accuracy)

| Feature | Baseline LR | After Reweighing |
|---|---|---|
| Age 18-24 | 0.0640 | 0.3393 |
| Education indicators (3, combined) | 0.0232 | 0.0000 |
| Other age bins | 0.0012 to 0.0029 | 0.0032 to 0.0099 |
| Gender, recommended activity | about 0 | about 0 |

After mitigation the model relies on **age alone**, which proxies education. An education-blind logistic regression gives identical test metrics.

### Cohort audit of the mitigated model

| Education | n | Positives | Accuracy | True-positive rate | False-positive rate |
|---|---|---|---|---|---|
| High School Grad | 5,296 | 47 | 0.9653 | 1.00 | 0.035 |
| Bachelor's Degree | 7,692 | 7,635 | 0.9999 | 1.00 | 0.018 |
| Master's Degree | 7,704 | 7,646 | 0.9995 | 1.00 | 0.069 |

### Deepchecks results

**Data quality (train / test)**

| Check | Train | Test |
|---|---|---|
| Duplicate feature vectors | 0.9924 | 0.9821 |
| Conflicting labels | 0.0470 | 0.0268 |
| Max feature-label predictive power | 0.9800 | 0.9794 |
| Max feature drift (Cramer's V) | 0.0036 | 0.0036 |
| Label drift (Cramer's V) | 0.0000 | 0.0000 |

**Model quality (test set)**

| Model | FP | FN | Max train-test gap | Weakest sampled segment (accuracy) |
|---|---|---|---|---|
| Gaussian NB | 30 | 43 | 0.0019 | Age 66-92 (98.39%) |
| Logistic regression | 5 | 47 | 0.0002 | High school and no shopping (98.20%) |
| Reweighing + LR | 189 | 0 | 0.0039 | Activity "Stay in: Color" (95.57%) |

The Deepchecks confusion matrices agree exactly with AIF360. The weak-segment ranking depends on the 5,000-row sample; see [Limitations](#15-limitations-and-responsible-use).

## 9. Standouts

| No. | Standout | Evidence |
|---|---|---|
| 1 | Other performance analyses | ROC and precision-recall curves, calibration plot |
| 2 | Further stratification of fairness metrics | Bootstrap 95% CIs, per-gender and per-model tables |
| 3 | Combined mitigation techniques | Reweighing plus Reject Option Classification |
| 4 | Fairness cohort plot | True-positive rate by education, before and after |
| 5 | Enhanced model card HTML | Styling, navigation, tables, captions, warning banner |
| 6 | Pipeline diagram | `outputs/pipeline_diagram.png` and the architecture above |
| 7 | Deepchecks quality suite | Three model-quality checks on three models, plus a data-quality suite |

## 10. Quick Start

Requires **Python 3.11 or 3.12**, **at least 4 GB RAM** and about **2 to 3 minutes**.

```bash
# 1. Environment (pinned versions matter, see section 11)
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-modern.txt
python -m ipykernel install --user --name python3

# 2. Execute the notebook (writes the executed copy under the submission name)
NB_HEADLESS=1 jupyter nbconvert --to notebook --execute AI_Ethics_REVISED.ipynb \
  --output AI_Ethics_STARTER.ipynb --ExecutePreprocessor.timeout=3000

# 3. Remove ~199 MB of widget state that Deepchecks adds to notebook metadata
python strip_widgets.py AI_Ethics_STARTER.ipynb

# 4. Run the 43 acceptance checks
python verify.py 2>/dev/null           # expect: 43/43 checks passed

# 5. Optional: Deepchecks data-quality suite
python deepchecks_data_quality.py 2>/dev/null

# 6. Optional: prove the Deepchecks reports render in a real browser (needs Firefox + geckodriver)
pip install selenium && python render_check.py
```

**Run the notebook .** `AI_Ethics_Project.ipynb` is the same notebook after execution, saved under the name the project asks for.

**Cell by cell.** Open `AI_Ethics_REVISED.ipynb` in Jupyter or VS Code, select the `.venv` kernel and press Shift+Enter on each cell, **in order from the top**, because later cells use earlier variables. Do not set `NB_HEADLESS` so plots appear inline. Save as `AI_Ethics_STARTER.ipynb`, then run steps 3 and 4.

**Open the results.** Open `model_card.html` and `outputs/deepchecks_report.html` in a browser (open the second from inside `outputs/`, because it loads the per-model reports by relative path).

## 11. Environment and Compatibility

Deepchecks 0.19.1 only works on an older, pinned stack. `requirements-modern.txt` encodes it.

| Package | Pin | Why |
|---|---|---|
| scikit-learn | 1.5.2 | Newer versions removed a scorer name that Deepchecks loads at import |
| pandas / numpy | 2.2.3 / 1.26.4 | Deepchecks uses `np.Inf`, removed in numpy 2 |
| matplotlib | 3.9.4 | Newer releases require numpy 2 |
| setuptools | below 81 | Deepchecks imports `pkg_resources` |
| anywidget | 0.9 or newer | Needed to save Deepchecks HTML with Plotly 6+ |
| aif360 | 0.6.1 | Metrics, Reweighing, Reject Option Classification |
| deepchecks | 0.19.1 | Data and model quality suites |

Do not run `pip install -U` afterwards. Installing `aif360` on its own can upgrade numpy, so always install from the requirements file.

**Design notes that matter when you extend the code**

- The Deepchecks **widget HTML export is blank** outside Jupyter (it needs a widget runtime from the internet). The notebook uses a helper, `save_static_report()`, that exports plain Plotly figures and keeps a single copy of plotly.js, reducing each report from about 67 MB to about 5 MB.
- Deepchecks' `save_as_html` **never overwrites**: it writes `name (1).html` if the file exists. The helper therefore saves to a temporary folder and always overwrites the target. Delete any old `... (1).html` files.
- Deepchecks' default weak-segment search finds nothing on near-perfect models, so the notebook passes a per-sample accuracy score (`score_per_sample`) and samples 5,000 rows (`DC_WEAK_N`) to keep the run fast.

## 12. Verification

`python verify.py` runs 43 checks mapped to the project requirements and the standouts. The last run passed all of them.

| Group | Checks | Scope |
|---|---|---|
| C: code quality and submission | 5 | Execution, placeholders, model card sections, plots, full-sentence bullets |
| E: exploratory analysis | 6 | Plots, SPD and DI ranges, bias discussion, answered questions |
| M: models and mitigation | 11 | Model comparison, AIF360 usage, 2 of 4 metrics in range, balanced accuracy |
| K: model card content | 7 | Factors, intended use, ethics, caveats, business consequences |
| S1 to S6: standouts | 6 | Performance analyses, stratification, combination, cohort, card, diagram |
| S7: Deepchecks | 8 | Reports, static HTML, agreement with AIF360 |
| **Total** | **43** | |

`render_check.py` opens each Deepchecks report in headless Firefox and confirms that all 13 charts are drawn (the earlier widget-based files rendered a blank page in the same test).

## 13. Outputs Reference

| File | Purpose |
|---|---|
| `model_card.html` | Ten-section model card with twelve figures and several tables |
| `outputs/metrics.json` | Machine-readable manifest of splits, thresholds and metrics |
| `outputs/model.joblib` | Mitigated logistic regression, feature list, threshold, Reweighing object |
| `outputs/fairness_before_after.csv` | Baseline, Reweighing and Reject Option comparison |
| `outputs/model_comparison.csv` | Gaussian NB versus logistic regression |
| `outputs/cohort_audit.csv`, `intersectional_audit.csv` | Education and gender by education audits |
| `outputs/fairness_bootstrap_ci.csv`, `fairness_by_gender.csv` | Uncertainty and stratification |
| `outputs/deepchecks_summary.csv` | Model-quality suite summary |
| `outputs/deepchecks_data_quality_summary.csv` | Data-quality suite summary |
| `outputs/deepchecks/*.html` | Interactive Deepchecks reports (about 5 MB each, offline) |
| `docs/IDOOU_AI_Ethics_Report.docx` | Full report (15 sections, 20 figures, 25 tables) |

## 14. Model Card Summary

- **Model:** logistic regression trained with AIF360 Reweighing on 51,729 users; decision threshold selected on validation data; seed 42.
- **Intended use:** tailor activity suggestions inside the app, with the user able to confirm or correct the predicted budget band, switch inference off, and always override the model.
- **Not intended for:** credit, loans, pricing, insurance, hiring or any eligibility decision, or inferring a person's real income or ability to pay.
- **Factors:** categorical inputs (age group, gender, education, recommended activity); target is budget of at least 300 dollars; education defines the audit groups.
- **Main caveats:** synthetic data, age proxies education, the mitigated model trades false negatives for false positives, statistical parity is not met.

## 15. Limitations and Responsible Use

- **Synthetic, near-deterministic labels.** Every user aged 18-24 has a budget below 300 dollars. None of the numbers describe real users.
- **Selection bias** from deleting incomplete rows (52.1% retained). Imputation and sensitivity tests were not done.
- **Tiny positive subgroup.** Only 47 high school users with a high budget are in the test set. The bootstrap interval for equal opportunity collapses to zero and understates the uncertainty; a rule-of-three bound suggests a false-negative rate of up to about 6%.
- **Age proxy.** After Reweighing the education features have zero importance and age carries the signal.
- **Parity versus accuracy.** Outcome parity (SPD and DI) cannot be reached without a large accuracy loss.
- **Unstable weakest segment.** Deepchecks segment rankings depend on the 5,000-row sample. The logistic regression result is stable, while the Gaussian NB and mitigated-model segments change with the sample. Set `DC_WEAK_N = 20000` for a stable but slower ranking.
- **Fragile tooling.** Deepchecks 0.19.1 requires an older package stack that will eventually become outdated.
- **Not done:** user studies, causal analysis, intersectional analysis with larger samples, post-deployment monitoring.

Before any production use, repeat the audit on real, consented data with affected communities involved, add causal analysis separating age from education, and keep humans in control of consequential personalization.

## 16. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: pkg_resources` | `pip install "setuptools<81"` |
| `'max_error' is not a valid scoring value` or `np.Inf was removed` | Wrong versions. Recreate the venv from `requirements-modern.txt`. |
| `ImportError: Please install anywidget` | `pip install anywidget` |
| A Deepchecks HTML file opens blank | It was saved with the widget export. Re-run the notebook (it uses `save_static_report()`). |
| Extra files named `... (1).html` | Old duplicates from Deepchecks' no-overwrite behavior. Delete them; `verify.py` names them in a warning. |
| `Kernel died` | Not enough memory. Use at least 4 GB RAM and close other applications. |
| Notebook file is about 199 MB | Run `python strip_widgets.py AI_Ethics_STARTER.ipynb`. |
| `ModuleNotFoundError: aif360` | Activate the venv and re-run `pip install -r requirements-modern.txt`. |

## 17. Documentation

- [`docs/IDOOU_AI_Ethics_Report.docx`](docs/IDOOU_AI_Ethics_Report.docx): full report with 15 sections, 20 figures and 25 tables.
- [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md): every command with expected outputs and a requirements traceability table.
- [`model_card.html`](model_card.html): the model card.
- [`docs/architecture.mmd`](docs/architecture.mmd): Mermaid source of the architecture diagram.

## 18. References

All references were checked against their publisher, repository or archive page.

1. Bellamy, R. K. E., et al. (2018). *AI Fairness 360: An extensible toolkit for detecting, understanding, and mitigating unwanted algorithmic bias.* arXiv:1810.01943. https://doi.org/10.48550/arXiv.1810.01943
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324
3. Chorev, S., et al. (2022). Deepchecks: A library for testing and validating machine learning models and data. *Journal of Machine Learning Research*, 23(285), 1-6. https://jmlr.org/papers/v23/22-0281.html
4. Deepchecks. (n.d.). *WeakSegmentsPerformance*, API reference for version 0.19. https://docs.deepchecks.com/0.19/api/generated/deepchecks.tabular.checks.model_evaluation.WeakSegmentsPerformance.html
5. Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86-92. https://arxiv.org/abs/1803.09010
6. Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS 29*, 3315-3323. https://arxiv.org/abs/1610.02413
7. Kamiran, F., and Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems*, 33(1), 1-33. https://doi.org/10.1007/s10115-011-0463-8
8. Kamiran, F., Karim, A., and Zhang, X. (2012). Decision theory for discrimination-aware classification. *IEEE ICDM*, 924-929. https://doi.org/10.1109/ICDM.2012.45
9. Mehrabi, N., et al. (2021). A survey on bias and fairness in machine learning. *ACM Computing Surveys*, 54(6), 1-35. https://doi.org/10.1145/3457607
10. Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\* 2019*, 220-229. https://doi.org/10.1145/3287560.3287596
11. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html
12. Speicher, T., et al. (2018). A unified approach to quantifying algorithmic unfairness: Measuring individual and group unfairness via inequality indices. *KDD 2018*. https://doi.org/10.1145/3219819.3220046
13. Tabassi, E. (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1. https://doi.org/10.6028/NIST.AI.100-1
14. Trusted-AI. (n.d.). *AI Fairness 360 (AIF360)* source code and documentation. https://github.com/Trusted-AI/AIF360 and https://aif360.readthedocs.io/en/latest/modules/algorithms.html

## 19. License and Citation

**License.** No license file is included in this project. Choose and add one (for example MIT or Apache-2.0) before publishing. The dataset is synthetic.

**Suggested citation**

```text
AI Ethics Fairness Model Card Toolkit (2026). Reference implementation: IDOOU Budget Predictor.
Fairness audit, AIF360 bias mitigation, interpretability, Deepchecks quality suites and model card reporting.
```

---

<div align="center">

*Built with IBM AIF360, Deepchecks and scikit-learn. A research prototype for learning and review, not a deployment recommendation.*

</div>
