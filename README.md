# Associative Semantic Memory: From Cues to Chains

**Status:** Active research project — data auditing, preprocessing, leak-free participant split, R1 statistical baseline, and evaluation framework are complete. Position-specific baselines, sequential chaining analyses, and interpretable dynamic activation models are in progress.

## Overview

When a person generates a sequence of free word associations from an initial cue (`CUE -> R1 -> R2 -> R3 -> ...`), how does retrieval unfold over time? Do later responses continue to be drawn primarily from the original cue (**cue-driven retrieval**), or does each generated word act as a new source of activation for the next response (**local response chaining**)?

This repository investigates the dynamics of human associative retrieval using the English **Small World of Words (SWOW-EN18)** dataset as a large-scale empirical foundation. Rather than treating associative retrieval purely as a next-word prediction leaderboard, the goal is to quantify sequential dependence in human responses and build interpretable, neuroscience-informed computational models whose internal dynamics can be evaluated against human trajectories.

## Completed Milestones

- **Dataset inspection & hygiene audit:** Audited raw missingness markers, normalization collisions, and response-availability structure in `SWOW-EN.R100.20180827.csv`.
- **Leak-free participant-level split:** Constructed a 70 / 15 / 15 split over unique participants (`warm-cue / unseen-participant` evaluation).
- **R1 statistical frequency baseline:** Built a cue-conditional probability lookup-and-ranking model trained strictly on held-in `R1` responses.
- **Evaluation suite & unit tests:** Implemented per-cue and macro-averaged ranking, modal-agreement, and coverage metrics with unit tests in `pytest`.

## Dataset & Preprocessing

Primary dataset: **Small World of Words – English (SWOW-EN18)** (De Deyne et al., 2019).  
Working file: `data/raw/SWOW-EN18/SWOW-EN.R100.20180827.csv` (excluded from Git; download from the [official SWOW research page](https://smallworldofwords.org/en/project/research)).

### Local Archive Summary

| Quantity | Observed Value |
|---|---:|
| Cue–participant observations (rows) | 1,228,200 |
| Unique participants | 83,864 |
| Unique cues | 12,282 |
| Observations per cue | 100 (min = max = 100) |
| Unique `R1` response strings | 64,826 |
| Missing entries (`R1` / `R2` / `R3`) | 31,044 / 79,713 / 170,053 |

*Archive note:* Counts reflect the exact local `SWOW-EN.R100.20180827.csv` archive processed by `scripts/preprocess_swow.py` and differ slightly from release-level summary counts displayed elsewhere on the SWOW website (e.g., 12,292 presented cues, 83,863 final participants, or 12,217 final cues). All metrics in this repository are tied strictly to the local `R100` file.

### Data Cleaning Decisions (`scripts/preprocess_swow.py`)

- **Literal string preservation:** CSVs are loaded with `dtype=str` and `keep_default_na=False` so literal word responses such as `na`, `null`, or `nan` are never silently cast to missing values.
- **Explicit missingness flags:** Only exact uppercase `NA` markers are treated as unavailable responses; availability is recorded in `R1_available`, `R2_available`, and `R3_available`, and unavailable cells are stored as empty strings.
- **Normalization collisions:** Cases where distinct cue strings from the same participant collide under normalization (e.g., `co-worker` and `coworker`, which yielded different responses) are retained rather than blindly deduplicated.
- **Known limitation:** The current cleaned file does not separate missingness subtypes (such as `Unknown word` vs. `No more responses` in `SWOW-EN.complete.20180827.csv`) or reconstruct upstream official duplicate-removal shifts.

## Experimental Setup

### Participant-Level Split (`scripts/create_split.py`)

Splitting is performed over **unique participants** (`random_state=42`) rather than individual rows so no participant's responses can leak across training, validation, and test sets:

| Split | Participants | Share | Participants per Cue (min / median / max) |
|---|---:|---:|---:|
| Train | 58,704 | 70% | 52 / 70 / 85 |
| Validation | 12,580 | 15% | 4 / 15 / 30 |
| Test | 12,580 | 15% | 3 / 15 / 31 |
| **Total** | **83,864** | **100%** | **100** |

This is a **warm-cue, unseen-participant split**: all 12,282 cues appear across splits, evaluating generalization to unseen participants on known cues. Because per-cue test support ranges from 3 to 31 participants, cue-level support variation must be accounted for in downstream statistical tests. A separate **cold-cue split** (holding out entire cue words) is planned for representation-based models.

### R1 Statistical Frequency Baseline (`scripts/build_baseline.py`)

The current baseline estimates conditional response probabilities strictly from valid `R1` responses in the training split:

```text
P_hat(r | c) = N_train(c, r) / sum_{r'} N_train(c, r')
```

Candidates for each cue are ranked by conditional probability (with count and alphabetical tie-breaking).

- **Training participants assigned:** 58,704 (43 had no valid `R1`; **58,661** valid training participants)
- **Valid `R1` training observations:** 838,272
- **Unique cues in baseline:** 12,282
- **Unique `R1` response strings:** 53,791
- **Unique `(cue, response)` pairs:** 377,803

## Evaluation Framework & Baseline Results

Implemented in `src/semantic_memory/evaluation.py` and executed via `scripts/evaluate_baseline.py`. Empty target responses are excluded, candidate lists are deduplicated while preserving rank order, and all metrics are computed per cue and macro-averaged across all **12,282 cues**.

### Metric Definitions

- **Precision@K:** Fraction of top-`K` predicted words present at least once among held-out responses for that cue.
- **Recall@K:** Fraction of distinct held-out response types retrieved in the top `K`.
- **Weighted Recall@K:** Fraction of held-out response *occurrences* (probability mass) covered by the top `K`.
- **NDCG@K:** Normalized discounted cumulative gain using held-out response frequencies as graded relevance.
- **MRR:** Reciprocal rank of the first relevant predicted word.
- **Top-1 modal agreement:** Whether the top-1 prediction matches a most frequent held-out response for that cue (ties count as agreement).
- **Candidate coverage / Weighted candidate coverage:** Fraction of held-out response vocabulary / occurrence mass present anywhere in the model's candidate list.

### R1-Trained Baseline Results (Held-Out Participants)

| Metric | R1 | R2 | R3 |
|---|---:|---:|---:|
| Valid held-out responses | 179,015 | 171,876 | 158,240 |
| Precision@1 | 0.8949 | 0.6663 | 0.4550 |
| Recall@1 | 0.1082 | 0.0600 | 0.0403 |
| Weighted Recall@1 | 0.2476 | 0.0879 | 0.0505 |
| Weighted Recall@10 | 0.5677 | 0.3510 | 0.2523 |
| NDCG@1 | 0.7748 | 0.5053 | 0.3524 |
| NDCG@10 | 0.6693 | 0.4449 | 0.3190 |
| Top-1 modal agreement | 0.6554 | 0.3637 | 0.2603 |
| Modal tie rate | 0.2405 | 0.4452 | 0.5418 |
| MRR | 0.9388 | 0.7902 | 0.6334 |
| Candidate coverage | 0.5542 | 0.4123 | 0.3365 |
| Weighted candidate coverage | 0.6795 | 0.4749 | 0.3726 |

### Critical Methodological Caveat

- **`Precision@1` vs. individual accuracy:** `Precision@1 = 0.8949` means the top predicted word appeared at least once among held-out participants for 89.5% of cues—not that 89.5% of individual participants produced that exact word (which is reflected by `Weighted Recall@1 = 0.2476`).
- **Do not over-interpret the `R1 -> R3` drop:** Because this baseline was trained **exclusively on `R1`**, its declining performance on `R2` and `R3` is a diagnostic observation rather than evidence that later responses are inherently less predictable or that response chaining caused the decline. Evaluating sequential structure requires position-specific models (`P(R2 | C)`, `P(R3 | C)`) and matched-sample sequence-conditioned comparisons (`P(R2 | C, R1)`, `P(R3 | C, R1, R2)`).

## Repository Structure

```text
associative-semantic-memory/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/SWOW-EN18/                  # Ignored by Git (place SWOW-EN.R100.20180827.csv here)
│   └── processed/                      # Generated cleaned data, splits, and baseline tables
│       ├── swow_r100_clean.csv
│       ├── participant_splits.csv
│       └── statistical_associations.csv
├── scripts/
│   ├── inspect_swow.py                 # Raw dataset inspection
│   ├── check_data_quality.py           # Missingness & normalization diagnostics
│   ├── preprocess_swow.py              # Cleaning & availability flags
│   ├── create_split.py                 # 70/15/15 participant-level split
│   ├── build_baseline.py               # R1 conditional frequency baseline
│   └── evaluate_baseline.py            # Evaluation across R1, R2, and R3
├── src/semantic_memory/
│   ├── __init__.py
│   ├── data.py                         # Data loading utilities
│   ├── evaluation.py                   # Ranking, modal-agreement, and coverage metrics
│   ├── graph.py                        # Graph utilities (exploratory / in progress)
│   └── activation.py                   # Activation mechanics (exploratory / in progress)
├── tests/
│   ├── test_evaluation.py              # Unit tests for evaluation metrics
│   └── test_activation.py              # Unit tests for activation module
├── notebooks/                          # Exploratory notebooks
├── reports/
│   ├── baseline_summary.csv            # Macro-averaged baseline evaluation metrics
│   └── baseline_per_cue_metrics.csv    # Per-cue evaluation metrics
└── results/                            # Experimental outputs
```

*Note:* The only completed, evaluated model so far is the R1 statistical frequency baseline; `graph.py` and `activation.py` are not yet finished modeling pipelines.

## Setup & Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download SWOW-EN18:**
   Place `SWOW-EN.R100.20180827.csv` inside `data/raw/SWOW-EN18/`.
3. **Run the pipeline:**
   ```bash
   python scripts/preprocess_swow.py
   python scripts/create_split.py
   python scripts/build_baseline.py
   python scripts/evaluate_baseline.py
   ```
4. **Run tests:**
   ```bash
   PYTHONPATH=src pytest tests/test_evaluation.py -q
   ```

## Research Roadmap

1. **Position-specific & matched-sample sequential baselines (SWOW):**
   - Train separate position-specific baselines `P(R1 | C)`, `P(R2 | C)`, and `P(R3 | C)`.
   - Compare cue-only baselines, an **exclusion-controlled cue baseline** (accounting for within-trial non-repetition), and smoothed sequential models (`P(R2 | C, R1)`, `P(R3 | C, R1)`, `P(R3 | C, R2)`, `P(R3 | C, R1, R2)`, and Markov foils `P(R2 | R1)`, `P(R3 | R2)`) on identical eligible held-out rows.
   - Evaluate with **held-out cross-entropy (in bits)** alongside ranking metrics, with participant-level bootstrap confidence intervals and cue-level heterogeneity analysis.
2. **Interpretable dynamic associative-activation model:**
   - Implement a parameterized activation model combining cue influence (`alpha`), local chaining (`beta`), recency decay (`lambda`), and retrieval temperature (`tau`):
     ```text
     A_t(w) = alpha * S(w, C) + sum_{j=1..k} beta * lambda^(j-1) * S(w, R_{t-j})
     P(R_t = w | C, R_{<t}) = softmax(A_t(w) / tau)
     ```
   - Bracket the interpretable model between the smoothed statistical baselines (statistical floor) and a GRU sequence predictor (black-box upper bound) across both **warm-cue** and **cold-cue** splits.
   - Evaluate graph-based spreading activation, GNNs, or recurrent attractor dynamics only where they address documented failure modes of simpler models.
3. **Longer trajectories & response latencies:**
   - Because SWOW collects at most three responses per cue—limiting visibility into extended semantic trajectories and disproportionately capturing early lexical associations (Dymarska & Connell, 2025)—evaluate the dynamic activation model on public 20-response association trajectories and test whether model uncertainty/activation predicts human response times.
   - Explore a targeted follow-up behavioural experiment manipulating cue-focused vs. sequential retrieval instructions.

## Scope & Interpretive Boundaries

- **Predictive dependence is not causal proof:** Showing that `R1` improves prediction of `R2` in observational SWOW data does not by itself prove that `R1` causally generated `R2`.
- **Existing literature:** Response chaining is an established phenomenon examined both in the original SWOW norming paper (De Deyne et al., 2019) and in recent 20-response trajectory and latency work (Dymarska & Connell, 2025). The aim here is mechanistic computational modeling and cross-dataset evaluation, not claiming discovery of chaining.
- **Neuroscience-informed, not neural recording:** Without EEG, fMRI, or intracranial data, computational models in this repository are behavioural/cognitive models informed by associative-memory principles—not direct claims about specific brain circuits.

## References & Resources

- De Deyne, S., Navarro, D. J., Perfors, A., Brysbaert, M., & Storms, G. (2019). The "Small World of Words" English word association norms for over 12,000 cue words. *Behavior Research Methods*, 51, 987–1006. https://doi.org/10.3758/s13428-018-1115-7
- Dymarska, A., & Connell, L. (2025). Free word association is driven by local response chaining of linguistic and sensorimotor relationships. *Cognition*, 260, 106127. https://doi.org/10.1016/j.cognition.2025.106127
- SWOW official research page: https://smallworldofwords.org/en/project/research
- SWOW-EN18 repository: https://github.com/SimonDeDeyne/SWOWEN-2018
- Dymarska & Connell (2025) open data & code (OSF): https://osf.io/ts97x/
