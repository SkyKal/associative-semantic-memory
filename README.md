# Associative Semantic Memory: From Human Retrieval Dynamics to Brain-Inspired Models

**Status:** Active research project — SWOW-EN18 preprocessing, leak-free participant split, R1 statistical frequency baseline, ranking/coverage evaluation suite, and sequential/metadata audit are complete. Probabilistic evaluation and matched-sample sequential baselines are in progress.

## Overview

When a person generates a sequence of free word associations from an initial cue (`CUE -> R1 -> R2 -> R3 -> ...`), human memory solves an **anchoring-vs-exploration trade-off**: maintaining relevance to the original cue, disambiguating polysemous senses, moving out of exhausted semantic neighborhoods without repetition, exploiting asymmetric local chaining, and knowing when to stop. Modern language models and dense retrievers frequently struggle with this same balance—looping within a single semantic cluster, drifting away from the initial cue, ignoring strong associative asymmetry, or failing to detect retrieval exhaustion.

Using the English **Small World of Words (SWOW-EN18)** dataset (1.23M cue–participant trajectories across 12,282 cues and 83,864 participants) as an empirical foundation, this project pursues three linked aims:
1. **Human Associative Benchmark:** Quantify human sequential retrieval dynamics in held-out bits per response on matched samples, decomposing position shift, non-repetition (exclusion), cue-transfer chaining, sense disambiguation, associative asymmetry, and retrieval stopping.
2. **Diagnostic Evaluation of Language Models:** Evaluate open-weight LLMs on the same SWOW decomposition and on longer 20-response trajectories (Dymarska & Connell, 2025) to measure where current architectures diverge from human associative retrieval.
3. **Brain-Inspired Associative Mechanisms:** Translate computational principles from associative-memory theory—continuous **semantic-basin adaptation (inhibition-of-return / latching fatigue)** and **adaptive cue-clamping**—into lightweight modules for modern models, evaluated on both human trajectory alignment and downstream associative tasks (e.g., Remote Associates Test, divergent search, diverse multi-hop retrieval).

## Completed Milestones

- **Dataset inspection & hygiene audit:** Audited raw missingness markers, normalization collisions, and response-availability structure in `SWOW-EN.R100.20180827.csv`.
- **Leak-free participant-level split:** Constructed a 70 / 15 / 15 split over unique participants (`warm-cue / unseen-participant` evaluation).
- **R1 statistical frequency baseline & ranking suite:** Built a cue-conditional `R1` frequency baseline and per-cue/macro-averaged ranking, modal-agreement, and coverage metrics with `pytest` unit tests.
- **Sequential & metadata audit (`scripts/audit_sequential_properties.py`):** Quantified within-trial repetition rates, cue–response vocabulary overlap and case structure, forward/backward associative asymmetry, `SWOW-EN.complete` linkage (`Unknown word` vs. `No more responses`), and demographic coverage.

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
- **Audited `SWOW-EN.complete` linkage (`scripts/audit_sequential_properties.py`):** `SWOW-EN.R100` joins 1-to-1 (100.0% of 1,228,200 rows) to `SWOW-EN.complete.20180827.csv` on `id` and `participantID`, reconciling missingness subtypes (`Unknown word` vs. `No more responses`) and confirming 632 upstream duplicate-removal left-shifts in `R2`. Demographics (`age`, `gender`, `nativeLanguage`, `country`, `education`) are already present in `SWOW-EN.R100` (with 99.6–100% coverage for all except `education` at 38.9% of participants).

### Sequential & Metadata Audit (`reports/sequential_metadata_audit.json`)

Distributional properties below were measured strictly on `train` (zero validation/test leakage):

- **Non-zero within-trial repetitions:** `R2 == R1` occurs in 145 / 803,971 trials (0.0180%) and `R3 == R1` in 365 / 740,773 trials (0.0493%), while `R3 == R2` is 0 exact (3 case-folded). Exclusion-controlled probabilistic baselines therefore require **soft learned inhibition** (`rho < 1`) rather than hard zeroing (`rho = 1`), which would yield infinite cross-entropy. Across all R100 rows, 27 rows are non-monotonic (e.g., `R1` missing while `R2`/`R3` are present) and are excluded by matched-sample masks.
- **High cue–response overlap with zero case collisions:** 394 of 12,282 cues contain uppercase letters, with **0 case collisions** across cues. **89.45%** of valid `R1` tokens (89.69% case-folded) and **86.62%** of valid `R2` tokens (86.87% case-folded) appear directly in the 12,282-cue vocabulary, enabling direct cue-transfer Markov evaluation on ~90% of trials.
- **Strong associative asymmetry (`train` `R1` cue-to-cue pairs):** Even among strong associations (`count >= 5`, 32,284 directed edges), **57.08%** are strictly unidirectional (`N(b -> a) = 0`), forward-vs-backward correlation is `r = 0.128`, and bidirectional pairs still differ by a median factor of **4.11x** (across all `count >= 1` edges: 83.15% unidirectional, `r = 0.210`).
- **Clean retrieval stopping signal:** Conditioning on `R1_available == True` removes 99.99% of `Unknown word` entries; remaining missingness at `R2` (4.09% overall; cue 10th–90th percentile: 0.0%–10.1%) and `R3 | R2` (7.86% overall; cue 10th–90th percentile: 2.7%–14.7%) predominantly reflects `No more responses` (retrieval exhaustion) and correlates only weakly with raw `R1` entropy (`r = 0.06–0.07`).

## Experimental Setup

### Participant-Level Split (`scripts/create_split.py`)

Splitting is performed over **unique participants** (`random_state=42`) rather than individual rows so no participant's responses can leak across training, validation, and test sets:

| Split | Participants | Share | Participants per Cue (min / median / max) |
|---|---:|---:|---:|
| Train | 58,704 | 70% | 52 / 70 / 85 |
| Validation | 12,580 | 15% | 4 / 15 / 30 |
| Test | 12,580 | 15% | 3 / 15 / 31 |
| **Total** | **83,864** | **100%** | **100** |

This is a **warm-cue, unseen-participant split**: all 12,282 cues appear across splits, evaluating generalization to unseen participants on known cues. Because per-cue held-out support ranges from 3 to 31 participants, cue-level support variation must be accounted for in downstream statistical tests (reporting both micro-averaged and cue-macro-averaged metrics with participant-clustered bootstrap CIs). A separate **cold-cue split** (holding out entire cue words) is planned for representation-based and neural models.

> **Test-set lock policy:** The initial diagnostic `R1` baseline (`scripts/evaluate_baseline.py`) was evaluated on `test`. Going forward, `split == "test"` remains strictly locked until final evaluation: smoothing weights and hyperparameters are tuned via participant-grouped inner cross-validation inside `train`, and all model comparisons and ablations run on `validation`.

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
│   ├── evaluate_baseline.py            # Diagnostic ranking evaluation across R1, R2, R3
│   └── audit_sequential_properties.py  # Sequential, asymmetry, and metadata audit
├── src/semantic_memory/
│   ├── __init__.py
│   ├── data.py                         # Shared data loading & split utilities (in progress)
│   ├── evaluation.py                   # Ranking, modal-agreement, and coverage metrics
│   ├── graph.py                        # Graph utilities (planned)
│   └── activation.py                   # Dynamic activation & adaptation models (planned)
├── tests/
│   ├── test_evaluation.py              # Unit tests for evaluation metrics
│   └── test_activation.py              # Unit tests for activation module (planned)
├── notebooks/                          # Exploratory notebooks
├── reports/
│   ├── baseline_summary.csv            # Macro-averaged diagnostic R1 baseline metrics
│   ├── baseline_per_cue_metrics.csv    # Per-cue diagnostic R1 baseline metrics
│   └── sequential_metadata_audit.json  # Sequential & metadata audit summary
└── results/                            # Intermediate experimental outputs (gitignored)
```

*Note:* Completed components so far are preprocessing, participant splitting, the diagnostic R1 baseline with ranking evaluation, and the sequential/metadata audit. `data.py`, `graph.py`, and `activation.py` are placeholders to be implemented as the modeling pipeline progresses.

## Setup & Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download SWOW-EN18:**
   Place `SWOW-EN.R100.20180827.csv` (and `SWOW-EN.complete.20180827.csv` for missingness-subtype auditing) inside `data/raw/SWOW-EN18/`.
3. **Run the pipeline:**
   ```bash
   python scripts/preprocess_swow.py
   python scripts/create_split.py
   python scripts/build_baseline.py
   python scripts/evaluate_baseline.py
   python scripts/audit_sequential_properties.py
   ```
4. **Run tests:**
   ```bash
   PYTHONPATH=src pytest -q
   ```

## Research Roadmap

1. **Human associative retrieval benchmark (SWOW-EN18):**
   - Build a shared leak-free data loader (`src/semantic_memory/data.py`), trial-level probabilistic evaluation (cross-entropy in bits on shared probability support with paired participant-cluster bootstrap CIs), and matched-sample statistical baselines on `validation`: `P(R1|C)`, `P(R2|C)`, `P(R3|C)`, soft exclusion-controlled cue baselines, empirical and cue-transfer Markov foils (`P(R2|R1)`, `P(R3|R2)`, `P_R1(w | cue=R_{t-1})`), and hierarchical sequential models (`P(R2|C,R1)`, `P(R3|C,R1)`, `P(R3|C,R2)`, `P(R3|C,R1,R2)`).
   - Decompose net sequential predictability across non-repetition, cue sense disambiguation (polysemy/homonymy), demographic heterogeneity, and genuine local chaining.
2. **Mechanistic & behavioral audit of language models:**
   - Evaluate open-weight LLMs on the same SWOW-EN18 decomposition (warm-cue and cold-cue) and on longer 20-response + response-time trajectories (Dymarska & Connell, 2025; OSF `ts97x`).
   - Probe internal attention and representation trajectories (`C` vs. `R_{<t}`) to characterize failure modes including semantic-basin looping, runaway drift, associative asymmetry mismatch, and failure to detect retrieval exhaustion.
3. **Brain-inspired associative mechanisms:**
   - Translate computational principles from associative-memory theory—continuous **semantic-basin adaptation (short-term synaptic depression / inhibition-of-return)** and **adaptive cue-clamping** grounded in asymmetric Modern Hopfield / latching dynamics—into lightweight inference/memory modules for modern models.
   - Benchmark against standard decoding and retrieval baselines (temperature, top-p, repetition/presence penalties, contrastive decoding, dense cosine retrieval) on both human trajectory/RT alignment and downstream associative tasks (e.g., Remote Associates Test, divergent semantic search, diverse multi-hop retrieval).

## Scope & Interpretive Boundaries

- **Predictive dependence is not causal proof:** Showing that `R1` improves prediction of `R2` in observational SWOW data does not by itself prove that `R1` causally generated `R2`.
- **Existing literature:** Response chaining is an established phenomenon examined both in the original SWOW norming paper (De Deyne et al., 2019) and in recent 20-response trajectory and latency work (Dymarska & Connell, 2025). The aim here is decomposing retrieval mechanisms, diagnosing modern AI failure modes, and translating brain-inspired associative dynamics into AI models—not claiming discovery of chaining.
- **Brain-inspired mechanisms, not neural recording claims:** Without EEG, fMRI, or intracranial data, computational models in this repository are framed honestly as brain-inspired computational mechanisms evaluated on human behavioral dynamics and AI benchmarks—not direct claims about specific brain circuits.

## References & Resources

- De Deyne, S., Navarro, D. J., Perfors, A., Brysbaert, M., & Storms, G. (2019). The "Small World of Words" English word association norms for over 12,000 cue words. *Behavior Research Methods*, 51, 987–1006. https://doi.org/10.3758/s13428-018-1115-7
- Dymarska, A., & Connell, L. (2025). Free word association is driven by local response chaining of linguistic and sensorimotor relationships. *Cognition*, 260, 106127. https://doi.org/10.1016/j.cognition.2025.106127
- SWOW official research page: https://smallworldofwords.org/en/project/research
- SWOW-EN18 repository: https://github.com/SimonDeDeyne/SWOWEN-2018
- Dymarska & Connell (2025) open data & code (OSF): https://osf.io/ts97x/
