"""
Pre-modeling sequential and metadata audit for SWOW-EN18.

This read-only diagnostic script audits structural and distributional
properties of SWOW-EN18 before probabilistic modeling:
  1. Missingness patterns across (R1, R2, R3) and exact joinability between
     SWOW-EN.R100.20180827.csv and SWOW-EN.complete.20180827.csv to distinguish
     "Unknown word" from "No more responses" (retrieval stopping).
  2. Participant demographic coverage already present in SWOW-EN.R100.
  3. Within-trial repetition rates (R2 == R1, R3 in {R1, R2}, Rt == cue)
     measured strictly on the training split.
  4. Case sensitivity and cue-response vocabulary overlap on train (exact vs.
     case-folded), plus case-collision audit among the 12,282 cues.
  5. Forward vs. backward associative asymmetry on train R1 pairs.
  6. Stopping-rate heterogeneity across cues on train (and correlation with
     cue R1 entropy).

Outputs a structured JSON summary to reports/sequential_metadata_audit.json
and prints a human-readable report to stdout.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_R100_PATH = PROJECT_ROOT / "data/raw/SWOW-EN18/SWOW-EN.R100.20180827.csv"
RAW_COMPLETE_PATH = PROJECT_ROOT / "data/raw/SWOW-EN18/SWOW-EN.complete.20180827.csv"
CLEAN_PATH = PROJECT_ROOT / "data/processed/swow_r100_clean.csv"
SPLIT_PATH = PROJECT_ROOT / "data/processed/participant_splits.csv"
OUTPUT_JSON_PATH = PROJECT_ROOT / "reports/sequential_metadata_audit.json"

RESPONSE_COLS = ["R1", "R2", "R3"]
DEMOGRAPHIC_COLS = ["age", "gender", "nativeLanguage", "country", "education"]


def load_clean_with_splits() -> pd.DataFrame:
    """Load cleaned R100 data and attach leak-free participant splits."""
    df = pd.read_csv(
        CLEAN_PATH,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    splits = pd.read_csv(
        SPLIT_PATH,
        dtype=str,
        keep_default_na=False,
    )
    df = df.merge(splits, on="participantID", how="left", validate="many_to_one")
    assert df["split"].notna().all(), "Missing split assignment for some participants."

    for col in RESPONSE_COLS:
        df[f"{col}_available"] = df[f"{col}_available"] == "True"

    return df


def audit_missingness_patterns(df: pd.DataFrame) -> dict:
    """Check availability combinations across (R1, R2, R3), including anomalies."""
    pattern = (
        df["R1_available"].astype(int).astype(str)
        + df["R2_available"].astype(int).astype(str)
        + df["R3_available"].astype(int).astype(str)
    )
    counts = pattern.value_counts().to_dict()
    total = len(df)
    return {
        "total_rows": int(total),
        "pattern_counts_R1R2R3": {k: int(v) for k, v in sorted(counts.items())},
        "pattern_rates_R1R2R3": {k: round(v / total, 6) for k, v in sorted(counts.items())},
        "non_monotonic_rows": int(
            ((~df["R1_available"]) & (df["R2_available"] | df["R3_available"])).sum()
            + ((~df["R2_available"]) & df["R3_available"]).sum()
        ),
    }


def audit_complete_join_and_subtypes(df_clean: pd.DataFrame) -> dict:
    """Verify joinability between R100 and SWOW-EN.complete and audit NA subtypes."""
    r100_unique_ids = int(df_clean["id"].nunique())

    complete_cols = ["id", "participantID", "cue", "R1Raw", "R2Raw", "R3Raw", "R1", "R2", "R3"]
    complete = pd.read_csv(
        RAW_COMPLETE_PATH,
        usecols=complete_cols,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    for col in ["cue", "R1Raw", "R2Raw", "R3Raw", "R1", "R2", "R3"]:
        complete[col] = complete[col].str.strip()

    complete_unique_ids = int(complete["id"].nunique())
    complete_dup_ids = int(len(complete) - complete_unique_ids)

    # Deduplicate complete by id only if needed for diagnostic check (reported explicitly).
    complete_dedup = complete.drop_duplicates(subset=["id"], keep="first")

    merged = df_clean[["id", "participantID", "cue", "R1", "R2", "R3",
                        "R1_available", "R2_available", "R3_available"]].merge(
        complete_dedup,
        on="id",
        how="left",
        suffixes=("_r100", "_complete"),
    )

    matched_mask = merged["participantID_complete"].notna()
    matched_rows = int(matched_mask.sum())

    m = merged[matched_mask]
    exact_pid_match = int((m["participantID_r100"] == m["participantID_complete"]).sum())
    exact_cue_match = int((m["cue_r100"] == m["cue_complete"]).sum())

    # Compare R1/R2/R3 strings (mapping complete's "NA" to "" to match clean R100).
    response_agreement = {}
    na_subtypes = {}
    for col in RESPONSE_COLS:
        comp_norm = m[f"{col}_complete"].replace("NA", "")
        response_agreement[col] = {
            "exact_matches": int((m[f"{col}_r100"] == comp_norm).sum()),
            "mismatches": int((m[f"{col}_r100"] != comp_norm).sum()),
        }

        missing_in_r100 = m[~m[f"{col}_available"]]
        raw_lower = missing_in_r100[f"{col}Raw"].str.lower()
        top_raw = raw_lower.value_counts().head(10).to_dict()

        unknown_count = int((raw_lower == "unknown word").sum())
        no_more_count = int((raw_lower == "no more responses").sum())
        other_count = int(len(missing_in_r100) - unknown_count - no_more_count)

        na_subtypes[col] = {
            "total_missing_matched": int(len(missing_in_r100)),
            "unknown_word": unknown_count,
            "no_more_responses": no_more_count,
            "other_raw_values": other_count,
            "top_10_raw_lowercase": {k: int(v) for k, v in top_raw.items()},
        }

    return {
        "r100_rows": int(len(df_clean)),
        "r100_unique_ids": r100_unique_ids,
        "complete_rows": int(len(complete)),
        "complete_unique_ids": complete_unique_ids,
        "complete_duplicate_ids": complete_dup_ids,
        "matched_rows_by_id": matched_rows,
        "match_rate": round(matched_rows / len(df_clean), 6),
        "matched_participantID_exact": exact_pid_match,
        "matched_cue_exact": exact_cue_match,
        "response_agreement_on_matched": response_agreement,
        "na_subtypes_on_matched": na_subtypes,
    }


def audit_demographics_in_r100() -> dict:
    """Audit completeness of demographic columns already present in SWOW-EN.R100."""
    cols = ["participantID"] + DEMOGRAPHIC_COLS
    raw = pd.read_csv(
        RAW_R100_PATH,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    total_rows = len(raw)
    per_participant = raw.drop_duplicates(subset=["participantID"])
    n_participants = len(per_participant)

    row_cov = {}
    part_cov = {}
    top_values = {}
    for col in DEMOGRAPHIC_COLS:
        vals = raw[col].str.strip()
        pvals = per_participant[col].str.strip()
        valid_row = (vals != "") & (vals != "NA")
        valid_part = (pvals != "") & (pvals != "NA")
        row_cov[col] = round(float(valid_row.mean()), 6)
        part_cov[col] = round(float(valid_part.mean()), 6)
        top_values[col] = {
            k: int(v) for k, v in pvals[valid_part].value_counts().head(6).items()
        }

    return {
        "total_rows": int(total_rows),
        "unique_participants": int(n_participants),
        "row_non_missing_rate": row_cov,
        "participant_non_missing_rate": part_cov,
        "top_participant_values": top_values,
    }


def audit_train_repetitions(train: pd.DataFrame) -> dict:
    """Measure within-trial repetition rates strictly on the training split."""
    r1_valid = train[train["R1_available"]]
    r12_valid = train[train["R1_available"] & train["R2_available"]]
    r123_valid = train[train["R1_available"] & train["R2_available"] & train["R3_available"]]

    def rate_pair(frame: pd.DataFrame, col_a: str, col_b: str) -> dict:
        exact = int((frame[col_a] == frame[col_b]).sum())
        folded = int((frame[col_a].str.lower() == frame[col_b].str.lower()).sum())
        n = len(frame)
        return {
            "eligible_rows": int(n),
            "exact_count": exact,
            "exact_rate": round(exact / n, 6) if n else 0.0,
            "casefolded_count": folded,
            "casefolded_rate": round(folded / n, 6) if n else 0.0,
        }

    r3_any_prev_exact = int(
        ((r123_valid["R3"] == r123_valid["R1"]) | (r123_valid["R3"] == r123_valid["R2"])).sum()
    )
    r3_any_prev_folded = int(
        (
            (r123_valid["R3"].str.lower() == r123_valid["R1"].str.lower())
            | (r123_valid["R3"].str.lower() == r123_valid["R2"].str.lower())
        ).sum()
    )

    return {
        "R1_eq_cue": rate_pair(r1_valid, "R1", "cue"),
        "R2_eq_cue": rate_pair(r12_valid, "R2", "cue"),
        "R3_eq_cue": rate_pair(r123_valid, "R3", "cue"),
        "R2_eq_R1": rate_pair(r12_valid, "R2", "R1"),
        "R3_eq_R1": rate_pair(r123_valid, "R3", "R1"),
        "R3_eq_R2": rate_pair(r123_valid, "R3", "R2"),
        "R3_in_R1_or_R2": {
            "eligible_rows": int(len(r123_valid)),
            "exact_count": r3_any_prev_exact,
            "exact_rate": round(r3_any_prev_exact / len(r123_valid), 6),
            "casefolded_count": r3_any_prev_folded,
            "casefolded_rate": round(r3_any_prev_folded / len(r123_valid), 6),
        },
    }


def audit_case_and_vocab_overlap(train: pd.DataFrame) -> dict:
    """Audit capitalization and response-to-cue vocabulary overlap on train."""
    cues = sorted(train["cue"].unique())
    cue_set = set(cues)
    cue_lower_map: dict[str, list[str]] = {}
    for c in cues:
        cue_lower_map.setdefault(c.lower(), []).append(c)

    cues_with_upper = [c for c in cues if c != c.lower()]
    cue_case_collisions = {k: v for k, v in cue_lower_map.items() if len(v) > 1}
    cue_lower_set = set(cue_lower_map.keys())

    position_stats = {}
    all_train_responses = set()
    for col in RESPONSE_COLS:
        valid = train.loc[train[f"{col}_available"], col]
        all_train_responses.update(valid.unique())
        has_upper = int((valid != valid.str.lower()).sum())
        in_cue_exact = int(valid.isin(cue_set).sum())
        in_cue_lower = int(valid.str.lower().isin(cue_lower_set).sum())
        unique_types = valid.unique()
        types_in_cue_exact = int(sum(w in cue_set for w in unique_types))
        types_in_cue_lower = int(sum(w.lower() in cue_lower_set for w in unique_types))
        n = len(valid)
        position_stats[col] = {
            "valid_tokens": int(n),
            "unique_types": int(len(unique_types)),
            "tokens_with_uppercase": has_upper,
            "tokens_with_uppercase_rate": round(has_upper / n, 6),
            "token_in_cue_vocab_exact_rate": round(in_cue_exact / n, 6),
            "token_in_cue_vocab_casefolded_rate": round(in_cue_lower / n, 6),
            "case_recovery_gain_tokens": int(in_cue_lower - in_cue_exact),
            "type_in_cue_vocab_exact_rate": round(types_in_cue_exact / len(unique_types), 6),
            "type_in_cue_vocab_casefolded_rate": round(types_in_cue_lower / len(unique_types), 6),
        }

    return {
        "n_unique_cues": len(cues),
        "n_cues_with_uppercase": len(cues_with_upper),
        "example_uppercase_cues": cues_with_upper[:15],
        "n_cue_case_collisions": len(cue_case_collisions),
        "example_cue_case_collisions": dict(list(cue_case_collisions.items())[:15]),
        "total_unique_train_response_types_R1R2R3": len(all_train_responses),
        "by_position": position_stats,
    }


def audit_train_asymmetry(train: pd.DataFrame) -> dict:
    """Measure forward vs. backward R1 association asymmetry among cue-to-cue pairs."""
    r1 = train[train["R1_available"]]
    cue_set = set(train["cue"].unique())
    cue_totals = r1.groupby("cue").size().to_dict()

    # Keep only pairs (c, r) where r is also a SWOW cue and r != c.
    c2c = r1[r1["R1"].isin(cue_set) & (r1["R1"] != r1["cue"])]
    pair_counts = c2c.groupby(["cue", "R1"]).size().to_dict()

    # Evaluate across all observed directed edges (a -> b) with count >= 1 and >= 3.
    results = {}
    for min_count in (1, 3, 5):
        edges = [(a, b, cnt) for (a, b), cnt in pair_counts.items() if cnt >= min_count]
        n_edges = len(edges)
        n_unidirectional = 0
        fwd_probs = []
        bwd_probs = []
        abs_diffs = []
        log2_ratios = []

        for a, b, cnt_ab in edges:
            p_ab = cnt_ab / cue_totals[a]
            cnt_ba = pair_counts.get((b, a), 0)
            p_ba = cnt_ba / cue_totals[b]
            fwd_probs.append(p_ab)
            bwd_probs.append(p_ba)
            abs_diffs.append(abs(p_ab - p_ba))
            if cnt_ba == 0:
                n_unidirectional += 1
            else:
                log2_ratios.append(abs(math.log2(p_ab / p_ba)))

        corr = float(np.corrcoef(fwd_probs, bwd_probs)[0, 1]) if n_edges > 1 else 0.0
        results[f"min_count_{min_count}"] = {
            "n_directed_cue_to_cue_edges": int(n_edges),
            "strictly_unidirectional_count": int(n_unidirectional),
            "strictly_unidirectional_rate": round(n_unidirectional / n_edges, 6) if n_edges else 0.0,
            "pearson_r_fwd_vs_bwd": round(corr, 6),
            "mean_abs_prob_diff": round(float(np.mean(abs_diffs)), 6) if abs_diffs else 0.0,
            "median_abs_log2_ratio_bidirectional": (
                round(float(np.median(log2_ratios)), 6) if log2_ratios else 0.0
            ),
        }

    return results


def audit_train_stopping_and_entropy(train: pd.DataFrame) -> dict:
    """Measure cue-level stopping rates (conditional on R1_available) vs. R1 entropy."""
    known = train[train["R1_available"]].copy()

    rows = []
    for cue, grp in known.groupby("cue"):
        n = len(grp)
        counts = Counter(grp["R1"])
        entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
        stop_at_r2 = float((~grp["R2_available"]).mean())
        r2_known = grp[grp["R2_available"]]
        stop_at_r3_given_r2 = float((~r2_known["R3_available"]).mean()) if len(r2_known) else 0.0
        rows.append((cue, n, entropy, stop_at_r2, stop_at_r3_given_r2))

    stats_df = pd.DataFrame(
        rows,
        columns=["cue", "n_known", "r1_entropy_bits", "stop_at_r2_rate", "stop_at_r3_given_r2_rate"],
    )

    corr_r2 = float(stats_df["r1_entropy_bits"].corr(stats_df["stop_at_r2_rate"]))
    corr_r3 = float(stats_df["r1_entropy_bits"].corr(stats_df["stop_at_r3_given_r2_rate"]))

    return {
        "n_cues": int(len(stats_df)),
        "stop_at_r2_given_r1_overall": round(float((~known["R2_available"]).mean()), 6),
        "stop_at_r3_given_r2_overall": round(
            float((~known.loc[known["R2_available"], "R3_available"]).mean()), 6
        ),
        "cue_stop_at_r2_quantiles": {
            q: round(float(stats_df["stop_at_r2_rate"].quantile(float(q))), 6)
            for q in ("0.10", "0.25", "0.50", "0.75", "0.90")
        },
        "cue_stop_at_r3_given_r2_quantiles": {
            q: round(float(stats_df["stop_at_r3_given_r2_rate"].quantile(float(q))), 6)
            for q in ("0.10", "0.25", "0.50", "0.75", "0.90")
        },
        "pearson_r_r1_entropy_vs_stop_at_r2": round(corr_r2, 6),
        "pearson_r_r1_entropy_vs_stop_at_r3_given_r2": round(corr_r3, 6),
    }


def main() -> None:
    print("Loading cleaned SWOW-EN18 R100 data and participant splits...")
    df = load_clean_with_splits()
    train = df[df["split"] == "train"].copy()

    report = {
        "missingness_patterns_all_r100": audit_missingness_patterns(df),
        "complete_join_and_na_subtypes": audit_complete_join_and_subtypes(df),
        "demographics_in_r100": audit_demographics_in_r100(),
        "train_repetitions": audit_train_repetitions(train),
        "train_case_and_vocab_overlap": audit_case_and_vocab_overlap(train),
        "train_asymmetry": audit_train_asymmetry(train),
        "train_stopping_and_entropy": audit_train_stopping_and_entropy(train),
    }

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 68)
    print("SWOW-EN18 SEQUENTIAL & METADATA AUDIT SUMMARY")
    print("=" * 68)
    print(json.dumps(report, indent=2))
    print(f"\nSaved structured audit report to: {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()
