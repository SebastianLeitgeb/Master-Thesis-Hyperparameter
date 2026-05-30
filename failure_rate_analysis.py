import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TOTAL_RUNS = 588

# All expected parameter values (12 × 7 × 7 = 588)
TEMPERATURES = [0.1, 0.4, 0.6, 0.9, 1.2, 1.4, 1.7, 1.9, 2.2, 2.5, 2.7, 3.0]
TOP_KS       = [20, 50, 80, 110, 140, 170, 200]
TOP_PS       = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]

# Single source of truth: the merged results file used for all analyses
INPUT_FILE = "merged_final_results.csv"

# DV columns per condition
CONDITIONS = {
    "zero_shot": ["Usefulness_zero_shot", "Originality_zero_shot", "Num_Clusters_zero_shot"],
    "one_shot":  ["Usefulness_one_shot",  "Originality_one_shot",  "Num_Clusters_one_shot"],
    "few_shot":  ["Usefulness_few_shot",  "Originality_few_shot",  "Num_Clusters_few_shot"],
}

# ---------------------------------------------------------------------------
# Load data & classify failures
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

# A run is a "complete failure" if ALL three DVs are NaN for that condition.
# A run is a "partial failure" if at least one DV is present but not all three.
for condition, cols in CONDITIONS.items():
    all_nan = df[cols[0]].isna() & df[cols[1]].isna() & df[cols[2]].isna()
    any_nan = df[cols[0]].isna() | df[cols[1]].isna() | df[cols[2]].isna()

    df[f"completely_failed_{condition}"] = all_nan
    df[f"partially_failed_{condition}"]  = any_nan & ~all_nan

# ---------------------------------------------------------------------------
# Helper: build a failure-rate table grouped by a column
# ---------------------------------------------------------------------------
def failure_table(group_col, failure_prefix):
    """Return a DataFrame with failure % per condition, grouped by group_col."""
    rows = []
    for val in sorted(df[group_col].unique()):
        row = {group_col: val}
        for condition in CONDITIONS:
            grp = df[df[group_col] == val]
            col = f"{failure_prefix}_{condition}"
            failed = grp[col].sum()
            total  = len(grp)
            row[f"Failed_{condition}"]       = int(failed)
            row[f"Failed_{condition} (%)"]   = round(failed / total * 100, 2)
        rows.append(row)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Table 1a — Overall completely failed runs
# ---------------------------------------------------------------------------
overall_complete_rows = []
for condition in CONDITIONS:
    failed = df[f"completely_failed_{condition}"].sum()
    overall_complete_rows.append({
        "Condition":        condition,
        "Total Runs":       TOTAL_RUNS,
        "Failed Runs":      int(failed),
        "Failure Rate (%)": round(failed / TOTAL_RUNS * 100, 2),
    })
overall_complete = pd.DataFrame(overall_complete_rows)

# ---------------------------------------------------------------------------
# Table 1b — Overall partially failed runs
# ---------------------------------------------------------------------------
overall_partial_rows = []
for condition in CONDITIONS:
    failed = df[f"partially_failed_{condition}"].sum()
    overall_partial_rows.append({
        "Condition":        condition,
        "Total Runs":       TOTAL_RUNS,
        "Partial Fails":    int(failed),
        "Failure Rate (%)": round(failed / TOTAL_RUNS * 100, 2),
    })
overall_partial = pd.DataFrame(overall_partial_rows)

# ---------------------------------------------------------------------------
# Tables 2-4 for completely failed runs (by Temperature, Top_K, Top_P)
# ---------------------------------------------------------------------------
complete_by_temp = failure_table("Temperature", "completely_failed")
complete_by_topk = failure_table("Top_K",       "completely_failed")
complete_by_topp = failure_table("Top_P",       "completely_failed")

# ---------------------------------------------------------------------------
# Tables 2-4 for partially failed runs (by Temperature, Top_K, Top_P)
# ---------------------------------------------------------------------------
partial_by_temp = failure_table("Temperature", "partially_failed")
partial_by_topk = failure_table("Top_K",       "partially_failed")
partial_by_topp = failure_table("Top_P",       "partially_failed")

# ---------------------------------------------------------------------------
# Print everything
# ---------------------------------------------------------------------------
print("=" * 60)
print("  COMPLETELY FAILED RUNS")
print("  (All three DVs = NaN in merged results)")
print("=" * 60)

print("\n--- Table 1a: Overall ---")
print(overall_complete.to_string(index=False))

print("\n--- Table 2a: By Temperature ---")
print(complete_by_temp.to_string(index=False))

print("\n--- Table 3a: By Top_K ---")
print(complete_by_topk.to_string(index=False))

print("\n--- Table 4a: By Top_P ---")
print(complete_by_topp.to_string(index=False))

print("\n")
print("=" * 60)
print("  PARTIALLY FAILED RUNS  (some DVs present, some NaN)")
print("=" * 60)

print("\n--- Table 1b: Overall ---")
print(overall_partial.to_string(index=False))

print("\n--- Table 2b: By Temperature ---")
print(partial_by_temp.to_string(index=False))

print("\n--- Table 3b: By Top_K ---")
print(partial_by_topk.to_string(index=False))

print("\n--- Table 4b: By Top_P ---")
print(partial_by_topp.to_string(index=False))

# ---------------------------------------------------------------------------
# Save CSVs
# ---------------------------------------------------------------------------
overall_complete.to_csv("complete_failure_overall.csv",          index=False)
complete_by_temp.to_csv("complete_failure_by_temperature.csv",   index=False)
complete_by_topk.to_csv("complete_failure_by_topk.csv",          index=False)
complete_by_topp.to_csv("complete_failure_by_topp.csv",          index=False)

overall_partial.to_csv("partial_failure_overall.csv",            index=False)
partial_by_temp.to_csv("partial_failure_by_temperature.csv",     index=False)
partial_by_topk.to_csv("partial_failure_by_topk.csv",            index=False)
partial_by_topp.to_csv("partial_failure_by_topp.csv",            index=False)

print("\nSaved 8 CSV files:")
print("  complete_failure_overall.csv, complete_failure_by_temperature.csv,")
print("  complete_failure_by_topk.csv, complete_failure_by_topp.csv,")
print("  partial_failure_overall.csv, partial_failure_by_temperature.csv,")
print("  partial_failure_by_topk.csv, partial_failure_by_topp.csv")