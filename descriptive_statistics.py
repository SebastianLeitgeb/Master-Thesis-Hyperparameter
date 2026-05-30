import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_FILE = "merged_final_results.csv"

CONDITIONS = {
    "zero_shot": {
        "Usefulness":    "Usefulness_zero_shot",
        "Originality":   "Originality_zero_shot",
        "Num_Clusters":  "Num_Clusters_zero_shot",
    },
    "one_shot": {
        "Usefulness":    "Usefulness_one_shot",
        "Originality":   "Originality_one_shot",
        "Num_Clusters":  "Num_Clusters_one_shot",
    },
    "few_shot": {
        "Usefulness":    "Usefulness_few_shot",
        "Originality":   "Originality_few_shot",
        "Num_Clusters":  "Num_Clusters_few_shot",
    },
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

# ---------------------------------------------------------------------------
# Compute descriptive statistics
# ---------------------------------------------------------------------------
rows = []

for condition, dvs in CONDITIONS.items():
    for dv_label, col_name in dvs.items():
        series = df[col_name].dropna()
        rows.append({
            "Condition":  condition,
            "Variable":   dv_label,
            "N":          int(len(series)),
            "Mean":       round(series.mean(), 2),
            "Median":     round(series.median(), 2),
            "SD":         round(series.std(), 2),
            "Min":        round(series.min(), 2),
            "Max":        round(series.max(), 2),
        })

result = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------------
print("=" * 75)
print("  DESCRIPTIVE STATISTICS PER CONDITION PER DEPENDENT VARIABLE")
print("  Source:", INPUT_FILE)
print("=" * 75)
print()
print(result.to_string(index=False))

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
result.to_csv("descriptive_statistics.csv", index=False)
print("\nSaved: descriptive_statistics.csv")