import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FILES = {
    "one_shot": {
        "prompted": "one_shot_bias_per_run.csv",
        "baseline": "one_shot_on_zero_shot_bias_per_run.csv",
    },
    "few_shot": {
        "prompted": "few_shot_bias_per_run.csv",
        "baseline": "few_shot_on_zero_shot_bias_per_run.csv",
    },
}

# ---------------------------------------------------------------------------
# Load and clean data
# ---------------------------------------------------------------------------
data = {}
for condition, paths in FILES.items():
    for label, path in paths.items():
        df = pd.read_csv(path)
        df["Bias_CosineSim"] = pd.to_numeric(df["Bias_CosineSim"], errors="coerce")
        df = df.dropna(subset=["Bias_CosineSim"])
        data[f"{condition}_{label}"] = df

# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
print("=" * 70)
print("  ANCHORING BIAS — DESCRIPTIVE STATISTICS")
print("=" * 70)

desc_rows = []
for key, df in data.items():
    series = df["Bias_CosineSim"]
    desc_rows.append({
        "Group":  key,
        "N":      int(len(series)),
        "Mean":   round(series.mean(), 4),
        "Median": round(series.median(), 4),
        "SD":     round(series.std(), 4),
        "Min":    round(series.min(), 4),
        "Max":    round(series.max(), 4),
    })

desc_df = pd.DataFrame(desc_rows)
print()
print(desc_df.to_string(index=False))

# ---------------------------------------------------------------------------
# Mann-Whitney U tests (prompted vs baseline)
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("  ANCHORING BIAS — MANN-WHITNEY U TESTS")
print("=" * 70)

test_rows = []
for condition in FILES:
    prompted = data[f"{condition}_prompted"]["Bias_CosineSim"]
    baseline = data[f"{condition}_baseline"]["Bias_CosineSim"]

    U, p = mannwhitneyu(prompted, baseline, alternative="two-sided")

    # Effect size r = Z / sqrt(N)
    n_total = len(prompted) + len(baseline)
    Z = (U - (len(prompted) * len(baseline)) / 2) / np.sqrt(
        len(prompted) * len(baseline) * (n_total + 1) / 12
    )
    r = Z / np.sqrt(n_total)

    test_rows.append({
        "Condition":      condition,
        "Prompted Mean":  round(prompted.mean(), 4),
        "Baseline Mean":  round(baseline.mean(), 4),
        "N Prompted":     int(len(prompted)),
        "N Baseline":     int(len(baseline)),
        "U":              round(U, 1),
        "Z":              round(Z, 4),
        "p-value":        round(p, 6) if p >= 0.001 else "<.001",
        "Effect r":       round(r, 4),
        "Significant":    "Yes" if p < 0.05 else "No",
    })

test_df = pd.DataFrame(test_rows)
print()
print(test_df.to_string(index=False))

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
desc_df.to_csv("anchoring_bias_descriptives.csv", index=False)
test_df.to_csv("anchoring_bias_mann_whitney.csv", index=False)

print("\nSaved: anchoring_bias_descriptives.csv")
print("Saved: anchoring_bias_mann_whitney.csv")