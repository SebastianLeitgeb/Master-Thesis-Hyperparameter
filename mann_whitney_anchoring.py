import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu


def load_bias(path):
    df = pd.read_csv(path)
    df = df[df["Bias_CosineSim"] != "ERROR"]
    return df["Bias_CosineSim"].astype(float).dropna().values


one_shot        = load_bias("one_shot_bias_per_run.csv")
one_shot_zero   = load_bias("one_shot_on_zero_shot_bias_per_run.csv")
few_shot        = load_bias("few_shot_bias_per_run.csv")
few_shot_zero   = load_bias("few_shot_on_zero_shot_bias_per_run.csv")

tests = [
    ("One-shot example", "Prompted (one-shot)", one_shot, "Zero-shot ideas", one_shot_zero),
    ("Few-shot examples", "Prompted (few-shot)", few_shot, "Zero-shot ideas", few_shot_zero),
]

rows = []

for test_name, g1_label, g1, g2_label, g2 in tests:
    U, p = mannwhitneyu(g1, g2, alternative="two-sided")
    n1, n2 = len(g1), len(g2)
    r = 1 - (2 * U) / (n1 * n2)

    rows.append({
        "Test": test_name,
        "Group 1": g1_label,
        "G1 Mean (SD)": f"{np.mean(g1):.4f} ({np.std(g1):.4f})",
        "Group 2": g2_label,
        "G2 Mean (SD)": f"{np.mean(g2):.4f} ({np.std(g2):.4f})",
        "N1": n1,
        "N2": n2,
        "U": round(U, 2),
        "p-value": round(p, 4),
        "Effect Size r": round(r, 4),
        "Significant (p<.05)": "Yes" if p < 0.05 else "No"
    })

results = pd.DataFrame(rows)

print("=== Mann-Whitney U Tests: Anchoring Bias ===")
print(results.to_string(index=False))

results.to_csv("mann_whitney_anchoring_results.csv", index=False)
print("\nSaved: mann_whitney_anchoring_results.csv")
