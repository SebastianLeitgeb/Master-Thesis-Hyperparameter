import pandas as pd
from scipy.stats import kruskal
import scikit_posthocs as sp

df = pd.read_csv("merged_final_results.csv")

conditions = ["zero_shot", "one_shot", "few_shot"]
dvs = ["Usefulness", "Num_Clusters", "Originality"]
comparisons = [
    ("zero_shot", "one_shot"),
    ("zero_shot", "few_shot"),
    ("one_shot", "few_shot"),
]

omnibus_rows = []
posthoc_rows = []

for dv in dvs:
    groups = [df[f"{dv}_{c}"].dropna().values for c in conditions]
    n = sum(len(g) for g in groups)
    k = len(conditions)

    H, p = kruskal(*groups)
    eta2 = (H - k + 1) / (n - k)

    omnibus_rows.append({
        "Variable": dv,
        "H": round(H, 4),
        "p-value": round(p, 4),
        "eta_squared": round(eta2, 4),
        "Significant (p<.05)": "Yes" if p < 0.05 else "No"
    })

    if p < 0.05:
        long = pd.concat([
            pd.DataFrame({"Value": df[f"{dv}_{c}"].dropna(), "Condition": c})
            for c in conditions
        ], ignore_index=True)

        dunn = sp.posthoc_dunn(long, val_col="Value", group_col="Condition", p_adjust="bonferroni")

        for c1, c2 in comparisons:
            p_adj = dunn.loc[c1, c2]
            posthoc_rows.append({
                "Variable": dv,
                "Comparison": f"{c1} vs {c2}",
                "p-value (adjusted)": round(p_adj, 4),
                "Significant (p<.05)": "Yes" if p_adj < 0.05 else "No"
            })

omnibus_df = pd.DataFrame(omnibus_rows)
posthoc_df = pd.DataFrame(posthoc_rows)

print("=== Kruskal-Wallis Omnibus Tests ===")
print(omnibus_df.to_string(index=False))

if not posthoc_df.empty:
    print("\n=== Dunn's Post-Hoc Tests (Bonferroni) ===")
    print(posthoc_df.to_string(index=False))
else:
    print("\nNo significant omnibus tests — post-hoc not run.")

omnibus_df.to_csv("kruskal_wallis_results.csv", index=False)
print("\nSaved: kruskal_wallis_results.csv")

if not posthoc_df.empty:
    posthoc_df.to_csv("dunns_posthoc_results.csv", index=False)
    print("Saved: dunns_posthoc_results.csv")
