import pandas as pd
from scipy.stats import shapiro

df = pd.read_csv("merged_final_results.csv")

conditions = ["zero_shot", "one_shot", "few_shot"]
dvs = ["Usefulness", "Num_Clusters", "Originality"]

rows = []

for condition in conditions:
    for dv in dvs:
        col = f"{dv}_{condition}"
        data = df[col].dropna()
        w, p = shapiro(data)
        rows.append({
            "Condition": condition,
            "Variable": dv,
            "N": len(data),
            "W": round(w, 4),
            "p-value": round(p, 4),
            "Normal (α=.05)": "Yes" if p > 0.05 else "No"
        })

results = pd.DataFrame(rows)

print(results.to_string(index=False))

results.to_csv("shapiro_wilk_results.csv", index=False)
print("\nSaved: shapiro_wilk_results.csv")
