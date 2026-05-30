import pandas as pd
import numpy as np
import statsmodels.api as sm

merged = pd.read_csv("merged_final_results.csv")

def load_bias(path):
    df = pd.read_csv(path)
    df = df[df["Bias_CosineSim"] != "ERROR"].copy()
    df["Bias_CosineSim"] = df["Bias_CosineSim"].astype(float)
    return df

one_shot_bias = load_bias("one_shot_bias_per_run.csv")
few_shot_bias = load_bias("few_shot_bias_per_run.csv")

ivs = ["Temperature", "Top_K", "Top_P"]

models = [
    ("zero_shot",  "Usefulness",     merged,        "Usefulness_zero_shot"),
    ("zero_shot",  "Num_Clusters",   merged,        "Num_Clusters_zero_shot"),
    ("zero_shot",  "Originality",    merged,        "Originality_zero_shot"),
    ("one_shot",   "Usefulness",     merged,        "Usefulness_one_shot"),
    ("one_shot",   "Num_Clusters",   merged,        "Num_Clusters_one_shot"),
    ("one_shot",   "Originality",    merged,        "Originality_one_shot"),
    ("few_shot",   "Usefulness",     merged,        "Usefulness_few_shot"),
    ("few_shot",   "Num_Clusters",   merged,        "Num_Clusters_few_shot"),
    ("few_shot",   "Originality",    merged,        "Originality_few_shot"),
    ("one_shot",   "Bias_CosineSim", one_shot_bias, "Bias_CosineSim"),
    ("few_shot",   "Bias_CosineSim", few_shot_bias, "Bias_CosineSim"),
]

summary_rows = []
coef_rows = []

for condition, dv_label, df, dv_col in models:
    data = df[ivs + [dv_col]].dropna()

    X = sm.add_constant(data[ivs])
    y = data[dv_col]

    result = sm.OLS(y, X).fit(cov_type="HC3")

    sd_y = y.std()

    summary_rows.append({
        "Condition":   condition,
        "DV":          dv_label,
        "R2":          round(result.rsquared, 4),
        "Adj_R2":      round(result.rsquared_adj, 4),
        "F-stat":      round(result.fvalue, 4),
        "F p-value":   round(result.f_pvalue, 4),
        "N":           int(result.nobs),
    })

    for iv in ivs:
        b    = result.params[iv]
        se   = result.bse[iv]
        t    = result.tvalues[iv]
        p    = result.pvalues[iv]
        sd_x = data[iv].std()
        beta = b * (sd_x / sd_y) if sd_y != 0 else np.nan

        coef_rows.append({
            "Condition":        condition,
            "DV":               dv_label,
            "Predictor":        iv,
            "B":                round(b, 4),
            "Beta":             round(beta, 4),
            "SE (HC3)":         round(se, 4),
            "t":                round(t, 4),
            "p-value":          round(p, 4),
            "Significant (p<.05)": "Yes" if p < 0.05 else "No",
        })

summary_df = pd.DataFrame(summary_rows)
coef_df    = pd.DataFrame(coef_rows)

print("=== Model Summary ===")
print(summary_df.to_string(index=False))

print("\n=== Coefficients ===")
print(coef_df.to_string(index=False))

summary_df.to_csv("ols_model_summary.csv", index=False)
coef_df.to_csv("ols_coefficients.csv", index=False)
print("\nSaved: ols_model_summary.csv, ols_coefficients.csv")
