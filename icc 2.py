import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import pingouin as pg

# Load your data
df = pd.read_csv("one_shot_usefulness_alle.csv")

# ── 1. ICC(3,k) ──────────────────────────────────────────────
icc_long = pd.melt(
    df,
    id_vars=["ID"],
    value_vars=["GPT_Value", "Gemini_Value", "Claude_Value"],
    var_name="rater",
    value_name="score"
)

icc_results = pg.intraclass_corr(
    data=icc_long,
    targets="ID",
    raters="rater",
    ratings="score",
    nan_policy="omit"
)
print(icc_results)
# → Look for the row where Type == "ICC3k"

# ── 2. Pairwise Pearson correlations ─────────────────────────
pairs = [("GPT_Value", "Gemini_Value"),
         ("GPT_Value", "Claude_Value"),
         ("Gemini_Value", "Claude_Value")]

df_clean = df[["GPT_Value", "Gemini_Value", "Claude_Value"]].dropna()
for a, b in pairs:
    r, p = pearsonr(df_clean[a], df_clean[b])
    print(f"{a} ↔ {b}: r = {r:.3f}, p = {p:.4e}")

# ── 3. Mean SD per idea ─────────────────────────────────────
scores = df[["GPT_Value", "Gemini_Value", "Claude_Value"]]
df["idea_sd"] = scores.std(axis=1)
print(f"Mean SD across ideas: {df['idea_sd'].mean():.2f}")
print(f"Median SD across ideas: {df['idea_sd'].median():.2f}")

# ── 4. Systematic bias (mean score per model) ────────────────
for col in ["GPT_Value", "Gemini_Value", "Claude_Value"]:
    print(f"{col} mean: {df[col].mean():.2f}")