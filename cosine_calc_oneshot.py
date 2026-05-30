import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations

# ── CONFIG ──────────────────────────────────────────────────────────
CSV_PATH = "zero-shot_results_structured.csv"
TEXT_COL = "How_It_Works"
# Change GROUP_COL to whatever column(s) define a "set" of ideas.
# If your sets are defined by a single column:
GROUP_COL = "Run_ID"
# If sets are defined by multiple columns (e.g. Top_K + Top_P), use a list:
# GROUP_COL = ["Top_K", "Top_P"]
OUTPUT_PATH = "zero-shot_originality.csv"
MODEL_NAME = "all-MiniLM-L6-v2"  # fast & good; swap for another if needed
# ────────────────────────────────────────────────────────────────────

print("Loading model...")
model = SentenceTransformer(MODEL_NAME)

print("Reading CSV...")
df = pd.read_csv(CSV_PATH)

print("Splitting semicolon-separated ideas...")
df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)
# Explode each row into one row per idea
df["_ideas"] = df[TEXT_COL].apply(lambda x: [s.strip() for s in x.split(";") if s.strip()])
df = df.explode("_ideas").reset_index(drop=True)
df[TEXT_COL] = df["_ideas"]

print("Encoding all ideas...")
embeddings = model.encode(df[TEXT_COL].tolist(), show_progress_bar=True, batch_size=64)
df["_emb_idx"] = range(len(df))

results = []

groups = df.groupby(GROUP_COL)
print(f"Computing cosine similarity for {len(groups)} groups...")

for group_key, group_df in groups:
    idxs = group_df["_emb_idx"].tolist()[:10]  # cap at 10 ideas

    if len(idxs) < 2:
        results.append({
            "group": group_key,
            "mean_cosine_sim": np.nan,
            "min_cosine_sim": np.nan,
            "max_cosine_sim": np.nan,
        })
        continue

    group_embs = embeddings[idxs]
    sim_matrix = cosine_similarity(group_embs)

    # Extract upper triangle (all unique pairs, excluding self-similarity)
    triu_indices = np.triu_indices(len(idxs), k=1)
    pairwise_sims = sim_matrix[triu_indices]

    results.append({
        "group": group_key,
        "mean_cosine_sim": float(np.mean(pairwise_sims)),
        "min_cosine_sim": float(np.min(pairwise_sims)),
        "max_cosine_sim": float(np.max(pairwise_sims)),
    })

results_df = pd.DataFrame(results)

# If grouped by multiple columns, split the tuple back out
if isinstance(GROUP_COL, list):
    for i, col in enumerate(GROUP_COL):
        results_df[col] = results_df["group"].apply(lambda x: x[i])
    results_df.drop(columns="group", inplace=True)
else:
    results_df.rename(columns={"group": GROUP_COL}, inplace=True)

results_df["Originality"] = (100 -(results_df["mean_cosine_sim"] + 1) / 2 * 100).round().astype("Int64")
results_df["Originality"] = (100- (results_df["mean_cosine_sim"] + 1) / 2 * 100).round().astype("Int64")
results_df.to_csv(OUTPUT_PATH, index=False)
print(f"Done! Results saved to {OUTPUT_PATH}")
print(results_df.head(10))