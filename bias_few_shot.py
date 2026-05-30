"""
One-Shot Prompt Anchoring Bias — Cosine Similarity
───────────────────────────────────────────────────
Compares the one-shot example to each idea's "How_It_Works"
using all-MiniLM-L6-v2 sentence embeddings.
"""

import csv
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT = "zero-shot_results_structured.csv"
OUTPUT = "few_shot_on_zero_shot_bias_per_run.csv"
    
FEW_SHOT_EXAMPLES = [
    "Train an eagle to catch the egg mid-fall",
    "Freeze the egg before dropping it",
    "Drop the egg into a body of water directly below"
]

# ── Parse all How_It_Works descriptions per run ──
runs = []
all_descriptions = []

with open(INPUT, "r", encoding="utf-8", errors="replace") as f:
    f = (line.replace('\x00', '') for line in f)
    reader = csv.DictReader(f)
    for row in reader:
        run = {
            "Run_ID": int(row["Run_ID"]),
            "Top_K": int(row["Top_K"]),
            "Top_P": float(row["Top_P"]),
            "Temperature": float(row["Temperature"]),
            "is_error": "JSON ERROR" in row["Idea_Title"],
            "desc_indices": []
        }

        if not run["is_error"]:
            descs = [d.strip() for d in row["How_It_Works"].split(";") if d.strip()]
            for d in descs:
                run["desc_indices"].append(len(all_descriptions))
                all_descriptions.append(d)

        runs.append(run)

# ── Encode with all-MiniLM-L6-v2 ──
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print(f"Encoding {len(all_descriptions)} descriptions...")
example_embs = model.encode(FEW_SHOT_EXAMPLES)
example_emb = example_embs.mean(axis=0, keepdims=True)  # average all examples into one vector
desc_embs = model.encode(all_descriptions, show_progress_bar=True)

# ── Cosine similarity ──
similarities = np.dot(desc_embs, example_emb.T).flatten() / (
    np.linalg.norm(desc_embs, axis=1) * np.linalg.norm(example_emb)
)

# ── Aggregate per run ──
rows_out = []
for run in runs:
    if run["is_error"]:
        rows_out.append({"Run_ID": run["Run_ID"], "Top_K": run["Top_K"],
                         "Top_P": run["Top_P"], "Temperature": run["Temperature"],
                         "Bias_CosineSim": "ERROR"})
        continue

    sims = [similarities[i] for i in run["desc_indices"]]
    avg_sim = round(float(np.mean(sims)), 6) if sims else 0

    rows_out.append({"Run_ID": run["Run_ID"], "Top_K": run["Top_K"],
                     "Top_P": run["Top_P"], "Temperature": run["Temperature"],
                     "Bias_CosineSim": avg_sim})

with open(OUTPUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["Run_ID", "Top_K", "Top_P", "Temperature", "Bias_CosineSim"])
    writer.writeheader()
    writer.writerows(rows_out)

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

