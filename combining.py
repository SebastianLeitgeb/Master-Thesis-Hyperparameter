import csv

# --- File paths ---
USEFULNESS_FILE = "zero_shot_usefulness_alle.csv"
CLUSTERING_FILE = "zero-shot_flexibility.csv"
COSINE_FILE = "zero-shot_originality.csv"
OUTPUT_FILE = "zero_shot_final_result.csv"

# Usefulness: header row, ID is col 0, Mean_Value is the mean across all raters
usefulness = {}
with open(USEFULNESS_FILE) as f:
    for row in csv.DictReader(f):
        usefulness[row["ID"].strip()] = row["Mean_Value"]

# Clustering: header row, need Num_Clusters + parameters
clusters = {}
params = {}
with open(CLUSTERING_FILE) as f:
    for row in csv.DictReader(f):
        rid = row["Run_ID"].strip()
        clusters[rid] = row["Num_Clusters"]
        params[rid] = (row["Top_K"], row["Top_P"], row["Temperature"])

# Cosine similarity: header row, need Originality
originality = {}
with open(COSINE_FILE) as f:
    for row in csv.DictReader(f):
        originality[row["Run_ID"].strip()] = row["Originality"]

# Combine on shared IDs
all_ids = sorted(
    usefulness.keys() & clusters.keys() & originality.keys(),
    key=lambda x: int(x),
)

with open(OUTPUT_FILE, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ID", "Top_K", "Top_P", "Temperature", "Usefulness", "Num_Clusters", "Originality"])
    for rid in all_ids:
        top_k, top_p, temp = params[rid]
        w.writerow([rid, top_k, top_p, temp, usefulness[rid], clusters[rid], originality[rid]])

print(f"Done – {len(all_ids)} rows written to {OUTPUT_FILE}")