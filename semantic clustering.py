import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# === CONFIGURATION ===
INPUT_FILE = 'zero-shot_results_structured.csv'
OUTPUT_FILE = 'clustering_analysis_per_run.csv'
MODEL_NAME = 'all-MiniLM-L6-v2'
SIMILARITY_THRESHOLD = 0.28

print("Loading model...")
model = SentenceTransformer(MODEL_NAME)

df = pd.read_csv(INPUT_FILE)
results = []

for _, row in df.iterrows():
    run_id = row['Run_ID']
    ideas = [s.strip() for s in row['How_It_Works'].split('; ') if s.strip()][:10]

    if len(ideas) < 3:
        results.append({
            'Run_ID': run_id, 'Top_K': row['Top_K'], 'Top_P': row['Top_P'],
            'Temperature': row['Temperature'], 'Num_Ideas': len(ideas),
            'Avg_Cosine_Similarity': None, 'Num_Clusters': None,
            'Cluster_Sizes': None, 'Num_Singletons': None, 'Silhouette_Score': None
        })
        continue

    # Encode with sentence transformer
    embeddings = model.encode(ideas)
    sim_matrix = cosine_similarity(embeddings)

    n = len(ideas)
    pair_sims = [sim_matrix[i, j] for i in range(n) for j in range(i + 1, n)]
    avg_cos = round(float(np.mean(pair_sims)), 4)

    # Distance matrix for clustering
    dist_matrix = np.clip(1 - sim_matrix, 0, None)
    np.fill_diagonal(dist_matrix, 0)

    # Agglomerative clustering
    clustering = AgglomerativeClustering(
        n_clusters=None, distance_threshold=SIMILARITY_THRESHOLD,
        metric='precomputed', linkage='average'
    )
    labels = clustering.fit_predict(dist_matrix)

    num_clusters = len(set(labels))
    cluster_sizes = sorted(np.bincount(labels).tolist(), reverse=True)
    num_singletons = cluster_sizes.count(1)

    # Silhouette score
    if 2 <= num_clusters < n:
        sil = round(float(silhouette_score(dist_matrix, labels, metric='precomputed')), 4)
    else:
        sil = None

    results.append({
        'Run_ID': run_id, 'Top_K': row['Top_K'], 'Top_P': row['Top_P'],
        'Temperature': row['Temperature'], 'Num_Ideas': n,
        'Avg_Cosine_Similarity': avg_cos, 'Num_Clusters': num_clusters,
        'Cluster_Sizes': str(cluster_sizes), 'Num_Singletons': num_singletons,
        'Silhouette_Score': sil
    })

    if run_id % 50 == 0:
        print(f"Processed Run_ID {run_id}")

out = pd.DataFrame(results)
out.to_csv(OUTPUT_FILE, index=False)

print(f"\nDone! {len(out)} runs saved to {OUTPUT_FILE}")
print(f"SIMILARITY_THRESHOLD = {SIMILARITY_THRESHOLD}\n")
selected = out[out['Run_ID'].isin([8, 211, 444, 529])]
print(selected[['Run_ID', 'Avg_Cosine_Similarity', 'Num_Clusters', 'Cluster_Sizes',
                'Num_Singletons', 'Silhouette_Score']].to_string(index=False))