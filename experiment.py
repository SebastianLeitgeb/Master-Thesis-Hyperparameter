import ollama
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# --- CONFIGURATION ---^
MODEL = "gpt-oss:120b-cloud"
OUTPUT_FILE = "zero-shot_results_structured_seedtes2.csv"
SIMILARITY_FILE = "zero-shot_similarity_matrix_seedtest2.csv"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_WORKERS = 6  # Number of parallel <API calls (adjust based on rate limits)

# Base options
BASE_OPTIONS = {
    "seed": 4321,
}

# Parameter ranges for experimentation
TOP_K_VALUES = [20, 50, 80, 110, 140, 170, 200]
TOP_P_VALUES = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
TEMPERATURE_VALUES = [0.1, 0.4, 0.6, 0.9, 1.2, 1.4, 1.7, 1.9, 2.2, 2.5, 2.7, 3.0]

# 1. Update Prompt to strictly request JSON
# We ask for a specific schema so we can extract it easily later.
system_instruction = "You are a creative API that outputs data in JSON format."
user_prompt = """
Create 10 unique and new ideas to ensure that a hen's egg dropped from a height of 10m does not break.

Return ONLY a valid JSON array with exactly 10 objects, no extra text. Use this exact format:
[
  {
    "idea_number": 1,
    "idea_title": "Short name of the idea",
    "how_it_works": "A brief explanation of how it works"
  },
  ...
]
"""

def run_single_experiment(run_id, top_k, top_p, temperature, total_runs):
    """Run a single experiment with given parameters."""
    options = BASE_OPTIONS.copy()
    options["top_k"] = top_k
    options["top_p"] = top_p
    options["temperature"] = temperature

    print(f"RUN {run_id}/{total_runs} | K={top_k} | P={top_p} | T={temperature} | ", end="", flush=True)

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            options=options,
            format="json",
            stream=False
        )

        full_response = response["message"]["content"]
        data = json.loads(full_response)

        # Handle both array and single-object responses
        ideas = data if isinstance(data, list) else [data]
        print(f"Got: {len(ideas)} ideas")

        return {
            "Run_ID": run_id,
            "Top_K": top_k,
            "Top_P": top_p,
            "Temperature": temperature,
            "Idea_Title": "; ".join(str(i.get("idea_title", "")) for i in ideas),
            "How_It_Works": "; ".join(str(i.get("how_it_works", "")) for i in ideas),
            "Raw_JSON": full_response
        }

    except json.JSONDecodeError:
        print("Failed to parse JSON")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return {
            "Run_ID": run_id,
            "Top_K": top_k,
            "Top_P": top_p,
            "Temperature": temperature,
            "Idea_Title": "ERROR",
            "How_It_Works": str(e),
            "Raw_JSON": str(e)
        }

def main():
    print(f"Model: {MODEL}")
    print(f"Max parallel workers: {MAX_WORKERS}")
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    # Generate all parameter combinations
    total_runs = len(TOP_K_VALUES) * len(TOP_P_VALUES) * len(TEMPERATURE_VALUES)
    print(f"Total runs: {total_runs}")

    start_time = time.time()

    # Create list of all experiments to run
    experiments = []
    run_id = 0
    for top_k in TOP_K_VALUES:
        for top_p in TOP_P_VALUES:
            for temperature in TEMPERATURE_VALUES:
                run_id += 1
                experiments.append((run_id, top_k, top_p, temperature, total_runs))

    # Run experiments in parallel
    results_data = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_params = {
            executor.submit(run_single_experiment, *params): params
            for params in experiments
        }

        # Collect results as they complete
        for future in as_completed(future_to_params):
            try:
                result = future.result()
                if result is not None:
                    results_data.append(result)
            except Exception as e:
                params = future_to_params[future]
                print(f"Experiment {params[0]} failed: {e}")

    elapsed_time = time.time() - start_time
    print(f"\nCompleted {len(results_data)} runs in {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")

    # --- CSV EXPORT ---
    if results_data:
        df = pd.DataFrame(results_data)
        # Sort by Run_ID to maintain correct order (parallel execution may complete out of order)
        df = df.sort_values('Run_ID')
        # Reorder columns for readability
        df = df[["Run_ID", "Top_K", "Top_P", "Temperature", "Idea_Title", "How_It_Works", "Raw_JSON"]]
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"Success! Saved {len(df)} rows to '{OUTPUT_FILE}'")

        # --- COSINE SIMILARITY MATRIX ---
        print(f"\nCalculating cosine similarity matrix...")

        # Extract text for comparison (combine title + explanation)
        texts = []
        for _, row in df.iterrows():
            # Combine idea_title and how_it_works for more complete comparison
            title = row['Idea_Title'] if pd.notna(row['Idea_Title']) else ""
            how = row['How_It_Works'] if pd.notna(row['How_It_Works']) else ""
            combined_text = f"{title}. {how}".strip()
            texts.append(combined_text)

        # Generate embeddings
        embeddings = embedding_model.encode(texts)

        # Calculate cosine similarity matrix
        similarity_matrix = cosine_similarity(embeddings)

        # Print formatted similarity matrix to console
        print("\nCosine Similarity Matrix:")
        print("-" * 100)
        for i in range(len(texts)):
            row = ["{:.3f}".format(x) for x in similarity_matrix[i]]
            run_id = df.iloc[i]['Run_ID']
            top_k = df.iloc[i]['Top_K']
            top_p = df.iloc[i]['Top_P']
            temp = df.iloc[i]['Temperature']
            print(f"Run {run_id:3d} (K={top_k}, P={top_p}, T={temp}): {' '.join(row[:10])}...")  # Show first 10 for readability
        print("-" * 100)

        # Create DataFrame with Run_ID as index and columns
        similarity_df = pd.DataFrame(
            similarity_matrix,
            index=df['Run_ID'],
            columns=df['Run_ID']
        )

        # Save similarity matrix
        similarity_df.to_csv(SIMILARITY_FILE)
        print(f"\nSaved similarity matrix to '{SIMILARITY_FILE}'")

        # Print some statistics
        # Get upper triangle (excluding diagonal) for unique pairs
        upper_triangle = np.triu(similarity_matrix, k=1)
        non_zero_similarities = upper_triangle[upper_triangle > 0]

        if len(non_zero_similarities) > 0:
            print(f"\nSimilarity Statistics:")
            print(f"  Mean similarity: {non_zero_similarities.mean():.3f}")
            print(f"  Min similarity: {non_zero_similarities.min():.3f}")
            print(f"  Max similarity: {non_zero_similarities.max():.3f}")
            print(f"  Std deviation: {non_zero_similarities.std():.3f}")
    else:
        print("No data was collected.")

if __name__ == "__main__":
    main()