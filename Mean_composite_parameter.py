import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_FILE = "sweet_spot_full_results.csv"

CONDITIONS = ["zero_shot", "one_shot", "few_shot"]
PARAMETERS = ["Temperature", "Top_K", "Top_P"]

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

# ---------------------------------------------------------------------------
# Compute mean composite by parameter level per condition
# ---------------------------------------------------------------------------
all_rows = []

for param in PARAMETERS:
    for condition in CONDITIONS:
        comp_col = f"Composite_{condition}"
        grouped = df.groupby(param)[comp_col].agg(["mean", "count"]).reset_index()
        grouped.columns = ["Level", "Mean_Composite", "N"]  # <-- common name
        grouped["Condition"] = condition
        grouped["Parameter"] = param
        grouped["Mean_Composite"] = grouped["Mean_Composite"].round(4)
        all_rows.append(grouped)

result = pd.concat(all_rows, ignore_index=True)
result = result[["Parameter", "Level", "Condition", "Mean_Composite", "N"]]
# ---------------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------------
for param in PARAMETERS:
    print(f"\n{'=' * 60}")
    print(f"  MEAN COMPOSITE BY {param.upper()}")
    print(f"{'=' * 60}")
    
    subset = df[[param]].drop_duplicates().sort_values(param)
    
    header = f"{'Level':>8}"
    for condition in CONDITIONS:
        header += f"  {condition:>12}"
    print(header)
    
    for val in subset[param]:
        row = f"{val:>8}"
        for condition in CONDITIONS:
            comp_col = f"Composite_{condition}"
            mean = df[df[param] == val][comp_col].mean()
            row += f"  {mean:>12.4f}"
        print(row)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
result.to_csv("mean_composite_by_parameter2.csv", index=False)
print(f"\nSaved: mean_composite_by_parameter2.csv")