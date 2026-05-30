import pandas as pd
import numpy as np

df = pd.read_csv("merged_final_results.csv")

conditions = ["zero_shot", "one_shot", "few_shot"]
ivs = ["Temperature", "Top_K", "Top_P"]
display_cols = ["Temperature", "Top_K", "Top_P"]

full_results = df[ivs].copy()

for condition in conditions:
    u_col  = f"Usefulness_{condition}"
    nc_col = f"Num_Clusters_{condition}"
    or_col = f"Originality_{condition}"

    sub = df[[*ivs, u_col, nc_col, or_col]].dropna()

    for col in [u_col, nc_col, or_col]:
        sub[f"z_{col}"] = (sub[col] - sub[col].mean()) / sub[col].std()

    sub[f"Composite_{condition}"] = sub[[f"z_{u_col}", f"z_{nc_col}", f"z_{or_col}"]].mean(axis=1)

    print(f"\n{'='*70}")
    print(f"CONDITION: {condition.upper()}")
    print(f"{'='*70}")

    # Top 10 by composite
    top10 = sub.sort_values(f"Composite_{condition}", ascending=False).head(10).copy()
    top10.insert(0, "Rank", range(1, 11))
    top10_display = top10[["Rank", "Temperature", "Top_K", "Top_P",
                            u_col, nc_col, or_col, f"Composite_{condition}"]].rename(columns={
        u_col: "Usefulness", nc_col: "Num_Clusters", or_col: "Originality",
        f"Composite_{condition}": "Composite"
    })
    print(f"\n--- Top 10 by Composite Score ---")
    print(top10_display.to_string(index=False))
    top10_display.to_csv(f"sweet_spot_top10_{condition}.csv", index=False)

    # Top 10 by individual DVs
    for dv_col, dv_label in [(u_col, "Usefulness"), (nc_col, "Num_Clusters"), (or_col, "Originality")]:
        top_ind = sub.sort_values(dv_col, ascending=False).head(10).copy()
        top_ind.insert(0, "Rank", range(1, 11))
        top_ind_display = top_ind[["Rank", "Temperature", "Top_K", "Top_P",
                                    u_col, nc_col, or_col, f"Composite_{condition}"]].rename(columns={
            u_col: "Usefulness", nc_col: "Num_Clusters", or_col: "Originality",
            f"Composite_{condition}": "Composite"
        })
        print(f"\n--- Top 10 by {dv_label} ---")
        print(top_ind_display.to_string(index=False))

    # Mean composite by each IV
    for iv in ivs:
        grouped = sub.groupby(iv)[f"Composite_{condition}"].mean().reset_index()
        grouped.columns = [iv, "Mean Composite"]
        grouped["Mean Composite"] = grouped["Mean Composite"].round(4)
        print(f"\n--- Mean Composite by {iv} ---")
        print(grouped.to_string(index=False))

    # Merge composite back for full export
    full_results = full_results.merge(
        sub[[*ivs, u_col, nc_col, or_col, f"Composite_{condition}"]],
        on=ivs, how="left"
    )

full_results.to_csv("sweet_spot_full_results.csv", index=False)
print("\nSaved: sweet_spot_full_results.csv")
print("Saved: sweet_spot_top10_zero_shot.csv, sweet_spot_top10_one_shot.csv, sweet_spot_top10_few_shot.csv")
