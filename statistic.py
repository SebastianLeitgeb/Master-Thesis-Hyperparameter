import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("combined.csv")
df['Top_P'] = df['Top_P'].round(2)
df['Top_K'] = df['Top_K'].astype(int)

all_top_p = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
all_top_k = [20, 50, 80, 110, 140, 170, 200]

temperatures = sorted(df['Temperature'].unique())

for temp in temperatures:
    subset = df[df['Temperature'] == temp]

    pivot_data = subset.pivot_table(index='Top_P', columns='Top_K',
                                    values='Num_Clusters', aggfunc='mean')
    pivot_data = pivot_data.reindex(index=all_top_p, columns=all_top_k)
    pivot_data = pivot_data.sort_index(ascending=False)

    pivot_ids = subset.pivot_table(index='Top_P', columns='Top_K',
                                   values='ID', aggfunc=lambda x: ', '.join(x.astype(str)))
    pivot_ids = pivot_ids.reindex(index=all_top_p, columns=all_top_k)
    pivot_ids = pivot_ids.sort_index(ascending=False)

    # Build combined annotation: "62.3\n#42"
    annot = pivot_data.copy().astype(object)
    for r in pivot_data.index:
        for c in pivot_data.columns:
            val = pivot_data.loc[r, c]
            rid = pivot_ids.loc[r, c] if r in pivot_ids.index and c in pivot_ids.columns else ''
            if pd.isna(val):
                annot.loc[r, c] = ''
            else:
                annot.loc[r, c] = f'{val:.1f}\n#{rid}'

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(pivot_data, cmap='viridis', cbar=True,
                annot=annot, fmt='', ax=ax)
    ax.set_xlabel("Top-K")
    ax.set_ylabel("Top-P")
    mean_clusters = subset['Num_Clusters'].mean()
    ax.set_title(f'Num Clusters — Temperature: {temp}  |  Mean: {mean_clusters:.1f}', fontsize=14, fontweight='bold')

    fname = f'heatmap_clusters_temp_{str(temp).replace(".", "_")}.png'
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")

print("Done!")
