import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

base = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/gesamt ergebnisse/"

df = pd.read_csv(base + "merged_final_results.csv")

conditions = ["zero_shot", "one_shot", "few_shot"]
dvs = ["Usefulness", "Originality", "Num_Clusters"]
dv_labels = {"Usefulness": "Usefulness", "Originality": "Originality", "Num_Clusters": "Num. Clusters"}
condition_labels = {"zero_shot": "Zero-shot", "one_shot": "One-shot", "few_shot": "Few-shot"}

colors = {"zero_shot": "#1f77b4", "one_shot": "#ff7f0e", "few_shot": "#d62728"}

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax, dv in zip(axes, dvs):
    data_by_condition = []
    for cond in conditions:
        col = f"{dv}_{cond}"
        vals = df[col].dropna().values
        data_by_condition.append(vals)

    bp = ax.boxplot(
        data_by_condition,
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker='o', markersize=3, linestyle='none', alpha=0.4),
    )

    for patch, cond in zip(bp['boxes'], conditions):
        patch.set_facecolor(colors[cond])
        patch.set_alpha(0.7)

    ax.set_title(dv_labels[dv], fontsize=13, pad=10)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([condition_labels[c] for c in conditions], fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
output_path = base + "boxplot_by_condition.png"
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
