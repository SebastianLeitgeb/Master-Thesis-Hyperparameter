import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

base = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/"

df = pd.read_csv(base + "ols_coefficients.csv")

df = df[df['Predictor'].isin(['Temperature', 'Top_P'])]
df = df[df['DV'].isin(['Usefulness', 'Originality', 'Num_Clusters'])]

df['SE_Beta'] = df['Beta'].abs() / df['t'].abs()
df['CI_low']  = df['Beta'] - 1.96 * df['SE_Beta']
df['CI_high'] = df['Beta'] + 1.96 * df['SE_Beta']

dvs        = ['Usefulness', 'Originality', 'Num_Clusters']
dv_labels  = {'Usefulness': 'Usefulness', 'Originality': 'Originality', 'Num_Clusters': 'Num. Clusters'}
conditions = ['zero_shot', 'one_shot', 'few_shot']
cond_labels = {'zero_shot': 'Zero-shot', 'one_shot': 'One-shot', 'few_shot': 'Few-shot'}
colors     = {'zero_shot': '#1f77b4', 'one_shot': '#ff7f0e', 'few_shot': '#d62728'}
predictors = ['Temperature', 'Top_P']
pred_labels = {'Temperature': 'Temperature', 'Top_P': 'Top-P'}
offsets    = [-0.22, 0.0, 0.22]

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

for ax, dv in zip(axes, dvs):
    sub = df[df['DV'] == dv]

    for pi, pred in enumerate(predictors):
        y_center = len(predictors) - 1 - pi  # Temperature=1, Top_P=0

        for ci, cond in enumerate(conditions):
            row = sub[(sub['Predictor'] == pred) & (sub['Condition'] == cond)]
            if row.empty:
                continue
            row = row.iloc[0]
            y = y_center + offsets[ci]
            sig = row['Significant (p<.05)'] == 'Yes'

            ax.errorbar(
                row['Beta'], y,
                xerr=[[row['Beta'] - row['CI_low']], [row['CI_high'] - row['Beta']]],
                fmt='o',
                color=colors[cond],
                markerfacecolor=colors[cond] if sig else 'white',
                markeredgecolor=colors[cond],
                markeredgewidth=1.8,
                markersize=8,
                capsize=3,
                linewidth=1.5,
                elinewidth=1.3,
            )

    ax.axvline(0, color='black', linewidth=0.9, linestyle='--')
    ax.set_yticks([0, 1])
    ax.set_yticklabels([pred_labels[p] for p in reversed(predictors)], fontsize=12)
    ax.set_title(dv_labels[dv], fontsize=13, pad=10)
    ax.set_ylim(-0.6, 1.6)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.set_xlabel('Standardized β', fontsize=11)

legend_handles = [
    mlines.Line2D([0], [0], marker='o', color='w',
                  markerfacecolor=colors[c], markeredgecolor=colors[c],
                  markersize=9, label=cond_labels[c])
    for c in conditions
] + [
    mlines.Line2D([0], [0], marker='o', color='w',
                  markerfacecolor='#555', markeredgecolor='#555',
                  markersize=9, label='p < .05 (filled)'),
    mlines.Line2D([0], [0], marker='o', color='w',
                  markerfacecolor='white', markeredgecolor='#555',
                  markersize=9, label='n.s. (open)'),
]
fig.legend(handles=legend_handles, fontsize=10, loc='lower center',
           ncol=5, framealpha=0.9, bbox_to_anchor=(0.5, -0.08))

plt.tight_layout()
output_path = base + "coef_plot_by_dv.png"
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
