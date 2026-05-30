import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

base = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/"

df = pd.read_csv(base + "mean_composite_by_parameter.csv")

parameters  = ['Temperature', 'Top_K', 'Top_P']
param_labels = {'Temperature': 'Temperature', 'Top_K': 'Top-K', 'Top_P': 'Top-P'}
conditions  = ['zero_shot', 'one_shot', 'few_shot']
cond_labels = {'zero_shot': 'Zero-shot', 'one_shot': 'One-shot', 'few_shot': 'Few-shot'}
colors      = {'zero_shot': '#1f77b4', 'one_shot': '#ff7f0e', 'few_shot': '#d62728'}
markers     = {'zero_shot': 'o', 'one_shot': 'o', 'few_shot': 'o'}

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

for ax, param in zip(axes, parameters):
    sub = df[df['Parameter'] == param]

    for cond in conditions:
        data = sub[sub['Condition'] == cond].sort_values('Level')
        x = data['Level'].values
        y = data['Mean_Composite'].values

        x_smooth = np.linspace(x.min(), x.max(), 300)
        y_smooth = PchipInterpolator(x, y)(x_smooth)

        ax.plot(x_smooth, y_smooth, linewidth=2, color=colors[cond], label=cond_labels[cond])
        ax.scatter(x, y, marker='o', s=40, color=colors[cond], zorder=5)

    ax.axhline(0, color='black', linewidth=0.9, linestyle='--')
    ax.set_xlabel(param_labels[param], fontsize=12)
    ax.set_ylabel('Mean Composite', fontsize=12)
    ax.set_xticks(sub['Level'].unique())
    ax.grid(axis='y', linestyle='--', alpha=0.4)

axes[0].legend(fontsize=10, loc='upper left')

plt.tight_layout()
output_path = base + "mean_composite_by_parameter.png"
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
