import csv
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

csv_path = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/complete_failure_by_topp.csv"

top_p, zero_shot, few_shot = [], [], []
with open(csv_path) as f:
    for row in csv.DictReader(f):
        top_p.append(float(row['Top_P']))
        zero_shot.append(float(row['Failed_zero_shot (%)']))
        few_shot.append(float(row['Failed_few_shot (%)']))

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(top_p, zero_shot, marker='o', linewidth=2, label='Zero-shot', color='#1f77b4')
ax.plot(top_p, few_shot,  marker='s', linewidth=2, label='Few-shot',  color='#d62728')



ax.set_xlabel('Top P', fontsize=12)
ax.set_ylabel('%', fontsize=12)
ax.set_xticks(top_p)
ax.set_xlim(0.0, 1.1)
ax.set_ylim(0, 60)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))



ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
output_path = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/complete_failure_by_topp.png"
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
