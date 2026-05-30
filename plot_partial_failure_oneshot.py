import csv
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

base = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/"

def read_oneshot(path, key_col):
    levels, values = [], []
    with open(path) as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            levels.append(i)
            values.append(float(row['Failed_one_shot (%)']))
    return levels, values

temp_levels, temp_vals = read_oneshot(base + 'partial_failure_by_temperature.csv', 'Temperature')
topp_levels, topp_vals = read_oneshot(base + 'partial_failure_by_topp.csv', 'Top_P')

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(temp_levels, temp_vals, marker='o', linewidth=2, label='Temperature (one-shot)', color='#1f77b4')
ax.plot(topp_levels, topp_vals, marker='s', linewidth=2, label='Top-P (one-shot)',       color='#d62728')

ax.set_xlabel('Parameter Level', fontsize=12)
ax.set_ylabel('Partial Failure Rate (%)', fontsize=12)
ax.set_title('Partial Failure Rate (One-Shot) by Parameter Level', fontsize=13, pad=12)

ax.set_xticks(range(1, len(temp_levels) + 1))
ax.set_xlim(0.5, len(temp_levels) + 0.5)
ax.axhline(y=17, color='black', linestyle='--', linewidth=1.2)
ax.set_ylim(0, 35)

yticks = list(ax.get_yticks())
if 17 not in yticks:
    yticks.append(17)
    yticks.sort()
ax.set_yticks(yticks)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))

ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
output_path = base + 'partial_failure_oneshot.png'
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
