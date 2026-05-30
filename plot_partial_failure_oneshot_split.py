import csv
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

base = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/"

def read_oneshot(path, key_col):
    x, y = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            x.append(float(row[key_col]))
            y.append(float(row['Failed_one_shot (%)']))
    return x, y

temp_x, temp_y = read_oneshot(base + 'partial_failure_by_temperature.csv', 'Temperature')
topp_x, topp_y = read_oneshot(base + 'partial_failure_by_topp.csv', 'Top_P')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax in (ax1, ax2):
    ax.set_ylim(0, 35)
    ax.grid(axis='y', linestyle='--', alpha=0.4)

ax1.plot(temp_x, temp_y, marker='o', linewidth=2, color='#1f77b4')
ax1.set_xlabel('Temperature', fontsize=12)
ax1.set_ylabel('Partial Failure Rate (%)', fontsize=12)

ax1.set_xticks(temp_x)
ax1.set_xlim(0.0, 3.1)

ax2.plot(topp_x, topp_y, marker='s', linewidth=2, color='#d62728')
ax2.set_xlabel('Top-P', fontsize=12)

ax2.set_xticks(topp_x)
ax2.set_xlim(0.0, 1.1)



plt.tight_layout()
output_path = base + 'partial_failure_oneshot_split.png'
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
