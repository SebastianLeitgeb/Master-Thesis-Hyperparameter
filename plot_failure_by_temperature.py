import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

temperatures = [0.1, 0.4, 0.6, 0.9, 1.2, 1.4, 1.7, 1.9, 2.2, 2.5, 2.7, 3.0]
zero_shot = [10.2, 16.33, 14.29, 4.08, 12.24, 14.29, 14.29, 14.29, 24.49, 32.65, 30.61, 51.02]
few_shot  = [0.0,   4.08,  4.08,  4.08,  6.12,  6.12, 12.24,  6.12, 22.45, 26.53, 34.69, 46.94]

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(temperatures, zero_shot, marker='o', linewidth=2, label='Zero-shot', color='#1f77b4')
ax.plot(temperatures, few_shot,  marker='s', linewidth=2, label='Few-shot',  color='#d62728')
ax.axhline(y=17, color='black', linestyle='--', linewidth=1.2)


ax.set_xlabel('Temperature', fontsize=12)
ax.set_ylabel('%', fontsize=12)
ax.set_xticks(temperatures)
ax.set_xlim(0.0, 3.1)
ax.set_ylim(0, 60)

yticks = list(ax.get_yticks())
if 17 not in yticks:
    yticks.append(17)
    yticks.sort()
ax.set_yticks(yticks)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))

ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.4)



plt.tight_layout()
output_path = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/complete_failure_by_temperature.png"
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
