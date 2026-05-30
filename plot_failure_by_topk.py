import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

top_k     = [20, 50, 80, 110, 140, 170, 200]
zero_shot = [25.0, 21.43, 15.48, 21.43, 19.05, 21.43, 15.48]
few_shot  = [11.9, 14.29, 19.05, 14.29, 11.9,  16.67, 13.1]

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(top_k, zero_shot, marker='o', linewidth=2, label='Zero-shot', color='#1f77b4')
ax.plot(top_k, few_shot,  marker='s', linewidth=2, label='Few-shot',  color='#d62728')
ax.axhline(y=17, color='black', linestyle='--', linewidth=1.2)

ax.set_xlabel('Top-K', fontsize=12)
ax.set_ylabel('Complete Failure Rate (%)', fontsize=12)
ax.set_title('Complete Failure Rate by Top-K and Prompting Strategy', fontsize=13, pad=12)

ax.set_xticks(top_k)
ax.set_xlim(10, 210)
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
output_path = "/Users/sebastianleitgeb/Library/CloudStorage/GoogleDrive-invoice@talent-befreit.com/Meine Ablage/FH/Master/Ergebnisse/Ergebnisse final/Bias/complete_failure_by_topk.png"
plt.savefig(output_path, dpi=180, bbox_inches='tight')
print(f"Saved to {output_path}")
