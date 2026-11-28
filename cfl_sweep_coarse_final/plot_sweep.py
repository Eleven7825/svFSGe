import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('/svFSGe/cfl_sweep_coarse_final/sweep_summary.json') as f:
    data = json.load(f)

steps_per_cycle = {'steps_200': 200, 'steps_100': 100, 'steps_50': 50, 'steps_25': 25, 'steps_10': 10, 'steps_5': 5}
rows = {r['name']: r for r in data['pointwise_vs_steps_200']}

names = ['steps_100', 'steps_50', 'steps_25', 'steps_10', 'steps_5']
x = [steps_per_cycle[n] for n in names]
tawss_err = [rows[n]['tawss_mean_rel_err_pct'] for n in names]
amp_err = [rows[n]['amp_mean_rel_err_pct'] for n in names]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, title in [(ax1, 'linear'), (ax2, 'log-log')]:
    ax.plot(x, tawss_err, 'o-', label='magnitude (TAWSS)', color='#2166ac')
    ax.plot(x, amp_err, 's-', label='amplitude (peak-to-peak)', color='#b2182b')
    ax.axhline(1.0, color='gray', linestyle=':', linewidth=1, label='1% error')
    ax.set_xlabel('steps per cardiac cycle')
    ax.set_ylabel('mean relative error vs steps_200 (%)')
    ax.invert_xaxis()
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
if True:
    ax2.set_xscale('log')
    ax2.set_yscale('log')
ax1.set_title('Linear scale')
ax2.set_title('Log-log scale')
fig.suptitle('WSS reduction accuracy vs. pulsatile step count (coarse mesh, final geometry)')
plt.tight_layout()
plt.savefig('/svFSGe/cfl_sweep_coarse_final/sweep_error_vs_steps.png', dpi=140)
print('saved plot')
