"""Figures for the paper, drawn from the result files (no new measurements)."""
import json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
F = os.path.expanduser('~/dsan6000-final/finish/'); O = os.path.expanduser('~/dsan6000-final/report/figures/')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
NAME = {'apt': 'Apartment', 'a3': 'A3', 'a8': 'A8', 'b7': 'B7'}

# 1. glass F1 per held-out scan, three methods (four-scan LOSO, F1 at the inner-LOSO threshold)
L = {r['test_scan']: r for r in json.load(open(F + 'out/glass_loso_4scans.json'))}
def f1(r, k): return r[k].get('f1_t', r[k]['f1'])
scans = ['apt', 'a3', 'a8', 'b7']; meth = [('photo_vote', 'Photo vote', '#9aa0a6'), ('gbt_geometry_lidar', 'GBT, geometry + LiDAR', '#4c78a8'), ('gbt_all', 'GBT, all features', '#f58518')]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, (k, lab, c) in enumerate(meth):
    v = [f1(L[s], k) for s in scans]
    b = ax.bar([j + (i - 1) * 0.26 for j in range(4)], v, 0.26, label=lab, color=c)
    for x, y in zip([j + (i - 1) * 0.26 for j in range(4)], v): ax.text(x, y + 0.008, f'{y:.2f}', ha='center', fontsize=7.5)
ax.set_xticks(range(4)); ax.set_xticklabels([NAME[s] + ' held out' for s in scans]); ax.set_ylabel('F1 on glass voxels'); ax.set_ylim(0, 0.5)
ax.legend(frameon=False, fontsize=8, loc='upper right'); fig.tight_layout(); fig.savefig(O + 'glass_f1.png', dpi=300); plt.close(fig)

# 2. labeled share by height band (Athena q3)
R = json.load(open(F + 'athena/out/q3_coverage_by_height.results.json'))['ResultSet']['Rows']
rows = [[c.get('VarCharValue') for c in r['Data']] for r in R][1:]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for s, c in zip(scans, ['#54a24b', '#4c78a8', '#f58518', '#e45756']):
    d = sorted((float(r[1]), float(r[3])) for r in rows if r[0] == s)
    ax.plot([z + 0.25 for z, _ in d], [p for _, p in d], marker='o', ms=3.5, color=c, label=NAME[s])
ax.set_xlabel('height band centre (m, scanner frame)'); ax.set_ylabel('points with a label (%)'); ax.set_ylim(60, 101)
ax.legend(frameon=False, fontsize=8, ncol=4, loc='lower left'); fig.tight_layout(); fig.savefig(O + 'coverage_by_height.png', dpi=300); plt.close(fig)

# 3. the four top views in one 2 x 2 image (each scaled to 1200 px wide)
ims = [Image.open(F + f'figs/topdown/topdown_{s}.png').convert('RGB') for s in scans]
ims = [im.resize((1200, round(im.height * 1200 / im.width))) for im in ims]
h1, h2 = max(ims[0].height, ims[1].height), max(ims[2].height, ims[3].height)
G = Image.new('RGB', (2400, h1 + h2), 'white')
for im, (x, y) in zip(ims, [(0, 0), (1200, 0), (0, h1), (1200, h1)]): G.paste(im, (x, y))
G.save(O + 'topviews.png', optimize=True)
print('ok')
