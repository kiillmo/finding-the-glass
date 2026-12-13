"""B7 glass candidates in one pass (points loaded once): for each rough (x, y, nx, ny) refine the vertical plane by RANSAC
on LiDAR points within 1.2 m and +-0.3 m of the rough plane, then draw (1) an elevation of the plane coloured by LAS RGB and
(2) the occupancy raster used by hole_rect (glass = LiDAR passes through = a hole). Points only, no labels.
usage: b7_candidates.py OUT_DIR 'name:x,y,nx,ny;...'"""
import os
import sys, json, numpy as np, pyarrow.dataset as ds, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIN = os.path.expanduser('~/dsan6000-final')+'/finish/'
out = sys.argv[1]; cands = [c.split(':') for c in sys.argv[2].split(';')]
I = json.load(open(FIN + 'out/index_b7_eomt.json')); fl, ce = I['floor'], I['ceiling']
t = ds.dataset(FIN + 'work/points_b7.parquet').to_table(columns=['point_id', 'x', 'y', 'z'])
X = np.stack([t[k].to_numpy() for k in 'xyz'], 1)
rgb = ds.dataset(FIN + 'work/rgb_b7.parquet').to_table(columns=['r', 'g', 'b'])
C = np.stack([rgb[k].to_numpy() for k in 'rgb'], 1).astype(np.float32) / 255
res = {}
for name, v in cands:
    x, y, nx, ny = map(float, v.split(','))
    n = np.array([nx, ny]); n /= np.linalg.norm(n); c = np.array([x, y])
    near = (np.abs(X[:, 0] - x) < 1.6) & (np.abs(X[:, 1] - y) < 1.6) & (X[:, 2] > fl + .2) & (X[:, 2] < ce - .2)
    P = X[near, :2]; s = (P - c) @ n; P = P[np.abs(s) < .3]
    rng = np.random.default_rng(0); best = (0, c, n)
    for _ in range(300):
        a, b = P[rng.choice(len(P), 2, replace=False)]; d = b - a; L = np.linalg.norm(d)
        if L < .2: continue
        m = np.array([-d[1], d[0]]) / L
        if abs(m @ n) < .9: continue
        k = (np.abs((P - a) @ m) < .015).sum()
        if k > best[0]: best = (k, a, m)
    k, a, m = best
    if m @ n < 0: m = -m
    inl = P[np.abs((P - a) @ m) < .015]; c2 = np.array([x, y]) - ((np.array([x, y]) - a) @ m) * m  # foot of the rough point
    es = np.array([-m[1], m[0]]); hw = 2.0
    sel = (np.abs(X[:, 0] - x) < hw + .3) & (np.abs(X[:, 1] - y) < hw + .3)
    Q = X[sel]; QC = C[sel]; d = (Q[:, :2] - c2) @ m; u = (Q[:, :2] - c2) @ es; z = Q[:, 2]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    e = (np.abs(d) < .25) & (np.abs(u) < hw)
    o = np.argsort(-d[e])  # nearest the room drawn last
    ax[0].scatter(u[e][o], z[e][o], c=QC[e][o], s=.3); ax[0].set_aspect('equal'); ax[0].set_title(f'{name}: elevation, RGB, slab +-25 cm', fontsize=8)
    R = .05; hm = (np.abs(d) < .04) & (np.abs(u) < hw) & (z > fl - .05) & (z < ce + .05)
    nu = int(2 * hw / R); nz = int((ce + .05 - (fl - .05)) / R) + 1; H = np.zeros((nz, nu))
    np.add.at(H, (((z[hm] - fl + .05) / R).astype(int), ((u[hm] + hw) / R).astype(int)), 1)
    ax[1].imshow(np.log1p(H), origin='lower', extent=(-hw, hw, fl - .05, fl - .05 + nz * R), cmap='gray_r'); ax[1].set_title(f'plane occupancy +-4 cm (holes = see-through); inliers {k}', fontsize=8)
    for a_ in ax: a_.grid(alpha=.4); a_.set_xticks(np.arange(-2, 2.01, .25), minor=True); a_.grid(which='minor', alpha=.15)
    fig.savefig(f'{out}/{name}.png', dpi=80, bbox_inches='tight'); plt.close(fig)
    res[name] = dict(c=[round(float(c2[0]), 3), round(float(c2[1]), 3)], n=[round(float(m[0]), 4), round(float(m[1]), 4)], inliers=int(k))
    print(name, res[name], flush=True)
json.dump(res, open(f'{out}/planes.json', 'w'), indent=1)
