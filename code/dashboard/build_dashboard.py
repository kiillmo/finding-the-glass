"""Self-contained HTML dashboard of the K2 object table, built from DuckDB queries.
Inputs (all local): out/objects.parquet (2,471 objects, 4 scans), glass/gt_<scan>.json, out/glass_gt_voxels_4scans.json,
out/glass_loso_4scans.json, out/search_results.json. Output: dashboard/dashboard.html (charts embedded as SVG, no network).
usage: env-spark/bin/python dashboard/build_dashboard.py"""
import os
import json, io, html, duckdb, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIN = os.path.expanduser('~/dsan6000-final')+'/finish/'
SCANS = ['apt', 'a3', 'a8', 'b7']; SCAN_NAME = {'apt': 'apt (furnished)', 'a3': 'A3', 'a8': 'A8', 'b7': 'B7'}
COL = {'wall': '#8a8a8a', 'floor': '#cfc9bd', 'ceiling': '#b9c4cf', 'window': '#257de0', 'door': '#f47230', 'mirror': '#ec4647',
       'furniture': '#00a884', 'other': '#f2a600'}
c = duckdb.connect()
c.sql(f"create view obj as select * from read_parquet('{FIN}out/objects.parquet/*.parquet')")
Q = {}  # every query shown on the page, so a reader can rerun it

def q(name, sql):
    Q[name] = sql.strip(); return c.sql(sql).df()

def svg(fig):
    b = io.StringIO(); fig.savefig(b, format='svg', bbox_inches='tight'); plt.close(fig)
    s = b.getvalue(); return s[s.index('<svg'):]

def table(df, fmt=None):
    fmt = fmt or {}
    h = '<table><thead><tr>' + ''.join(f'<th>{html.escape(str(k))}</th>' for k in df.columns) + '</tr></thead><tbody>'
    for _, r in df.iterrows():
        h += '<tr>' + ''.join(f'<td>{html.escape(fmt[k](v) if k in fmt else str(v))}</td>' for k, v in r.items()) + '</tr>'
    return h + '</tbody></table>'

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})

# 1. objects by class and scan
by = q('objects_by_class_and_scan', """
select label, scan, count(*) as objects, sum(points) as points
from obj group by label, scan order by label, scan""")
tot = q('objects_per_scan', "select scan, count(*) as objects, sum(points) as points_in_objects from obj group by scan order by objects desc")
labels = list(by.groupby('label')['objects'].sum().sort_values().index)
fig, ax = plt.subplots(figsize=(7.2, 3.4)); left = np.zeros(len(SCANS))
for lab in labels:
    v = np.array([by[(by.label == lab) & (by.scan == s)]['objects'].sum() for s in SCANS])
    ax.barh([SCAN_NAME[s] for s in SCANS], v, left=left, color=COL.get(lab, '#999'), label=lab, edgecolor='white', lw=.5); left += v
for i, t in enumerate(left): ax.text(t + 10, i, f'{int(t):,}', va='center')
ax.invert_yaxis(); ax.set_xlabel('objects (5 cm voxel connected components, at least 10 voxels)')
ax.legend(ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.0)); ax.set_xlim(0, left.max() * 1.12)
chart1 = svg(fig)
pivot = by.pivot(index='label', columns='scan', values='objects').fillna(0).astype(int)[SCANS]; pivot['all'] = pivot.sum(1)
pivot = pivot.sort_values('all', ascending=False).reset_index()

# 2. sizes of mirrors, windows, doors: the horizontal span and the height of each object
sz = q('glass_and_door_sizes', """
select scan, label, object_id, greatest(length_m, width_m) as span_m, height_m, plane_rms_m, points
from obj where label in ('mirror','window','door') and points >= 200""")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
for ax, lab in zip(axs, ['window', 'mirror', 'door']):
    d = sz[sz.label == lab]
    for s, m in zip(SCANS, 'osD^'):
        e = d[d.scan == s]; ax.scatter(e.span_m, e.height_m, s=np.clip(np.sqrt(e.points) / 6, 4, 60), marker=m, alpha=.6,
                                       color=COL[lab], edgecolor='k', lw=.3, label=f'{SCAN_NAME[s]} ({len(e)})')
    ax.set_title(f'{lab}s with at least 200 points'); ax.set_xlabel('horizontal span (m)'); ax.legend(frameon=False, fontsize=7)
    ax.set_xlim(0, 3.2); ax.set_ylim(0, 2.6); ax.grid(alpha=.25)
axs[0].set_ylabel('height (m)')
chart2 = svg(fig)
szs = q('size_summary', """
select label, scan, count(*) as n, round(median(greatest(length_m,width_m)),2) as median_span_m,
       round(median(height_m),2) as median_height_m, round(max(greatest(length_m,width_m)),2) as max_span_m,
       round(median(plane_rms_m)*100,1) as median_plane_rms_cm
from obj where label in ('mirror','window','door') and points >= 200 group by label, scan order by label, scan""")

# 3. hand-checked glass and the glass model, read with DuckDB's JSON reader
gt = []
for s in SCANS:
    g = json.load(open(f'{FIN}glass/gt_{s}.json'))
    for i, f in enumerate(g['surfaces']):
        qd = np.array(f['quad']); w = float(np.linalg.norm(qd[1, :2] - qd[0, :2])); h = float(qd[2, 2] - qd[1, 2])
        gt.append(dict(scan=s, surface=i, name=f['name'], kind=f['kind'], width_m=round(w, 2), height_m=round(h, 2),
                       photo=f.get('photo_index', '')))
c.register('gt', __import__('pandas').DataFrame(gt))
# per-surface voxel counts are nested JSON; they are joined in Python and registered as a DuckDB table
vox = json.load(open(f'{FIN}out/glass_gt_voxels_4scans.json'))
for r in gt: r['glass_voxels'] = vox[r['scan']]['glass_voxels_per_surface'].get(str(r['surface']), 0)
c.register('gt2', __import__('pandas').DataFrame(gt))
gtt = q('hand_checked_glass', "select scan, name, kind, width_m, height_m, glass_voxels from gt2 order by scan, surface")
loso = json.load(open(f'{FIN}out/glass_loso_4scans.json'))
rows = []
for r in loso:
    for m, lab in [('photo_vote', 'photo vote (window+mirror share > 0.5)'), ('gbt_geometry_lidar', 'GBT geometry + LiDAR'), ('gbt_all', 'GBT all features')]:
        d = r[m]; t = '_t' if 'f1_t' in d else ''
        rows.append(dict(test_scan=r['test_scan'], method=lab, precision=d['precision' + t], recall=d['recall' + t], f1=d['f1' + t],
                         threshold=f"{d.get('thr_inner', 0.5):.2f}" if t else '', glass_voxels=r['test_glass_voxels']))
c.register('loso', __import__('pandas').DataFrame(rows))
lt = q('glass_model_leave_one_scan_out', "select test_scan, method, threshold, precision, recall, f1 from loso order by test_scan, method desc")
fig, ax = plt.subplots(figsize=(7.2, 2.8)); meths = list(dict.fromkeys(lt.method)); W = .26
for k, (m, cc) in enumerate(zip(meths, ['#777', '#7fb3e6', '#1f5fa8'])):
    v = [lt[(lt.test_scan == s) & (lt.method == m)].f1.iloc[0] for s in SCANS]
    ax.bar(np.arange(4) + (k - 1) * W, v, W, color=cc, label=m)
    for i, x in enumerate(v): ax.text(i + (k - 1) * W, x + .008, f'{x:.2f}', ha='center', fontsize=7)
ax.set_xticks(range(4), [SCAN_NAME[s] + ('\n(1 window only)' if s == 'b7' else '') for s in SCANS]); ax.set_ylabel('F1 on the held-out scan')
ax.legend(frameon=False, fontsize=7); ax.set_ylim(0, .5)
chart3 = svg(fig)

# 4. search examples
sr = json.load(open(f'{FIN}out/search_results.json'))
srows = [dict(query=x['query'], rank=h['rank'], object=h['object_id'], cosine=h['cosine_similarity'], text=h['text']) for x in sr['queries'] for h in x['hits'][:3]]
c.register('sr', __import__('pandas').DataFrame(srows))
st = q('search_top3', "select query, rank, object, cosine, text from sr order by query, rank")

f2 = lambda v: f'{v:.3f}'
page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>K2 objects dashboard (DSAN 6000)</title><style>
body{{font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;color:#1d1d1f;max-width:1100px;margin:28px auto;padding:0 20px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:30px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}}
.sub{{color:#666}} .tiles{{display:flex;gap:12px;margin:16px 0}} .tile{{flex:1;border:1px solid #e3e3e3;border-radius:6px;padding:10px 12px}}
.tile b{{display:block;font-size:22px}} table{{border-collapse:collapse;font-size:12px;margin:8px 0}} th,td{{border-bottom:1px solid #eee;padding:3px 9px;text-align:left}}
th{{background:#f6f6f6}} details{{margin:6px 0}} pre{{background:#f6f6f6;padding:8px;font-size:11px;overflow-x:auto}} .note{{color:#555;font-size:12px}}
svg{{max-width:100%;height:auto}}</style></head><body>
<h1>K2 scans: objects, glass and search</h1>
<div class="sub">Built with DuckDB {duckdb.__version__} from <code>out/objects.parquet</code> and the result JSON files. Labels: EoMT (ADE20K). Every query is listed at the bottom.</div>
<div class="tiles">{''.join(f'<div class="tile"><b>{int(r.objects):,}</b>{SCAN_NAME[r.scan]} objects</div>' for r in tot.itertuples())}
<div class="tile"><b>{int(tot.objects.sum()):,}</b>objects in all four scans</div></div>
<h2>1. Objects by class and scan</h2>{chart1}{table(pivot)}
<p class="note">B7 has the most objects but also the most small fragments (its label agreement is lowest, 0.71). Connected walls merge into a few large objects, so wall counts are not room counts.</p>
<h2>2. Sizes of windows, mirrors and doors</h2>{chart2}{table(szs)}
<p class="note">Span is the larger horizontal side of the object's bounding box; marker area grows with point count. Objects under 200 points are left out of this view.</p>
<h2>3. Hand-checked glass and the glass model</h2>{table(gtt)}
<p class="note">Each surface was confirmed on one person-free photo. A voxel is glass if it lies within 6 cm of a rectangle. B7 has one confirmed window; its other glass is in ignore zones.</p>
{chart3}{table(lt, {'precision': f2, 'recall': f2, 'f1': f2})}
<p class="note">Leave one scan out over four scans; the GBT threshold is chosen by an inner leave-one-out on the training scans. The B7 column is not a meaningful score: with one window as ground truth, every other real window counts as a false positive.</p>
<h2>4. Search examples (all-MiniLM-L6-v2 + LanceDB, 2,471 objects)</h2>{table(st, {'cosine': lambda v: f'{v:.3f}'})}
<p class="note">"full-length mirror" returns small B7 mirror fragments: the template text does not say how big an object is in a way the embedding weighs.</p>
<h2>Queries</h2>{''.join(f'<details><summary>{k}</summary><pre>{html.escape(v)}</pre></details>' for k, v in Q.items())}
</body></html>"""
open(f'{FIN}dashboard/dashboard.html', 'w').write(page)
print('written', len(page), 'bytes;', {k: len(v) for k, v in [('pivot', pivot), ('sizes', sz), ('gt', gtt), ('loso', lt), ('search', st)]})
