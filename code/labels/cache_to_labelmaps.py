"""Build per-crop EoMT label maps (the A3 format the join reads: labels/<cam>/<cam>__<t>.npz with
top5_id_<k>, top5_log_<k>, log_sum_<k>) from a k2_segment cache tar plus the views.json that maps each
view to its cache keys. The crop index is read from each entry's own eomt_view.crop_index, and only
entries whose pass is "eomt" are used (SAM entries in the same tar are skipped).
usage: cache_to_labelmaps.py CACHE_TAR VIEWS_JSON OUT_DIR"""
import sys, os, io, json, tarfile, numpy as np, collections
tar, views, out = sys.argv[1:4]
V = json.load(open(views))['views']
want = collections.defaultdict(list)  # eomt cache key -> [(view_id, crop)] (content-addressed, so a key can serve several views)
for v in V:
    for c in v['cache_keys']:
        if c.get('eomt'):
            want[c['eomt']].append((v['view_id'], c['label_view']))
per_view = collections.defaultdict(dict)  # view_id -> {crop: arrays}
pending = {}  # key -> (entry or labels) halves
st = collections.Counter()
with tarfile.open(tar, mode='r|') as t:
    for m in t:
        if not m.isfile():
            continue
        parts = m.name.split('/')
        if len(parts) < 4 or parts[-1] not in ('entry.json', 'labels.npz'):
            continue
        key = parts[-2]
        if key not in want:
            st['not_in_views'] += 1
            continue
        slot = pending.setdefault(key, {})
        if parts[-1] == 'entry.json':
            e = json.load(t.extractfile(m))
            kd = e['key_document']
            slot['pass'] = kd.get('pass'); slot['crop'] = kd.get('eomt_view', {}).get('crop_index')
            slot['cam'] = kd.get('eomt_view', {}).get('camera_id')
        else:
            z = np.load(io.BytesIO(t.extractfile(m).read()))
            slot['arr'] = {n: z[n] for n in z.files}
        if 'pass' in slot and 'arr' in slot:
            if slot['pass'] == 'eomt':
                for vid, crop in want[key]:
                    assert crop == slot['crop'], (vid, crop, slot['crop'])
                    per_view[vid][crop] = slot['arr']
                st['eomt_entries'] += 1
            else:
                st['other_pass_' + str(slot['pass'])] += 1
            del pending[key]
nfull = 0
for vid, crops in per_view.items():
    cam = vid.split('__')[0]
    os.makedirs(f'{out}/{cam}', exist_ok=True)
    d = {}
    for k, a in sorted(crops.items()):
        d[f'top5_id_{k}'] = a['top5_id']; d[f'top5_log_{k}'] = a['top5_log']; d[f'log_sum_{k}'] = a['log_sum']
    np.savez(f'{out}/{cam}/{vid}.npz', **d)
    nfull += len(crops) == (1 if cam == 'camera_2' else 3)
st['views_written'] = len(per_view); st['views_all_crops'] = nfull; st['views_in_json'] = len(V); st['keys_unmatched'] = len(pending)
print(json.dumps(st, indent=1))
