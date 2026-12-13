"""DSAN 6000 final project: the K2 scan pipeline as one Airflow DAG.

discover -> per scan (mapped task group): ingest_points, ingest_rgb, build_index, label_join, summarize, glass_features
         -> across scans: objects -> glass_loso (MLlib GBT, leave-one-scan-out, MLflow) -> search_index

The scripts are the same ones run by hand (finish/join, objects, glass, search); the DAG only orders them.
A scan is "ready" when its folder under captures/k2 has map.las AND an entry in join/scans.json
(photo package + EoMT labels). New folders without that entry are reported, not run.
Params:
  only_new=True  -> run the per-scan group only for ready scans with no out/summary_<scan>.json yet
  only_new=False -> backfill: rerun every ready scan
The Spark steps need the whole machine, so the DAG runs one task at a time (max_active_tasks=1).
"""
import json, os, glob
import pendulum
from airflow.decorators import dag, task, task_group
from airflow.models.param import Param

FIN = os.path.expanduser('~/dsan6000-final')+'/finish'
CAPS = os.environ.get('K2_CAPTURES',os.path.expanduser('~/captures/k2'))
PY = os.path.expanduser('~/dsan6000-final')+'/env-spark/bin/python'          # Spark env (pyspark, numba, laspy, scipy)
PYML = f'{FIN}/venv-ml/bin/python'                   # MLlib + MLflow
PYS = f'{FIN}/venv-search/bin/python'                # sentence-transformers + LanceDB


@dag(dag_id='k2_pipeline', schedule=None, start_date=pendulum.datetime(2026, 12, 1, tz='UTC'), catchup=False,
     max_active_tasks=1, max_active_runs=1, tags=['dsan6000'],
     params={'only_new': Param(False, type='boolean', description='True: only scans without a summary yet; False: backfill all ready scans')})
def k2_pipeline():

    @task
    def discover(params=None):
        cfg = json.load(open(f'{FIN}/join/scans.json'))
        by_folder = {v['name']: k for k, v in cfg.items()}
        ready, waiting = [], []
        for d in sorted(glob.glob(f'{CAPS}/*_20*')):
            if not os.path.exists(f'{d}/map.las'):
                continue
            name = os.path.basename(d)
            if name in by_folder:
                ready.append(by_folder[name])
            else:
                waiting.append(name)
        if params['only_new']:
            ready = [s for s in ready if not os.path.exists(f'{FIN}/out/summary_{s}.json')]
        print('ready:', ready, '| new folders without photo package/labels (not run):', waiting)
        return [{'scan': s, 'las': f"{CAPS}/{cfg[s]['name']}/map.las", 'points': cfg[s]['points']} for s in ready]

    @task_group(group_id='per_scan')
    def per_scan(item):
        @task.bash
        def ingest_points(item):
            return f"[ -e {item['points']} ] && echo 'points already in Parquet' || {PY} {FIN}/../fusion/las_to_parquet.py {item['las']} {item['points']}"

        @task.bash
        def ingest_rgb(item):
            out = f"{FIN}/work/rgb_{item['scan']}.parquet"
            return f"[ -e {out} ] && echo 'colour already in Parquet' || {PY} {FIN}/join/las_extras.py {item['las']} {out}"

        @task.bash
        def build_index(item):
            return f"cd {FIN} && {PY} join/fuse_scan.py index --scan {item['scan']} --master 10"

        @task.bash
        def label_join(item):
            return f"cd {FIN} && {PY} join/fuse_scan.py fuse --scan {item['scan']} --master 10 --mod 1 --tag {item['scan']}"

        @task.bash
        def summarize(item):
            return f"cd {FIN} && {PY} join/summarize.py {item['scan']} && cat out/summary_{item['scan']}.json"

        @task.bash
        def glass_features(item):
            return f"cd {FIN} && {PY} glass/features.py {item['scan']} --master 10"

        ingest_points(item) >> ingest_rgb(item) >> build_index(item) >> label_join(item) >> summarize(item) >> glass_features(item)

    @task.bash(trigger_rule='all_success')
    def objects():
        scans = ' '.join(json.load(open(f'{FIN}/join/scans.json')).keys())
        return f"cd {FIN} && {PY} objects/objects.py --scans {scans} --master 10"

    @task.bash
    def glass_loso():
        # only scans whose glass surfaces have been outlined by hand and checked on a photo (glass/gt_<scan>.json)
        scans = ' '.join(s for s in json.load(open(f'{FIN}/join/scans.json')) if os.path.exists(f'{FIN}/glass/gt_{s}.json'))
        return f"cd {FIN} && KMP_DUPLICATE_LIB_OK=TRUE {PYML} glass/train_glass.py --scans {scans} --master 10"

    @task.bash
    def search_index():
        return f"cd {FIN} && {PYS} search/build_search.py"

    groups = per_scan.expand(item=discover())
    groups >> objects() >> glass_loso() >> search_index()


k2_pipeline()
