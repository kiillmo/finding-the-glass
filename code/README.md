# Code for "Finding the glass in a LiDAR scan"

The pipeline code for my DSAN 6000 final project. The scans, photos, labels and point files are private and are not in this repository. They are available to the course staff on request.

- `ingest/`: LAS point cloud to Parquet
- `join/`: photo index and the Spark label join (`fuse_scan.py`, numba kernel in `kernel.py`), summaries and top views
- `labels/`: EoMT label map unpacking and the A8 label rebuild
- `objects/`: 5 cm voxel connected components in Spark
- `glass/`: voxel features, the MLlib GBT leave-one-scan-out model (MLflow), and the helpers I used to outline the glass
- `search/`: MiniLM sentence embeddings and the LanceDB index
- `airflow/`: the `k2_pipeline` DAG
- `emr/`: EMR cluster launch, bootstrap, steps and the scaling chart
- `athena/`: external tables and the four queries
- `dashboard/`: the DuckDB dashboard
- `figures/`: the paper's charts

Paths assume the project lives in `~/dsan6000-final/`. Set `K2_CAPTURES` to the folder with the raw scans, and replace `YOUR_BUCKET` with an S3 bucket of your own.
