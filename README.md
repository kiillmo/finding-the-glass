# Finding the glass in a LiDAR scan

My final project for DSAN 6000 (Georgetown, fall 2026). I join EoMT photo labels onto 354.9 million LiDAR points from four apartment scans with Spark, build an object table, a glass classifier (Spark MLlib, MLflow), a text search (MiniLM, LanceDB), an Airflow DAG, Athena tables and a DuckDB dashboard, and time the join on Amazon EMR.

- Paper (web): https://kiillmo.github.io/finding-the-glass/
- Paper (PDF): `docs/index.pdf`
- Source: `index.qmd` (Quarto manuscript), figures in `figures/`, pipeline code in `code/`

The scans are private because they show the inside of real homes, so no data is included. It is available to the course staff on request.

To rebuild the paper: `quarto render` (HTML and a Typst PDF go to `docs/`).
