CREATE EXTERNAL TABLE IF NOT EXISTS dsan6000.labeled_points (
  point_id bigint, x float, y float, z float, label string, views int, agreement float)
PARTITIONED BY (scan string)
STORED AS PARQUET
LOCATION 's3://YOUR_BUCKET/dsan6000/results4/labeled/'
