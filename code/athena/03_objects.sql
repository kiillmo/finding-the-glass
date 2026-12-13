CREATE EXTERNAL TABLE IF NOT EXISTS dsan6000.objects (
  scan string, label string, comp int, points bigint, voxels bigint, cx double, cy double, cz double,
  xmin float, ymin float, zmin float, xmax float, ymax float, zmax float,
  length_m double, width_m double, height_m double, plane_nx double, plane_ny double, plane_nz double,
  plane_rms_m double, plane_d double, object_id string)
STORED AS PARQUET
LOCATION 's3://YOUR_BUCKET/dsan6000/athena/objects/'
