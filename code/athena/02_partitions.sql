ALTER TABLE dsan6000.labeled_points ADD IF NOT EXISTS
  PARTITION (scan='apt') LOCATION 's3://YOUR_BUCKET/dsan6000/results4/labeled/r2_apt_w8/'
  PARTITION (scan='a3')  LOCATION 's3://YOUR_BUCKET/dsan6000/results4/labeled/r2_a3_w8/'
  PARTITION (scan='a8')  LOCATION 's3://YOUR_BUCKET/dsan6000/results4/labeled/r2_a8_w8/'
  PARTITION (scan='b7')  LOCATION 's3://YOUR_BUCKET/dsan6000/results4/labeled/r2_b7_w8/'
