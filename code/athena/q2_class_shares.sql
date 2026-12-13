SELECT scan, label, count(*) AS points,
       round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY scan), 2) AS pct_of_scan
FROM dsan6000.labeled_points GROUP BY scan, label ORDER BY scan, points DESC
