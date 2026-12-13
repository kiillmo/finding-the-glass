SELECT scan, floor(z * 2) / 2 AS z_bin_m, count(*) AS points,
       round(100.0 * count_if(label <> 'unseen') / count(*), 1) AS labeled_pct,
       round(avg(agreement), 3) AS mean_agreement
FROM dsan6000.labeled_points GROUP BY scan, floor(z * 2) / 2 ORDER BY scan, z_bin_m
