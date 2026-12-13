SELECT scan, label, count(*) AS objects, count_if(points >= 1000) AS objects_1000pts,
       round(approx_percentile(greatest(length_m, width_m), 0.5), 2) AS median_span_m,
       sum(points) AS points
FROM dsan6000.objects WHERE label IN ('window', 'mirror') GROUP BY scan, label ORDER BY scan, label
