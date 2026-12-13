SELECT scan, count(*) AS points_in_box,
       count_if(label <> 'unseen') AS labeled_points,
       round(100.0 * count_if(label <> 'unseen') / count(*), 2) AS labeled_pct,
       approx_percentile(views, 0.5) AS median_views
FROM dsan6000.labeled_points GROUP BY scan ORDER BY scan
