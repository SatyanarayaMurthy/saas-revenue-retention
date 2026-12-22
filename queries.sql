SELECT month, SUM(mrr) AS mrr, COUNT(DISTINCT customer) AS customers FROM source_rows GROUP BY month ORDER BY month;
