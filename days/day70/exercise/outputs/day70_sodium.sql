SELECT
  CASE
    WHEN sodium IS NULL THEN 'Missing'
    WHEN sodium < 135 THEN '<135'
    WHEN sodium < 137 THEN '135-136.9'
    WHEN sodium < 141 THEN '137-140.9'
    WHEN sodium < 143 THEN '141-142.9'
    ELSE '143+'
  END AS sodium_group,
  COUNT(*) AS discharges,
  SUM(readmitted_30d) AS readmitted,
  1.0 * SUM(readmitted_30d) / COUNT(*) AS readmission_rate
FROM training_discharges
GROUP BY 1;
