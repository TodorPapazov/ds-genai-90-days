SELECT department,
       COUNT(*) AS discharges,
       SUM(readmitted_30d) AS readmitted,
       AVG(p_uncalibrated) AS mean_uncalibrated,
       AVG(p_selected) AS mean_selected,
       AVG(1.0 * readmitted_30d) AS observed_rate,
       AVG((p_selected - readmitted_30d) * (p_selected - readmitted_30d)) AS brier_selected
FROM test_predictions
GROUP BY department
ORDER BY department;
