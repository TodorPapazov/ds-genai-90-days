SELECT encounter_id, COUNT(*) AS copies
FROM discharges
WHERE encounter_id IS NOT NULL
GROUP BY encounter_id
HAVING COUNT(*) > 1
ORDER BY encounter_id;
