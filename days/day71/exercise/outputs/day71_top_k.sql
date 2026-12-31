WITH ranked AS (
  SELECT encounter_id, probability, readmitted_30d,
         ROW_NUMBER() OVER (ORDER BY probability DESC, row_order) AS review_rank
  FROM validation_predictions
)
SELECT COUNT(*) AS reviewed,
       COALESCE(SUM(readmitted_30d), 0) AS readmitted,
       1.0 * COALESCE(SUM(readmitted_30d), 0) / NULLIF(COUNT(*), 0) AS precision_at_k
FROM ranked
WHERE review_rank <= 141;
