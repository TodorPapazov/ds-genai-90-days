# The same contract in Snowflake Cortex (Day 37 reference, do not run today)

On Day 37 you used AI_COMPLETE (the newer name for Cortex COMPLETE) with `response_format`. The Pydantic JSON Schema from
`python schema.py` can be pasted into that argument almost as is. Cortex checks the SHAPE while it generates; it does not run your
Pydantic validators, so the cross-field follow-up rule and the risk flags still belong in Python (or in a SQL CHECK step after).
Snowflake docs: for OpenAI (GPT) models every object needs `additionalProperties: false` and `required` listing every property
(the Pydantic schema already does both).

```sql
SELECT NOTE_ID,
       AI_COMPLETE(
         model => 'llama3.1-8b',
         prompt => 'Extract the fields from this simulated note. <note>' ||
                   REPLACE(REPLACE(NOTE_TEXT, '<note>', ''), '</note>', '') || '</note>',
         model_parameters => {'temperature': 0, 'max_tokens': 300},
         response_format => {'type': 'json', 'schema': {
           'type': 'object', 'additionalProperties': false,
           'properties': {
             'primary_diagnosis': {'type': 'string', 'enum': ['Heart failure', 'COPD exacerbation', 'Pneumonia',
                 'Type 2 diabetes, hyperglycemia', 'Hip replacement', 'Sepsis, urinary source', 'Atrial fibrillation', 'Cellulitis']},
             'age': {'type': ['integer', 'null']},
             'medications': {'type': 'array', 'items': {'type': 'string'}},
             'followup_booked': {'type': 'boolean'},
             'followup_days': {'type': ['integer', 'null']}},
           'required': ['primary_diagnosis', 'age', 'medications', 'followup_booked', 'followup_days']}}
       ) AS FIELDS
FROM DISCHARGE_NOTES WHERE NOTE_ID <= 5;
```

Not run on the lesson box. Check the nullable syntax (`["integer", "null"]`) against the current Snowflake docs before you use it.

Same idea in both places: one schema, temperature 0, validate the result, and keep a golden set to catch regressions.
