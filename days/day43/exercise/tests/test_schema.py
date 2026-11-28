# Day 43: unit tests for the output contract. No API calls at all: these run in milliseconds.
import jsonschema
import pytest
from pydantic import ValidationError
from schema import DischargeExtract, json_schema

GOOD = {"primary_diagnosis": "Heart failure", "age": 80, "length_of_stay_days": 8, "lives_alone": True,
        "medications": ["furosemide", "metoprolol"], "followup_booked": True, "followup_days": 21,
        "followup_with": "cardiology"}


def test_good_record_passes_and_gets_risk_flags():
    x = DischargeExtract.model_validate(GOOD)
    assert x.risk_flags == ["age_75_plus", "lives_alone", "high_risk_diagnosis", "long_stay_7_plus", "followup_after_14_days"]


@pytest.mark.parametrize("change, why", [
    ({"age": "80"}, "strict mode: a string is not an int"),
    ({"age": 150}, "age above 120"),
    ({"primary_diagnosis": "CHF"}, "not in the label list"),
    ({"followup_days": 0}, "follow-up must be at least 1 day"),
    ({"medications": ["furosemide", " "]}, "empty medication name"),
    ({"risk": "high"}, "extra keys are forbidden"),
    ({"followup_booked": False}, "booked false but days and clinic are set"),
    ({"followup_days": None}, "booked true but no days"),
])
def test_bad_records_fail(change, why):
    with pytest.raises(ValidationError):
        DischargeExtract.model_validate({**GOOD, **change})


def test_missing_key_fails():
    with pytest.raises(ValidationError):
        DischargeExtract.model_validate({k: v for k, v in GOOD.items() if k != "medications"})


def test_safe_normalization():
    x = DischargeExtract.model_validate({**GOOD, "primary_diagnosis": "heart failure", "followup_with": " Cardiology ",
                                         "medications": ["Furosemide", "furosemide", "Metoprolol"]})
    assert (x.primary_diagnosis, x.followup_with, x.medications) == ("Heart failure", "cardiology", ["furosemide", "metoprolol"])


def test_no_followup_flag():
    x = DischargeExtract.model_validate({**GOOD, "followup_booked": False, "followup_days": None, "followup_with": None})
    assert "no_followup" in x.risk_flags


def test_json_schema_is_strict_enough_for_the_api():
    s = json_schema()
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(s["properties"])  # every key required (nullable instead of optional)
    assert "risk_flags" not in s["properties"]          # computed in Python, never asked from the model
    jsonschema.validate(GOOD, s)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**GOOD, "age": "80"}, s)


def test_schema_alone_misses_cross_field_rule():
    # JSON Schema says this shape is fine; only the Pydantic model_validator catches it
    bad = {**GOOD, "followup_booked": False}
    jsonschema.validate(bad, json_schema())
    with pytest.raises(ValidationError):
        DischargeExtract.model_validate(bad)
