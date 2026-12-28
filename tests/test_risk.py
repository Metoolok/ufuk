import json

import polars as pl

from ufuk.records import risk_points as total
from ufuk.risk import level, rule_reasons


def reason(kind, weight):
    return {"kind": kind, "weight": weight}


def test_same_kind_counts_once():
    assert total([reason("sessizlik", 0.5), reason("sessizlik", 0.3)]) == 50
    assert total([reason("sessizlik", 0.5), reason("davranış", 0.4)]) == 70


def test_model_alone_cannot_reach_review():
    assert level(total([reason("davranış", 0.4)])) == "izle"


def test_rule_reason_keeps_time_and_text():
    events = pl.DataFrame(
        {"mmsi": [7], "kind": ["sessizlik"], "value": [60.0], "reason": ["sustu"]}
    )
    events = events.with_columns(pl.lit("2025-02-10 10:00:00").str.to_datetime().alias("end"))
    (found,) = rule_reasons(events)[7]
    assert found == {"kind": "sessizlik", "t": 1739181600, "text": "sustu", "weight": 0.25}
    json.dumps(found)
