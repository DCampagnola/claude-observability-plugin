from __future__ import annotations

import json

import pytest


@pytest.mark.parametrize(
    ("content", "output"),
    [
        ('{"a": [1, 2]}', {"a": [1, 2]}),
        ([{"type": "text", "text": '{"a": 1}'}], {"a": 1}),
        ([{"type": "text", "text": '{"a": 1}'}, {"type": "text", "text": "Deleted."}], [{"a": 1}, "Deleted."]),
        ([{"type": "tool_reference", "tool_name": "x"}], {"type": "tool_reference", "tool_name": "x"}),
        ("[main 1a2b3c] commit message", "[main 1a2b3c] commit message"),
        ("42", "42"),
        ("plain", "plain"),
    ],
)
def test_tool_output_json_is_structured(hook_module, content, output):
    assert hook_module.render_tool_result_content(content)[0] == output


def test_large_json_is_cut_but_stays_json(hook_module):
    value = {"rows": [{"id": i, "text": "x" * 50} for i in range(1000)], "last": "y"}
    cut, meta = hook_module.truncate_json(value, 1000)

    assert meta["truncated"] is True
    assert meta["orig_len"] == len(json.dumps(value))
    assert len(json.dumps(cut)) < 1500
    assert cut["rows"][0] == value["rows"][0]
    assert "more items" in cut["rows"][-1]


def test_long_string_in_json_is_cut_with_a_marker(hook_module):
    cut, _ = hook_module.truncate_json({"log": "z" * 5000}, 100)
    assert cut["log"].startswith("zzz") and cut["log"].endswith("more chars]")
