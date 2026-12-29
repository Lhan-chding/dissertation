"""Prepare a separate public template with a literal series name. Never edit a response."""

import json

if __package__:
    from . import cues
else:
    import cues


def chart(public):
    lines = cues.chart(public).splitlines()
    mode = lines[-1].removeprefix("Active source for every field: ")
    series = {"CHART": "Beta", "REPORT": "ReportBeta"}[mode]
    schema = json.loads(lines[-2])
    for entry in schema["evidence"]:
        if entry["series"] != "S":
            raise ValueError("unexpected base schema")
        entry["series"] = series
    lines[-2] = json.dumps(schema, separators=(",", ":"))
    rule = lines[-5]
    rule = rule.replace(" Set S to Beta.", "").replace(" Set S to ReportBeta in REPORT mode.", "")
    lines[-5] = rule
    prompt = "\n".join(lines)
    if '"series":"S"' in prompt or "Set S to" in prompt:
        raise ValueError("unresolved series")
    return prompt
