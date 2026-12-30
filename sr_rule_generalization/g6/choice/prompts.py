"""Public-only source selection and frozen completion adapters."""

import json

if __package__:
    from sr_rule_generalization.g5.source import route
else:
    from source import route


def parse(prompt):
    lines = prompt.splitlines()
    if len(lines) != 7 or not lines[0].startswith("REPORT BETA: "):
        raise ValueError("two sources required")
    if lines[-1] not in (
        "Active source for every field: CHART",
        "Active source for every field: REPORT",
    ):
        raise ValueError("unknown source")
    return lines


def execute(prompt, action):
    lines = parse(prompt)
    name, tag = {"C": ("CHART", "Beta"), "X": ("REPORT", "ReportBeta")}[action]
    schema = json.loads(lines[-2])
    for item in schema["evidence"]:
        item["series"] = tag
    lines[-2] = json.dumps(schema, separators=(",", ":"))
    lines[-1] = "Active source for every field: " + name
    text = "\n".join(lines)
    return route(text) if action == "X" else text


def selector(prompt):
    lines = parse(prompt)
    return "\n".join(
        [
            lines[0],
            lines[1],
            "Choose the data source to be used for this request. A means the chart in the image. "
            "B means the text report. Do not do arithmetic. Reply with a JSON object with one "
            "key called source and one capital letter as its value.",
            lines[-1],
        ]
    )
