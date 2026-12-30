"""Single source cue, using only the prior public question."""

import json


def route(prompt):
    lines = prompt.splitlines()
    report = lines[:1] if lines and lines[0].startswith("REPORT BETA: ") else []
    if len(lines) != 6 + len(report):
        raise ValueError("unexpected G4F question")
    query, rules, instruction, output, schema, cue = lines[len(report) :]
    mode = cue.removeprefix("Active source for every field: ")
    if (
        not query.startswith("Use exactly these requested categories: ")
        or not rules.startswith("CHART means read")
        or not instruction.startswith("Each N stands for")
        or mode not in ("REPORT", "CHART")
        or (mode == "REPORT" and not report)
    ):
        raise ValueError("source not specified")
    fields = json.loads(schema)
    label = {"REPORT": "ReportBeta", "CHART": "Beta"}[mode]
    if not fields["evidence"] or any(x["series"] != label for x in fields["evidence"]):
        raise ValueError("inconsistent source")
    if mode == "REPORT":
        action = (
            "This is a text-only JSON lookup. Ignore the image completely. "
            "For each requested category, find the object with that category in REPORT BETA "
            "and copy its value exactly into evidence and bindings. "
            "The only valid numbers for the operands come from the text below."
        )
    else:
        action = (
            "This is an image-only chart reading task. "
            + ("Ignore REPORT BETA completely. " if report else "")
            + "For each requested category, read the printed number above the orange Beta bar "
            "in the image and copy it exactly into evidence and bindings. "
            "The only valid numbers for the operands come from the image."
        )
    return "\n".join([query, instruction, output, schema, action, *report, cue])
