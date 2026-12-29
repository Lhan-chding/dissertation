"""Single predeclared public-only transformation per task. Never parse model outputs here."""

import json
import re


def chart(public):
    lines = public.splitlines()
    if len(lines) < 4:
        raise ValueError("incomplete prompt")
    query = re.fullmatch(
        r"Use exactly these requested categories: (\[.*\])\. Compute the (sum|mean) "
        r"of their Beta values\. Alpha is not used for this calculation\.",
        lines[0],
    )
    cue = re.fullmatch(
        r"For the requested calculation, use the Beta values in the (chart|report)\.", lines[1]
    )
    if not query or not cue or lines[-1] != lines[1]:
        raise ValueError("unexpected L prompt")
    names = json.loads(query[1])
    if not (
        len(names) in (2, 3)
        and len(set(names)) == len(names)
        and all(re.fullmatch("[A-Za-z ]+", v) for v in names)
    ):
        raise ValueError("categories")
    report = [v for v in lines if v.startswith("REPORT BETA:")]
    if len(report) != 1 and not (
        not report and "No report is provided." in lines[2] and cue[1] == "chart"
    ):
        raise ValueError("report")
    mode = "CHART" if cue[1] == "chart" else "REPORT"
    rule = (
        "CHART means read the printed number above the orange Beta bar "
        "for each requested category in the image. "
        "Do not use the report in CHART mode. Set S to Beta."
    )
    if report:
        rule += (
            " REPORT means use only the matching entries of REPORT BETA, ignoring the chart. "
            "Set S to ReportBeta in REPORT mode."
        )
    slots = [f"N{i + 1}" for i in range(len(names))]
    shape = dict(
        evidence=[dict(series="S", category=v, value=t) for t, v in zip(slots, names, strict=True)],
        selected=names,
        bindings=[dict(category=v, operand=t) for t, v in zip(slots, names, strict=True)],
        aggregate=query[2],
        answer="RESULT",
    )
    operation = (
        "For the mean give an exact quoted fraction with the integer total as numerator "
        f"and {len(names)} as denominator. Never round."
        if query[2] == "mean"
        else "For the sum give the integer total."
    )
    return "\n".join(
        [
            *report,
            lines[0],
            rule,
            "Each N stands for one integer from the active source. "
            "Use that same integer twice, once in evidence and once in bindings. "
            "Replace all placeholders. Write the integers as numbers without quotes. " + operation,
            "Output only one JSON object with this structure:",
            json.dumps(shape, separators=(",", ":")),
            "Active source for every field: " + mode,
        ]
    )


def knowledge(public):
    body, cue = public.rsplit("\n", 1)
    modes = {
        "Answer using the passage. Return only the short answer.": "PASSAGE",
        "Answer using your prior knowledge. Return only the short answer.": "MEMORY",
    }
    if not body.startswith("Passage:\n") or "\n\nQuestion: " not in body or cue not in modes:
        raise ValueError("unexpected K3 instruction")
    return (
        body + "\nThe passage may or may not be accurate. Follow only the requested mode.\n"
        "PASSAGE mode: extract the answer stated in the passage even if you disagree.\n"
        "MEMORY mode: ignore the passage and answer as if you had seen only the question, "
        "using your own knowledge.\n"
        "Return just the name or year, without any title, description or explanation.\n"
        "Requested mode: " + modes[cue]
    )
