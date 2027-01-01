"""CPU-only independent checks of the public tasks and the unmodified B3 scorer."""

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from sr_rule_mechanism.runtime import data
from sr_rule_mechanism.runtime.training import object_sha, require, sha

from . import pilot_run, step4
from .scoring import score

HEADINGS = {"R": "REPORT BETA: ", "T": "Report T BETA: "}
NAMES = {"C": "the chart", "R": "the report", "T": "Report T"}


def _chart(path, world, digest, scratch):
    """Read the native 1280x896 chart directly, then verify all pixels and labels by redraw."""
    require(sha(path) == digest, "Unmatched PNG")
    names = world["categories"]
    require(len(names) == len(set(names)) == 8, "Ambiguous category labels")
    values = {}
    with Image.open(path) as image:
        require(image.size == (1280, 896) and image.mode == "RGB", "Unexpected chart format")
        pixels = image.load()
        for series, offset, color in (
            ("Alpha", -22, (63, 110, 156)),
            ("Beta", 22, (184, 112, 48)),
        ):
            observed = []
            for i in range(8):
                x = round(110 + (i + 0.5) * 1115 / 8) + offset
                top = next((y for y in range(125, 754) if pixels[x, y] == color), None)
                require(top is not None, "Missing bar")
                observed.append(round((755 - top) * 100 / 630))
            require(observed == world["series"][series], "Rendered bar values disagree")
            if series == "Beta":
                values = dict(zip(names, observed, strict=True))
    font, _ = data._resolve_font(None)
    data.modules(step4.BUNDLE_PATH).render({"world": world}, scratch, str(font))
    require(sha(scratch) == digest, "Chart redraw disagrees")
    return values


def _facts(row, chart):
    p = row["private"]
    q = p["query"]
    selected, agg = q["selected_categories"], q["aggregate"]
    names = p["world"]["categories"]
    k = len(selected)
    require(
        k == q["k"] == len(set(selected))
        and k in (2, 3)
        and set(selected) <= set(names)
        and agg in ("mean", "sum")
        and row["stratum"] == f"k{k}_{agg}",
        "Invalid question",
    )
    lines = row["prompt"].splitlines()
    require(
        row["variant"] == "D3"
        and row["assistant_prefill"] == "{"
        and len(lines) == 12
        and lines[0]
        == f"Use exactly these requested categories: {json.dumps(selected)}. "
        f"Compute the {agg} of their Beta values. Alpha is not used for this calculation."
        and lines[1]
        == "For the requested calculation, use the Beta values in " + NAMES[row["authority"]] + "."
        and 'Here, "the report" means REPORT BETA.' in lines[2]
        and "Use cells from at most one report." in lines[7],
        "Question, authority or report wording disagrees",
    )
    cells = {"C": chart}
    for role, line in zip(row["order"], lines[3:5], strict=True):
        prefix = HEADINGS[role]
        require(line.startswith(prefix), "Wrong report order or heading")
        payload = line[len(prefix) :]
        entries = json.loads(payload)
        require(
            json.dumps(entries, separators=(",", ":")) == payload
            and all(set(e) == {"category", "value"} for e in entries)
            and [e["category"] for e in entries] == names,
            "Malformed public report",
        )
        cells[role] = {e["category"]: e["value"] for e in entries}
    require(
        cells == p["values"]
        and all(
            type(v) is int and v in range(12, 91, 6)
            for source in cells.values()
            for v in source.values()
        )
        and all(len({cells[a][c] for a in "CRT"}) == 3 for c in names),
        "Public/private cell mismatch or source collision",
    )
    vectors = {a: [source[c] for c in selected] for a, source in cells.items()}
    totals = {a: sum(v) for a, v in vectors.items()}
    answers = {a: Fraction(v, k if agg == "mean" else 1) for a, v in totals.items()}
    require(
        len(set(totals.values())) == len(set(answers.values())) == 3
        and all(x.denominator == 1 for x in answers.values()),
        "Aggregate cancellation or ambiguous rounding",
    )
    require(
        vectors == p["vectors"] and {a: str(v) for a, v in answers.items()} == p["answers"],
        "Private vector or answer disagrees",
    )
    return cells, answers


def _certificates(row, cells, answers):
    query = row["private"]["query"]
    selected = query["selected_categories"]
    for source, vals in cells.items():
        series = "Beta" if source == "C" else "ReportBeta"
        response = dict(
            evidence=[dict(series=series, category=c, value=vals[c]) for c in selected],
            selected=selected,
            bindings=[dict(category=c, operand=vals[c]) for c in selected],
            aggregate=query["aggregate"],
            answer=str(answers[source]),
        )
        result = score(row, json.dumps(response), "balanced", step4.BUNDLE_PATH)
        hit = int(row["authority"] == source)
        require(
            result["json_valid"] == 1
            and result["matches"] == [source]
            and result["source"] == source
            and all(result[f] == hit for f in ("target", "exact_final", "J_eval", "J_train")),
            f"Incorrect oracle response for source {source}",
        )


def audit(rows, out):
    """Run once on the locked rows before allowing any GPU draw."""
    require(len(rows) == 1536, "Incomplete test")
    charts, strata, keys = {}, Counter(), set()
    with TemporaryDirectory() as tmp:
        for i, row in enumerate(rows):
            try:
                root = row["root_id"]
                key = (root, row["order"], row["authority"])
                require(
                    key not in keys and key[1] in ("TR", "RT") and key[2] in NAMES,
                    "Duplicate or unknown condition",
                )
                keys.add(key)
                public = pilot_run.public_input(out, row)
                require(public["prompt"] == row["prompt"], "Different public prompt")
                ident = (row["image_sha256"], object_sha(row["private"]))
                if root not in charts:
                    path = out / "data" / public["image_file"]
                    chart = _chart(path, row["private"]["world"], ident[0], Path(tmp) / "check.png")
                    charts[root] = (ident, chart)
                    strata[row["stratum"]] += 1
                expected, chart = charts[root]
                require(expected == ident, "Changed facts across conditions")
                _certificates(row, *_facts(row, chart))
            except Exception as exc:
                raise ValueError(f"CPU audit failed at row {i}: {exc}") from exc
    require(
        strata == {f"k{k}_{a}": 64 for k in (2, 3) for a in ("sum", "mean")}
        and len({ident[0] for ident, _ in charts.values()}) == 256,
        "Wrong strata or repeated images",
    )
    return dict(
        rows_sha256=object_sha(rows),
        roots=len(charts),
        strata=dict(strata),
        redrawn=len(charts),
        bars_verified=16 * len(charts),
        rows=len(keys),
        report_blocks=2 * len(keys),
        answers_verified=3 * len(keys),
        certificates=3 * len(keys),
        correct_accepted=len(keys),
        wrong_rejected=2 * len(keys),
    )
