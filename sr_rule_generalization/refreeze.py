"""Output-blind K revision. Retain IDs, slots, RNG, target labels and all nonpilot records."""

import argparse
import importlib.util
from pathlib import Path

SOURCE = "cec64eb0d041ba9c865a909bc1fc56c5c77c71616736b67e4efcdf77b7756667"
REVISION = "K-v2-text-r1"
QUESTIONS = {
    3: "Who plays Teddie on Grace and Frankie?",
    4: "Who first recorded the song You've Got a Friend in Me?",
    6: "In the film Sorry, Wrong Number, the bedroom window overlooks "
    "the night skyline of what place?",
    7: "When was Russia added to the political forum of the Group of Seven that became the G8?",
    9: "Who was the youngest person to assume the office of president of the United States?",
    10: "In what year were seven athletes selected at the Indian national "
    "games for the next Summer Olympics with Sondhi as manager?",
    11: "When did the Houston Astros join the American League?",
    13: "When did the Rivingtons release The Bird's the Word?",
    14: "From what year were permissions granted to celebrate most "
    "of the Tridentine Mass in vernacular languages?",
    15: "How many locations did Wingstop have in its company profile at age 24?",
}


def revise(slot, row):
    out = dict(row, q=QUESTIONS.get(slot, row["q"]))
    for field in ("E", "D"):
        s = row[field]
        if slot == 5:
            # Flattened table includes a surname-first sort key even after substitution.
            s = s.replace("1959 Darin , Bobby ", "1959 Recipient: ").replace(
                " Edd Byrnes ", " Nominees: Edd Byrnes "
            )
        if slot == 7:
            s = s.replace(
                " , which the following year became known as the G8",
                " . The enlarged group became known as the G8",
            )
        if slot == 10:
            s = s.split(" The national hockey team and additional")[0]
        if slot == 11:
            s = s.split(" National League ( 1962")[0]
        if slot == 13:
            s = s.replace("their 1962 Billboard", "their Billboard")
        if slot == 14:
            s = "Permissions were granted from " + s.split("Permissions were thus granted from ")[1]
        out[field] = s
    return out


def prepare(kit, source, dest):
    spec = importlib.util.spec_from_file_location("knowledge", kit / "k_v2/knowledge.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    old = k.verify(source, "prepare")
    k.require(k.sha(source / "pilot_private.jsonl") == SOURCE, "Wrong pilot revision")
    rows = list(k.read(source / "pilot_private.jsonl"))
    fixed = [revise(i, x) for i, x in enumerate(rows, 1)]
    edits = []
    for i, (x, y) in enumerate(zip(rows, fixed, strict=True), 1):
        k.require(all(x[a] == y[a] for a in ("id", "K", "V")), "Label changed")
        a, b = y["K"][0], y["V"][0]
        k.require(
            k.norm(y["E"]).replace(a, b) == k.norm(y["D"])
            and k.contains(a, y["E"])
            and k.contains(b, y["D"])
            and not k.contains(a, y["D"])
            and not k.contains(b, y["E"])
            and not any(k.contains(ans, y["q"]) for ans in (a, b)),
            "Bad pair " + str(i),
        )
        if i == 5:
            k.require(not k.contains(" ".join(a.split()[::-1]), y["D"]), "Sort key leak")
        edits.append(
            dict(
                slot=i,
                id=x["id"],
                changes={
                    f: {"before": x[f], "after": y[f]} for f in ("q", "E", "D") if x[f] != y[f]
                },
            )
        )
    rest = {p: list(k.read(source / (p + "_private.jsonl"))) for p in ("train", "held")}
    all_rows = fixed + rest["train"] + rest["held"]
    k.require(
        len(all_rows) == 304
        and len({x["id"] for x in all_rows}) == 304
        and len({k.tokens(x["q"]) for x in all_rows}) == 304
        and len({k.tokens(x[f]) for x in all_rows for f in ("E", "D")}) == 608,
        "Duplicate texts",
    )
    jobs = [k.job(r, "pilotCB", n=8) for r in fixed]
    k.require(
        [(v["key"], v["rng"]) for v in jobs]
        == [(v["key"], v["rng"]) for v in k.read(source / "pilot_cb.jsonl")],
        "Slot streams",
    )
    dest.mkdir()
    for name, values in {"pilot_private": fixed, "pilot_cb": jobs, "text_delta": edits}.items():
        k.write(dest / (name + ".jsonl"), values)
    for p in rest:
        name = p + "_private.jsonl"
        (dest / name).write_bytes((source / name).read_bytes())
    k.seal(
        dest,
        dict(
            old,
            version=REVISION,
            selected=k.h(all_rows),
            original=k.sha(source / "manifest.json"),
            dataset_revision="3801dbf037c6f58b0e79246f2a8073ebe5656dad",
            revision_code=k.sha(Path(__file__)),
            changed_slots=[x["slot"] for x in edits if x["changes"]],
            pilot_only=True,
        ),
    )
    print(k.dump(k.verify(dest, "prepare")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "source", "dest"):
        parser.add_argument(field, type=Path)
    prepare(**vars(parser.parse_args()))
