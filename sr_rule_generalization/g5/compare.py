"""Cross two frozen endpoints with two cue versions. All native scores stay intact."""

import argparse
import json
from pathlib import Path

from sr_rule_generalization.g4u import readout as r
from sr_rule_generalization.g5.source import route


def prompt_pairs(original, repaired, cell):
    x, y = original["r"], repaired["r"]
    changed = {"prompt", "model_input", "prompt_tensor_hash", "old_input_id"}
    expected = route(x["prompt"])
    r.need(
        y["prompt"] == expected
        and y["model_input"] == dict(x["model_input"], prompt=expected)
        and all(x[k] == y[k] for k in set(r.PAIRED) - changed)
        and x["policy_sha256"] == y["policy_sha256"]
        and original["s"]["version"] == repaired["s"]["version"],
        "unexpected intervention",
    )
    schema = json.loads(x["prompt"].splitlines()[-2])
    key = original["key"]
    block = "G" if ".M50." in key else key.split(".")[1]
    return dict(
        key=key,
        draw=original["draw"],
        block=block,
        cell=cell,
        operation=schema["aggregate"],
        image=x["model_input"]["image_sha256"],
        original=r.endpoint(original, schema, cell),
        repaired=r.endpoint(repaired, schema, cell),
    )


def delta(data, old, new):
    out = []
    for d in data:
        a, b = d[old], d[new]
        same = a["operands"] is not None and a["operands"] == b["operands"]
        switch = (
            d["block"] != "ONLY"
            and d["cell"].endswith("D")
            and {a["source"], b["source"]} == {"C", "X"}
        )
        out.append(
            dict(
                **{k: d[k] for k in ("key", "draw", "block", "cell", "operation", "image")},
                same_text=int(d[old + "_text"] == d[new + "_text"]),
                same_operands=int(same),
                switch=int(switch),
                **{"pre_" + k: v for k, v in a.items()},
                **{"post_" + k: v for k, v in b.items()},
            )
        )
    return out


def metrics(draws):
    dev = [d for d in draws if d["block"] == "DEV"]
    pairs = r.dev_pairs(draws)
    summary = {"dev": r.summary(dev), "all": r.summary(draws), "pairs": {}}
    for cell in ("CD", "XD"):
        summary[cell] = r.summary([d for d in dev if d["cell"] == cell])
    for op in ("sum", "mean"):
        summary[op] = r.summary([d for d in dev if d["operation"] == op])
    for k in ("both_c", "both_J"):
        summary["pairs"][k] = {p: sum(x[p + "_" + k] for x in pairs) for p in ("pre", "post")}
        summary["pairs"][k].update(
            gain=sum(x["pre_" + k] < x["post_" + k] for x in pairs),
            loss=sum(x["pre_" + k] > x["post_" + k] for x in pairs),
        )
    c = summary["pairs"]["both_c"]
    summary["improved_without_side_loss"] = c["post"] > c["pre"] and all(
        summary[k]["post_c"] >= summary[k]["pre_c"] for k in ("CD", "XD")
    )
    return summary


def run(parent, trial, out):
    cells = {g["key"]: g["cell"] for g in r.load(parent / "G4F/audit.json")["groups"]}
    receipt = r.load(parent / "done.json")
    r.need(receipt["parent"] == r.BASE and receipt["updates"] == 1, "parent")
    panels = {}
    previous = {}
    for name, sub, pin in (("pre", "pilot", r.BASE), ("post", "post", receipt["records"])):
        src = parent / sub / "records.jsonl"
        dest = trial / name / "pilot/records.jsonl"
        done = r.load(trial / name / "done.json")
        r.need(
            done["endpoint"] == name
            and done["updates"] == 0
            and r.sha(src) == pin
            and r.sha(dest) == done["records"]
            and r.sha(trial / name / "audit.json") == done["audit"],
            "bad endpoint",
        )
        old, new = r.keyed(r.rows(src), 200), r.keyed(r.rows(dest), 200)
        r.need(old.keys() == new.keys(), "keys")
        for k, x in old.items():
            y = new[k]
            cell = cells.get(k[0], ("CD" if x["r"]["prompt"].endswith("CHART") else "XD"))
            z = prompt_pairs(x, y, cell)
            if name == "pre":
                panels[k] = {
                    f: z[f] for f in ("key", "draw", "block", "cell", "operation", "image")
                }
            for ver, item in (("original", x), ("repaired", y)):
                panels[k][name + ver] = z[ver]
                panels[k][name + ver + "_text"] = item["r"]["full_text"]
            if name == "post":
                r.need(all(y["r"][f] == previous[k]["r"][f] for f in r.PAIRED), "replay")
        previous = new
    out.mkdir(exist_ok=False)
    results = {}
    for name, left, right in [
        ("prompt_g0", "preoriginal", "prerepaired"),
        ("prompt_g1", "postoriginal", "postrepaired"),
        ("update_old", "preoriginal", "postoriginal"),
        ("update_new", "prerepaired", "postrepaired"),
    ]:
        draws = delta(panels.values(), left, right)
        r.table(out / (name + ".csv"), draws)
        r.table(out / (name + "_pairs.csv"), r.dev_pairs(draws))
        results[name] = metrics(draws)
    results["behavior_repair"] = all(
        results[k]["improved_without_side_loss"] for k in ("prompt_g0", "prompt_g1")
    )
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("behavior", results["behavior_repair"])
    for k in ("prompt_g0", "prompt_g1", "update_old", "update_new"):
        s = results[k]
        print(
            k,
            s["pairs"],
            {
                c: (
                    s[c]["pre_c"],
                    s[c]["post_c"],
                    s[c]["pre_J"],
                    s[c]["post_J"],
                    s[c]["switch_gain"],
                    s[c]["switch_loss"],
                )
                for c in ("CD", "XD", "dev", "all")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("parent", "trial", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
