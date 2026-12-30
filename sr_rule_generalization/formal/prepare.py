"""Freeze one formal native G4F comparison using the v2 panel and mask functions."""

import argparse
import hashlib
import importlib.util
from pathlib import Path

from sr_rule_generalization.v4 import cues, series_fix

V2_SCRIPT = "c027b4e478dbe9dd3f315496534049e723463c642c9831d5cd45e050fa872168"
RENDERER = "2718f31bf3fb279e4f224432fa68b32e1b57b690f326a515f737eb353ab5b2c4"
AUDIT = "b06780e48cbed68c0189debf51836eb1696fd49f56ccd2d770d967c09441992d"
RAW = "80123c350066d211c1afe4c634cd2000a4518c1733668c011187c742a9da8b32"
COMMIT = "c1b7122dfb15ee22a9499db30e33cbb681ddf95f8245f09ce1a91071597fec92"
HOLD = "ef40023d293671bc754534d9103c9fc3a08c5e816e2f72135bfa499c01962240"


def checked_module(path, pin):
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"Unregistered dependency {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def review(src, pilot):
    # Preserve the original HOLD separately. Only the repaired B interface passed.
    g4f = pilot / "G4F"
    if not g4f.exists():
        g4f = pilot.parent / "sr_rule_gemma_series_20261229/G4F"
    done = src.load(g4f / "done.json")
    check = src.load(pilot / "update_B.json")["checks"]
    commit = pilot / "pilot/U_B/COMMIT.json"
    step = src.load(pilot / "done.json")
    src.need(
        done["audit"] == src.sha(g4f / "audit.json") == AUDIT
        and done["records"] == src.sha(pilot / "pilot/records.jsonl") == step["parent"] == RAW
        and done["decision"] == "BILATERAL"
        and step["updates"] == 1
        and step["commit"] == check["commit_sha256"] == src.sha(commit) == COMMIT
        and src.load(commit)["identity"]["g0_sha256"] == src.G0
        and all(
            check[k] is True
            for k in (
                "snapshot_locked",
                "visual_forward",
                "prefix_once",
                "scorer_regression",
                "group_rng",
                "mask_test",
                "token_logprob_check",
                "reference_frozen",
                "update_finite",
                "policy_changed",
                "checkpoint_reload",
            )
        ),
        "G4F pilot or engineering evidence changed",
    )
    audit = src.load(g4f / "audit.json")
    cells = audit["by_cell"]
    src.need(
        audit["stage"] == "G4F"
        and audit["signal"] == "BILATERAL"
        and all(audit["checks"].values())
        and all(
            cells[k]["n"] == n and cells[k]["V"] >= 0.90 * n and cells[k]["truncated"] <= 0.05 * n
            for k, n in (("DEV", 64), ("G", 128))
        )
        and audit["G_total"]["mixed"] >= 4
        and all(cells["G_" + k + "D"]["positive"] >= 1 for k in "CX"),
        "G4F signal or format",
    )
    hits = {k: cells["DEV_" + k + "D"]["c"] for k in "CX"}
    single = "MZERO_C" if hits["C"] - hits["X"] >= 4 else "MZERO_L"
    src.need(hits == {"C": 26, "X": 6} and single == "MZERO_C", "wrong DEV panel")
    return dict(
        original_v2=dict(decision="HOLD", gate_sha256=HOLD),
        interface="G4F",
        candidate_task="B",
        decision="BILATERAL",
        automatic_launch=False,
        pilot_sha256=AUDIT,
        raw_sha256=RAW,
        engineering_commit=COMMIT,
        g0_sha256=src.G0,
        dev_hits_of_32=hits,
        single=single,
        kept_side="X",
        G_total=audit["G_total"],
        G_CD=cells["G_CD"],
        G_XD=cells["G_XD"],
        checks=audit["checks"],
    )


def transform(src, row, image):
    """Exactly the existing L -> G4F public transformations, including both input IDs."""
    src.need(row["task"] == "B" and row["assistant_prefill"] == "{", "scope")
    first = src.prompt(row["prompt"])
    text = series_fix.chart(first)
    side = {"C": "CHART", "X": "REPORT"}[row["authority"]]
    src.need(text.endswith("Active source for every field: " + side), "cue mismatch")
    previous = src.digest(["L", row["old_input_id"], first, image])
    return dict(
        row,
        image_sha256=image,
        prompt=text,
        old_input_id=src.digest(["G4F", previous, text, image]),
    )


def targets(src, original, out, records):
    first = {x["key"]: x["r"] for x in records if x["key"].startswith("B.M50.") and x["draw"] == 0}
    src.need(len(first) == 16, "first batch")
    images = {}
    out.mkdir()
    for row in original:
        world = row["private_case"]["task"]["world"]
        old = row["image_sha256"]
        if old not in images:
            data = src.labelled(world)
            digest = hashlib.sha256(data).hexdigest()
            with (out / (digest + ".png")).open("xb") as stream:
                stream.write(data)
            images[old] = (world, digest)
        scene, image = images[old]
        src.need(scene == world, "same image, different scene")
        target = transform(src, row, image)
        if row.get("step") == 1:
            r = first[row["key"]]
            src.need(
                r["prompt"] == target["prompt"]
                and r["model_input"]["image_sha256"] == image
                and r["old_input_id"] == target["old_input_id"]
                and str(r["group_seed"]) == target["group_seed"]
                and str(r["draw_seed"]) == target["draw_seeds"][0],
                "G4F first batch drift " + row["key"],
            )
        yield target
    src.need(len(images) == 512, "image coverage")


def freeze(v2, pilot, out, plan_source):
    src = checked_module(plan_source, RENDERER)
    gv = checked_module(v2 / "gemma_v2/gemma.py", V2_SCRIPT)
    gate = review(src, pilot)
    parent = v2.parent
    previous = parent / "out/review.bwNo2iBX/g_gate/gate.json"
    summary = parent / "G/pilot/audit_1798525968753382614/review/pilot_summary.json"
    if not previous.exists():
        previous = parent / "evidence/g_gate/gate.json"
        summary = parent / "evidence/G/review/pilot_summary.json"
    original_gate = gv.assess(summary)
    src.need(
        gv.digest(previous) == HOLD
        and original_gate == gv.load(previous)
        and original_gate["decision"] == "HOLD"
        and original_gate["g0_sha256"] == gate["g0_sha256"],
        "original gate mismatch",
    )
    gate["original_v2"]["pilot_sha256"] = gv.digest(summary)
    kit = v2 / "gemma_kit"
    src.need(src.sha(kit / "SHA256SUMS") == src.KIT, "original kit")
    pins = {
        name: h
        for h, name in (s.split(maxsplit=1) for s in (kit / "SHA256SUMS").read_text().splitlines())
    }
    names = {a: f"locked/data/B_{a}.jsonl" for a in ("M50", "MZERO_L", "MAIN2")}
    sources = {s: src.sha(kit / s) for s in [*names.values(), "locked/data/pilot.jsonl"]}
    src.need(all(pins[s] == h for s, h in sources.items()), "original manifests")
    data = {a: gv.rows(kit / s) for a, s in names.items()}
    main = data.pop("MAIN2")
    keys = gv.panel(main, "B", 2, 128)
    masks = gv.masks(data, "M50", gate["single"], "B")
    selected = {x["key"] for x in keys}
    original = data["M50"] + [r for r in main if r["key"] in selected]
    src.need(
        len({r["key"] for r in original}) == len(original) == 640
        and len(keys) == 512
        and len(masks) == 768,
        "budget",
    )
    out.mkdir(parents=True, exist_ok=False)
    records = src.read(pilot / "pilot/records.jsonl")
    gv.lines(out / "targets.jsonl", targets(src, original, out / "img", records))
    gv.lines(out / "train_masks.jsonl", masks)
    gv.lines(out / "eval_keys.jsonl", keys)
    gv.save(out / "gate.json", gate)
    files = {
        s: src.sha(out / s)
        for s in ("eval_keys.jsonl", "train_masks.jsonl", "gate.json", "targets.jsonl")
    }
    plan = dict(
        task="B",
        dual="M50",
        single=gate["single"],
        legacy=False,
        draws=2,
        model=gv.MODEL,
        parent="g0",
        g0_sha256=src.G0,
        train_seed=gv.SEED,
        step=24,
        roots=128,
        train_draws=6144,
        eval_draws=len(keys) * 3,
        cost_proxy_hours=None,
        automatic_launch=False,
        pilot_sha256=AUDIT,
        sources=sources,
        script=V2_SCRIPT,
        files=files,
        interface="G4F",
        prepare_sha256=src.sha(__file__),
        renderer_sha256=RENDERER,
        template={m.__name__: src.sha(m.__file__) for m in (cues, series_fix)},
    )
    gv.save(out / "plan.json", plan)
    print("B G4F", plan["dual"], plan["single"], "plan SHA256", src.sha(out / "plan.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v2", "pilot", "out", "plan-source"):
        parser.add_argument("--" + name, type=Path, required=True)
    freeze(**vars(parser.parse_args()))
