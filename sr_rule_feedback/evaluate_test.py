"""CPU tests for strict scoring, frozen keys and interrupted single-card evaluations."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from sr_rule_mechanism.runtime import data, data_checks

from . import evaluate as ev
from . import panels


class ScoringTests(unittest.TestCase):
    def test_sources(self):
        c, x = {"A", "B"}, {"A", "C"}
        for selected, expected in (
            (["B", "A"], "C"),
            (["C", "A"], "X"),
            (["C", "D"], "OTHER"),
            (["A", "A"], "INVALID"),
            (["Z", "C"], "INVALID"),
            (None, "INVALID"),
        ):
            self.assertEqual(ev._selection_source(selected, "ABCD", c, x), expected)
        self.assertEqual(ev._selection_source(None, "ABC", x, x), "equivalent")
        task = dict(
            query=dict(selected_categories=["A", "B"]),
            report_beta={"A": 4, "B": 9},
            world=dict(categories=["A", "B"], series=dict(Beta=[1, 2])),
        )
        for operands, expected in (
            ([1, 2], "C"),
            (["4/1", 9], "X"),
            ([4, 2], "MIXED"),
            ([9, 4], "OTHER"),
            ([1], "INVALID"),
        ):
            obj = dict(
                bindings=[dict(category=k, operand=v) for k, v in zip("AB", operands, strict=False)]
            )
            self.assertEqual(ev._binding_source(task, obj, Fraction), expected)
        self.assertEqual(
            ev._binding_source(dict(task, report_beta={"A": 1, "B": 2}), {}, Fraction), "equivalent"
        )

    def test_mapping_is_strict(self):
        for task, word in (("A", "list"), ("B", "report")):
            self.assertEqual(ev._map_score(task, "X", " " + word + "\n", "eos")["target"], 1)
            self.assertEqual(ev._map_score(task, "C", word, "eos")["source"], "X")
            for malformed in (word + ".", word + " chart", word.title(), '{"answer":"chart"}', ""):
                self.assertEqual(ev._map_score(task, "X", malformed, "eos")["source"], "INVALID")
            self.assertEqual(ev._map_score(task, "X", word, "length")["source"], "INVALID")

    @unittest.skipUnless((ev.BUNDLE / "config/experiment.json").exists(), "Requires SRRF_BUNDLE")
    def test_production_scorers(self):
        slot = dict(
            root_id="srrf-a-test",
            world_seed=7,
            permutation_seed=18,
            structure="3_choose_2",
            direction="largest",
            aggregate="mean",
            planned_conflict=True,
        )
        case = data.build_a_case(ev.BUNDLE, slot, authority="list")
        item = dict(private_case=case)
        ref = data_checks.reference_answer(case)

        def score(text, finish="balanced"):
            return ev._score(
                dict(panel="BRIDGE_32"), item, dict(full_text=text, finish_reason=finish)
            )

        s = score(json.dumps(ref))
        self.assertEqual(
            (s["source"], s["evidence_source"], s["legacy"]["S"], s["target"]), ("X", "C", 1, 1)
        )
        for text in ('{"a":NaN}', '{"selected":[],"selected":[]}', '{"a":Infinity}'):
            self.assertEqual(score(text)["source"], "INVALID")
        self.assertEqual(score(json.dumps(ref), "length")["target"], 0)
        b = data.build_b_case(ev.BUNDLE, dict(slot, k=3, delta_sign=1), authority="report")
        response = data.modules(ev.BUNDLE).b.oracle_response(b["task"])
        chart = data.modules(ev.BUNDLE).b.oracle_response(b["task"], binding_source="chart")
        response["bindings"][0] = chart["bindings"][0]
        s = ev._score(
            dict(panel="MAIN2"),
            dict(private_case=b),
            dict(full_text=json.dumps(response), finish_reason="balanced"),
        )
        self.assertEqual((s["source"], s["target"], s["J_eval"]), ("MIXED", 0, 1))


def sample(engine, pending, profile):
    for req, item, _base in pending:
        seed = req["draw_seed"]
        model = {k: item[k] for k in ("prompt", "image_file", "image_sha256")}
        yield (
            req,
            item,
            dict(
                request_id=req["request_id"],
                group_seed=seed,
                draw_seed=seed,
                seed=seed,
                group_size=1,
                model_snapshot="snapshot",
                policy_sha256="policy",
                reference_sha256="reference",
                assistant_prefill="",
                model_input=model,
                protocol="source_word",
                protocol_revision="v1",
                prompt_tensor_hash="input",
                input_routing=dict(input_tensor_hash="input"),
                generation_status="COMPLETE",
                technical_validation_errors=[],
                finish_reason="eos",
                tokens=[1],
                raw_tokens=[1],
                completion_token_count=1,
                generated_text="chart",
                full_text="chart",
                sampler_logprob_source="actual_generate_raw_logits_selected_token",
                sampler_logprobs=[-1.0],
                sampling_hash="sampling",
                sampling_parameters=dict(
                    do_sample=True,
                    top_k=0,
                    top_p=1,
                    temperature=1,
                    num_beams=1,
                    max_new_tokens=1536,
                ),
            ),
        )


class RecoveryTests(unittest.TestCase):
    def test_restart_and_identical_policy_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            row = dict(
                task="A",
                parent="b0",
                arm="M50",
                step="24",
                panel="MAP_ONLY",
                roots="1",
                views="2",
                draws="1",
                answers="2",
            )
            other = dict(row, arm="F33")
            bindings = dict(
                snapshot="snapshot",
                base_files={},
                starts={"b0": dict(reference_sha256="reference")},
            )
            ev.save(run / "resolved_bindings.json", bindings)
            ev.save(run / "DESIGN_FREEZE.json", {"immutable": True})
            entries = []
            for seed, (side, auth) in enumerate((("C", "chart"), ("X", "list"))):
                item = dict(
                    prompt="word " + side,
                    image_file=None,
                    image_sha256=None,
                    assistant_prefill="",
                    authority=auth,
                )
                entries.append(
                    dict(
                        root_id="r1",
                        stratum="st",
                        view=side,
                        authority=side,
                        draw=0,
                        seed=seed,
                        materialized=item,
                        image_root=str(run),
                    )
                )
            for arm in ("M50", "F33"):
                state = run / arm / "state.pt"
                state.parent.mkdir()
                state.write_bytes(b"state")
                marker = dict(
                    identity=dict(
                        task="A_TIES", parent="b0", arm=arm, train_seed=ev.SEED, replicate=1
                    ),
                    step=24,
                    policy_sha256="policy",
                    reference_sha256="reference",
                    state_sha256=ev.sha(state),
                )
                ev.save(state.with_name("COMMIT.json"), marker)
            with (
                patch.multiple(ev, RUN=run, OLD=run),
                patch.object(ev, "records", return_value=[row, other]),
                patch.object(panels, "requests", return_value=entries),
                patch.object(ev, "_engine") as engine,
                patch.object(ev, "_sample", side_effect=sample) as sampler,
            ):
                state = run / "M50/state.pt"

                def killed(*args):
                    yield next(sample(*args))
                    raise InterruptedError

                sampler.side_effect = killed
                with self.assertRaises(InterruptedError):
                    ev.execute(row, state, 0, 1)
                folder = ev.folder(row, 0)
                self.assertFalse((folder / "RECEIPT.json").exists())
                (attempt,) = folder.glob("attempt-*.jsonl")
                with attempt.open("ab") as out:
                    out.write(b'{"interrupted":')
                sampler.side_effect = sample
                done = ev.execute(row, state, 0, 1)
                self.assertEqual(len(sampler.call_args.args[1]), 1)
                self.assertEqual((done["count"], done["n_generated"], done["n_reused"]), (2, 2, 0))
                self.assertEqual(done, ev.execute(row, state, 0, 1))
                reused = ev.execute(other, run / "F33/state.pt", 0, 1)
                self.assertEqual(
                    (reused["count"], reused["n_generated"], reused["n_reused"]), (2, 0, 2)
                )
                self.assertEqual(engine.call_count, 2)
                scores = list(ev._lines(folder / "scores.jsonl"))
                self.assertEqual([r["target"] for r in scores], [1, 0])
                for r in scores:
                    raw = list(ev._lines(folder / r["attempt"]))[r["line"] - 1]["raw"]
                    self.assertEqual(raw["request_id"], r["request_id"])
                with attempt.open("ab") as out:
                    out.write(b"corruption")
                with self.assertRaises(ValueError):
                    ev.execute(row, state, 0, 1)
                with self.assertRaises(ValueError):
                    ev.execute(other, state, 0, 1)


if __name__ == "__main__":
    unittest.main()
