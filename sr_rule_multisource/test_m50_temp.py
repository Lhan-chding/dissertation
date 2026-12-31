from unittest import TestCase, skipUnless

from . import m50_observe
from . import m50_panel as panel
from . import m50_temp as t
from . import m50_temp_report as stats


class TempTests(TestCase):
    def test_native_truncation_flag(self):
        raw = dict(truncated=False)
        value = m50_observe.observation(raw)
        self.assertIs(raw["truncated"], False)
        self.assertIs(type(value["truncated"]), int)
        self.assertEqual(m50_observe.observation(dict(truncated=True))["truncated"], 1)
        for bad in ("false", -1, None, 0.0):
            with self.assertRaises(ValueError):
                m50_observe.observation(dict(truncated=bad))

    def test_reward_not_identity_alone(self):
        draws = [
            dict(
                draw=i,
                target=int(i < 3),
                authority="T",
                source="T" if i < 3 else "R",
                J_train=0,
                J_eval=0,
                json_valid=1,
                truncated=0,
            )
            for i in range(8)
        ]
        s = stats.one_group(draws)
        self.assertEqual((s["both"], s["positive"]), (1, 0))
        draws[0].update(J_train=1, J_eval=1)
        self.assertEqual(stats.one_group(draws)["positive"], 1)
        draws[-1]["target"] = 1
        with self.assertRaises(ValueError):
            stats.one_group(draws)

    def test_probability(self):
        d = dict(
            completion_token_count=1,
            tokens=[2],
            sampler_logprobs=[-0.3],
            base_logprobs=[-0.6],
            sampler_logprob_source=t.SOURCE,
            sampling_parameters=dict(temperature=1.2),
            score_transform_verified=True,
        )
        t.check_draw(d, 1.2)
        for bad in (
            dict(sampler_logprobs=[-0.6]),
            dict(sampler_logprobs=[float("nan")]),
            dict(score_transform_verified=False),
            dict(sampler_logprob_source=t.BASE),
        ):
            with self.assertRaises(ValueError):
                t.check_draw(dict(d, **bad), 1.2)

    def test_off_target_reward_does_not_make_a_contrast(self):
        draws = [
            dict(
                draw=i,
                authority="C",
                source=src,
                target=int(src == "C"),
                J_train=int(src == "OTHER"),
                J_eval=int(src == "OTHER"),
                json_valid=1,
                truncated=0,
            )
            for i, src in enumerate(["OTHER", "C", "C", "R", "R", "R", "R", "T"])
        ]
        s = stats.one_group(draws)
        self.assertEqual((s["J"], s["J_off_target"], s["positive"], s["any_report"]), (1, 1, 0, 0))
        for i in (1, 3, 4):
            draws[i].update(J_train=1, J_eval=1)
        self.assertEqual(stats.one_group(draws)["positive"], 0)
        self.assertEqual(stats.one_group(draws)["any_report"], 1)

    @skipUnless((panel.OUT / "train.jsonl").exists(), "needs frozen panel")
    def test_jobs(self):
        rows = panel.read_rows(panel.OUT / "train.jsonl")
        jobs = t.schedule(rows)
        self.assertEqual(len(jobs), 264)
        self.assertEqual(len([j for j in jobs if j["reuse"] is None]), 248)
        groups = []
        for j in jobs:
            r = j["row"]
            if r["authority"] == "T":
                self.assertEqual(t.swap(t.swap(r))["prompt"], r["prompt"])
            groups.append(
                dict(
                    temp=j["temp"],
                    root_id=r["root_id"],
                    authority=r["authority"],
                    order=r["order"],
                    input=r["prompt"],
                    metrics=dict(positive=0, hit_group=1, J_group=0),
                )
            )
        self.assertEqual(stats.summarize(groups)["T_TR"]["1.2"]["groups"], 24)
        groups[0]["input"] = "oops"
        with self.assertRaises(ValueError):
            stats.summarize(groups)
