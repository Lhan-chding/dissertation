from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import m50_test_panel as panel


def sample():
    private = dict(
        world=dict(categories=["a", "b"], series=dict(Alpha=[60, 72], Beta=[12, 18])),
        query=dict(selected_categories=["a", "b"], aggregate="sum", k=2),
        values=dict(C=dict(a=12, b=18), R=dict(a=18, b=24), T=dict(a=30, b=36)),
    )
    rows = []
    for order, auth in panel.CELLS:
        lines = ["prefix", auth, "instruction", "REPORT BETA: R", "Report T BETA: T", *["tail"] * 7]
        if order == "TR":
            lines[3:5] = reversed(lines[3:5])
        rows.append(
            dict(
                root_id="test",
                stratum="k2_sum",
                private=private,
                authority=auth,
                order=order,
                condition=order,
                variant="D3",
                image_sha256="image",
                assistant_prefill="{",
                prompt="\n".join(lines),
                seeds=[str(ord(auth))],
            )
        )
    return rows


class TestFrozenPanel(TestCase):
    def test_overlap_rejects_even_relabelled_beta_and_truncated_seed(self):
        block = sample()
        seen = {k: set() for k in ("image", "root", "chart", "beta", "seed")}
        self.assertIsNone(panel.admit(block, seen))
        new = sample()
        for r in new:
            r.update(root_id="new", image_sha256="other")
        self.assertEqual(panel.admit(new, seen), "chart")
        new[0]["private"]["world"]["series"]["Alpha"] = [12, 18]
        self.assertEqual(panel.admit(new, seen), "beta")
        new[0]["private"]["world"]["series"]["Beta"] = [72, 84]
        for r in new:
            r["seeds"] = [str(int(r["seeds"][0]) + 2**32)]
        self.assertEqual(panel.admit(new, seen), "seed")
        self.assertNotIn("new", seen["root"])

    def test_cell_collision_cancellation_and_noninteger_mean(self):
        p = sample()[0]["private"]
        self.assertTrue(panel.conflict(p))
        for a, b in [(12, 24), (18, 12)]:
            p["values"]["R"] = dict(a=a, b=b)
            self.assertFalse(panel.conflict(p))
        p["query"]["aggregate"] = "mean"
        p["values"]["R"] = dict(a=19, b=24)
        self.assertFalse(panel.conflict(p))

    def test_paired_prompt_and_randomness(self):
        build = SimpleNamespace(seed=lambda _, root, a, j: ord(a))
        with patch.object(panel.pilot_run, "public_input"):
            panel.validate_block(sample(), 0, build)
            for field, value in (
                ("seeds", ["123"]),
                ("prompt", "extra"),
                ("group_seed", "123"),
                ("image_sha256", "different"),
                ("assistant_prefill", ""),
            ):
                block = sample()
                block[-1][field] = value
                with self.assertRaises(ValueError):
                    panel.validate_block(block, 0, build)

    @skipUnless((panel.OUT / "plan.json").is_file(), "needs frozen server panel")
    def test_sealed_server_inputs(self):
        _, plan, rows = panel.setup()
        self.assertEqual(len(rows), 1536)
        self.assertEqual(len({r["image_sha256"] for r in rows}), 256)
        self.assertEqual(len({panel.pilot_run.seed_for(r) for r in rows}), 768)
        self.assertEqual(sorted(plan["strata"].values()), [64] * 4)
