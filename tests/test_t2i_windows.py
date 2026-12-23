"""Small formula, causality and receipt checks for the AdamW window study."""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import atomic_json
from research.t2i import t2i_window_select as selection
from research.t2i.t2i_window_controls import previous_events, control_choices, single, verify
from research.t2i.t2i_window_review import inventory
from research.t2i.t2i_window_spectrum import direction, dot, spectral
from research.t2i.t2i_window_lar import probability
from research.t2i.t2i_window_select import precompute, rolling, plateau, alarm
from tests.test_t2i_gain import event


class Windows(unittest.TestCase):
    def test_factored_spectrum_and_frobenius(self):
        rng = np.random.RandomState(1)
        trials = [(rng.randn(5, 4, 9), rng.randn(5, 7, 4)) for _ in range(3)]
        full = [b @ a for a, b in trials]
        r, e = spectral(trials[0])
        v = np.linalg.svd(full[0], compute_uv=False) ** 2
        np.testing.assert_allclose(v.sum(1), e)
        p = v / v.sum(1, keepdims=True)
        np.testing.assert_allclose(np.exp(-np.sum(p * np.log(p), 1)), r)
        self.assertAlmostEqual(dot(trials[0], trials[1]), np.vdot(full[0], full[1]))
        for start in (None, trials[0]):
            vec = full[1] - (full[0] if start is not None else 0)
            delta = full[2] - full[1]
            cos, length = direction(start, trials[1], trials[2])
            self.assertAlmostEqual(
                cos, np.vdot(vec, delta) / (np.linalg.norm(vec) * np.linalg.norm(delta))
            )
            self.assertAlmostEqual(length, np.linalg.norm(delta))
        with self.assertRaises(ValueError):
            direction(None, trials[1], trials[1])

    def test_basis_change_does_not_create_a_turn(self):
        rng = np.random.RandomState(4)
        a, b = rng.randn(3, 4, 12), rng.randn(3, 11, 4)
        m = np.diag([2.0, 3.0, 0.25, -1.0])
        x = (a, b)
        y = (m @ a, 2 * b @ np.linalg.inv(m))
        self.assertAlmostEqual(direction(None, x, y)[0], 1.0)
        self.assertAlmostEqual(direction(None, y, x)[0], -1.0)

    def test_excluded_source_and_open_left_interval(self):
        all_seen = dict(event(179), used=[0, 1, 2])
        cache = precompute(
            [event(150), event(151, cross=0.4), all_seen, event(200, cross=-0.1), event(201)], 3
        )
        w = rolling(cache, 200, 50)
        self.assertEqual(w["n"], 2)
        self.assertEqual(w["seen"], 1)
        self.assertAlmostEqual(w["total"], 0.3)
        self.assertAlmostEqual(w["snr"], 0.15 / np.std([0.4, -0.1], ddof=1))
        self.assertAlmostEqual(w["balanced"], -np.log(0.6 * 1.1) / 2)
        self.assertIsNone(rolling(cache, 199, 10))
        self.assertIsNone(rolling(cache, 200, 10)["snr"])
        self.assertIsNone(rolling(precompute([event(198), event(200)], 3), 200, 50)["snr"])

    def test_actual_last_eligible_excludes_all_seen(self):
        items = [event(s) for s in range(1, 31)]
        for e in items[9:20]:
            e["used"] = [0, 1, 2]
        kept = previous_events(items, 3, 10)
        self.assertEqual([(r["step"], r["end"]) for r in kept], [(9, 10), (30, 30)])
        self.assertEqual(items[8]["end"], 9)
        steps, values = single(items, 3)
        np.testing.assert_array_equal(steps, [30])
        np.testing.assert_allclose(values, [0.1])

    def test_rank_mean_cannot_hide_layer_moves(self):
        pts = {s: {"rank": np.full(128, 3.0)} for s in [100, 200, 300]}
        self.assertFalse(plateau(pts, 200))
        self.assertTrue(plateau(pts, 300))
        pts[300]["rank"] += np.tile([-0.2, 0.2], 64)
        self.assertFalse(plateau(pts, 300))
        self.assertTrue(plateau(pts, 300, multiplier=2.0))

    def test_full_window_after_gate_and_confirmation_cost(self):
        rows = [dict(step=s, width=100, gain=-1.0, snr=0.05, cos=-0.2) for s in range(200, 701, 10)]
        self.assertEqual(alarm(rows, "Q2", 300), (400, 410, True, 400, 400))
        self.assertEqual(alarm(rows, "Q3", 300)[:3], (500, 510, True))
        self.assertEqual(alarm(rows, "joint", 300, confirm_gap=50)[:3], (500, 550, True))
        self.assertEqual(alarm(rows, "Q2", None), (1000, 1000, False, None, None))
        diagnostics = {k: v for k, v, _ in control_choices(rows, 300, 10, {})}
        self.assertEqual(diagnostics["carry_Q2"][:2], (300, 310))
        self.assertEqual(diagnostics["disjoint_rank_Q2"][:2], (400, 500))
        rows[21]["snr"] = None
        self.assertEqual(alarm(rows, "Q2", 300)[:2], (420, 430))
        self.assertEqual(alarm(rows[:24], "Q2", 300), alarm(rows, "Q2", 300))
        self.assertFalse(alarm(rows[:21], "Q2", 300)[2])

    def test_archived_coefficients_use_step_specific_centers(self):
        model = dict(
            fields=["b", "a"],
            coef=[0.1, 0.2],
            mean=np.array([[0.0, 0.0], [2.0, 1.0]]),
            scale=np.ones(2),
            prior=[0.25, 0.5],
        )
        p = probability(model, np.array([[1.0, 2.0], [1.0, 2.0]]), ["a", "b"])
        np.testing.assert_allclose(p, [0.65, 0.5])

    def test_decision_mutation_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "locked"
            out.mkdir()
            for f in [
                "design.txt",
                "weights.json",
                "locked/decisions.csv",
                "locked/signals.csv",
                "locked/rank.csv",
                "locked/receipts.json",
            ]:
                (root / f).write_text("placeholder")
            atomic_json(
                out / "lock.json",
                dict(
                    online=True,
                    design=digest(root / "design.txt"),
                    weights=digest(root / "weights.json"),
                    code=digest(selection.__file__),
                    files={p.name: digest(p) for p in out.iterdir()},
                ),
            )
            self.assertTrue(verify(root)[1])
            (out / "decisions.csv").write_text("new choice")
            with self.assertRaisesRegex(ValueError, "Invalid selection seal"):
                verify(root)
            (root / "bank").mkdir()
            atomic_json(root / "weights.json", {})
            atomic_json(root / "bank/plan.json", [])
            with self.assertRaises(ValueError):
                inventory(root)

    def test_synthetic_dense_observations_and_unchanged_endpoints(self):
        from research.t2i.t2i_gain_bank import batches, END
        from research.t2i.t2i_resume import fingerprint
        from research.t2i.t2i_window_train import dense_records
        from research.t2i.train_t2i_mask import WEIGHTS, SOURCE_SHA

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "observations/73-2"
            folder.mkdir(parents=True)
            (root / "bank").mkdir()
            bank = root / "bank/2.safetensors"
            bank.write_text("test training input")
            job = dict(index=2, group="grid/glue", ids=[4, 5, 6], files=list(range(13)), sha=digest(bank))
            paths = [
                root / "research/t2i" / f"t2i_{f}.py" for f in ("gain_train", "gain_bank", "window_train")
            ]
            paths[0].parent.mkdir(parents=True)
            for f in paths:
                f.write_text(f.name)
            key = fingerprint([job, 73, END, SOURCE_SHA, *map(digest, paths)])
            atomic_json(
                folder / "launch.json",
                dict(key=key, index=2, seed=73, trainer=SOURCE_SHA, device="test-cpu"),
            )
            trace = []
            events = []
            sources = list(range(3)) * 4
            values = np.ones((4, 3, 4)).tolist()
            for step, ids in enumerate(batches(len(sources), 73), 1):
                src = [sources[i] for i in ids]
                trace.append(dict(step=step, indices=ids, src=src, t=[7, 12, 31, 87], mse=1.0))
                events.append(
                    dict(
                        step=step,
                        end=step,
                        used=sorted(set(src)),
                        batch_before=1.0,
                        batch_after=0.9,
                        before=values,
                        after=values,
                        delta=0.2,
                        seconds=0.005,
                        total_seconds=0.01,
                    )
                )
            atomic_json(folder / "trace.json", dict(index=2, seed=73, sources=sources, updates=trace))

            def save():
                atomic_json(
                    folder / "signals.json",
                    dict(
                        index=2,
                        seed=73,
                        group=job["group"],
                        ids=job["ids"],
                        signals=events,
                        weights={str(s): str(s) for s in range(10, END + 1, 10)},
                        step=END,
                    ),
                )
                checks = {f: digest(folder / f) for f in ("signals.json", "trace.json", "launch.json")}
                atomic_json(
                    folder / "done.json",
                    dict(
                        key=key,
                        steps=END,
                        train_seconds=100,
                        probes=END,
                        files={**checks, WEIGHTS: "adapter"},
                    ),
                )

            save()
            probes, weights, stats = dense_records(root, job, 73)
            self.assertEqual(len(probes), END)
            self.assertEqual(len(weights), 100)
            self.assertTrue(0 < stats["skipped"] < END)
            events[1]["before"] = np.full((4, 3, 4), 1.2).tolist()
            save()
            with self.assertRaisesRegex(ValueError, "Broken AdamW transition"):
                dense_records(root, job, 73)

    def test_additive_log_gains_and_oracle_limit(self):
        try:
            from research.t2i.t2i_window_analysis import decompose, future_limit
        except ModuleNotFoundError as error:
            if error.name not in ("scipy", "matplotlib"):
                raise
            self.skipTest("Analysis environment required")
        a = event(1, own=0.5, cross=-0.4)
        b = event(2, own=0.1, cross=0.2)
        b["after"] *= a["after"] / a["before"]
        b["before"] = a["after"]
        block = list(decompose([a, b], 3, 2))[0]
        self.assertGreater(block["direct"], 0)
        self.assertLess(block["transfer"], 0)
        self.assertAlmostEqual(block["net"], block["direct"] + block["transfer"])
        self.assertAlmostEqual(block["net"], np.log(a["before"] / b["after"]).mean())
        b["before"] = a["before"]
        with self.assertRaises(ValueError):
            list(decompose([a, b], 3, 2))
        t, excess = future_limit(np.array([200, 300, 400]), np.array([1.0, 1.2, 1.5]), 250)
        self.assertEqual(t, 300)
        self.assertAlmostEqual(excess, 20.0)

    def test_absolute_reduction_and_log_ratio_use_the_same_templates(self):
        from research.t2i.t2i_window_scale import changes

        first = event(1, own=0.95, cross=0.20)
        second = event(2, own=0.55, cross=-0.10)
        for k in ("before", "after"):
            second[k] *= 3
        skipped = dict(event(3), used=[0, 1, 2])
        rows = changes([first, second, skipped], 3)
        np.testing.assert_array_equal(rows["absolute"][0], [1, 2])
        np.testing.assert_allclose(rows["absolute"][1], [1.0, -1.5])
        np.testing.assert_allclose(rows["log"][1], -np.log([0.8, 1.1]))
        second["before"][:, 2] = 0
        with self.assertRaises(ValueError):
            changes([second], 3)
