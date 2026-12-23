"""Validation-free scheduling, causal selection, normalization and exact EMA invariants."""

import importlib.util
import random
from collections import Counter
from pathlib import Path
import unittest

import numpy as np

from research.t2i.t2i_gain_bank import DENSE, batches
from research.t2i.t2i_isolate_train import SPANS, NEW_SEEDS, order, rotation
from research.t2i.t2i_isolate_rules import (
    observations,
    rank_motion,
    low_signal,
    snr,
    quarter_snr,
    first_pair,
    anchor,
    exposure,
    count_choices,
    readouts,
    choose,
    PRIMARY,
)
from research.t2i.t2i_stopping_audit import excess, signs, nearest, summarize
from research.t2i.t2i_ema_train import Shadow, budget
from research.t2i.t2i_isolate_review import locate
from research.t2i.train_t2i_mask import WEIGHTS


def sample(n=3):
    ix = (3, 6, 7, 15).index(n)
    return dict(
        group=DENSE[ix], index=(2, 6, 12, 25)[ix], ids=list(range(100, 100 + n)), pixels=list(range(n))
    )


class Rotation(unittest.TestCase):
    def test_paired_intervals_refill_only_held_and_all_repeats_blocked(self):
        rng = random.getstate()
        for n in (3, 6, 7, 15):
            job = sample(n)
            sources = list(range(n)) * ((84 if n == 7 else 60) // n)
            random.Random(17).shuffle(sources)
            for seed in NEW_SEEDS:
                base = batches(len(sources), seed)
                variants = []
                for w in SPANS:
                    held = rotation(job, seed, w)
                    series = order(job, seed, w, sources)
                    variants.append(series)
                    self.assertEqual(len(series), 1000)
                    self.assertEqual(series[:100], order(job, seed, w, sources, total=100))
                    self.assertEqual(sum(a != b for a, b in zip(held, held[1:])), 1000 // w - 1)
                    hist = Counter(held[::w])
                    counts = [hist[k] for k in range(n)]
                    self.assertLessEqual(max(counts) - min(counts), 1)
                    for s, (old, new) in enumerate(zip(base, series)):
                        self.assertEqual(len(set(new)), 4)
                        self.assertNotIn(held[s], [sources[k] for k in new])
                        for u, v in zip(old, new):
                            self.assertEqual(u != v, sources[u] == held[s])
                for i, (a, b) in enumerate(zip(*variants)):
                    if i % 200 < 100:
                        self.assertEqual(a, b)
                    else:
                        self.assertNotEqual(rotation(job, seed, 100)[i], rotation(job, seed, 200)[i])
        self.assertEqual(random.getstate(), rng)

    def test_bad_plan(self):
        job = sample()
        job["pixels"][1] = 0
        with self.assertRaises(ValueError):
            rotation(job, 73, 100)
        with self.assertRaises(ValueError):
            rotation(sample(), 73, 99)
        with self.assertRaises(ValueError):
            order(sample(), 73, 100, [0, 0, 1, 2])

    def test_real_endpoints_and_isolated_source_not_all_excluded(self):
        events = []
        values = np.ones((4, 3, 4))
        for s in range(4):
            after = values * np.array([0.7, 1.2, 0.9])[None, :, None]
            events.append(
                dict(
                    before=values.copy(), after=after.copy(), used=[0], batch_before=2.0, batch_after=1.0
                )
            )
            values = after
        obs = observations(events, [2] * 4, 3)
        np.testing.assert_allclose(obs["fraction"], 0.1)
        np.testing.assert_allclose(obs["batch"], -np.log(0.7))
        np.testing.assert_allclose(obs["other"], -np.log(1.2))
        np.testing.assert_allclose(obs["train"], np.log(2))
        self.assertAlmostEqual(obs["log"].mean((1, 2)).sum(), -4 * np.log(0.9))
        self.assertFalse(obs["seen"].any())
        events[1]["before"][0, 2, 0] = 1.0
        with self.assertRaises(ValueError):
            observations(events, [2] * 4, 3)

    def test_isolation_failure_is_never_zero_gain(self):
        job = sample()
        held = rotation(job, 73, 100)
        ev = [
            dict(
                before=np.ones((4, 3, 4)),
                after=np.ones((4, 3, 4)),
                used=[k],
                batch_before=1.0,
                batch_after=1.0,
            )
            for k in held
        ]
        with self.assertRaisesRegex(ValueError, "Isolation breached"):
            readouts(job, 73, ev, [[k] * 4 for k in held], 100, {}, True)

    def test_soft_rank_without_time_gate(self):
        self.assertEqual(rank_motion({10: 2.0, 200: 2.0}, 0, 200), 0.0)
        m = rank_motion({100: 3.0, 200: 3.05}, 100, 200)
        self.assertAlmostEqual(m, 0.5)
        self.assertTrue(low_signal(0.07, 0))
        self.assertFalse(low_signal(0.07, m))
        self.assertTrue(low_signal(-0.1, m))
        self.assertFalse(low_signal(-0.2, m, batch=-1))
        self.assertFalse(low_signal(None, 0))
        self.assertIsNone(snr([1]))
        self.assertIsNone(snr([0.1] * 6))
        z = np.repeat(np.arange(4.0), 25).reshape(100, 1, 1)
        self.assertAlmostEqual(quarter_snr(z), 1.5 / np.std(np.arange(4.0), ddof=1) / 5)

    def test_linear_budget_actual_and_effective_exposures(self):
        visits = exposure([[0, 1, 2, 3] for _ in range(1000)], 4)
        out = count_choices(visits)
        self.assertEqual(out["count80"][0], 320)
        self.assertEqual(out["median320"][0], 320)
        self.assertEqual(out["effective80"][0], 320)
        self.assertEqual(out["active80"][0], 240)
        self.assertEqual(count_choices(exposure([[0, 1, 2, 3]] * 1000, 15))["count80"][0], 1000)
        self.assertEqual(budget(sample(15)), 1500)
        self.assertEqual(budget(sample(7)), 1000)

    def test_causality_and_fallback_charge(self):
        dates = [200, 400, 600, 800, 1000]
        self.assertEqual(first_pair({200: True, 600: True}, dates), (1000, 1000, False))
        signals = {200: True, 400: True, 600: False, 800: True}
        self.assertEqual(first_pair(signals, dates), (200, 400, True))
        self.assertEqual(anchor(signals, dates, 6), (480, 600, False))
        self.assertEqual(anchor({400: True, 600: True}, dates, 6), (400, 600, True))
        self.assertEqual(anchor(signals, dates, 3), (240, 240, False))

    def test_decisions_ignore_future_after_confirmation(self):
        a = [
            dict(
                step=t,
                batch=1.0,
                cumulative=0.0,
                snr=0.01,
                motion=0.3,
                snr_absolute=0.0,
                snr_log=0.0,
                sparse_snr=0.01,
                sparse_gain=0.1,
            )
            for t in range(200, 1001, 200)
        ]
        exposures = np.array([[s] * 4 for s in range(1, 1001)])
        base = [dict(step=q["step"], snr=0.02) for q in a]
        d = choose(a, a, exposures, base)
        self.assertEqual(d[PRIMARY], (200, 400, True))
        a[2].update(snr=100.0, batch=-1.0)
        self.assertEqual(choose(a, a, exposures, base)[PRIMARY], d[PRIMARY])

    def test_external_units_and_sign_permutations(self):
        self.assertEqual(nearest([300, 200], 250), 200)
        self.assertEqual(signs([1.0] * 9), 1 / 512)
        raw = {t: 1.2 for t in range(100, 801, 50)}
        raw[250] = 1.0
        smooth = {t: 0.95 for t in range(100, 801, 100)}
        smooth[400] = 0.90
        q = summarize("p", 3, 23, raw, smooth)
        self.assertEqual(q["raw80_step"], 250)
        self.assertEqual(q["raw80_coarse_step"], 200)
        self.assertAlmostEqual(q["ema100"], -5.0)
        self.assertAlmostEqual(q["ema100_self"], excess(0.95, 0.90))
        self.assertGreater(q["ema100_self"], 5)
        self.assertEqual(locate(Path("x"), "73-25-ema", 300), Path("x/train/73-25/ema/300") / WEIGHTS)
        self.assertEqual(locate(Path("x"), "73-25", 300), Path("x/train/73-25/snapshots/300") / WEIGHTS)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch test")
    def test_exact_ema_and_no_mutation(self):
        import torch

        a = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        b = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        z = Shadow([a, b], 0.5)
        with torch.no_grad():
            a.add_(2)
            b.add_(2)
        versions = [x._version for x in (a, b)]
        z.update(1)
        self.assertEqual(versions, [a._version, b._version])
        self.assertTrue(torch.equal(z.values[0], torch.full((2,), 2.0)))
        self.assertTrue(torch.equal(z.values[1], torch.ones(2)))
        self.assertTrue(torch.equal(a, torch.full_like(a, 3)))
        self.assertTrue(all(p.dtype == torch.float32 for p in z.values))
        with self.assertRaises(ValueError):
            z.update(1)
        with self.assertRaises(ValueError):
            z.update(3)

    def test_ema_fixed_budgets_match_selector_ids_after_csv_parse(self):
        from research.t2i.t2i_isolate_view import pick

        for key in (250.0, 300.0, 500.0, "80n", "100n", "80n+100"):
            item = pick({"method": key, "step": 500.0}, ["method", "step"])
            self.assertIsInstance(item["method"], str)
            self.assertIn(item["method"], ("250", "300", "500", "80n", "100n", "80n+100"))
            self.assertEqual(item["step"], 500)

    def test_three_denominators_and_capped_schedule(self):
        from research.t2i.t2i_isolate_score import ema_decisions, summaries
        from research.t2i.t2i_isolate_seal import ema_picks
        from crisp_qwen.core.io import atomic_json, write_csv
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "locked").mkdir()
            t = list(range(100, 1501, 10))
            atomic_json(
                root / "weights.json",
                {name: {str(s): name + str(s) for s in t} for name in ("73-25", "73-25-ema")},
            )
            write_csv(root / "locked/decisions.csv", list(ema_picks(root, "73-25", 73, sample(15))))
            rows = [
                dict(
                    seed=73,
                    group="pcb1/melt",
                    step=s,
                    variant=kind,
                    mse=(1.0 if s == 500 else 1.1) if kind == "raw" else (0.9 if s == 1100 else 0.95),
                )
                for s in t
                for kind in ("raw", "ema")
            ]
            series = ema_decisions(root, rows)
            q = next(
                v
                for v in series
                if v["scope"] == "fine" and v["method"] == "100n" and v["variant"] == "ema"
            )
            self.assertEqual(q["step"], 1500)
            self.assertEqual(q["best"], 1100)
            self.assertAlmostEqual(q["ref_pct"], -5)
            self.assertAlmostEqual(q["excess"], 100 * (0.95 / 0.9 - 1))
            self.assertEqual(q["joint_pct"], q["excess"])
            raw = next(
                v
                for v in series
                if v["scope"] == "fine" and v["method"] == "80n" and v["variant"] == "raw"
            )
            self.assertAlmostEqual(raw["joint_pct"], 100 * (1.1 / 0.9 - 1))
            capped = [v for v in series if v["scope"] == "previous" and v["method"] == "100n"]
            self.assertTrue(all(v["step"] == 1000 and v["capped"] for v in capped))
            self.assertTrue(list(summaries(series, ["scope", "variant", "method"])))

    def test_changed_choice_or_protocol_prevents_release(self):
        from tempfile import TemporaryDirectory
        from crisp_qwen.core.io import atomic_json
        from crisp_qwen.core.hashing import digest
        from research.t2i import t2i_isolate_seal as seal
        from research.t2i import t2i_isolate_rules as rules
        from research.t2i.t2i_isolate_review import check

        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "bank").mkdir()
            (root / "locked").mkdir()
            for f in (
                "design.txt",
                "amendment.txt",
                "bank/plan.json",
                "weights.json",
                "locked/decisions.csv",
                "locked/evidence.json",
            ):
                (root / f).write_text("initial")
            row = dict(
                arm="ema",
                inputs=seal.anchor_inputs(root),
                selector=digest(seal.__file__),
                rules=digest(rules.__file__),
                files={f.name: digest(f) for f in (root / "locked").iterdir()},
            )
            atomic_json(root / "locked/seal.json", row)
            self.assertTrue(seal.verify(root))
            for f in (
                "locked/decisions.csv",
                "bank/plan.json",
                "design.txt",
                "amendment.txt",
                "weights.json",
            ):
                (root / f).write_text("changed")
                with self.assertRaisesRegex(ValueError, "Unverified"):
                    check(root)
                (root / f).write_text("initial")
