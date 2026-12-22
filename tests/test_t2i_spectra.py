"""Training diagnostics use only low-rank factors and fixed training probes."""

import importlib.util
import unittest

import numpy as np


class SpectraChecks(unittest.TestCase):
    def test_low_rank_matches_dense_and_is_invariant_to_basis(self):
        from research.t2i.t2i_spectra import spectrum

        rng = np.random.default_rng(24)
        a, b = rng.normal(size=(4, 9)), rng.normal(size=(7, 4))
        dense = np.linalg.svd(b @ a, compute_uv=False)[:4]
        p = dense**2 / (dense**2).sum()
        for aa, bb in [(a, b), (np.diag([4, 1, 0.5, 2]) @ a, b @ np.diag([0.25, 1, 2, 0.5]))]:
            s = spectrum(aa, bb)
            np.testing.assert_allclose(s["p"], p, rtol=1e-9)
            self.assertAlmostEqual(s["rank"], np.exp(-np.dot(p, np.log(p))))
            self.assertAlmostEqual(s["energy"], (dense**2).sum())
        self.assertAlmostEqual(spectrum(np.eye(4), np.ones((9, 4)))["rank"], 1)
        with self.assertRaises(ValueError):
            spectrum(a, b * 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Full environments only")
    def test_alignment_is_batch_rms_log_ratio(self):
        import torch
        from research.t2i.t2i_spectra import energies, spectrum
        from research.t2i.t2i_alignment import lar

        a = torch.arange(12).reshape(3, 4).float()
        b = torch.arange(15).reshape(5, 3).float()
        x = torch.arange(48).reshape(2, 6, 4).float()
        y = x @ ((b @ a).T)
        x2, y2 = energies(x, a, b.T @ b).sum(0).tolist()
        expected = torch.log(y.square().mean() / (x.square().mean() * (b @ a).square().mean())) / (
            2 * np.log(4)
        )
        self.assertAlmostEqual(
            lar(x2, y2, spectrum(a.numpy(), b.numpy())["energy"], 4), expected.item(), places=6
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Full environments only")
    def test_noise_split_does_not_mix_or_lose_change_energy(self):
        import torch
        from research.t2i.t2i_spectra import Changes

        ch = Changes()
        z = torch.zeros(4, 3)
        self.assertIsNone(ch.update(z))
        line = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        self.assertIsNone(ch.update(line))
        line[1] *= -1
        scores = ch.update(line)
        np.testing.assert_allclose(scores["cos"], [1, -1, 1, 1])
        self.assertAlmostEqual(scores["pooled"], 22 / 30)
        self.assertAlmostEqual(sum(scores["share"]), 1.0)

    def test_online_votes_do_not_look_ahead_or_score_validation(self):
        from research.t2i.t2i_spectra import policy

        rows = [
            dict(
                step=i * 100,
                rank=2.0 if i else None,
                clean=4,
                cos=[0.981] * 4 if i >= 2 else None,
                pooled=0.98 if i >= 2 else None,
            )
            for i in range(11)
        ]
        rows[2]["rank"] = 1.5
        self.assertIsNone(policy(rows[:5])["joint"])
        self.assertEqual(policy(rows[:6])["joint"], 500)
        self.assertEqual(policy(rows)["joint"], 500)
        self.assertEqual(policy(rows)["corr"], 300)
        dirty = [dict(r, val_loss=0.0) for r in rows]
        with self.assertRaises(ValueError):
            policy(dirty)
        with self.assertRaises(ValueError):
            policy(rows[1:])

    def test_deceleration_is_detected_at_confirmation(self):
        from research.t2i.t2i_spectra import policy

        seq = [2, 1.8, 1.6, 1.4, 1.39, 1.38]
        rows = [
            dict(
                step=i * 100,
                rank=r if i else None,
                clean=r,
                cos=[0.96] * 4 if i >= 2 else None,
                pooled=0.96 if i >= 2 else None,
            )
            for i, r in enumerate(seq)
        ]
        self.assertEqual(policy(rows)["slow_clean"], 500)
        self.assertEqual(policy(rows)["slow_rank"], 500)
        self.assertIsNone(policy(rows)["joint"])
        self.assertIsNone(policy(rows[:5])["slow_rank"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Full environments only")
    def test_clean_ranks_match_the_existing_aggregate(self):
        import torch
        from research.t2i.t2i_probe import split_clean
        from research.t2i.t2i_alignment import centered, effective_rank

        torch.manual_seed(2)
        y = torch.randn(4, 12, 7)
        x = torch.randn(4, 12, 7)
        s = torch.tensor([0.875, 0.625, 0.375, 0.125])
        keep = torch.tensor([True] * 12)
        by_noise = split_clean(centered(y), [(x, keep, s, s)])
        self.assertAlmostEqual(np.mean(by_noise), effective_rank(x - y * s[:, None, None]), places=5)

    def test_template_concentration_counts_distinct_draws_and_splits_ties(self):
        from research.t2i.t2i_templates import coverage

        # Two draws close to template zero, one to template one. Invalid draws are excluded.
        x = coverage([[0], [0], [1], []], 2)
        self.assertAlmostEqual(x["collision"], 1 / 3)
        self.assertAlmostEqual(x["dominant"], 2 / 3)
        self.assertAlmostEqual(coverage([[0, 1], [0, 1]], 2)["collision"], 0.5)
        self.assertAlmostEqual(coverage([[0], [0]], 3)["coverage"], 1 / 3)
        with self.assertRaises(ValueError):
            coverage([[0], []], 2)

    def test_time_roundoff_is_allowed_but_never_reordered(self):
        from research.t2i.t2i_probe import valid_grid, SIGMAS

        self.assertTrue(valid_grid([0.8750000596, 0.625, 0.37500003, 0.125], SIGMAS))
        self.assertFalse(valid_grid(SIGMAS[::-1], SIGMAS))
        self.assertFalse(valid_grid(SIGMAS, [0.875, 0.625, 0.375, 0.124]))

    def test_same_cost_baseline_only_shuffles_within_product(self):
        from research.t2i.t2i_lar import exchange

        d = {
            "a/y": {300: {"q": 2}, 700: {"q": 4}},
            "a/x": {300: {"q": 0}, 700: {"q": 5}},
            "b/z": {700: {"q": 8}},
        }
        scores = exchange(d, {"a/y": 300, "a/x": 700, "b/z": 700}, "q")
        self.assertAlmostEqual(scores["observed"], 5)
        self.assertAlmostEqual(scores["random"], 4.5)
        self.assertAlmostEqual(scores["p_ge"], 0.5)

    def test_demean_drops_both_label_and_common_time_trends(self):
        from research.t2i.t2i_lar import residual

        q = np.arange(6).reshape(2, 3)
        np.testing.assert_allclose(residual(q), 0)
        np.testing.assert_allclose(residual([[1, -1], [-1, 1]]), [[1, -1], [-1, 1]])

    def test_lock_refuses_changed_trace(self):
        from research.t2i.t2i_lar import locked
        from crisp_qwen.core.io import atomic_json
        from crisp_qwen.core.hashing import digest
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "predictions.json"
            atomic_json(path, {"test": 300})
            atomic_json(folder / "lock.json", dict(predictions=digest(path)))
            atomic_json(path, {"test": 400})
            with self.assertRaises(ValueError):
                locked(folder)

    def test_decision_uses_weight_rank_and_scalar_clean_rank(self):
        from research.t2i.t2i_lar import signal_points

        detail = [
            dict(
                step=200,
                rank=1.23,
                clean=4.5,
                cos875=0.98,
                cos625=0.99,
                cos375=0.91,
                cos125=0.86,
                pooled=0.95,
            )
        ]
        self.assertEqual(
            signal_points(detail),
            [dict(step=200, rank=1.23, clean=4.5, cos=[0.98, 0.99, 0.91, 0.86], pooled=0.95)],
        )

    def test_confirmation_has_fixed_controls_and_reuses_repeated_weights(self):
        from research.t2i.t2i_lar_check import confirm_steps

        self.assertEqual(
            confirm_steps(dict(joint=None, balanced=1000, corr=600, rank=300, slow_joint=600)),
            [300, 500, 600, 1000],
        )

    def test_confirmation_rejects_reordered_samples(self):
        from research.t2i.t2i_lar_score import check_slots
        from research.t2i.t2i_lar_check import SEED, N

        rows = [dict(seed=SEED + i, index=i, group="g") for i in range(N)]
        check_slots(rows, "g")
        with self.assertRaises(ValueError):
            check_slots(rows[::-1], "g")
        with self.assertRaises(ValueError):
            check_slots(rows[:20], "g")

    def test_lag_uses_the_next_increment_without_demeaning_the_same_endpoint(self):
        from research.t2i.t2i_lar import lagged

        xs = np.array([[2.0, 4.0, 3.0, 7.0]])
        ys = np.array([[1.0, 2.0, 3.0, 5.0]])
        a, b = lagged(xs, ys, "next")
        np.testing.assert_array_equal(a, [[2.0, 4.0, 3.0]])
        np.testing.assert_array_equal(b, [[1.0, 1.0, 2.0]])
        a, b = lagged(xs, ys, "increments")
        np.testing.assert_array_equal(a, [[2.0, -1.0, 4.0]])
        np.testing.assert_array_equal(b, [[1.0, 1.0, 2.0]])

    def test_view_binds_all_masks_to_matching_generations(self):
        from research.t2i.t2i_lar_view import numeric

        self.assertEqual(
            numeric({"step": "500", "near": "0.75", "rank": "", "group": "grid/glue", "rule": "500"}),
            {"step": 500.0, "near": 0.75, "rank": None, "group": "grid/glue", "rule": "500"},
        )
        with self.assertRaises(ValueError):
            numeric({"rank": "NaN"})

    def test_excluding_an_influential_group_recomputes_the_denominator(self):
        from research.t2i.t2i_lar_view import sensitivity

        records = [
            dict(group=k, step=s, quality=v)
            for k, s, v in [("a", 500, 0.9), ("a", 1000, 0.5), ("b", 500, 0.4), ("b", 1000, 0.6)]
        ]
        effects = sensitivity(records, {"a": {"slow_joint": 500}, "b": {"slow_joint": 500}})
        self.assertAlmostEqual(effects["a"], -0.2)
        self.assertAlmostEqual(effects["b"], 0.4)
