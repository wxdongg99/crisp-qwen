"""Ten-step mask replay should fail loudly on anchor drift and protocol changes."""

import unittest
import importlib.util


class DenseTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch")
    def test_anchor_comparison_is_exact_not_metadata_dependent(self):
        import torch
        from analysis.t2i_dense_train import compare

        a = {"x": torch.tensor([0.25, 0.0]), "y": torch.ones(4)}
        b = {k: v.clone() for k, v in reversed(list(a.items()))}
        self.assertTrue(compare(a, b)["exact"])
        b["y"][1] = 1.01
        self.assertFalse(compare(a, b)["exact"])
        with self.assertRaises(ValueError):
            compare(a, {"x": a["x"]})

    def test_intervals_include_both_neighbours_outside_focus(self):
        from analysis.t2i_dense_train import STEPS, FOCUS

        self.assertEqual(len(STEPS), 100)
        self.assertEqual(FOCUS, list(range(550, 751, 10)))
        self.assertTrue(set(FOCUS) <= set(STEPS))

    def test_lar_blocks_use_all_four_branches_and_noise_bins(self):
        from analysis.t2i_dense_probe import collapse
        import numpy as np

        mat = np.arange(512).reshape(32, 4, 4) / 1024
        features = collapse(mat, [[0, 9], [10, 21], [22, 31]])
        self.assertAlmostEqual(features["mid_v"], mat[10:22, 2].mean())
        self.assertAlmostEqual(features["late"], mat[22:].mean())
        self.assertAlmostEqual(features["early_v_875"], mat[:10, 2, 0].mean())
        self.assertAlmostEqual(features["total"], mat.mean())
        with self.assertRaises(ValueError):
            collapse(mat[:31], [[0, 9], [10, 21], [22, 31]])

    def test_switches_move_both_lora_factors_and_only_requested_blocks(self):
        from analysis.t2i_dense_render import patch_keys

        m = {
            f"transformer.transformer_blocks.{i}.attn.{pr}.lora_{side}.weight"
            for i in range(32)
            for pr in ["to_q", "to_k", "to_v", "to_out.0"]
            for side in "AB"
        }
        bands = [[0, 9], [10, 21], [22, 31]]
        self.assertEqual(len(patch_keys(m, "mid_v", bands)), 24)
        self.assertEqual(patch_keys(m, "all_v", bands) | patch_keys(m, "not_v", bands), m)
        self.assertFalse(patch_keys(m, "all_v", bands) & patch_keys(m, "not_v", bands))
        self.assertEqual(set.union(*(patch_keys(m, k, bands) for k in ("early", "mid", "late"))), m)
        self.assertEqual(patch_keys(m, "600", bands), set())
        self.assertEqual(patch_keys(m, "700", bands), m)
        with self.assertRaises(ValueError):
            patch_keys(m, "wrong", bands)

    def test_training_sampler_rewinds_only_the_incomplete_epoch(self):
        import random
        from analysis.t2i_dense_train import replay_batches

        for n in [15, 21]:

            def epoch_factory():
                rng = random.Random(23)

                def epoch():
                    a = list(range(n * 4))
                    rng.shuffle(a)
                    b = [a[i : i + 4] for i in range(0, len(a), 4)]
                    rng.shuffle(b)
                    return iter(b)

                return epoch

            original = epoch_factory()
            expected = [v for _ in range(44) for v in original()]
            resume = epoch_factory()
            calls = []
            first = list(replay_batches(resume, n, 600, lambda: calls.append(True)))
            self.assertEqual(first + list(resume()), expected[600 : 600 + len(first) + n])
            self.assertEqual(len(calls), int(600 % n > 0))

    def test_delta_is_separate_for_each_trajectory_and_stays_causal(self):
        from analysis.t2i_dense_analysis import differences

        self.assertEqual(differences([0.3, 0.5, 0.4])[0][0], None)
        v, a = differences([0.3, 0.5, 0.4])
        self.assertEqual(a[:2], [None, None])
        self.assertAlmostEqual(v[-1], -0.1)
        self.assertAlmostEqual(a[-1], -0.3)
        self.assertEqual((v, a), tuple(x[:3] for x in differences([0.3, 0.5, 0.4, 8.0])))

    def test_work_split_filters_complete_steps(self):
        from analysis.t2i_dense_render import select_steps

        self.assertEqual(select_steps("check", [710, 650]), ["710", "650"])
        for v in ([100, 630], [600, 600], []):
            with self.assertRaises(ValueError):
                select_steps("check", v)

    def test_original_endpoints_not_hidden_in_continuation(self):
        from analysis.t2i_dense_render import select_steps

        labels = select_steps("branch")
        self.assertEqual(labels[0], "600")
        self.assertEqual(labels[-2:], ["700", "old700"])
        self.assertEqual(len(set(labels)), 12)

    def test_heldout_cache_excludes_training_indices(self):
        from analysis.t2i_dense_after import check_split

        self.assertRaises(ValueError, check_split, [1, 2], [2, 3, 4])
        self.assertRaises(ValueError, check_split, [1, 2], [3, 4])
        check_split([1, 2], [3, 4, 5])

    def test_template_winners_and_elongation_are_not_confused_with_area(self):
        from analysis.t2i_dense_score import morphology
        import numpy as np

        a = np.zeros((30, 30), bool)
        a[10:15, 8:23] = 1
        self.assertAlmostEqual(morphology(a), 3)
        self.assertAlmostEqual(morphology(a.T), 3)
        self.assertEqual(morphology(np.zeros_like(a)), 0)

    def test_original_and_restarted_slots_cannot_be_substituted(self):
        from analysis.t2i_dense_score import identity

        self.assertEqual(identity("main", "700"), ("replay", 700))
        self.assertEqual(identity("branch", "old700"), ("archive", 700))
        self.assertEqual(identity("branch", "700"), ("branch", 700))
        self.assertEqual(identity("branch", "600"), ("archive", 600))
        self.assertRaises(ValueError, identity, "main", "old700")

    def test_both_seeds_use_identical_interventions(self):
        from analysis.t2i_dense_render import select_steps

        self.assertEqual(select_steps("swap_main"), select_steps("swap"))

    def test_paired_differences_preserve_each_seed_including_failures(self):
        from analysis.t2i_dense_analysis import paired

        a = [dict(seed=i, match=x) for i, x in enumerate([0, 1, 0, 0.5])]
        b = [dict(seed=i, match=x) for i, x in enumerate([1, 0, 1, 0.5])]
        s = paired(a, b, "match")
        self.assertAlmostEqual(s["delta"], 0.25)
        self.assertEqual((s["better"], s["worse"], s["same"]), (2, 1, 1))
        with self.assertRaises(ValueError):
            paired(a, b[::-1], "match")

    def test_permutation_sampling_preserves_unobserved_prefix(self):
        from analysis.t2i_dense_analysis import layer_grid
        import numpy as np

        source = np.arange(512).reshape(32, 4, 4) / 512
        cells = [dict(lar=list(t)) for t in source.reshape(-1, 4)]
        np.testing.assert_allclose(layer_grid(cells), source)
        with self.assertRaises(ValueError):
            layer_grid(cells[:-1])

    def test_reference_calibration_rejects_small_lar_drift(self):
        from analysis.t2i_dense_after import check_reference
        import numpy as np

        x = np.ones((32, 4, 4)) * 0.51
        check_reference(x, x.tolist())
        y = x.copy()
        y[9, 0, 0] += 0.0001
        with self.assertRaises(ValueError):
            check_reference(y, x.tolist())

    def test_anchor_gaps_are_never_differenced(self):
        from analysis.t2i_dense_analysis import with_derivatives

        with self.assertRaises(ValueError):
            with_derivatives([{"step": 600, "total": 0.4}, {"step": 700, "total": 0.5}], ["total"])
        seq = [dict(step=600 + i * 10, total=x) for i, x in enumerate([0.4, 0.5, 0.2])]
        with_derivatives(seq, ["total"])
        self.assertAlmostEqual(seq[2]["v_total"], -0.3)
        self.assertAlmostEqual(seq[2]["a_total"], -0.4)

    def test_lead_uses_the_previous_transition(self):
        from analysis.t2i_dense_analysis import lead

        s = lead([2.0, 6.0, 5.0, 7.0], [0.0, 2.0, 8.0, 13.0])
        self.assertAlmostEqual(s["next"], 1.0)
        self.assertNotAlmostEqual(s["same"], 1.0)

    def test_panel_denominators_count_real_control_renders(self):
        from analysis.t2i_dense_analysis import planned

        self.assertEqual(planned(dict(cases=[{}] * 4, n=[64, 32])), (296, 13440))

    def test_size_normalization_preserves_aspect_and_area_vote_splits_ties(self):
        import numpy as np
        from analysis.t2i_dense_score import standard_shape, closest_size

        m = np.zeros((18, 14), bool)
        m[3:15, 5:8] = 1
        r = standard_shape(m)
        self.assertEqual(r.shape, (64, 16))
        np.testing.assert_array_equal(r, standard_shape(np.repeat(np.repeat(m, 2, 0), 2, 1)))
        self.assertEqual(closest_size(10, "a", dict(a=[5], b=[20], c=[40])), 0.5)

    def test_area_breakdown_uses_all_attempts_as_denominator(self):
        from analysis.t2i_dense_view import area_buckets

        rows = [dict(usable=True, area_pct=100 * x / 65536) for x in (0, 45, 67, 130, 134, 170)]
        rows[0]["usable"] = False
        self.assertEqual(area_buckets(rows, 67, 134), [1, 2, 2, 1])

    def test_normalized_shape_sensitivity_preserves_ratio_at_other_sizes(self):
        from analysis.t2i_dense_score import standard_shape
        import numpy as np

        for side in (32, 96):
            self.assertEqual(standard_shape(np.ones((10, 20), bool), side).shape, (side // 2, side))
