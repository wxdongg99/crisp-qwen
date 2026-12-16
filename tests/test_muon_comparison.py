import unittest
from compare_zju_muon import paired_means, check_configs


class PairingTests(unittest.TestCase):
    def test_matched_rows_and_denominator(self):
        # Repeating a noise condition cannot create a second independent image.
        x = [
            dict(key="a", index=0, objective=1.0),
            dict(key="a", index=1, objective=3.0),
            dict(key="b", index=0, objective=6.0),
            dict(key="b", index=1, objective=2.0),
        ]
        y = [dict(v, objective=v["objective"] * 0.5) for v in reversed(x)]
        result = paired_means(x, y, "objective")
        self.assertEqual(result["n_images"], 2)
        self.assertEqual(result["adamw"], 3)
        self.assertEqual(result["muon"], 1.5)
        self.assertEqual(result["relative_pct"], -50)
        self.assertEqual(result["wins"], 2)
        for bad in (y[1:], y + [y[0]], y[:-1] + [dict(y[-1], key="other")]):
            with self.assertRaises(ValueError):
                paired_means(x, bad, "objective")

    def test_only_optimizer_can_differ(self):
        a = dict(
            optimizer="AdamW",
            seed=23,
            cache_sha="abc",
            schedule_sha="def",
            objective="global",
            smoke=False,
        )
        b = dict(
            a,
            optimizer="Muon",
            muon={"momentum": 0.95, "nesterov": True, "ns_steps": 5, "adjust_lr_fn": "match_rms_adamw"},
        )
        check_configs(a, b)
        for name, value in [
            ("seed", 42),
            ("cache_sha", "changed"),
            ("schedule_sha", "changed"),
            ("objective", "lfp"),
        ]:
            with self.assertRaises(ValueError):
                check_configs(a, dict(b, **{name: value}))
