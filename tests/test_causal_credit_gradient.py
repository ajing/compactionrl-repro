import unittest

from scripts.simulate_causal_credit_gradient import (
    simulate,
    update_chosen_probability,
)


class CausalCreditGradientTest(unittest.TestCase):
    def test_negative_advantage_reduces_the_sampled_action(self) -> None:
        self.assertLess(
            update_chosen_probability(
                0.8,
                advantage=-1.0,
                learning_rate=0.1,
            ),
            0.8,
        )

    def test_equal_mass_relocation_changes_the_intended_decision(self) -> None:
        report = simulate()
        self.assertTrue(all(report["checks"].values()))
        local = report["schemes"]["occurrence_local"]
        causal = report["schemes"]["marker_gated_causal_prefix"]
        self.assertAlmostEqual(local["total_negative_event_mass"], -1.0)
        self.assertAlmostEqual(causal["total_negative_event_mass"], -1.0)
        self.assertEqual(local["final_duplicate_field_probability"], 0.8)
        self.assertLess(causal["final_duplicate_field_probability"], 0.8)
        self.assertGreater(
            causal["final_correct_milestone_probability"],
            local["final_correct_milestone_probability"],
        )


if __name__ == "__main__":
    unittest.main()
