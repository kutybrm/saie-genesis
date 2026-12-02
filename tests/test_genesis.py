import io
import json
from math import hypot, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from genesis.interface import Experiment
from genesis.researcher import Hypothesis, adaptive_pick, disagreement_pick, fit, random_picker
from genesis.study import POOL_SIZE, TEST_SIZE, paired_family_results, run_study, split_experiments, training_only
from genesis.world import HiddenLaw, _force_on_first, _trajectory, draw_law, instrument


class WorldTests(unittest.TestCase):
    def test_world_draw_is_balanced_reproducible_and_varies_scale_within_family(self):
        seeds = range(1, 10)
        laws = [draw_law(seed) for seed in seeds]
        self.assertEqual(laws, [draw_law(seed) for seed in seeds])
        self.assertEqual(len({law.scale for law in laws}), len(laws))
        for i in range(len(laws) - 2):
            self.assertEqual(len({law.family for law in laws[i:i+3]}), 3)
        self.assertTrue(all(0.75 <= law.scale <= 1.65 for law in laws))

    def test_all_worlds_depend_on_scale_and_match_their_formula(self):
        expected_at_scale = {"softened_power": 1.2, "quadratic_core": 2.4 / 2**1.35,
                             "shifted_power": 2.4 / 2**2.7}
        for family, expected in expected_at_scale.items():
            with self.subTest(family=family):
                law = HiddenLaw(family, 1.3)
                self.assertAlmostEqual(law.magnitude(1.3), expected)
                self.assertGreater(HiddenLaw(family, 1.4).magnitude(1.3), expected)

    def test_signed_force_along_a_rotated_axis(self):
        positions = ((0.0, 0.0), (0.6, 0.8))
        repulsion = _force_on_first(positions, 1, draw_law(1))
        attraction = _force_on_first(positions, -1, draw_law(1))
        self.assertLess(repulsion[0], 0)
        self.assertLess(repulsion[1], 0)
        self.assertAlmostEqual(repulsion[0] / repulsion[1], 0.6 / 0.8)
        self.assertEqual(attraction, tuple(-component for component in repulsion))

    def test_trajectory_moves_particles_and_preserves_pair_momentum(self):
        positions = ((-0.3, -0.4), (0.3, 0.4))
        repulsion = _trajectory(positions, 1, 0.02, draw_law(1))
        attraction = _trajectory(positions, -1, 0.02, draw_law(1))
        self.assertGreater(hypot(*repulsion.positions[1]), 0.5)
        self.assertLess(hypot(*attraction.positions[1]), 0.5)
        for velocity_pair in (repulsion.velocities, attraction.velocities):
            for first, second in zip(*velocity_pair):
                self.assertAlmostEqual(first + second, 0.0)

    def test_repeated_simulated_reading_is_reproducible(self):
        setting = Experiment("one", 1.0, 0.8, (-1, 1))
        law = HiddenLaw("softened_power", 1.0)
        first = instrument(42, law)(setting)
        self.assertEqual(first, instrument(42, law)(setting))
        self.assertNotEqual(first, instrument(43, law)(setting))
        self.assertAlmostEqual(first.signal, -1.2, delta=0.08)


class ResearchTests(unittest.TestCase):
    def test_fitter_recovers_each_family_and_scale_from_measurements(self):
        for family in ("softened_power", "quadratic_core", "shifted_power"):
            with self.subTest(family=family):
                law = HiddenLaw(family, scale=1.25, exponent=3.125)
                samples = [(radius, -law.magnitude(radius)) for radius in (0.6, 1, 2, 3, 4.4)]
                model, _ = fit(samples)[0]
                self.assertEqual(model.family, family)
                self.assertAlmostEqual(model.amplitude, -law.coupling)
                self.assertAlmostEqual(model.shape, law.exponent)
                self.assertAlmostEqual(model.scale, law.scale)
                self.assertAlmostEqual(model.residual_sse, 0.0)

    def test_maximum_gap_uses_one_representative_per_family(self):
        pool = [Experiment("near", 1.0, 0, (1, 1)), Experiment("far", 3.0, 0, (1, 1))]
        # At r=1 all three best models predict 0.5. At r=3 they disagree.
        fits = [(Hypothesis("softened_power", 1, 2, 1, 0.0), 1.0),
                (Hypothesis("shifted_power", 2, 2, 1, 0.1), 1.0),
                (Hypothesis("quadratic_core", 1, 2, 1, 0.2), 1.0),
                (Hypothesis("shifted_power", 100, 2, 1, 0.3), 1.0)]
        decisions = {}
        self.assertEqual(disagreement_pick(pool, fits, decisions=decisions), pool[1])
        self.assertAlmostEqual(decisions["far"]["max_pairwise_gap"], 0.025)
        self.assertEqual(len(decisions["far"]["family_predictions"]), 3)
        self.assertEqual(disagreement_pick(pool, fits[:1]), pool[0])

    def test_policy_responds_to_predicted_uncertainty(self):
        _, pool, _ = split_experiments(1)
        candidates = list(reversed(pool))
        power = Hypothesis("shifted_power", 1.0, 3.0, 1.0, 0.0)
        self.assertEqual(adaptive_pick(candidates, [(power, 1.0)]), pool[0])
        self.assertEqual(random_picker(42)(candidates, []), random_picker(42)(candidates, []))


class StudyTests(unittest.TestCase):
    def test_held_out_radii_and_measurements_are_excluded_from_training(self):
        anchors, pool, test = split_experiments(2)
        train = anchors + pool
        self.assertEqual(len(pool), POOL_SIZE)
        self.assertEqual(len(test), TEST_SIZE)
        self.assertTrue({trial.id for trial in train}.isdisjoint(trial.id for trial in test))
        self.assertTrue(all(abs(a.radius - b.radius) > 1e-10 for a in train for b in test))
        measure = training_only(instrument(2, draw_law(2)), train)
        self.assertEqual(measure(anchors[0]).experiment, anchors[0])
        with self.assertRaises(ValueError):
            measure(test[0])

    def test_paired_budget_freeze_order_and_reported_errors(self):
        journal = io.StringIO()
        report = run_study(1, 1, 5, journal)
        repeat_log = io.StringIO()
        self.assertEqual(report, run_study(1, 1, 5, repeat_log))
        self.assertEqual(journal.getvalue(), repeat_log.getvalue())

        events = [json.loads(line) for line in journal.getvalue().splitlines()]
        test_events = [event for event in events if event.get("phase") == "test"]
        first_test = events.index(test_events[0])
        self.assertEqual(len(test_events), TEST_SIZE)
        self.assertTrue(all(event.get("phase") == "test" for event in events[first_test:-1]))
        self.assertEqual(events[-1]["event"], "world_reveal")
        self.assertEqual(events[-1]["truth"], report["trials"][0]["truth"])
        self.assertTrue(all("truth" not in event for event in events[:-1]))
        self.assertEqual([event["policy"] for event in events[:first_test]
                          if event["event"] == "frozen_model"], ["disagreement", "adaptive", "random"])
        policy_readings = {}
        for policy in ("disagreement", "adaptive", "random"):
            training = [event for event in events
                        if event.get("policy") == policy and event.get("phase") == "train"]
            readings = [event["reading"] for event in training]
            policy_readings[policy] = readings
            self.assertEqual(len(readings), 8)
            self.assertEqual(len({reading["experiment"]["id"] for reading in readings}), 8)
            errors = [(event["predictions"][policy] - event["signal"])**2 for event in test_events]
            self.assertAlmostEqual(report["trials"][0][policy]["test_rmse"],
                                   sqrt(sum(errors) / len(errors)))
        common_readings = {}
        for readings in policy_readings.values():
            self.assertEqual(readings[:3], policy_readings["random"][:3])
            for reading in readings:
                experiment_id = reading["experiment"]["id"]
                self.assertEqual(reading, common_readings.setdefault(experiment_id, reading))
        traced = [e for e in events if "selection" in e]
        self.assertEqual(len(traced), 5)
        self.assertTrue(all(e["policy"] == "disagreement" and e["order"] > 3 for e in traced))
        family = report["trials"][0]["truth"]["family"]
        self.assertEqual(report["by_family"][family]["mean_test_rmse"], report["mean_test_rmse"])
        for policy in ("disagreement", "adaptive", "random"):
            hypothesis = report["trials"][0][policy]["hypothesis"]
            hit = hypothesis["family"] == family
            self.assertEqual(report["correct_family"][policy], int(hit))
            error = abs(hypothesis["scale"] - report["trials"][0]["truth"]["scale"])
            self.assertEqual(report["scale_mae_if_family_correct"][policy], error if hit else None)

    def test_paired_analysis_counts_gains_and_losses_on_the_same_world(self):
        def trial(new, baseline):
            return {"truth": {"family": "A"},
                    "disagreement": {"hypothesis": {"family": new}},
                    "adaptive": {"hypothesis": {"family": baseline}}}
        trials = [trial("A", "B")] * 3 + [trial("B", "A"), trial("A", "A"), trial("B", "B")]
        pair = paired_family_results(trials, "adaptive")
        self.assertEqual([pair[key] for key in ("new_only", "baseline_only", "both_correct", "both_wrong")],
                         [3, 1, 1, 1])
        self.assertAlmostEqual(pair["difference_percentage_points"], 100 / 3)
        self.assertAlmostEqual(pair["exact_mcnemar_p_two_sided"], 0.625)

    def test_complete_budget_produces_a_tie(self):
        report = run_study(2, 1, POOL_SIZE, io.StringIO())
        self.assertEqual(report["trials"][0]["adaptive"], report["trials"][0]["random"])
        self.assertEqual(report["trials"][0]["disagreement"], report["trials"][0]["random"])
        self.assertEqual(report["ties"], 1)
        for pair in report["paired_family_vs"].values():
            self.assertEqual(pair["new_only"] + pair["baseline_only"], 0)
            self.assertEqual(pair["exact_mcnemar_p_two_sided"], 1.0)

    def test_cli_writes_files_and_preserves_existing_run(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "study with spaces"
            run = [sys.executable, "-m", "genesis", "--seeds", "1", "--budget", "0",
                   "--out", str(dest)]
            subprocess.run(run, check=True, capture_output=True)
            summary = dest / "report.json"
            original = summary.read_bytes()
            self.assertEqual(json.loads(original)["training_per_policy"], 3)
            self.assertTrue((dest / "experiments.jsonl").is_file())
            self.assertNotEqual(subprocess.run(run, capture_output=True).returncode, 0)
            self.assertEqual(summary.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
