"""Run the controlled comparison and score frozen models on held-out readings."""

from dataclasses import asdict
from functools import partial
from math import comb, sqrt, tau
from random import Random
from statistics import fmean
from typing import TextIO
import json

from .interface import Experiment, Measure
from .researcher import adaptive_pick, disagreement_pick, investigate, random_picker
from .world import draw_law, instrument

POOL_SIZE = 36
TEST_SIZE = 24


def split_experiments(seed: int):
    """Create a common calibration set and two interleaved, disjoint radius grids."""
    rng = Random(f"{seed}:design")

    def setting(name: str, radius: float) -> Experiment:
        return Experiment(name, radius, rng.uniform(0, tau),
                          (rng.choice((-1, 1)), rng.choice((-1, 1))))

    anchors = tuple(setting(f"anchor-{i:02d}", radius)
                    for i, radius in enumerate((1.55, 1.87, 2.18)))
    pool = tuple(setting(f"pool-{i:02d}", 0.6 + 3.8 * i / (POOL_SIZE - 1))
                 for i in range(POOL_SIZE))
    test = tuple(setting(f"test-{i:02d}", 0.6 + 3.8 * (i + 0.5) / TEST_SIZE)
                 for i in range(TEST_SIZE))
    return anchors, pool, test


def training_only(measure: Measure, experiments: tuple[Experiment, ...]) -> Measure:
    allowed = frozenset(experiments)

    def read(experiment: Experiment):
        if experiment not in allowed:
            raise ValueError("Experiment is outside the training set.")
        return measure(experiment)

    return read


def _log(journal: TextIO, **event) -> None:
    print(json.dumps(event, allow_nan=False), file=journal)


def run_trial(seed: int, extra_budget: int, journal: TextIO) -> dict:
    anchors, pool, test = split_experiments(seed)
    law = draw_law(seed)
    measure = instrument(seed, law)
    read_training = training_only(measure, anchors + pool)
    results = {}
    decisions = {}
    policies = {
        "disagreement": partial(disagreement_pick, decisions=decisions),
        "adaptive": adaptive_pick,
        "random": random_picker(seed),
    }
    for policy, picker in policies.items():
        result = investigate(read_training, anchors, pool, extra_budget, picker)
        results[policy] = result
        for order, reading in enumerate(result.readings, start=1):
            selection = {}
            if policy == "disagreement" and reading.experiment.id in decisions:
                selection["selection"] = decisions[reading.experiment.id]
            _log(journal, event="measurement", seed=seed, phase="train", policy=policy,
                 order=order, reading=asdict(reading), signal=reading.signal, **selection)
        _log(journal, event="frozen_model", seed=seed, policy=policy,
             hypothesis=asdict(result.hypothesis))

    squared_errors = {policy: [] for policy in results}
    for order, experiment in enumerate(test, start=1):
        reading = measure(experiment)
        signal = reading.signal
        predictions = {
            policy: result.hypothesis.predict(experiment.radius)
            for policy, result in results.items()
        }
        for policy, predicted in predictions.items():
            squared_errors[policy].append((predicted - signal)**2)
        _log(journal, event="measurement", seed=seed, phase="test", order=order,
             reading=asdict(reading), signal=signal, predictions=predictions)

    _log(journal, event="world_reveal", seed=seed, truth=asdict(law))
    return {
        "seed": seed,
        "truth": asdict(law),
        **{
            policy: {
                "hypothesis": asdict(result.hypothesis),
                "alternatives": [asdict(model) for model in result.alternatives],
                "test_rmse": sqrt(fmean(squared_errors[policy])),
            }
            for policy, result in results.items()
        },
    }


def paired_family_results(trials: list[dict], baseline: str) -> dict:
    """Compare frozen family labels within each world, counting discordant pairs."""
    counts = {"new_only": 0, "baseline_only": 0, "both_correct": 0, "both_wrong": 0}
    for trial in trials:
        family = trial["truth"]["family"]
        new_hit = trial["disagreement"]["hypothesis"]["family"] == family
        old_hit = trial[baseline]["hypothesis"]["family"] == family
        if new_hit and old_hit:
            counts["both_correct"] += 1
        elif new_hit:
            counts["new_only"] += 1
        elif old_hit:
            counts["baseline_only"] += 1
        else:
            counts["both_wrong"] += 1
    gains = counts["new_only"]
    losses = counts["baseline_only"]
    n = gains + losses
    tail = sum(comb(n, i) for i in range(min(gains, losses) + 1))
    return {
        **counts,
        "difference_percentage_points": 100 * (gains - losses) / len(trials),
        "exact_mcnemar_p_two_sided": min(1.0, (2 * tail) / (2 ** n)),
    }


def summarize(trials: list[dict]) -> dict:
    policies = ("disagreement", "adaptive", "random")
    rmse = {policy: fmean(trial[policy]["test_rmse"] for trial in trials) for policy in policies}
    wins = sum(trial["adaptive"]["test_rmse"] < trial["random"]["test_rmse"] for trial in trials)
    ties = sum(trial["adaptive"]["test_rmse"] == trial["random"]["test_rmse"] for trial in trials)
    hits = {}
    scale_errors = {}
    for policy in policies:
        errors = [
            abs(trial[policy]["hypothesis"]["scale"] - trial["truth"]["scale"])
            for trial in trials if trial[policy]["hypothesis"]["family"] == trial["truth"]["family"]
        ]
        hits[policy] = len(errors)
        scale_errors[policy] = fmean(errors) if errors else None
    return {
        "count": len(trials),
        "mean_test_rmse": rmse,
        "adaptive_wins": wins,
        "random_wins": len(trials) - wins - ties,
        "ties": ties,
        "correct_family": hits,
        "paired_family_vs": {
            baseline: paired_family_results(trials, baseline) for baseline in ("adaptive", "random")
        },
        "scale_mae_if_family_correct": scale_errors,
    }


def run_study(start_seed: int, seed_count: int, extra_budget: int, journal: TextIO) -> dict:
    trials = []
    for seed in range(start_seed, start_seed + seed_count):
        trials.append(run_trial(seed, extra_budget, journal))
        journal.flush()
    return {
        "version": "0.3",
        "primary_metric": "correct_family",
        "start_seed": start_seed,
        "seed_count": seed_count,
        "training_per_policy": 3 + extra_budget,
        "test_per_seed": TEST_SIZE,
        **summarize(trials),
        "by_family": {
            family: summarize([trial for trial in trials if trial["truth"]["family"] == family])
            for family in sorted({trial["truth"]["family"] for trial in trials})
        },
        "trials": trials,
    }
