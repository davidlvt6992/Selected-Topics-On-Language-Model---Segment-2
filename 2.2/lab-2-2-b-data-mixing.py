"""Lab 2-2-b: Data mixing under a fixed compute budget.

Your clean training pool is split into five domains: stories, wiki, math, code
and web. We assume every document belongs to exactly one of them. A training
mixture is defined by five percentages that define how much documents of each
domain go into training.

The compute budget is fixed, so every token spent on one domain is a token not
spent on another. The domains are not equally useful for the validation loss,
and a bad mix wastes the budget the same way junk data does. Training a
full-size model for every candidate mix is too expensive, so you test mixes
cheaply: by hand, by random search, and with a model that predicts loss from a
mix.

The goal of this lab is to find the optimal data mix to train on, to yield a
minimal validation loss.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

import numpy as np

from mixing_api import DOMAINS, SimulatedMixingAPI, validate_mix

SEED = 1234
NUM_MEASURED_MIXES = 60
NUM_CANDIDATE_MIXES = 10_000
HELDOUT_FRACTION = 0.25


@dataclass
class MixtureModel:
    """A linear loss predictor over mixture features."""

    coefficients: np.ndarray
    include_interactions: bool


def main() -> None:
    set_seed(SEED)
    api = SimulatedMixingAPI()

    print("# Lab 2-2-b: Data mixing")
    print()
    print(f"domains: {', '.join(DOMAINS)}")
    print("Lower validation loss is better.")
    print()

    print("# Hand-designed mixtures (TODO 1)")
    hand_designed_mixes = make_hand_designed_mixes()
    hand_designed_results = evaluate_mixes(api, hand_designed_mixes, SEED)
    print_results_table(hand_designed_results)

    print("# Random search (TODO 2)")
    measured_mixes = sample_random_mixes(NUM_MEASURED_MIXES, seed=SEED + 100)
    measured_results = evaluate_mixes(
        api, name_mixes(measured_mixes, "random"), SEED + 101
    )
    best_observed = min(measured_results, key=lambda result: result["loss"])
    print(f"measured random mixtures: {len(measured_results)}")
    print_mix("best observed random mixture", best_observed["mix"])
    print(f"best observed random loss:  {best_observed['loss']:.4f}")
    print()

    train_results, heldout_results = split_results(
        measured_results, HELDOUT_FRACTION, SEED + 200
    )
    candidate_mixes = sample_random_mixes(NUM_CANDIDATE_MIXES, seed=SEED + 300)
    print(f"regression training mixtures: {len(train_results)}")
    print(f"held-out mixtures:            {len(heldout_results)}")
    print(f"candidate mixtures to search: {len(candidate_mixes)}")
    print()

    print("# An additive loss model (TODO 3)")
    additive_model = fit_mixture_model(train_results, include_interactions=False)
    print_prediction_error("additive", additive_model, heldout_results)
    additive_mix = choose_best_predicted_mix(additive_model, candidate_mixes)
    print_results_table(
        evaluate_mixes(
            api,
            {"uniform": hand_designed_mixes["uniform"], "best_additive": additive_mix},
            SEED + 301,
        )
    )

    print("# A loss model with interactions (TODO 4)")
    interaction_model = fit_mixture_model(train_results, include_interactions=True)
    print_prediction_error("interaction", interaction_model, heldout_results)
    print_interaction_coefficients(interaction_model)
    interaction_mix = choose_best_predicted_mix(interaction_model, candidate_mixes)
    print_results_table(
        evaluate_mixes(
            api,
            {
                "uniform": hand_designed_mixes["uniform"],
                "best_interaction": interaction_mix,
            },
            SEED + 401,
        )
    )


def make_hand_designed_mixes() -> dict[str, dict[str, float]]:
    """A few mixtures you designed by hand, for the first comparison.

    Returns:
        A dict mapping a short name of your choice to a mixture: a dict with
        one nonnegative weight per domain in DOMAINS, summing to 1. Return
        exactly five mixtures, the given uniform baseline and four of your own.
    """
    mixes = {
        "uniform": make_mix(stories=0.20, wiki=0.20, math=0.20, code=0.20, web=0.20),
        "web_to_stories": make_mix(stories=0.40, wiki=0.20, math=0.20, code=0.20, web=0.0),
        "web_to_wiki": make_mix(stories=0.20, wiki=0.40, math=0.20, code=0.20, web=0.0),
        "web_to_math": make_mix(stories=0.20, wiki=0.20, math=0.40, code=0.20, web=0.0),
        "web_to_code": make_mix(stories=0.20, wiki=0.20, math=0.20, code=0.40, web=0.0),
    }
    return mixes


def sample_random_mixes(num_mixes: int, seed: int) -> list[dict[str, float]]:
    """Sample random mixtures to measure and to search over.

    Args:
        num_mixes: how many mixtures to return.
        seed: seed of the sampling, so that the same seed gives the same
            mixtures.

    Returns:
        A list of exactly num_mixes mixtures, each a dict with one nonnegative
        weight per domain in DOMAINS, summing to 1.
    """
    rng = np.random.default_rng(seed)
    mixes = []

    for i in range(num_mixes):
        weights = rng.dirichlet(np.ones(len(DOMAINS)))
        mix = {domain: float(weight) for domain, weight in zip(DOMAINS, weights)}
        mixes.append(mix)

    return mixes


def fit_mixture_model(results: list[dict], include_interactions: bool) -> MixtureModel:
    """Fit a linear model that predicts validation loss from mixture weights.

    Args:
        results: measured mixtures, each a dict holding a mixture under "mix"
            and its measured validation loss under "loss".
        include_interactions: which features the model uses. If False, the
            features are a bias and the five domain weights. If True, the
            features also include one product per pair of domains, such as
            math*code. make_feature_matrix builds the features for both cases.
            Keep it False until the README tells you to turn it on.

    Returns:
        A MixtureModel object whose coefficients are the least-squares fit of the
        losses on the features of make_feature_matrix, in that feature order,
        and whose include_interactions matches the argument.
    """
    # TODO COMPLETE (4)

    features, _ = make_feature_matrix(
        [result["mix"] for result in results], include_interactions
    )

    # TODO COMPLETE (3)
    #the losses we measured are the targets
    losses = np.array([result["loss"] for result in results], dtype=float)
    #least squares find the coefficients that make features @ coefficients as close as possible to the losses
    coefficients, _, _, _ = np.linalg.lstsq(features, losses, rcond=None)
    return MixtureModel(coefficients=coefficients, include_interactions=include_interactions)


def make_mix(**weights: float) -> dict[str, float]:
    """Build a mixture from per-domain weights, rescaled to sum to 1."""
    mix = {domain: float(weights.get(domain, 0.0)) for domain in DOMAINS}
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mixture weights must sum to a positive value.")
    mix = {domain: weight / total for domain, weight in mix.items()}
    validate_mix(mix)
    return mix


def name_mixes(
    mixes: list[dict[str, float]], prefix: str
) -> dict[str, dict[str, float]]:
    return {f"{prefix}_{index:03d}": mix for index, mix in enumerate(mixes)}


def evaluate_mixes(
    api: SimulatedMixingAPI,
    mixes: dict[str, dict[str, float]],
    seed: int,
) -> list[dict]:
    """Measure a named set of mixtures with the training API."""
    results = []
    for index, (name, mix) in enumerate(mixes.items()):
        result = api.train_and_evaluate(mix, seed=seed + index)
        result["name"] = name
        results.append(result)
    return results


def split_results(
    results: list[dict], heldout_fraction: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Split measurements into a fitting set and a held-out set."""
    rng = random.Random(seed)
    shuffled = list(results)
    rng.shuffle(shuffled)
    heldout_size = max(5, int(round(len(shuffled) * heldout_fraction)))
    return shuffled[heldout_size:], shuffled[:heldout_size]


def make_feature_matrix(
    mixes: list[dict[str, float]], include_interactions: bool
) -> tuple[np.ndarray, list[str]]:
    """Turn mixtures into regression features.

    The additive features are a bias term and one weight per domain. With
    interactions, the pairwise products such as math*code are appended, which
    lets the fitted model say that a pair of domains is worth more together
    than the sum of what each is worth alone.
    """
    feature_names = ["bias"] + DOMAINS
    pairs = list(itertools.combinations(DOMAINS, 2))
    rows = []
    for mix in mixes:
        row = [1.0] + [mix[domain] for domain in DOMAINS]
        if include_interactions:
            row.extend(mix[left] * mix[right] for left, right in pairs)
        rows.append(row)
    if include_interactions:
        feature_names.extend(f"{left}*{right}" for left, right in pairs)
    return np.array(rows, dtype=float), feature_names


def predict_losses(model: MixtureModel, mixes: list[dict[str, float]]) -> np.ndarray:
    """Predicted validation loss for each mixture."""
    features, _ = make_feature_matrix(mixes, model.include_interactions)
    return features @ model.coefficients


def choose_best_predicted_mix(
    model: MixtureModel, candidate_mixes: list[dict[str, float]]
) -> dict[str, float]:
    """The candidate mixture with the lowest predicted loss."""
    return candidate_mixes[int(np.argmin(predict_losses(model, candidate_mixes)))]


def print_results_table(results: list[dict]) -> None:
    print(f"{'name':24s} {'loss':>9s} {'ppl':>9s}  mixture")
    print("-" * 92)
    for result in results:
        print(
            f"{result['name']:24s} "
            f"{result['loss']:9.4f} "
            f"{result['perplexity']:9.1f}  "
            f"{format_mix(result['mix'])}"
        )
    print()


def print_mix(title: str, mix: dict[str, float]) -> None:
    print(f"{title}: {format_mix(mix)}")


def format_mix(mix: dict[str, float]) -> str:
    return ", ".join(f"{domain}={mix[domain]:.2f}" for domain in DOMAINS)


def print_prediction_error(
    name: str, model: MixtureModel, heldout_results: list[dict]
) -> None:
    """Report how well a fitted model predicts mixtures it was not fitted on."""
    predicted = predict_losses(model, [result["mix"] for result in heldout_results])
    measured = np.array([result["loss"] for result in heldout_results], dtype=float)
    mae = float(np.mean(np.abs(predicted - measured)))
    rmse = math.sqrt(float(np.mean((predicted - measured) ** 2)))
    print(f"{name} model on held-out mixtures: MAE {mae:.4f}, RMSE {rmse:.4f}")
    print()


def print_interaction_coefficients(model: MixtureModel) -> None:
    _, feature_names = make_feature_matrix([], model.include_interactions)
    coefficients = dict(zip(feature_names, model.coefficients))
    pairs = sorted(
        ((name, value) for name, value in coefficients.items() if "*" in name),
        key=lambda item: item[1],
    )
    print("Fitted pairwise coefficients (the more negative, the more the pair is")
    print("worth together beyond what each domain is worth alone):")
    for name, value in pairs:
        print(f"  {name:16s} {value:+.4f}")
    print()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"{error} is not implemented yet. Stopping here.")
