#!/usr/bin/env python3
import importlib.util
import math
import sys
from pathlib import Path

LAB_PATH = Path(__file__).resolve().parent / "lab-2-2-b-data-mixing.py"

DUMMY_MIXES = [
    {"stories": 0.20, "wiki": 0.20, "math": 0.20, "code": 0.20, "web": 0.20},
    {"stories": 0.40, "wiki": 0.10, "math": 0.10, "code": 0.30, "web": 0.10},
    {"stories": 0.10, "wiki": 0.40, "math": 0.30, "code": 0.10, "web": 0.10},
    {"stories": 0.05, "wiki": 0.15, "math": 0.45, "code": 0.25, "web": 0.10},
    {"stories": 0.25, "wiki": 0.25, "math": 0.05, "code": 0.05, "web": 0.40},
    {"stories": 0.30, "wiki": 0.05, "math": 0.15, "code": 0.45, "web": 0.05},
    {"stories": 0.15, "wiki": 0.30, "math": 0.25, "code": 0.20, "web": 0.10},
    {"stories": 0.10, "wiki": 0.10, "math": 0.35, "code": 0.15, "web": 0.30},
    {"stories": 0.35, "wiki": 0.20, "math": 0.20, "code": 0.10, "web": 0.15},
    {"stories": 0.05, "wiki": 0.05, "math": 0.50, "code": 0.35, "web": 0.05},
]


def dummy_loss(mix):
    """Not the real loss calculated in the mixing API."""
    return 3.0 - 0.5 * mix["math"] + 0.1 * mix["code"] + 0.2 * mix["web"]


DUMMY_RESULTS = [{"mix": mix, "loss": dummy_loss(mix)} for mix in DUMMY_MIXES]


def load_lab():
    spec = importlib.util.spec_from_file_location("lab", LAB_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lab"] = module
    spec.loader.exec_module(module)
    return module


def check(name, got_fn, expected, compare=None):
    """Run got_fn(), compare against expected, print a PASS/FAIL line."""
    try:
        got = got_fn()
    except NotImplementedError:
        print(f"  [FAIL] {name}\n         not implemented yet")
        return False
    except Exception as error:
        print(f"  [FAIL] {name}\n         raised {type(error).__name__}: {error}")
        return False
    ok = compare(got, expected) if compare else got == expected
    if ok:
        print(f"  [PASS] {name}")
    else:
        print(
            f"  [FAIL] {name}\n         expected {expected!r}\n         got      {got!r}"
        )
    return ok


def check_raises(name, fn, exc_type, message_substring):
    try:
        fn()
    except exc_type as error:
        if message_substring in str(error):
            print(f"  [PASS] {name}")
            return True
        print(
            f"  [FAIL] {name}\n         expected message containing {message_substring!r}\n         got      {str(error)!r}"
        )
        return False
    except Exception as error:
        print(
            f"  [FAIL] {name}\n         expected {exc_type.__name__}, got {type(error).__name__}: {error}"
        )
        return False
    print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, nothing raised")
    return False


def all_mixes_are_valid(lab, mixes):
    for mix in mixes:
        lab.validate_mix(mix)
    return True


def todo_1(lab):
    """TODO 1: hand-designed mixtures"""
    return [
        check(
            "Test that make_hand_designed_mixes returns a dict that maps names to mixtures",
            lambda: isinstance(lab.make_hand_designed_mixes(), dict),
            True,
        ),
        check(
            "Test that make_hand_designed_mixes returns exactly five mixtures (uniform and four of your own)",
            lambda: len(lab.make_hand_designed_mixes()),
            5,
        ),
        check(
            "Test that every mixture has one nonnegative weight per domain in DOMAINS, and the weights sum to 1",
            lambda: all_mixes_are_valid(lab, lab.make_hand_designed_mixes().values()),
            True,
        ),
    ]


def todo_2(lab):
    """TODO 2: sampling random mixtures"""
    return [
        check(
            "Test that sample_random_mixes returns a list",
            lambda: isinstance(lab.sample_random_mixes(4, seed=0), list),
            True,
        ),
        check(
            "Test that sample_random_mixes returns num_mixes mixtures",
            lambda: len(lab.sample_random_mixes(7, seed=0)),
            7,
        ),
        check(
            "Test that sample_random_mixes returns a single mixture when num_mixes is 1",
            lambda: len(lab.sample_random_mixes(1, seed=3)),
            1,
        ),
        check(
            "Test that sample_random_mixes returns num_mixes mixtures when num_mixes is large",
            lambda: len(lab.sample_random_mixes(250, seed=11)),
            250,
        ),
    ]


def close(got, expected):
    return math.isclose(got, expected, abs_tol=1e-4)


def largest_prediction_error(lab, model):
    """The worst absolute prediction error of a model on the dummy mixtures."""
    predicted = lab.predict_losses(model, DUMMY_MIXES)
    return max(
        abs(prediction - result["loss"])
        for prediction, result in zip(predicted, DUMMY_RESULTS)
    )


def todo_3(lab):
    """TODO 3: fitting an additive loss model"""

    def additive():
        return lab.fit_mixture_model(DUMMY_RESULTS, include_interactions=False)

    return [
        check(
            "Test that the additive model has one coefficient for the bias and one per domain",
            lambda: tuple(additive().coefficients.shape),
            (6,),
        ),
        check(
            "Test that the additive model stores include_interactions=False",
            lambda: additive().include_interactions,
            False,
        ),
        check(
            "Test that the additive model closely reproduces losses that are linear in the domain weights",
            lambda: largest_prediction_error(lab, additive()),
            0.0,
            close,
        ),
    ]


def todo_4(lab):
    """TODO 4: fitting a loss model with interactions"""

    def interaction():
        return lab.fit_mixture_model(DUMMY_RESULTS, include_interactions=True)

    return [
        check(
            "Test that the interaction model has one coefficient for the bias, one per domain and one per domain pair",
            lambda: tuple(interaction().coefficients.shape),
            (16,),
        ),
        check(
            "Test that the interaction model stores include_interactions=True",
            lambda: interaction().include_interactions,
            True,
        ),
        check(
            "Test that the interaction model closely reproduces losses that are linear in the domain weights",
            lambda: largest_prediction_error(lab, interaction()),
            0.0,
            close,
        ),
    ]


TODOS = {
    1: ("hand-designed mixtures", todo_1),
    2: ("sampling random mixtures", todo_2),
    3: ("fitting an additive loss model", todo_3),
    4: ("fitting a loss model with interactions", todo_4),
}


def main():
    requested = sys.argv[1:]
    numbers = [int(n) for n in requested] if requested else sorted(TODOS)
    lab = load_lab()
    passed = total = 0
    for number in numbers:
        title, runner = TODOS[number]
        print(f"TODO {number}: {title}")
        results = runner(lab)
        passed += sum(results)
        total += len(results)
        print()
    print(f"{passed}/{total} checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
