#!/usr/bin/env python3
"""Tests for lab 2-4. Usage: python test_2_4.py [todo_number ...]"""

import importlib.util
import sys
from pathlib import Path

import torch

LAB_PATH = Path(__file__).resolve().parent / "lab-2-4-efficient-attention.py"

TOLERANCE = 1e-5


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


def close_lists(got, expected):
    """Compare nested lists (or tuples of nested lists) of floats."""
    if isinstance(expected, tuple):
        return len(got) == len(expected) and all(
            close_lists(g, e) for g, e in zip(got, expected)
        )
    return torch.allclose(
        torch.tensor(got), torch.tensor(expected), atol=TOLERANCE, rtol=TOLERANCE
    )


def as_lists(tensors):
    return tuple(tensor.tolist() for tensor in tensors)


def first_update_inputs():
    return (
        torch.tensor([[float("-inf"), float("-inf")]]),
        torch.zeros(1, 2),
        torch.zeros(1, 2, 2),
        torch.tensor([[[1.0, 2.0], [0.0, float("-inf")]]]),
        torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]),
    )


def second_update_inputs():
    return (
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[1.36787939, 1.0]]),
        torch.tensor([[[0.36787945, 1.0], [1.0, 0.0]]]),
        torch.tensor([[[3.0, -1.0], [0.5, 0.25]]]),
        torch.tensor([[[2.0, 2.0], [-1.0, 1.0]]]),
    )


def small_qkv():
    Q = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5], [0.5, -0.5]]])
    K = torch.tensor([[[0.5, 1.0], [1.0, -1.0], [0.0, 2.0], [1.0, 1.0], [-0.5, 0.0]]])
    V = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]])
    return Q, K, V


SMALL_CAUSAL_OUTPUT = [
    [
        [1.0, 2.0],
        [1.39114058, 2.39114070],
        [3.30618477, 4.30618525],
        [4.19341278, 5.19341278],
        [4.60435200, 5.60435200],
    ]
]

SMALL_NONCAUSAL_OUTPUT = [
    [
        [4.59795237, 5.59795284],
        [4.89212322, 5.89212322],
        [4.80355263, 5.80355310],
        [5.43783903, 6.43783903],
        [4.60435200, 5.60435200],
    ]
]


def wrapper_qkv():
    Q = torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]])
    K = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, -1.0, 0.0, 2.0]]])
    V = torch.tensor([[[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 3.0, 0.0], [2.0, 0.0, 0.0, 1.0]]])
    return Q, K, V


DUMMY_ROW_MAX = 100.0

INF = float("inf")

EXPECTED_MASK_CALLS = [(0, 0, 2, 2), (0, 2, 2, 1), (2, 0, 1, 2), (2, 2, 1, 1)]

EXPECTED_STATES = (
    ([[-INF, -INF]], [[0.0, 0.0]], [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]),
    ([[100.0, 100.0]], [[1.0, 1.0]], [[[1.0, 2.5, 1.5, 0.0], [0.0, 1.0, 3.0, 0.0]]]),
    ([[-INF]], [[0.0]], [[[0.0, 0.0, 0.0, 0.0]]]),
    ([[100.0]], [[1.0]], [[[1.0, 3.0, 3.0, 0.0]]]),
)

EXPECTED_NONCAUSAL_TILES = (
    ([[[1.0, 0.5], [0.0, 1.0]]], [[[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 3.0, 0.0]]]),
    ([[[0.5], [-1.0]]], [[[2.0, 0.0, 0.0, 1.0]]]),
    ([[[1.0, 1.0]]], [[[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 3.0, 0.0]]]),
    ([[[1.0]]], [[[2.0, 0.0, 0.0, 1.0]]]),
)

EXPECTED_CAUSAL_TILES = (
    ([[[1.0, -INF], [-INF, 1.0]]], [[[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 3.0, 0.0]]]),
    ([[[0.5], [-INF]]], [[[2.0, 0.0, 0.0, 1.0]]]),
    ([[[1.0, -INF]]], [[[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 3.0, 0.0]]]),
    ([[[1.0]]], [[[2.0, 0.0, 0.0, 1.0]]]),
)

EXPECTED_DUMMY_OUTPUT = [
    [[1.0, 1.25, 0.75, 0.25], [-1.0, 0.5, 1.5, -0.5], [1.5, 1.5, 1.5, 0.5]]
]


def run_with_dummy_helpers(lab, is_causal):
    """Run flash_attention_forward with dummy causal_tile_mask and online_softmax_update.

    The dummies record every call.  The dummy mask hides the entries whose row
    and column indices inside the tile have an odd sum.  The dummy update
    returns a row_max of DUMMY_ROW_MAX, adds one to row_sum, and adds the
    product of the finite scores and the values to the accumulator.
    """
    recorded = {"mask_calls": [], "states": [], "tiles": []}

    def dummy_causal_tile_mask(query_start, key_start, query_size, key_size, device):
        recorded["mask_calls"].append(
            (int(query_start), int(key_start), int(query_size), int(key_size))
        )
        rows = torch.arange(query_size, device=device).unsqueeze(1)
        columns = torch.arange(key_size, device=device).unsqueeze(0)
        return (rows + columns) % 2 == 0

    def dummy_online_softmax_update(
        row_max, row_sum, output_accumulator, scores_tile, values_tile
    ):
        recorded["states"].append(
            (row_max.tolist(), row_sum.tolist(), output_accumulator.tolist())
        )
        recorded["tiles"].append((scores_tile.tolist(), values_tile.tolist()))
        finite_scores = torch.nan_to_num(scores_tile, neginf=0.0)
        return (
            torch.full_like(row_max, DUMMY_ROW_MAX),
            row_sum + 1,
            output_accumulator + finite_scores @ values_tile,
        )

    original_mask = lab.causal_tile_mask
    original_update = lab.online_softmax_update
    lab.causal_tile_mask = dummy_causal_tile_mask
    lab.online_softmax_update = dummy_online_softmax_update
    try:
        output = lab.flash_attention_forward(*wrapper_qkv(), 2, is_causal)
    finally:
        lab.causal_tile_mask = original_mask
        lab.online_softmax_update = original_update
    recorded["output"] = output.tolist()
    return recorded


def todo_1(lab):
    """TODO 1: flash_attention_forward, with dummy helpers"""
    results = [
        check(
            "Test that flash_attention_forward calls causal_tile_mask once per pair of query tile and key tile, with the global start positions and the tile sizes",
            lambda: run_with_dummy_helpers(lab, True)["mask_calls"],
            EXPECTED_MASK_CALLS,
        ),
        check(
            "Test that flash_attention_forward does not call causal_tile_mask when is_causal is False",
            lambda: run_with_dummy_helpers(lab, False)["mask_calls"],
            [],
        ),
        check(
            "Test that flash_attention_forward starts every query tile from an empty softmax state and passes the returned state on to the next key tile",
            lambda: tuple(run_with_dummy_helpers(lab, False)["states"]),
            EXPECTED_STATES,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward passes online_softmax_update the scaled score tile and the matching value tile",
            lambda: tuple(run_with_dummy_helpers(lab, False)["tiles"]),
            EXPECTED_NONCAUSAL_TILES,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward sets to -inf exactly the scores that causal_tile_mask marks as False",
            lambda: tuple(run_with_dummy_helpers(lab, True)["tiles"]),
            EXPECTED_CAUSAL_TILES,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward writes the final accumulator divided by the final row_sum into the rows of each query tile",
            lambda: run_with_dummy_helpers(lab, False)["output"],
            EXPECTED_DUMMY_OUTPUT,
            close_lists,
        ),
    ]
    return results


def todo_2(lab):
    """TODO 2: causal_tile_mask"""
    results = [
        check(
            "Test that causal_tile_mask returns a lower-triangular mask for a diagonal tile at the start of the sequence",
            lambda: lab.causal_tile_mask(0, 0, 3, 3, "cpu").tolist(),
            [[True, False, False], [True, True, False], [True, True, True]],
        ),
        check(
            "Test that causal_tile_mask compares global positions, not positions inside the tile, for a non-square tile away from the start",
            lambda: lab.causal_tile_mask(2, 1, 2, 3, "cpu").tolist(),
            [[True, True, False], [True, True, True]],
        ),
        check(
            "Test that causal_tile_mask masks every entry when all keys come after all queries",
            lambda: lab.causal_tile_mask(0, 4, 2, 2, "cpu").tolist(),
            [[False, False], [False, False]],
        ),
        check(
            "Test that causal_tile_mask keeps every entry when all keys come before all queries",
            lambda: lab.causal_tile_mask(4, 0, 2, 2, "cpu").tolist(),
            [[True, True], [True, True]],
        ),
        check(
            "Test that causal_tile_mask returns a boolean tensor",
            lambda: lab.causal_tile_mask(0, 0, 2, 2, "cpu").dtype,
            torch.bool,
        ),
    ]
    return results


def todo_3(lab):
    """TODO 3: online_softmax_update"""
    results = [
        check(
            "Test that online_softmax_update returns the correct state after the first tile, starting from an empty state",
            lambda: as_lists(lab.online_softmax_update(*first_update_inputs())),
            (
                [[2.0, 0.0]],
                [[1.36787939, 1.0]],
                [[[0.36787945, 1.0], [1.0, 0.0]]],
            ),
            close_lists,
        ),
        check(
            "Test that online_softmax_update raises the running maximum and rescales the old state when a new tile has larger scores",
            lambda: as_lists(lab.online_softmax_update(*second_update_inputs())),
            (
                [[3.0, 0.5]],
                [[1.52153039, 2.38533139]],
                [[[2.11701965, 2.38619494], [1.82772994, 2.77880073]]],
            ),
            close_lists,
        ),
        check(
            "Test that online_softmax_update returns the correct state for the single-element example in its docstring",
            lambda: as_lists(
                lab.online_softmax_update(
                    torch.tensor([[0.0]]),
                    torch.tensor([[1.0]]),
                    torch.tensor([[[2.0]]]),
                    torch.tensor([[[1.0]]]),
                    torch.tensor([[[3.0]]]),
                )
            ),
            ([[1.0]], [[1.36787939]], [[[3.73575878]]]),
            close_lists,
        ),
        check(
            "Test that online_softmax_update returns finite values when the scores are very large",
            lambda: as_lists(
                lab.online_softmax_update(
                    torch.tensor([[float("-inf")]]),
                    torch.zeros(1, 1),
                    torch.zeros(1, 1, 1),
                    torch.tensor([[[1000.0, 1000.0]]]),
                    torch.tensor([[[1.0], [3.0]]]),
                )
            ),
            ([[1000.0]], [[2.0]], [[[4.0]]]),
            close_lists,
        ),
    ]
    return results


def todo_4(lab):
    """TODO 4: flash_attention_forward with your own helpers"""

    def matches_reference(block_size, is_causal, seq_len):
        torch.manual_seed(0)
        Q, K, V = (torch.randn(2, seq_len, 16) for _ in range(3))
        expected = lab.reference_attention(Q, K, V, is_causal=is_causal)
        got = lab.flash_attention_forward(Q, K, V, block_size, is_causal=is_causal)
        return float((expected - got).abs().max().item())

    results = [
        check(
            "Test that flash_attention_forward returns the correct causal output for a small example",
            lambda: lab.flash_attention_forward(*small_qkv(), 2, True).tolist(),
            SMALL_CAUSAL_OUTPUT,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward returns the correct non-causal output for a small example",
            lambda: lab.flash_attention_forward(*small_qkv(), 2, False).tolist(),
            SMALL_NONCAUSAL_OUTPUT,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward returns the same causal output when every tile holds one position",
            lambda: lab.flash_attention_forward(*small_qkv(), 1, True).tolist(),
            SMALL_CAUSAL_OUTPUT,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward returns the same causal output when block_size is larger than the sequence",
            lambda: lab.flash_attention_forward(*small_qkv(), 64, True).tolist(),
            SMALL_CAUSAL_OUTPUT,
            close_lists,
        ),
        check(
            "Test that flash_attention_forward matches reference_attention on random causal inputs whose length is not a multiple of block_size",
            lambda: matches_reference(8, True, 37) < TOLERANCE,
            True,
        ),
        check(
            "Test that flash_attention_forward matches reference_attention on random non-causal inputs whose length is not a multiple of block_size",
            lambda: matches_reference(5, False, 37) < TOLERANCE,
            True,
        ),
    ]
    return results


TODOS = {
    1: ("flash_attention_forward (with dummy helpers)", todo_1),
    2: ("causal_tile_mask", todo_2),
    3: ("online_softmax_update", todo_3),
    4: ("Combining everything", todo_4),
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
