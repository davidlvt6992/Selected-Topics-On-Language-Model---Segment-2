"""Lab 2-4: Exact efficient attention.

This lab revisits the scaled dot-product attention from Lab 1-2.
Ordinary attention materializes a score matrix and an attention-probability matrix of
shape (batch_size, seq_len, seq_len).  That is expensive for long contexts.

The tiled implementation below follows the central forward-pass idea of FlashAttention:
process one query tile against one key/value tile at a time, and use an online softmax
to combine the tiles exactly.  It never constructs the full attention matrix.

Similarly to previous labs, the implementation is in ordinary PyTorch (not as a
production-ready FlashAttention kernel). The tiled Python loops make it useful for
 understanding and checking the algorithm, but will likely be slower than ordinary PyTorch attention.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class Config:
    seed: int = 1234
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    batch_size: int = 2
    head_dim: int = 64
    block_size: int = 64
    correctness_seq_len: int = 97
    benchmark_seq_lens: list[int] = field(
        default_factory=lambda: [256, 512, 1_024, 2_048]
    )
    num_repeats: int = 10
    correctness_tolerance: float = 1e-5


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_device(device: str) -> torch.device:
    requested_device = torch.device(device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but torch.cuda.is_available() is False.")
    if requested_device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested, but it is not available.")
    return requested_device


def causal_mask(seq_len: int, device: torch.device | str) -> torch.Tensor:
    """Return a mask where position i may attend to positions j <= i."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def validate_attention_inputs(
    batched_Q: torch.Tensor,
    batched_K: torch.Tensor,
    batched_V: torch.Tensor,
    is_causal: bool,
) -> None:
    """Check the small, shared attention interface used throughout this lab."""
    if batched_Q.ndim != 3 or batched_K.ndim != 3 or batched_V.ndim != 3:
        raise ValueError(
            "Q, K, and V must each have shape (batch_size, seq_len, head_dim)."
        )
    if batched_Q.size(0) != batched_K.size(0) or batched_Q.size(0) != batched_V.size(0):
        raise ValueError("Q, K, and V must have the same batch size.")
    if batched_Q.size(-1) != batched_K.size(-1) or batched_Q.size(-1) != batched_V.size(
        -1
    ):
        raise ValueError("Q, K, and V must have the same head dimension.")
    if batched_K.size(1) != batched_V.size(1):
        raise ValueError("K and V must have the same sequence length.")
    if batched_Q.device != batched_K.device or batched_Q.device != batched_V.device:
        raise ValueError("Q, K, and V must be on the same device.")
    if batched_Q.dtype != batched_K.dtype or batched_Q.dtype != batched_V.dtype:
        raise ValueError("Q, K, and V must have the same dtype.")
    if is_causal and batched_Q.size(1) != batched_K.size(1):
        raise ValueError(
            "Causal attention in this lab expects self-attention with equal sequence lengths."
        )


def reference_attention(
    batched_Q: torch.Tensor,
    batched_K: torch.Tensor,
    batched_V: torch.Tensor,
    is_causal: bool,
) -> torch.Tensor:
    """Compute ordinary scaled dot-product attention by materializing scores.

    Args:
        batched_Q: queries of shape (batch_size, query_len, head_dim).
        batched_K: keys of shape (batch_size, key_len, head_dim).
        batched_V: values of shape (batch_size, key_len, head_dim).
        is_causal: if True, apply the decoder causal mask.  Causal attention in
            this lab is self-attention, so query_len and key_len must match.

    Returns:
        Context vectors of shape (batch_size, query_len, head_dim).
    """
    validate_attention_inputs(batched_Q, batched_K, batched_V, is_causal)
    head_dim = batched_Q.size(-1)

    scores = batched_Q @ batched_K.transpose(1, 2)
    scores = scores / math.sqrt(head_dim)
    if is_causal:
        scores = scores.masked_fill(
            ~causal_mask(batched_Q.size(1), batched_Q.device), float("-inf")
        )

    batched_A = torch.softmax(scores, dim=-1)
    batched_C = batched_A @ batched_V
    return batched_C


def pytorch_scaled_dot_product_attention(
    batched_Q: torch.Tensor,
    batched_K: torch.Tensor,
    batched_V: torch.Tensor,
    is_causal: bool,
) -> torch.Tensor:
    """Run PyTorch's standard scaled-dot-product attention implementation.

    The lab uses one attention head, while this PyTorch interface expects an
    explicit head dimension.  On CUDA, PyTorch may select a fused backend; the
    selected backend is intentionally part of this library-baseline comparison.
    """
    validate_attention_inputs(batched_Q, batched_K, batched_V, is_causal)
    batched_C = F.scaled_dot_product_attention(
        batched_Q.unsqueeze(1),
        batched_K.unsqueeze(1),
        batched_V.unsqueeze(1),
        is_causal=is_causal,
    )
    return batched_C.squeeze(1)


def flash_attention_forward(
    batched_Q: torch.Tensor,
    batched_K: torch.Tensor,
    batched_V: torch.Tensor,
    block_size: int,
    is_causal: bool,
) -> torch.Tensor:
    """Compute exact tiled attention without materializing a full score matrix.

    Args:
        batched_Q: queries of shape (batch_size, query_len, head_dim).
        batched_K: keys of shape (batch_size, key_len, head_dim).
        batched_V: values of shape (batch_size, key_len, head_dim).
        block_size: the number of query tokens and of key tokens per tile.
            The last tile along a sequence may be shorter.
        is_causal: if True, apply the decoder causal mask.  Causal attention in
            this lab is self-attention, so query_len and key_len must match.

    Returns:
        Context vectors of shape (batch_size, query_len, head_dim), equal to
        reference_attention(batched_Q, batched_K, batched_V, is_causal) up to
        floating-point rounding, for every block_size.

    IMPORTANT NOTE:
        No intermediate score or probability tensor is larger than (batch_size, block_size, block_size).

    Example:
        flash_attention_forward(tensor([[[1.], [1.]]]), tensor([[[0.], [0.]]]),
                                tensor([[[1.], [3.]]]), block_size=1,
                                is_causal=True)
        -> tensor([[[1.], [2.]]])
    """
    validate_attention_inputs(batched_Q, batched_K, batched_V, is_causal)
    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    batch_size, query_len, head_dim = batched_Q.shape
    key_len = batched_K.size(1)
    scale = 1.0 / math.sqrt(head_dim)
    batched_C = torch.empty_like(batched_Q)  # Output tensor, batched context vectors

    # TODO COMPLETE(1) - Outer loop over query tiles of block_size queries (the last one may be shorter).
    #                    Before the inner loop, create the starting state that online_softmax_update expects.
    for i in range(0, query_len, block_size):
        query_tile = batched_Q[:,i:i+block_size,:]
        q_size = query_tile.size(1)
        row_max = batched_Q.new_full((batch_size, q_size), float("-inf"))
        row_sum = batched_Q.new_zeros((batch_size, q_size))
        output_accumulator = batched_Q.new_zeros((batch_size, q_size, head_dim))


    # TODO COMPLETE(1) - Inner loop over key/value tiles of block_size keys (the last one may be shorter).
    #                    When is_causal is True, use causal_tile_mask to mask each score tile.
    #                    Merge each score tile into the running state with online_softmax_update.
        for j in range(0, key_len, block_size):
            K = batched_K[:,j:j+block_size,:]
            V = batched_V[:,j:j+block_size,:]
            k_size = K.size(1)
            scores_tile = query_tile @ K.transpose(1, 2) * scale
            if is_causal:
                mask = causal_tile_mask(i, j, query_tile.size(1), k_size, batched_Q.device)
                scores_tile = scores_tile.masked_fill(~mask, float("-inf"))
            row_max, row_sum, output_accumulator = online_softmax_update(
                row_max, row_sum, output_accumulator, scores_tile, V
            )

    # TODO COMPLETE(1) - After the inner loop (still inside the outer loop),
    #                    don't forget to update the query tile rows in the output tensor.
        batched_C[:, i:i+query_tile.size(1), :] = output_accumulator / row_sum.unsqueeze(-1)
    return batched_C


def causal_tile_mask(
    query_start: int,
    key_start: int,
    query_size: int,
    key_size: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Return the causal mask for one rectangular Q/K score tile.

    Args:
        query_start: global position (the position in the full sequence) of
            the tile's first query token.
        key_start: global position of the tile's first key token.
        query_size: number of query tokens in the tile.
        key_size: number of key tokens in the tile.
        device: device of the returned mask.

    Returns:
        A bool tensor of shape (query_size, key_size).  Entry [i, j] is True
        when the query at global position query_start + i may attend to the
        key at global position key_start + j, i.e. when the key is not in the
        query's future.

    Example:
        causal_tile_mask(2, 1, 2, 3, "cpu") -> tensor([[ True,  True, False],
                                                       [ True,  True,  True]])
    """
    # TODO COMPLETE (2)
    queries = torch.arange(query_start,query_start + query_size , device=device)
    keys = torch.arange(key_start,key_start + key_size , device=device)
    return queries.unsqueeze(1) >= keys.unsqueeze(0)

def online_softmax_update(
    row_max: torch.Tensor,
    row_sum: torch.Tensor,
    output_accumulator: torch.Tensor,
    scores_tile: torch.Tensor,
    values_tile: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge one score/value tile into a stable running softmax result.

    The running state describes every score tile seen so far, for each query
    row.  Before the first tile, row_max is -inf and row_sum and
    output_accumulator are zeros.

    Args:
        row_max: (batch_size, query_size), the maximum score seen so far.
        row_sum: (batch_size, query_size), the sum of exp(score - row_max)
            over all scores seen so far (the softmax denominator).
        output_accumulator: (batch_size, query_size, head_dim), the sum of
            exp(score - row_max) * value over all keys seen so far (the
            unnormalized attention output, before the division by row_sum).
        scores_tile: (batch_size, query_size, key_size), the new scaled
            scores (Q_tile @ K_tile^T / sqrt(head_dim)).  Masked entries are -inf.
        values_tile: (batch_size, key_size, head_dim), the values of the
            new keys.

    Returns:
        (new_row_max, new_row_sum, new_output_accumulator) with the same
        shapes as the inputs, describing all tiles seen so far including this
        one.  Dividing the final accumulator by the final row_sum gives exactly
        the softmax-weighted average of the values.  Must not overflow for
        large scores.
    """
    # TODO COMPLETE(3) - Update the running maximum
    tile_max = scores_tile.max(dim=-1).values
    new_row_max = torch.max(row_max, tile_max)
    # TODO COMPLETE(3) - Update the running row sum
    exp_row_max_diff = torch.exp(row_max - new_row_max)
    weights = torch.exp(scores_tile - new_row_max.unsqueeze(-1))
    # TODO COMPLETE(3) - Update the output accumulator
    new_row_sum = row_sum * exp_row_max_diff + weights.sum(dim=-1)
    new_output_accumulator = output_accumulator * exp_row_max_diff.unsqueeze(-1) + weights @ values_tile
    return new_row_max, new_row_sum, new_output_accumulator


def tensor_mib(tensor: torch.Tensor) -> float:
    """Return the storage occupied by one tensor in megabytes."""
    return tensor.numel() * tensor.element_size() / 1024**2


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def time_forward(
    function,
    batched_Q: torch.Tensor,
    batched_K: torch.Tensor,
    batched_V: torch.Tensor,
    repeats: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Warm up and return one output plus average forward latency in milliseconds."""
    if repeats <= 0:
        raise ValueError("num_repeats must be positive.")
    output = function(batched_Q, batched_K, batched_V)
    synchronize(device)

    start = time.perf_counter()
    for _ in range(repeats):
        output = function(batched_Q, batched_K, batched_V)
    synchronize(device)
    return output, (time.perf_counter() - start) * 1_000 / repeats


def make_random_qkv(
    batch_size: int, seq_len: int, head_dim: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.randn(batch_size, seq_len, head_dim, device=device),
        torch.randn(batch_size, seq_len, head_dim, device=device),
        torch.randn(batch_size, seq_len, head_dim, device=device),
    )


def make_check(
    name: str, maximum_difference: float, tolerance: float
) -> dict[str, object]:
    return {
        "name": name,
        "max_diff": maximum_difference,
        "passed": maximum_difference < tolerance,
    }


@torch.no_grad()
def run_correctness_checks(
    config: Config, device: torch.device
) -> list[dict[str, object]]:
    """Run small checks before the larger timing and memory experiment."""
    Q, K, V = make_random_qkv(
        config.batch_size, config.correctness_seq_len, config.head_dim, device
    )
    reference_C = reference_attention(Q, K, V, is_causal=True)
    flash_C = flash_attention_forward(Q, K, V, config.block_size, is_causal=True)
    checks = [
        make_check(
            "tiled causal output matches ordinary attention",
            float((reference_C - flash_C).abs().max().item()),
            config.correctness_tolerance,
        )
    ]

    alternate_block_size = max(1, config.block_size // 2)
    alternate_C = flash_attention_forward(Q, K, V, alternate_block_size, is_causal=True)
    checks.append(
        make_check(
            "changing the tile size preserves the output",
            float((flash_C - alternate_C).abs().max().item()),
            config.correctness_tolerance,
        )
    )

    prefix_len = config.correctness_seq_len // 2
    changed_K = K.clone()
    changed_V = V.clone()
    changed_K[:, prefix_len:] = torch.randn_like(changed_K[:, prefix_len:])
    changed_V[:, prefix_len:] = torch.randn_like(changed_V[:, prefix_len:])
    changed_C = flash_attention_forward(
        Q, changed_K, changed_V, config.block_size, is_causal=True
    )
    checks.append(
        make_check(
            "causal outputs ignore future keys and values",
            float(
                (flash_C[:, :prefix_len] - changed_C[:, :prefix_len]).abs().max().item()
            ),
            config.correctness_tolerance,
        )
    )

    if config.batch_size >= 2:
        changed_Q = Q.clone()
        changed_Q[1] = torch.randn_like(changed_Q[1])
        independent_C = flash_attention_forward(
            changed_Q, K, V, config.block_size, is_causal=True
        )
        checks.append(
            make_check(
                "each batch item is processed independently",
                float((flash_C[0] - independent_C[0]).abs().max().item()),
                config.correctness_tolerance,
            )
        )

    return checks


def print_correctness_check(check: dict[str, object]) -> None:
    status = "PASS" if check["passed"] else "FAIL"
    print(f"[{status}] {check['name']}: max difference {check['max_diff']:.2e}")


def benchmark_attention(
    config: Config, device: torch.device
) -> list[dict[str, object]]:
    """Compare ordinary and tiled forward passes without intentionally causing OOM."""
    results: list[dict[str, object]] = []
    for seq_len in config.benchmark_seq_lens:
        Q, K, V = make_random_qkv(config.batch_size, seq_len, config.head_dim, device)

        tiled_function = lambda q, k, v: flash_attention_forward(
            q, k, v, config.block_size, is_causal=True
        )
        tiled_C, tiled_ms = time_forward(
            tiled_function, Q, K, V, config.num_repeats, device
        )

        pytorch_function = lambda q, k, v: pytorch_scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        pytorch_C, pytorch_ms = time_forward(
            pytorch_function, Q, K, V, config.num_repeats, device
        )

        reference_function = lambda q, k, v: reference_attention(
            q, k, v, is_causal=True
        )
        reference_C, reference_ms = time_forward(
            reference_function, Q, K, V, config.num_repeats, device
        )
        max_diff = max(
            float((reference_C - tiled_C).abs().max().item()),
            float((reference_C - pytorch_C).abs().max().item()),
        )

        results.append(
            {
                "seq_len": seq_len,
                "reference_ms": reference_ms,
                "tiled_ms": tiled_ms,
                "pytorch_ms": pytorch_ms,
                "max_diff": max_diff,
            }
        )
    return results


def print_memory_table(config: Config, device: torch.device) -> None:
    print("seq len | reference tensors MiB | tiled tensors MiB")
    print("--------+-----------------------+------------------")
    for seq_len in config.benchmark_seq_lens:
        scores = torch.empty((config.batch_size, seq_len, seq_len), device=device)
        batched_A = torch.empty_like(scores)
        tile_size = min(seq_len, config.block_size)
        scores_tile = torch.empty(
            (config.batch_size, tile_size, tile_size), device=device
        )
        tile_probs_unnormalized = torch.empty_like(scores_tile)
        output_accumulator = torch.empty(
            (config.batch_size, tile_size, config.head_dim), device=device
        )
        row_max = torch.empty((config.batch_size, tile_size), device=device)
        row_sum = torch.empty_like(row_max)

        reference_mib = tensor_mib(scores) + tensor_mib(batched_A)
        tiled_mib = sum(
            tensor_mib(tensor)
            for tensor in [
                scores_tile,
                tile_probs_unnormalized,
                output_accumulator,
                row_max,
                row_sum,
            ]
        )
        print(f"{seq_len:7,} | {reference_mib:21.2f} | {tiled_mib:16.2f}")


def print_benchmark_table(results: list[dict[str, object]]) -> None:
    print("seq len | reference ms | tiled ms | PyTorch SDPA ms | max diff")
    print("--------+--------------+----------+-----------------+---------")
    for result in results:
        print(
            f"{result['seq_len']:7,} | "
            f"{result['reference_ms']:12.2f} | "
            f"{result['tiled_ms']:8.2f} | "
            f"{result['pytorch_ms']:15.2f} | "
            f"{result['max_diff']:8.2e}"
        )


def main() -> None:
    """Read this top-to-bottom: baseline, exact tiled algorithm, then comparison."""
    config = Config()
    device = validate_device(config.device)
    set_seed(config.seed)

    print("# Lab 2-4: Exact efficient attention")
    print(f"Using device: {device}")
    print(
        "Ordinary attention stores full score and probability matrices; "
        "tiled attention keeps only one score tile and running softmax state."
    )

    print("\n# Correctness checks")
    checks = run_correctness_checks(config, device)
    for check in checks:
        print_correctness_check(check)
    if not all(check["passed"] for check in checks):
        raise RuntimeError("A tiled-attention correctness check failed.")

    print("\n# Explicit attention-intermediate tensor storage")
    print_memory_table(config, device)
    print(
        "Measured with numel() * element_size() on real PyTorch tensors; Q, K, "
        "V, and the final output are shared costs and are excluded."
    )

    print("\n# Forward-pass comparison")
    results = benchmark_attention(config, device)
    print_benchmark_table(results)
    print(
        "\nThe tiled result is exact up to floating-point rounding, but the "
        "Python loops can be slower. A fused GPU kernel is needed to turn the "
        "lower memory traffic into a practical speedup."
    )


if __name__ == "__main__":
    main()
