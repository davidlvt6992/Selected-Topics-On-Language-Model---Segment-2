from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch import nn
from torch.utils.data import DataLoader, Dataset

PARALLELISM_CHOICES = [
    "none",
    "data-parallel",
    "model-parallel",
    "tensor-parallel",
    "sequence-parallel",
    "combined",
    "all",
]


@dataclass
class Config:
    seed: int = 1234
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    parallelism: str = "all"

    dataset_name: str = "roneneldan/TinyStories"
    tokenizer_vocab_size: int = 3_000
    max_train_examples: int = 800
    max_valid_examples: int = 150
    max_train_tokens: int = 60_000
    max_valid_tokens: int = 8_000

    block_size: int = 64
    batch_size: int = 16
    embedding_size: int = 128
    hidden_size: int = 256
    num_layers: int = 2
    num_heads: int = 4
    num_steps: int = 20
    learning_rate: float = 3e-3
    correctness_tolerance: float = 1e-5

    num_data_workers: int = 2
    num_tensor_workers: int = 2
    num_sequence_workers: int = 2
    data_parallel_devices: list[str] = field(default_factory=lambda: ["cpu", "cpu"])
    model_parallel_devices: list[str] = field(default_factory=lambda: ["cpu", "cpu"])
    tensor_parallel_devices: list[str] = field(default_factory=lambda: ["cpu", "cpu"])
    sequence_parallel_devices: list[str] = field(default_factory=lambda: ["cpu", "cpu"])


class TinyStoriesBPETokenizer:
    """Small BPE tokenizer trained on the lab corpus."""

    def __init__(self, texts: list[str], vocab_size: int):
        self.tokenizer = HFTokenizer(BPE(unk_token="[UNK]"))
        self.tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = ByteLevelDecoder()

        special_tokens = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
        trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens)
        self.tokenizer.train_from_iterator(texts, trainer=trainer)

        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.bos_id = self.tokenizer.token_to_id("[BOS]")
        self.eos_id = self.tokenizer.token_to_id("[EOS]")
        self.vocab_size = self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


class TokenBlockDataset(Dataset):
    """Fixed-length next-token prediction examples."""

    def __init__(self, token_ids: list[int], block_size: int):
        if len(token_ids) <= block_size:
            raise ValueError("Need more tokens than block_size.")
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size
        self.num_blocks = (len(token_ids) - 1) // block_size

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.block_size
        x = self.token_ids[start : start + self.block_size]
        y = self.token_ids[start + 1 : start + self.block_size + 1]
        return x, y


def load_tinystories_texts(config: Config) -> tuple[list[str], list[str]]:
    train = load_dataset(
        config.dataset_name, split=f"train[:{config.max_train_examples}]"
    )
    valid = load_dataset(
        config.dataset_name, split=f"validation[:{config.max_valid_examples}]"
    )
    return list(train["text"]), list(valid["text"])


def tokenize_texts(
    texts: list[str], tokenizer: TinyStoriesBPETokenizer, max_tokens: int
) -> list[int]:
    token_ids: list[int] = []
    for text in texts:
        token_ids.append(tokenizer.bos_id)
        token_ids.extend(tokenizer.encode(text))
        if tokenizer.eos_id is not None:
            token_ids.append(tokenizer.eos_id)
        if len(token_ids) >= max_tokens:
            break
    return token_ids[:max_tokens]


def make_dataloader(
    token_ids: list[int],
    block_size: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TokenBlockDataset(token_ids, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)


def peek_batch(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    return next(iter(loader))


def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Next-token cross entropy. Moves the targets to the logits' device."""
    targets = targets.to(logits.device)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def estimate_communication_mb(mode: str, model: nn.Module, config: Config) -> float:
    bytes_per_float = 4
    batch_seq_hidden = (
        config.batch_size * config.block_size * config.embedding_size * bytes_per_float
    )
    grad_bytes = sum(
        parameter.numel() * bytes_per_float for parameter in model.parameters()
    )
    if mode == "no_parallelism":
        return 0.0
    if mode == "data_parallel":
        return grad_bytes / 1e6
    if mode == "model_parallel":
        return 2 * batch_seq_hidden / 1e6
    if mode == "tensor_parallel":
        return config.num_layers * 4 * batch_seq_hidden / 1e6
    if mode == "sequence_parallel":
        return config.num_layers * 2 * batch_seq_hidden / 1e6
    if mode == "all_manual_parallelisms":
        return (
            grad_bytes
            + 2 * batch_seq_hidden
            + config.num_layers * 4 * batch_seq_hidden
            + config.num_layers * 2 * batch_seq_hidden
        ) / 1e6
    raise ValueError(f"Unknown mode: {mode}")


def estimate_memory_mb(mode: str, model: nn.Module, config: Config) -> dict[str, float]:
    parameter_mb = estimate_parameter_memory_per_worker_mb(mode, model, config)
    activation_mb = estimate_activation_memory_per_worker_mb(mode, config)
    return {
        "params": parameter_mb,
        "grads": parameter_mb,
        "optimizer": 2 * parameter_mb,
        "activations": activation_mb,
    }


def estimate_parameter_memory_per_worker_mb(
    mode: str, model: nn.Module, config: Config
) -> float:
    if mode in {"no_parallelism", "data_parallel"}:
        return module_parameter_mb(model)
    if mode == "sequence_parallel":
        return sequence_parallel_parameter_mb(model)
    if mode == "model_parallel":
        stage0 = (
            module_parameter_mb(model.stage0_token_embedding)
            + module_parameter_mb(model.stage0_position_embedding)
            + module_parameter_mb(model.stage0_block)
        )
        stage1 = (
            module_parameter_mb(model.stage1_block)
            + module_parameter_mb(model.stage1_ln)
            + module_parameter_mb(model.stage1_lm_head)
        )
        return max(stage0, stage1)
    if mode == "tensor_parallel":
        return tensor_parallel_parameter_mb(model, config)
    if mode == "all_manual_parallelisms":
        return all_parallel_parameter_mb(model, config)
    raise ValueError(f"Unknown mode: {mode}")


def estimate_activation_memory_per_worker_mb(mode: str, config: Config) -> float:
    hidden = config.batch_size * config.block_size * config.embedding_size * 4 / 1e6
    attention_scores = (
        config.batch_size
        * config.num_heads
        * config.block_size
        * config.block_size
        * 4
        / 1e6
    )
    mlp_hidden = config.batch_size * config.block_size * config.hidden_size * 4 / 1e6

    tokenwise_per_block = 4 * hidden + mlp_hidden
    attention_per_block = attention_scores
    full_model_activations = config.num_layers * (
        tokenwise_per_block + attention_per_block
    )
    if mode == "no_parallelism":
        return full_model_activations
    if mode == "data_parallel":
        return full_model_activations / config.num_data_workers
    if mode == "model_parallel":
        return full_model_activations / 2
    if mode == "tensor_parallel":
        return config.num_layers * (
            2 * hidden
            + (2 * hidden + mlp_hidden + attention_per_block)
            / config.num_tensor_workers
        )
    if mode == "sequence_parallel":
        return config.num_layers * (
            tokenwise_per_block / config.num_sequence_workers + attention_per_block
        )
    if mode == "all_manual_parallelisms":
        blocks_per_stage = config.num_layers / 2
        return blocks_per_stage * (
            tokenwise_per_block
            / (
                config.num_data_workers
                * config.num_sequence_workers
                * config.num_tensor_workers
            )
            + attention_per_block
            / (config.num_data_workers * config.num_tensor_workers)
        )
    raise ValueError(f"Unknown mode: {mode}")


def tensor_parallel_parameter_mb(model: Any, config: Config) -> float:
    replicated = (
        module_parameter_mb(model.token_embedding)
        + module_parameter_mb(model.position_embedding)
        + module_parameter_mb(model.ln)
        + module_parameter_mb(model.lm_head)
    )
    per_worker = []
    for worker_index in range(config.num_tensor_workers):
        total = replicated
        for block in model.blocks:
            total += module_parameter_mb(block.ln1) + module_parameter_mb(block.ln2)
            total += module_parameter_mb(block.attention.qkv_layers[worker_index])
            total += module_parameter_mb(block.attention.output_layers[worker_index])
            total += block.attention.output_bias.numel() * 4 / 1e6
            total += module_parameter_mb(block.mlp.up_layers[worker_index])
            total += module_parameter_mb(block.mlp.down_layers[worker_index])
            total += block.mlp.down_bias.numel() * 4 / 1e6
        per_worker.append(total)
    return max(per_worker)


def all_parallel_parameter_mb(model: Any, config: Config) -> float:
    stage0_replicated = module_parameter_mb(
        model.stage0_token_embedding
    ) + module_parameter_mb(model.stage0_position_embedding)
    stage1_replicated = module_parameter_mb(model.stage1_ln) + module_parameter_mb(
        model.stage1_lm_head
    )
    per_worker = []
    for worker_index in range(config.num_tensor_workers):
        per_worker.append(
            stage0_replicated
            + tensor_sequence_block_parameter_mb(model.stage0_block, worker_index)
        )
        per_worker.append(
            stage1_replicated
            + tensor_sequence_block_parameter_mb(model.stage1_block, worker_index)
        )
    return max(per_worker)


def tensor_sequence_block_parameter_mb(block: Any, worker_index: int) -> float:
    return (
        module_parameter_mb(block.ln1)
        + module_parameter_mb(block.ln2)
        + module_parameter_mb(block.attention.qkv_layers[worker_index])
        + module_parameter_mb(block.attention.output_layers[worker_index])
        + block.attention.output_bias.numel() * 4 / 1e6
        + module_parameter_mb(block.mlp.up_layers[worker_index])
        + module_parameter_mb(block.mlp.down_layers[worker_index])
        + block.mlp.down_bias.numel() * 4 / 1e6
    )


def sequence_parallel_parameter_mb(model: Any) -> float:
    total = (
        module_parameter_mb(model.token_embedding)
        + module_parameter_mb(model.position_embedding)
        + module_parameter_mb(model.lm_head)
        + module_parameter_mb(model.ln.layer_norms[0])
    )
    for block in model.blocks:
        total += (
            module_parameter_mb(block.ln1.layer_norms[0])
            + module_parameter_mb(block.attention)
            + module_parameter_mb(block.ln2.layer_norms[0])
            + module_parameter_mb(block.mlp)
        )
    return total


def module_parameter_mb(module: nn.Module) -> float:
    return sum(parameter.numel() * 4 for parameter in module.parameters()) / 1e6


def make_parallelism_summary_table(results: list[dict]) -> list[dict]:
    table = []
    for result in results:
        memory = result["memory"]
        table.append(
            {
                "mode": result["mode"],
                "train_loss": result["train_loss"],
                "valid_loss": result["valid_loss"],
                "valid_ppl": result["valid_ppl"],
                "tokens_per_second": result["tokens_per_second"],
                "params": memory["params"],
                "grads": memory["grads"],
                "optimizer": memory["optimizer"],
                "activations": memory["activations"],
                "total_memory_mb": result["total_memory_mb"],
                "communication_mb": result["communication_mb"],
            }
        )
    return table


def print_data_summary(
    train_texts: list[str],
    valid_texts: list[str],
    train_ids: list[int],
    valid_ids: list[int],
    tokenizer: TinyStoriesBPETokenizer,
    config: Config,
) -> None:
    print(f"train examples: {len(train_texts):,}")
    print(f"valid examples: {len(valid_texts):,}")
    print(f"train tokens used: {len(train_ids):,}")
    print(f"valid tokens used: {len(valid_ids):,}")
    print(f"vocabulary size: {tokenizer.vocab_size:,}")
    print(f"block size: {config.block_size}")
    print(f"batch size: {config.batch_size}")
    print()


def print_model_summary(model: nn.Module, config: Config) -> None:
    print("model: 2-layer Transformer LM")
    print(f"embedding size: {config.embedding_size}")
    print(f"hidden size: {config.hidden_size}")
    print(f"attention heads: {config.num_heads}")
    print(f"parameters: {count_parameters(model):,}")
    print()


def print_batch_shapes(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
    input_ids, targets = batch
    print(f"input_ids shape: {tuple(input_ids.shape)}")
    print(f"targets shape:   {tuple(targets.shape)}")
    print()


def print_training_result(result: dict) -> None:
    print(
        f"{result['mode']}: train_loss={result['train_loss']:.4f}, "
        f"valid_loss={result['valid_loss']:.4f}, ppl={result['valid_ppl']:.1f}, "
        f"local_tok/s={result['tokens_per_second']:.0f}"
    )
    print()


def print_parallelism_summary_table(systems_table: list[dict]) -> None:
    print(
        f"{'mode':26s} {'loss':>8s} {'ppl':>8s} {'tok/s':>9s} "
        f"{'param':>8s} {'grad':>8s} {'opt':>8s} {'act':>8s} {'comm':>8s}"
    )
    print("-" * 108)
    for row in systems_table:
        print(
            f"{row['mode']:26s} {row['valid_loss']:8.4f} {row['valid_ppl']:8.1f} "
            f"{row['tokens_per_second']:9.0f} {row['params']:8.2f} {row['grads']:8.2f} "
            f"{row['optimizer']:8.2f} {row['activations']:8.2f} {row['communication_mb']:8.2f}"
        )
    print()
    print("Memory columns (param, grad, opt, act) are estimated per-worker fp32 MB.")
    print("Communication (comm) is estimated MB per training step.")
    print("The tok/s column is not a real distributed speedup measurement.")
    print()


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_device_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Compare manual parallelisms for a tiny Transformer LM."
    )
    parser.add_argument(
        "--parallelism",
        type=str,
        default=Config.parallelism,
        choices=PARALLELISM_CHOICES,
        help="Which part of the lab to run. 'all' runs everything and prints the comparison.",
    )
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--device", type=str, default=Config.device)
    parser.add_argument("--data-parallel-devices", type=str, default="cpu,cpu")
    parser.add_argument("--model-parallel-devices", type=str, default="cpu,cpu")
    parser.add_argument("--tensor-parallel-devices", type=str, default="cpu,cpu")
    parser.add_argument("--sequence-parallel-devices", type=str, default="cpu,cpu")
    args = parser.parse_args()

    data_parallel_devices = parse_device_list(args.data_parallel_devices)
    tensor_parallel_devices = parse_device_list(args.tensor_parallel_devices)
    sequence_parallel_devices = parse_device_list(args.sequence_parallel_devices)

    return Config(
        seed=args.seed,
        device=args.device,
        parallelism=args.parallelism,
        num_data_workers=len(data_parallel_devices),
        num_tensor_workers=len(tensor_parallel_devices),
        num_sequence_workers=len(sequence_parallel_devices),
        data_parallel_devices=data_parallel_devices,
        model_parallel_devices=parse_device_list(args.model_parallel_devices),
        tensor_parallel_devices=tensor_parallel_devices,
        sequence_parallel_devices=sequence_parallel_devices,
    )
