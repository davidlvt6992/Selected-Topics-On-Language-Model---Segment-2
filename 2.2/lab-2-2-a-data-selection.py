"""Lab 2-2-a: Data cleaning for language-model training.

The compute budget is fixed: every token the model reads during training is
used compute.

You are given a pool of documents scraped together for training a small language model.
Some of them are good target-domain text and some of them are not. You'll write
cleaning strategies, each one removing bad documents to turn the dirty pool into a smaller clean pool,
and the lab trains the same model on the same number of tokens from each cleaned pool and reports the validation loss.

So: given a fixed compute budget, how does data quality affect training?
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch.utils.data import DataLoader, TensorDataset
from transformers import GPT2Config, GPT2LMHeadModel
from tqdm import tqdm

TARGET_VALID_LOSS = 2.7


@dataclass
class Config:
    seed: int = 1234
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    dirty_dataset_path: str = "dirty_dataset.jsonl.gz"
    validation_dataset_name: str = "roneneldan/TinyStories"
    valid_examples: int = 300

    tokenizer_vocab_size: int = 3_000
    max_train_tokens: int = 2_000_000
    block_size: int = 64
    batch_size: int = 32

    embedding_size: int = 128
    num_heads: int = 4
    num_epochs: int = 3
    learning_rate: float = 5e-4
    show_progress: bool = True

    strategies: list[str] | None = None


def main() -> None:
    config = parse_args()
    set_seed(config.seed)

    print("# Lab 2-2-a: Data cleaning under a fixed compute budget")
    print()

    dirty_texts = load_dirty_dataset(config.dirty_dataset_path)
    valid_texts = load_validation_texts(config)
    print(f"dirty candidate documents: {len(dirty_texts):,}")
    print_example_documents(dirty_texts)

    tokenizer = TinyStoriesBPETokenizer(
        dirty_texts, vocab_size=config.tokenizer_vocab_size
    )
    valid_ids = tokenize_texts(valid_texts, tokenizer)
    valid_loader = make_dataloader(
        valid_ids, config.block_size, config.batch_size, shuffle=False
    )
    print(f"vocabulary size: {tokenizer.vocab_size:,}")
    print(f"clean validation tokens: {len(valid_ids):,}")
    print()

    results = []
    for name in config.strategies or list(CLEANING_STRATEGIES):
        clean_fn = CLEANING_STRATEGIES[name]
        try:
            clean_texts = clean_fn(dirty_texts)
        except NotImplementedError:
            print(f"# {name}: not implemented yet, skipping\n")
            continue
        result = train_and_evaluate(name, clean_texts, valid_loader, tokenizer, config)
        results.append(result)

    print("# Results")
    print_results_table(results)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Compare data cleaning strategies under a fixed token budget."
    )
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--device", type=str, default=Config.device)
    parser.add_argument(
        "--dirty-dataset-path", type=str, default=Config.dirty_dataset_path
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=list(CLEANING_STRATEGIES),
        default=None,
        help="Which cleaning strategies to run. Defaults to all of them.",
    )
    args = parser.parse_args()

    return Config(
        seed=args.seed,
        device=args.device,
        dirty_dataset_path=args.dirty_dataset_path,
        show_progress=not args.no_progress,
        strategies=args.strategies,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_dirty_dataset(path: str) -> list[str]:
    """Read the gzipped JSONL candidate pool shipped with the lab."""
    texts = []
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        for line in handle:
            texts.append(json.loads(line)["text"])
    return texts


def load_validation_texts(config: Config) -> list[str]:
    valid = load_dataset(
        config.validation_dataset_name, split=f"validation[:{config.valid_examples}]"
    )
    return list(valid["text"])


def keep_everything(texts: list[str]) -> list[str]:
    """Baseline: train on the candidate pool exactly as it comes."""
    return list(texts)


def clean_strategy_one(texts: list[str]) -> list[str]:
    """Remove bad documents from the candidate pool with your first strategy.

    Args:
        texts: the dirty candidate documents, in the order they appear in the
            dataset file.

    Returns:
        The cleaned pool: the documents of `texts` that the strategy keeps,
        each one with its text unchanged. A non-empty list, no longer than
        the input pool, which the lab will train on. `texts` itself is left
        unchanged.
    """
    # TODO COMPLETE (2)
    #remove commercials by counting the percentage of capital letters in the text and removing those with more than 30% capital letters
    cleaned_texts = []
    for text in texts:
        if len(text) == 0:
            continue
        capital_letters = sum(1 for c in text if c.isupper())
        if capital_letters / len(text) < 0.3:
            cleaned_texts.append(text)
    return cleaned_texts


NAV_LINE = re.compile(r"^[^\n]*?(\s[|·•/»]\s[^\n]*?){3,}$", re.MULTILINE)
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")

def clean_strategy_two(texts: list[str]) -> list[str]:
    """Remove bad documents from the candidate pool with your second strategy.

    Args:
        texts: the dirty candidate documents, in the order they appear in the
            dataset file.

    Returns:
        The cleaned pool: the documents of `texts` that the strategy keeps,
        each one with its text unchanged. A non-empty list, no longer than
        the input pool, which the lab will train on. `texts` itself is left
        unchanged.
    """
    # TODO COMPLETE (2)
    #remove scraped web pages: documents with a navigation menu
    #(a line of short items separated by | · • / ») or html tags

    cleaned_texts = []
    for text in texts:
        if NAV_LINE.search(text) is not None or HTML_TAG.search(text) is not None:
            continue
        cleaned_texts.append(text)
    return cleaned_texts




def clean_strategy_three(texts: list[str]) -> list[str]:
    """Remove bad documents from the candidate pool with your third strategy.

    Args:
        texts: the dirty candidate documents, in the order they appear in the
            dataset file.

    Returns:
        The cleaned pool: the documents of `texts` that the strategy keeps,
        each one with its text unchanged. A non-empty list, no longer than
        the input pool, which the lab will train on. `texts` itself is left
        unchanged.
    """
    # TODO COMPLETE (2)
    #remove small documents by counting the number of words in the text and removing the smallest 10% of documents
    cleaned_texts = []
    if len(texts) == 0:
        return cleaned_texts
    word_counts = [len(text.split()) for text in texts]
    threshold = sorted(word_counts)[int(len(word_counts) * 0.1)]
    for text in texts:
        if len(text.split()) > threshold:
            cleaned_texts.append(text)
    return cleaned_texts

def clean_final_strategy(texts: list[str]) -> list[str]:
    """Apply a strategy that beats the validation loss of each earlier strategy.

    A rough, non-mandatory target is a validation loss below 2.7.

    Args:
        texts: the dirty candidate documents, in the order they appear in the
            dataset file.

    Returns:
        The cleaned pool: the documents of `texts` that the strategy keeps,
        each one with its text unchanged. A non-empty list, no longer than
        the input pool, which the lab will train on. `texts` itself is left
        unchanged.
    """
    # TODO COMPLETE (4)
    #combine the filters that worked (strategy one and two) and add a few more simple filters
    #strategy three is not used since it barely changed the loss
    common_words = ["the", "a", "and", "to", "was", "he", "she", "it", "of", "in", "they", "said"]
    seen_texts = set()
    cleaned_texts = []
    for text in texts:
        #skip empty texts
        if len(text.strip()) == 0:
            continue
        #remove website pages and html (same as strategy two)
        if NAV_LINE.search(text) is not None or HTML_TAG.search(text) is not None:
            continue
        #remove commercials with more than 30% capital letters (same as strategy one)
        capital_letters = sum(1 for c in text if c.isupper())
        if capital_letters / len(text) >= 0.3:
            continue
        #remove texts with broken characters
        if "â€" in text or "Ã" in text:
            continue
        #remove gibberish: in normal english, many of the words are common words like "the" and "and"
        words = text.lower().split()
        common_count = sum(1 for word in words if word in common_words)
        if common_count / len(words) < 0.1:
            continue
        #remove texts that were cut in the middle of a sentence
        last_char = text.strip()[-1]
        if last_char not in ".!?\"'":
            continue
        #6. remove duplicates, keep only the first copy of each text
        if text in seen_texts:
            continue
        seen_texts.add(text)
        cleaned_texts.append(text)
    return cleaned_texts


CLEANING_STRATEGIES = {
    "no_cleaning": keep_everything,
    "strategy_one": clean_strategy_one,
    "strategy_two": clean_strategy_two,
    "strategy_three": clean_strategy_three,
    "final_strategy": clean_final_strategy,
}


class TinyStoriesBPETokenizer:
    """Small byte-level BPE tokenizer with the same interface as earlier labs."""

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


def tokenize_texts(texts: list[str], tokenizer: TinyStoriesBPETokenizer) -> list[int]:
    token_ids = []
    for text in texts:
        token_ids.append(tokenizer.bos_id)
        token_ids.extend(tokenizer.encode(text))
        token_ids.append(tokenizer.eos_id)
    return token_ids


def make_dataloader(
    token_ids: list[int],
    block_size: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    input_blocks, target_blocks = make_next_token_blocks(token_ids, block_size)
    dataset = TensorDataset(input_blocks, target_blocks)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def make_next_token_blocks(
    token_ids: list[int], block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(token_ids) <= block_size:
        raise ValueError("Need more tokens than block_size.")
    ids = torch.tensor(token_ids, dtype=torch.long)
    num_blocks = (len(ids) - 1) // block_size
    usable_tokens = num_blocks * block_size
    input_blocks = ids[:usable_tokens].view(num_blocks, block_size)
    target_blocks = ids[1 : usable_tokens + 1].view(num_blocks, block_size)
    return input_blocks, target_blocks


def train_and_evaluate(
    strategy_name: str,
    train_texts: list[str],
    valid_loader: DataLoader,
    tokenizer: TinyStoriesBPETokenizer,
    config: Config,
) -> dict:
    """Train one model from scratch on one cleaned pool and score it."""
    print(f"# {strategy_name}")
    print(f"documents kept: {len(train_texts):,}")

    set_seed(config.seed)
    train_ids = tokenize_texts(train_texts, tokenizer)
    if len(train_ids) < config.max_train_tokens:
        print(
            f"WARNING: only {len(train_ids):,} tokens left after cleaning, "
            f"which does not fill the budget of {config.max_train_tokens:,} tokens."
        )
    train_ids = train_ids[: config.max_train_tokens]
    train_loader = make_dataloader(
        train_ids, config.block_size, config.batch_size, shuffle=True
    )

    model = build_transformer_lm(tokenizer, config).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    print(f"training tokens used: {len(train_ids):,}")
    for epoch in range(1, config.num_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, config.device, config.show_progress
        )
        valid_loss, valid_ppl = evaluate(model, valid_loader, config.device)
        print(
            f"epoch {epoch}: train loss {train_loss:.3f}, "
            f"valid loss {valid_loss:.3f}, valid ppl {valid_ppl:.1f}"
        )
    print()

    return {
        "strategy": strategy_name,
        "documents": len(train_texts),
        "train_tokens": len(train_ids),
        "valid_loss": valid_loss,
        "valid_ppl": valid_ppl,
    }


def build_transformer_lm(
    tokenizer: TinyStoriesBPETokenizer, config: Config
) -> GPT2LMHeadModel:
    hf_config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=config.block_size,
        n_ctx=config.block_size,
        n_embd=config.embedding_size,
        n_layer=2,
        n_head=config.num_heads,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        use_cache=False,
        bos_token_id=tokenizer.bos_id,
        eos_token_id=tokenizer.eos_id,
        pad_token_id=tokenizer.pad_id,
    )
    return GPT2LMHeadModel(hf_config)


def train_one_epoch(
    model: GPT2LMHeadModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    show_progress: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_batches = 0

    for input_ids, target_ids in tqdm(
        dataloader, desc="train", leave=False, disable=not show_progress
    ):
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids).logits
        loss = loss_fn(logits, target_ids)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return total_loss / total_batches


@torch.no_grad()
def evaluate(
    model: GPT2LMHeadModel,
    dataloader: DataLoader,
    device: torch.device | str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for input_ids, target_ids in dataloader:
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)
        logits = model(input_ids).logits
        total_loss += loss_fn(logits, target_ids).item()
        total_batches += 1

    avg_loss = total_loss / total_batches
    return avg_loss, math.exp(avg_loss)


def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    vocab_size = logits.size(-1)
    return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))


def print_example_documents(texts: list[str], num_examples: int = 8) -> None:
    print("Example candidate documents:")
    for index, text in enumerate(texts[:num_examples]):
        preview = re.sub(r"\s+", " ", text.strip())
        if len(preview) > 120:
            preview = preview[:120] + "..."
        print(f"  {index:2d} {preview}")
    print()


def print_results_table(results: list[dict]) -> None:
    header = (
        f"{'strategy':18s} {'documents':>10s} {'tokens':>10s} "
        f"{'valid loss':>11s} {'valid ppl':>10s}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        print(
            f"{result['strategy']:18s} "
            f"{result['documents']:10,d} "
            f"{result['train_tokens']:10,d} "
            f"{result['valid_loss']:11.3f} "
            f"{result['valid_ppl']:10.1f}"
        )
    print()
    by_name = {result["strategy"]: result for result in results}
    final = by_name.get("final_strategy")
    earlier = [
        by_name[name]
        for name in ["strategy_one", "strategy_two", "strategy_three"]
        if name in by_name
    ]
    if final is None or not earlier:
        print("Run final_strategy together with your earlier strategies to compare them.")
        return
    best_earlier = min(earlier, key=lambda result: result["valid_loss"])
    if final["valid_loss"] < best_earlier["valid_loss"]:
        print(
            f"final_strategy ({final['valid_loss']:.3f}) beats every earlier strategy "
            f"(best earlier: {best_earlier['strategy']}, {best_earlier['valid_loss']:.3f})."
        )
    else:
        print(
            f"final_strategy ({final['valid_loss']:.3f}) does not beat "
            f"{best_earlier['strategy']} ({best_earlier['valid_loss']:.3f}) yet."
        )
    if final["valid_loss"] < TARGET_VALID_LOSS:
        print(f"final_strategy also reaches the rough target of {TARGET_VALID_LOSS}.")


if __name__ == "__main__":
    main()
