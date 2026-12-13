"""Lab 2-5: Evaluating pre-trained models beyond perplexity.

This lab evaluates a *base* Qwen3 model as a next-token predictor.  The
model is never given a chat template: it either scores continuations by their
conditional likelihood or greedily generates the next tokens.

The lab uses Qwen/Qwen3-0.6B-Base and small, fixed evaluation slices of
WikiText-2, MMLU, HellaSwag and GSM8K.
"""

from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass


import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Config:
    seed: int = 1234
    model_name: str = "Qwen/Qwen3-0.6B-Base"

    # Perplexity is measured on the WikiText-2 raw test split, not on the
    # downstream benchmark data.  A fixed prefix makes the lab quick to run.
    perplexity_block_size: int = 512
    perplexity_num_blocks: int = 32

    # MMLU uses 25 test questions from each of two explicit subjects.
    mmlu_subjects: tuple[str, ...] = ("abstract_algebra", "high_school_physics")
    mmlu_examples_per_subject: int = 25

    hellaswag_examples: int = 50
    gsm8k_examples: int = 30
    gsm8k_num_fewshot: int = 2
    max_new_tokens: int = 512


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(config: Config, device: str):
    """Load the raw causal-LM checkpoint; no instruction wrapper is involved."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32,
    )
    model = model.to(device).eval()
    return model, tokenizer


def show_base_continuation(model, tokenizer, device: str) -> None:
    """Demonstrate ordinary left-to-right continuation from a base model."""
    prompt = "The capital of France is Paris. The French language is"
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=40)
    continuation = tokenizer.decode(
        generated[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )
    print(f"Prompt:       {prompt!r}")
    print(f"Continuation: {continuation!r}")


def evaluate_perplexity(model, tokenizer, device: str, config: Config) -> float:
    """Compute teacher-forced perplexity on contiguous WikiText-2 test blocks."""
    wiki_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in wiki_test if row["text"].strip())
    # We split this sequence ourselves before it reaches the model, so the
    # tokenizer's max-length warning would be misleading here.
    token_ids = tokenizer(text, add_special_tokens=False, verbose=False).input_ids

    block_size = config.perplexity_block_size
    num_tokens = block_size * config.perplexity_num_blocks
    blocks = torch.tensor(token_ids[:num_tokens], dtype=torch.long).view(-1, block_size)

    negative_log_likelihood = 0.0
    predicted_tokens = 0
    with torch.inference_mode():
        for block in blocks:
            input_ids = block.unsqueeze(0).to(device)
            logits = model(input_ids).logits[:, :-1]
            targets = input_ids[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            negative_log_likelihood += loss.item()
            predicted_tokens += targets.numel()

    perplexity = math.exp(negative_log_likelihood / predicted_tokens)
    print(f"WikiText-2 test tokens: {predicted_tokens:,}")
    print(f"WikiText-2 test perplexity: {perplexity:.2f}")
    return perplexity


def normalized_continuation_log_likelihood(
    model, tokenizer, device: str, prompt: str, continuation: str
) -> float:
    """Score a continuation by its average per-token log-probability.

    Args:
        model: the causal language model.
        tokenizer: the model's tokenizer.
        device: the device the model is on.
        prompt: the text the model conditions on.
        continuation: the candidate text that follows the prompt.

    Returns:
        The mean, over the continuation's tokens, of
        log P(token | prompt and the continuation tokens before it), as a
        Python float. Raises ValueError if the prompt or the continuation is
        empty after tokenization.
    """
    prompt_ids = tokenizer(
        prompt, add_special_tokens=False, return_tensors="pt"
    ).input_ids
    continuation_ids = tokenizer(
        continuation, add_special_tokens=False, return_tensors="pt"
    ).input_ids
    if prompt_ids.shape[1] == 0:
        raise ValueError("The scoring prompt must contain at least one token.")
    if continuation_ids.shape[1] == 0:
        raise ValueError("Each candidate continuation must contain at least one token.")
    input_ids = torch.cat([prompt_ids, continuation_ids], dim=1).to(device)

    with torch.inference_mode():
        log_probs = torch.log_softmax(model(input_ids).logits, dim=-1)  # TODO COMPLETE (1)

    prompt_length = prompt_ids.shape[1]
    continuation_length = continuation_ids.shape[1]
    continuation_log_probs = log_probs[:, prompt_length - 1 : prompt_length + continuation_length - 1, :]

    token_log_probs = continuation_log_probs.gather(dim=-1,index=continuation_ids.to(device).unsqueeze(-1))
    # TODO COMPLETE (1)
    return token_log_probs.mean().item()

def choose_most_likely_continuation(
    model, tokenizer, device: str, prompt: str, choices: list[str]
) -> int:
    """Choose the option with the greatest length-normalized likelihood."""
    if not choices:
        raise ValueError("At least one candidate continuation is required.")
    scores = [
        normalized_continuation_log_likelihood(
            model, tokenizer, device, prompt, " " + choice
        )
        for choice in choices
    ]
    return max(range(len(choices)), key=scores.__getitem__)


def mmlu_prompt(subject: str, demonstrations: Dataset, question: str) -> str:
    r"""Build the MMLU prompt that each answer choice is scored after.

    Args:
        subject: the MMLU subject name, with underscores.
        demonstrations: solved MMLU rows ("question", "choices", and "answer",
            the index of the correct choice) shown before the test question.
            May be empty.
        question: the test question.

    Returns:
        The prompt string. You choose the template (the README gives a few
        options). The prompt contains the test question after every
        demonstration. Each demonstration's question is followed by the text
        of its correct choice, and the demonstrations keep their given order.
        The prompt does not end with whitespace, because each answer choice
        is scored with a leading space.

    Example (one possible template):
        mmlu_prompt("anatomy", [{"question": "What is 2 + 3?", "choices": ["4", "5", "6", "7"], "answer": 1}], "Where is the femur?")
        -> "Questions about anatomy. Answer directly.\n\nQuestion: What is 2 + 3?\nAnswer: 5\n\nQuestion: Where is the femur?\nAnswer:"
    """
    # TODO COMPLETE (2, 3)
    prompt = ""

    for example in demonstrations:
        correct_answer = example["choices"][example["answer"]]
        prompt += f"Question: {example['question']}\n"
        prompt += f"Answer: {correct_answer}\n\n"

    prompt += f"Question: {question}\nAnswer:"

    return prompt

def subject_examples(dataset: Dataset, subject: str, count: int) -> Dataset:
    """Select a deterministic small slice without obscuring the evaluation loop."""
    examples = [example for example in dataset if example["subject"] == subject]
    return Dataset.from_list(examples[:count])


def evaluate_mmlu(
    model, tokenizer, device: str, mmlu, config: Config, num_fewshot: int
) -> float:
    """Evaluate answer-text likelihood on the named MMLU subjects."""
    correct = 0
    total = 0
    for subject in config.mmlu_subjects:
        demonstrations = subject_examples(mmlu["dev"], subject, num_fewshot)
        questions = subject_examples(
            mmlu["test"], subject, config.mmlu_examples_per_subject
        )
        for example in questions:
            prompt = mmlu_prompt(subject, demonstrations, example["question"])
            prediction = choose_most_likely_continuation(
                model, tokenizer, device, prompt, example["choices"]
            )
            correct += prediction == example["answer"]
            total += 1

    accuracy = correct / total
    print(f"MMLU answer-text, {num_fewshot}-shot: {correct}/{total} ({accuracy:.1%})")
    return accuracy


def hellaswag_context(example) -> str:
    """A simple HellaSwag prompt."""
    return example["ctx_a"] + " " + example["ctx_b"].capitalize()


def evaluate_hellaswag(
    model, tokenizer, device: str, hellaswag: Dataset, config: Config
) -> float:
    """Measure 0-shot HellaSwag accuracy by choosing the most likely ending.

    Args:
        model: the causal language model.
        tokenizer: the model's tokenizer.
        device: the device the model is on.
        hellaswag: HellaSwag rows with "ctx_a", "ctx_b", "endings" (four candidate endings) and
            "label" (the correct ending's index, as a string).
        config: config.hellaswag_examples is the number of rows to evaluate,
            taken from the start of the dataset.

    Returns:
        The fraction of evaluated rows whose chosen ending is the correct one, as a float.
    """
    if not 1 <= config.hellaswag_examples <= len(hellaswag):
        raise ValueError(f"hellaswag_examples must be between 1 and {len(hellaswag)}.")

    # TODO COMPLETE (4)
    examples = hellaswag.select(range(config.hellaswag_examples))
    correct = 0

    for example in examples:
        prompt = hellaswag_context(example)

        prediction = choose_most_likely_continuation(
            model, tokenizer, device, prompt, example["endings"]
        )

        correct += prediction == int(example["label"])

    accuracy = correct / len(examples)

    print(
        f"HellaSwag simple continuation, 0-shot: {correct}/{len(examples)} ({accuracy:.1%})"
    )
    return accuracy


def final_gsm8k_number(answer: str) -> str:
    """Extract the dataset's final number after its #### delimiter."""
    match = re.search(r"####\s*([\d,.-]+)", answer)
    if match is None:
        raise ValueError(f"GSM8K answer has no final-number delimiter: {answer!r}")
    return match.group(1).replace(",", "")


def last_number(text: str) -> str | None:
    """Use a transparent, intentionally simple flexible number extraction rule."""
    matches = re.findall(r"-?[$0-9.,]{2,}|-?[0-9]+", text)
    if not matches:
        return None
    return matches[-1].replace("$", "").replace(",", "").rstrip(".")


def gsm8k_prompt(
    demonstrations: list[dict], question: str, chain_of_thought: bool
) -> str:
    r"""Build a few-shot GSM8K prompt with direct answers or worked solutions.

    Args:
        demonstrations: solved GSM8K training rows: "question", and "answer",
            a worked solution that ends in "#### <final number>". May be empty.
        question: the test question.
        chain_of_thought: False for direct answers, where each demonstration
            answers with its final number only. True for chain of thought,
            where each demonstration answers with its full worked solution and
            the prompt ends with "Let's think step by step."

    Returns:
        The prompt string. You choose the template. The prompt contains the
        test question after every demonstration, and the demonstrations keep
        their given order.

    Example (one possible template), with
    demo = {"question": "A box holds 4 pens. How many pens are in 3 boxes?",
            "answer": "There are 4 * 3 = <<4*3=12>>12 pens.\n#### 12"}:
        gsm8k_prompt([demo], "What is 6 times 7?", chain_of_thought=False)
        -> "Question: A box holds 4 pens. How many pens are in 3 boxes?\nAnswer: The answer is 12.\n\nQuestion: What is 6 times 7?\nAnswer:"
        gsm8k_prompt([demo], "What is 6 times 7?", chain_of_thought=True)
        -> "Question: A box holds 4 pens. How many pens are in 3 boxes?\nAnswer: There are 4 * 3 = <<4*3=12>>12 pens.\n#### 12\n\nQuestion: What is 6 times 7?\nAnswer: Let's think step by step."
    """
    # TODO COMPLETE (5, 6)
    prompt = ""

    for example in demonstrations:
        if chain_of_thought:
            correct_answer = example["answer"]
        else:
            correct_answer = final_gsm8k_number(example["answer"])
            correct_answer = f"The answer is {correct_answer}."

        prompt += f"Question: {example['question']}\n"
        prompt += f"Answer: {correct_answer}\n\n"

    prompt += f"Question: {question}\nAnswer:"

    if chain_of_thought:
        prompt += " Let's think step by step."

    return prompt

def evaluate_gsm8k(
    model,
    tokenizer,
    device: str,
    gsm8k,
    config: Config,
    chain_of_thought: bool,
) -> float:
    r"""Measure GSM8K accuracy of the model's greedy answers.

    Args:
        model: the causal language model.
        tokenizer: the model's tokenizer.
        device: the device the model is on.
        gsm8k: the GSM8K dataset, with "train" and "test" splits.
        config: config.max_new_tokens caps the length of each generated
            answer. config.gsm8k_examples and config.gsm8k_num_fewshot set the
            number of questions and demonstrations selected below.
        chain_of_thought: which prompt format to use.

    Returns:
        The fraction of the selected questions whose predicted number equals the dataset's final number, as a float.
        The predicted number is the last number of the generated answer,
        before any next question that the model invents.
    """
    rng = random.Random(config.seed)
    demo_indices = rng.sample(range(len(gsm8k["train"])), config.gsm8k_num_fewshot)
    demonstrations = [gsm8k["train"][index] for index in demo_indices]
    questions = gsm8k["test"].select(range(config.gsm8k_examples))

    # TODO COMPLETE (5)
    correct = 0

    for example in questions:
        prompt = gsm8k_prompt(
            demonstrations,
            example["question"],
            chain_of_thought
        )

        inputs = tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=config.max_new_tokens
            )

        new_tokens = generated[0, inputs.input_ids.shape[1]:]

        completion = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        completion = completion.split("Question:", 1)[0]

        predicted_answer = last_number(completion)
        correct_answer = final_gsm8k_number(example["answer"])

        correct += predicted_answer == correct_answer

    accuracy = correct / len(questions)
    print(
        f"GSM8K {config.gsm8k_num_fewshot}-shot {'CoT' if chain_of_thought else 'direct'}: "
        f"{correct}/{len(questions)} ({accuracy:.1%})"
    )
    return accuracy


def parse_args() -> argparse.Namespace:
    """Each flag runs one part of the lab; with no flags, every part runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--perplexity",
        action="store_true",
        help="base continuation and WikiText-2 perplexity",
    )
    parser.add_argument("--mmlu", action="store_true", help="MMLU, 0-shot")
    parser.add_argument("--mmlu-fewshot", action="store_true", help="MMLU, 5-shot")
    parser.add_argument("--hellaswag", action="store_true", help="HellaSwag, 0-shot")
    parser.add_argument("--gsm8k", action="store_true", help="GSM8K, direct answers")
    parser.add_argument(
        "--gsm8k-cot", action="store_true", help="GSM8K, chain of thought"
    )
    args = parser.parse_args()
    if not any(vars(args).values()):
        for name in vars(args):
            setattr(args, name, True)
    return args


def main() -> None:
    """Read top-to-bottom: continuation, perplexity, and three task evaluations."""
    args = parse_args()
    config = Config()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = choose_device()

    print("# Lab 2-5: Evaluating pre-trained models beyond perplexity")
    print(f"Model: {config.model_name}")
    print(f"Device: {device}")
    model, tokenizer = load_model(config, device)

    if args.perplexity:
        print("\n# Part 1: A base model predicts the next token")
        show_base_continuation(model, tokenizer, device)

        print("\n# Part 2: Perplexity on held-out WikiText-2")
        evaluate_perplexity(model, tokenizer, device, config)

    if args.mmlu or args.mmlu_fewshot:
        print("\n# Part 3: MMLU answer-text likelihood")
        mmlu = load_dataset("cais/mmlu", "all")
        if args.mmlu:
            evaluate_mmlu(model, tokenizer, device, mmlu, config, num_fewshot=0)
        if args.mmlu_fewshot:
            evaluate_mmlu(model, tokenizer, device, mmlu, config, num_fewshot=5)

    if args.hellaswag:
        print("\n# Part 4: HellaSwag continuation likelihood")
        hellaswag = load_dataset("Rowan/hellaswag", split="validation")
        evaluate_hellaswag(model, tokenizer, device, hellaswag, config)

    if args.gsm8k or args.gsm8k_cot:
        print("\n# Part 5: GSM8K direct prompting and chain of thought")
        gsm8k = load_dataset("openai/gsm8k", "main")
        if args.gsm8k:
            evaluate_gsm8k(
                model, tokenizer, device, gsm8k, config, chain_of_thought=False
            )
        if args.gsm8k_cot:
            evaluate_gsm8k(
                model, tokenizer, device, gsm8k, config, chain_of_thought=True
            )


if __name__ == "__main__":
    main()
