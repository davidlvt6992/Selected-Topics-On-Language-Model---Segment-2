#!/usr/bin/env python3
"""Tests for lab 2-5. Usage: python test_2_5.py [todo_number ...]"""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from datasets import Dataset
from transformers import BatchEncoding

LAB_PATH = Path(__file__).resolve().parent / "lab-2-5-pretraining-evaluations.py"

VOCAB_SIZE = 128

COT_PHRASE = "Let's think step by step."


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
        print(f"  [FAIL] {name}\n         expected {expected!r}\n         got      {got!r}")
    return ok


def check_raises(name, fn, exc_type, message_substring):
    try:
        fn()
    except exc_type as error:
        if message_substring in str(error):
            print(f"  [PASS] {name}")
            return True
        print(f"  [FAIL] {name}\n         expected message containing {message_substring!r}\n         got      {str(error)!r}")
        return False
    except Exception as error:
        print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, got {type(error).__name__}: {error}")
        return False
    print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, nothing raised")
    return False


def close(got, expected):
    return math.isclose(got, expected, rel_tol=1e-5)


def missing_in_order(text, pieces):
    """Return the pieces that do not appear in text in the given order."""
    missing = []
    position = 0
    for piece in pieces:
        found = text.find(piece, position)
        if found == -1:
            missing.append(piece)
        else:
            position = found + len(piece)
    return missing


def prompt_ending(prompt):
    """The last characters of a prompt, to show trailing whitespace on failure."""
    return prompt[-40:]


class FakeTokenizer:
    """One token per ASCII character, so token boundaries are easy to see."""

    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False, return_tensors=None, **kwargs):
        ids = [ord(character) % VOCAB_SIZE for character in text]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def __call__(self, text, add_special_tokens=False, return_tensors=None, **kwargs):
        ids = self.encode(text)
        if return_tensors == "pt":
            ids = torch.tensor([ids], dtype=torch.long)
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
        return BatchEncoding({"input_ids": ids})

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(chr(index) for index in ids)

    def batch_decode(self, sequences, skip_special_tokens=False, **kwargs):
        return [self.decode(ids) for ids in sequences]


class FakeLM(torch.nn.Module):
    """A fixed bigram-plus-position language model over FakeTokenizer ids.

    `generate` ignores the logits. It finds which known test question the
    prompt asks, and returns the canned completion of that question. The
    marker "{next}" in a completion becomes an invented next question, written
    in the same template as the prompt.
    """

    def __init__(self, completions=None):
        super().__init__()
        rows = torch.arange(VOCAB_SIZE, dtype=torch.float32)[:, None]
        columns = torch.arange(VOCAB_SIZE, dtype=torch.float32)[None, :]
        self.bigram = torch.nn.Parameter(3 * torch.sin(0.7 * rows + 1.3 * columns), requires_grad=False)
        self.completions = completions or {}
        self.tokenizer = FakeTokenizer()

    @property
    def device(self):
        return self.bigram.device

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        positions = torch.arange(input_ids.shape[1], dtype=torch.float32, device=input_ids.device)
        columns = torch.arange(VOCAB_SIZE, dtype=torch.float32, device=input_ids.device)
        position_term = torch.cos(0.5 * positions[:, None] + 0.2 * columns[None, :])
        return SimpleNamespace(logits=self.bigram[input_ids] + position_term)

    def generate(self, input_ids=None, attention_mask=None, **kwargs):
        prompt = self.tokenizer.decode(input_ids[0])
        question = max(self.completions, key=prompt.rfind)
        start = prompt.rfind(question)
        question_prefix = prompt[:start].rsplit("\n", maxsplit=1)[-1]
        after_question = prompt[start + len(question):]
        invented = "\n\n" + question_prefix + "What is 6 plus 6?" + after_question + " The answer is 12."
        completion_text = self.completions[question].replace("{next}", invented)
        completion = torch.tensor([self.tokenizer.encode(completion_text)], dtype=torch.long)
        return torch.cat([input_ids, completion.to(input_ids.device)], dim=1)


MMLU_DEMONSTRATIONS = [
    {"question": "What is 2 + 3?", "choices": ["4", "5", "6", "7"], "answer": 1},
    {"question": "Which unit measures force?", "choices": ["joule", "watt", "newton", "pascal"], "answer": 2},
]

GSM8K_TRAIN = [
    {"question": "Tom has 3 apples and buys 2 more. How many apples does he have?", "answer": "Tom has 3 + 2 = <<3+2=5>>5 apples.\n#### 5"},
    {"question": "A box holds 4 pens. How many pens are in 3 boxes?", "answer": "There are 4 * 3 = <<4*3=12>>12 pens.\n#### 12"},
    {"question": "Ann earns $1,000 and spends $250. How much is left?", "answer": "She has 1000 - 250 = <<1000-250=750>>750 dollars.\n#### 750"},
]

GSM8K_TEST = [
    {"question": "What is 6 times 7?", "answer": "6 * 7 = 42\n#### 42"},
    {"question": "What is 5 plus 7?", "answer": "5 + 7 = 12\n#### 12"},
    {"question": "How much is 12 times 100 dollars?", "answer": "12 * 100 = 1200\n#### 1,200"},
    {"question": "What is 3 plus 3?", "answer": "3 + 3 = 6\n#### 6"},
]

GSM8K_COMPLETIONS = {
    "What is 6 times 7?": " The answer is 42.\n\n",
    "What is 5 plus 7?": " The answer is 7.{next}",
    "How much is 12 times 100 dollars?": " Twelve hundred dollars is $1,200.",
    "What is 3 plus 3?": " The answer is 5.",
}

GSM8K_COT_COMPLETIONS = {
    "What is 6 times 7?": " 6 times 7 is 6 * 7 = 42.\n#### 42{next}",
    "What is 5 plus 7?": " 5 plus 7 is 5 + 7 = 11.\n#### 11{next}",
    "How much is 12 times 100 dollars?": " 12 * 100 = 1200 dollars, so the answer is $1,200.",
    "What is 3 plus 3?": " 3 + 3 = 6. The answer is 6.",
}

HELLASWAG = [
    {"ctx_a": "A man is standing on a ladder.", "ctx_b": "he", "endings": ["paints the wall.", "falls asleep in a boat.", "eats a cake.", "climbs down slowly."], "label": "3"},
    {"ctx_a": "A girl holds a violin.", "ctx_b": "she", "endings": ["plays a short song.", "drives a truck.", "swims away.", "folds the violin."], "label": "1"},
    {"ctx_a": "Two dogs run in a park.", "ctx_b": "they", "endings": ["chase a ball.", "read a book.", "fly a kite.", "cook dinner."], "label": "3"},
    {"ctx_a": "A chef cuts onions.", "ctx_b": "the chef", "endings": ["cries a little.", "sings opera.", "jumps rope.", "fixes a car."], "label": "0"},
]

EXPECTED_SCORE_LONG = -7.056428389115767
EXPECTED_SCORE_ONE_TOKEN = -4.5131988525390625
EXPECTED_SCORE_SHORT_PROMPT = -5.628805160522461
EXPECTED_CHOICE = 2

EXPECTED_HELLASWAG_4 = 0.5
EXPECTED_HELLASWAG_3 = 0.6666666666666666
EXPECTED_HELLASWAG_1 = 1.0


def todo_1(lab):
    """TODO 1: normalized_continuation_log_likelihood"""
    model = FakeLM()
    tokenizer = FakeTokenizer()

    def score(prompt, continuation):
        return lab.normalized_continuation_log_likelihood(model, tokenizer, "cpu", prompt, continuation)

    results = [
        check("Test that normalized_continuation_log_likelihood gives the mean log-probability of a multi-token continuation after a multi-token prompt",
              lambda: score("The cat sat", " on the mat"),
              EXPECTED_SCORE_LONG, close),
        check("Test that normalized_continuation_log_likelihood gives the log-probability of a single-token continuation",
              lambda: score("Hello", "!"),
              EXPECTED_SCORE_ONE_TOKEN, close),
        check("Test that normalized_continuation_log_likelihood scores the first continuation token from the logits of a single-token prompt",
              lambda: score("A", "BC"),
              EXPECTED_SCORE_SHORT_PROMPT, close),
        check("Test that choose_most_likely_continuation picks the choice with the highest normalized_continuation_log_likelihood",
              lambda: lab.choose_most_likely_continuation(model, tokenizer, "cpu", "Q: x\nA:", ["red", "green", "blue"]),
              EXPECTED_CHOICE),
    ]
    return results


def todo_2(lab):
    """TODO 2: mmlu_prompt, zero-shot"""
    no_demonstrations = Dataset.from_list([])

    def physics_prompt():
        return lab.mmlu_prompt("high_school_physics", no_demonstrations, "What is the unit of force?")

    def anatomy_prompt():
        return lab.mmlu_prompt("anatomy", no_demonstrations, "Where is the femur?")

    results = [
        check("Test that the zero-shot mmlu_prompt returns a string that contains the test question",
              lambda: missing_in_order(physics_prompt(), ["What is the unit of force?"]),
              []),
        check("Test that the zero-shot mmlu_prompt contains the test question for a subject name without underscores",
              lambda: missing_in_order(anatomy_prompt(), ["Where is the femur?"]),
              []),
        check("Test that the zero-shot mmlu_prompt does not end with whitespace, since every choice is scored with a leading space",
              lambda: prompt_ending(physics_prompt()),
              "ends without whitespace",
              lambda got, expected: got == got.rstrip()),
    ]
    return results


def todo_3(lab):
    """TODO 3: mmlu_prompt, few-shot"""

    def one_demonstration():
        return lab.mmlu_prompt("elementary_mathematics", Dataset.from_list(MMLU_DEMONSTRATIONS[:1]), "What is 1 + 1?")

    def two_demonstrations():
        return lab.mmlu_prompt("high_school_physics", Dataset.from_list(MMLU_DEMONSTRATIONS), "What is the unit of power?")

    results = [
        check("Test that the few-shot mmlu_prompt shows the demonstration question, then its correct choice text, then the test question",
              lambda: missing_in_order(one_demonstration(), ["What is 2 + 3?", "5", "What is 1 + 1?"]),
              []),
        check("Test that the few-shot mmlu_prompt keeps the demonstrations in their given order, each followed by its correct choice text",
              lambda: missing_in_order(two_demonstrations(), ["What is 2 + 3?", "5", "Which unit measures force?", "newton", "What is the unit of power?"]),
              []),
        check("Test that the few-shot mmlu_prompt does not end with whitespace",
              lambda: prompt_ending(two_demonstrations()),
              "ends without whitespace",
              lambda got, expected: got == got.rstrip()),
    ]
    return results


def todo_4(lab):
    """TODO 4: evaluate_hellaswag"""
    model = FakeLM()
    tokenizer = FakeTokenizer()
    hellaswag = Dataset.from_list(HELLASWAG)

    def evaluate(num_examples):
        config = lab.Config(hellaswag_examples=num_examples)
        return lab.evaluate_hellaswag(model, tokenizer, "cpu", hellaswag, config)

    results = [
        check("Test that evaluate_hellaswag returns the fraction of rows whose most likely ending is the labelled one",
              lambda: evaluate(4),
              EXPECTED_HELLASWAG_4, close),
        check("Test that evaluate_hellaswag evaluates only the first config.hellaswag_examples rows",
              lambda: evaluate(3),
              EXPECTED_HELLASWAG_3, close),
        check("Test that evaluate_hellaswag works with a single row",
              lambda: evaluate(1),
              EXPECTED_HELLASWAG_1, close),
    ]
    return results


def todo_5(lab):
    """TODO 5: gsm8k_prompt (direct) and evaluate_gsm8k"""
    model = FakeLM(GSM8K_COMPLETIONS)
    tokenizer = FakeTokenizer()
    gsm8k = {"train": Dataset.from_list(GSM8K_TRAIN), "test": Dataset.from_list(GSM8K_TEST)}

    def evaluate(num_examples, num_fewshot):
        config = lab.Config(gsm8k_examples=num_examples, gsm8k_num_fewshot=num_fewshot, max_new_tokens=64)
        return lab.evaluate_gsm8k(model, tokenizer, "cpu", gsm8k, config, chain_of_thought=False)

    def direct_prompt():
        return lab.gsm8k_prompt(GSM8K_TRAIN[:2], "What is 6 times 7?", chain_of_thought=False)

    results = [
        check("Test that the direct gsm8k_prompt shows each demonstration question with its final number, in order, before the test question",
              lambda: missing_in_order(direct_prompt(), [GSM8K_TRAIN[0]["question"], "5", GSM8K_TRAIN[1]["question"], "12", "What is 6 times 7?"]),
              []),
        check("Test that the direct gsm8k_prompt leaves out the worked solutions of the demonstrations",
              lambda: [marker for marker in ["<<", "####", "4 * 3"] if marker in direct_prompt()],
              []),
        check("Test that the direct gsm8k_prompt does not ask the model to think step by step",
              lambda: COT_PHRASE in direct_prompt(),
              False),
        check("Test that the direct gsm8k_prompt with no demonstrations contains the test question",
              lambda: missing_in_order(lab.gsm8k_prompt([], "What is 6 times 7?", chain_of_thought=False), ["What is 6 times 7?"]),
              []),
        check("Test that evaluate_gsm8k returns the fraction of questions whose last generated number matches the dataset answer",
              lambda: evaluate(4, 2),
              0.5, close),
        check("Test that evaluate_gsm8k evaluates only the first config.gsm8k_examples questions",
              lambda: evaluate(3, 1),
              0.6666666666666666, close),
        check("Test that evaluate_gsm8k ignores the numbers of a next question that the model invents",
              lambda: evaluate(2, 0),
              0.5, close),
    ]
    return results


def todo_6(lab):
    """TODO 6: gsm8k_prompt (chain of thought)"""
    model = FakeLM(GSM8K_COT_COMPLETIONS)
    tokenizer = FakeTokenizer()
    gsm8k = {"train": Dataset.from_list(GSM8K_TRAIN), "test": Dataset.from_list(GSM8K_TEST)}

    def evaluate():
        config = lab.Config(gsm8k_examples=4, gsm8k_num_fewshot=2, max_new_tokens=64)
        return lab.evaluate_gsm8k(model, tokenizer, "cpu", gsm8k, config, chain_of_thought=True)

    def cot_prompt():
        return lab.gsm8k_prompt(GSM8K_TRAIN[:2], "What is 6 times 7?", chain_of_thought=True)

    results = [
        check("Test that the chain-of-thought gsm8k_prompt shows each demonstration question with its full worked solution, in order, before the test question",
              lambda: missing_in_order(cot_prompt(), [GSM8K_TRAIN[0]["question"], GSM8K_TRAIN[0]["answer"], GSM8K_TRAIN[1]["question"], GSM8K_TRAIN[1]["answer"], "What is 6 times 7?"]),
              []),
        check(f"Test that the chain-of-thought gsm8k_prompt ends with {COT_PHRASE!r}",
              lambda: prompt_ending(cot_prompt()),
              COT_PHRASE,
              lambda got, expected: got.rstrip().endswith(expected)),
        check(f"Test that the chain-of-thought gsm8k_prompt with no demonstrations still ends with {COT_PHRASE!r}",
              lambda: prompt_ending(lab.gsm8k_prompt([], "What is 6 times 7?", chain_of_thought=True)),
              COT_PHRASE,
              lambda got, expected: got.rstrip().endswith(expected)),
        check("Test that evaluate_gsm8k with chain of thought reads the final number of each worked answer and ignores invented next questions",
              lambda: evaluate(),
              0.75, close),
    ]
    return results


TODOS = {
    1: ("normalized_continuation_log_likelihood", todo_1),
    2: ("mmlu_prompt, zero-shot", todo_2),
    3: ("mmlu_prompt, few-shot", todo_3),
    4: ("evaluate_hellaswag", todo_4),
    5: ("gsm8k_prompt (direct) and evaluate_gsm8k", todo_5),
    6: ("gsm8k_prompt (chain of thought)", todo_6),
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
