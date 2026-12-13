# Lab 2-5: Evaluating pre-trained models

## Goal

By now, you have touched quite a few sides of pretraining.
But all of the evaluations so far relied only on validation loss. It's a nice metric, but a very basic one, and not necessarily a good proxy for how well the model performs on the tasks we care about.

In this lab, you'll go into this question more in depth: how can we evaluate pre-trained language models? 
You will evaluate a small *base* model (Qwen3-0.6B-Base) on three kinds of benchmarks: multiple-choice knowledge questions (MMLU), commonsense sentence completion (HellaSwag) and math word problems (GSM8K). 
Along the way you'll explore how different prompt-design decisions (with or without demonstrations, with or without step-by-step reasoning, etc) affect the evaluation metrics.

Before class, read the following materials (for the dataset links, you can mostly look at a few data examples to understand what the data looks like):
- Perplexity, as a reminder: [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity).
- Question-answering evals and multiple-choice formatting. MMLU is the example we use: [paper](https://arxiv.org/abs/2009.03300), [dataset](https://huggingface.co/datasets/cais/mmlu).
- Commonsense natural language inference (NLI), with HellaSwag as the example: [paper](https://arxiv.org/abs/1905.07830), [dataset](https://huggingface.co/datasets/Rowan/hellaswag).
- Few-shot prompting: Have an in-depth read of [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (aka the GPT-3 paper). This is where few-shot ability appeared as a by-product of pre-training.
- Chain-of-thought *prompting* (not training, that will come later): [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), and [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916).
- GSM8K: [paper](https://arxiv.org/abs/2110.14168), [dataset](https://huggingface.co/datasets/openai/gsm8k).

## Setup

This lab uses these files:

- `agents.md` — a guidelines file for coding agents. Keep it included with the code at all times.
- `README.md` — this file, containing instructions and questions.
- `lab-2-5-pretraining-evaluations.py` — the lab. Edit the code in this file.
- `test_2_5.py` — basic tests for your implementations.

The tests run on the CPU in a few seconds. They use a tiny dummy model and dummy tokenizer. These tests are basic and non-comprehensive. Grading uses unseen tests.

The lab script runs in parts. Each flag runs one part. You can pass several flags at once, and with no flags the script runs every part:

```
python lab-2-5-pretraining-evaluations.py --perplexity     # base-model continuation and WikiText-2 perplexity
python lab-2-5-pretraining-evaluations.py --mmlu           # MMLU, 0-shot
python lab-2-5-pretraining-evaluations.py --mmlu-fewshot   # MMLU, 5-shot
python lab-2-5-pretraining-evaluations.py --hellaswag      # HellaSwag, 0-shot
python lab-2-5-pretraining-evaluations.py --gsm8k          # GSM8K, direct answers
python lab-2-5-pretraining-evaluations.py --gsm8k-cot      # GSM8K, chain of thought
```

The first run downloads the model (about 1.2GB) and the datasets from the Hugging Face Hub.

Note: **A GPU is required** for the lab script. You should work either on a Google Colab notebook / on the Lambda cluster GPUs given to you / any other GPU setup you have and find comfortable to work with.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-2-5-pretraining-evaluations.py`. Do them in order.

### TODO 0: Pretrained base model perplexity

You have nothing to implement in this TODO.
Run the script on the perplexity calculation stage to see how a base model continues a prompt, and go over the perplexity calculation on WikiText-2 (in `evaluate_perplexity`):

```
python lab-2-5-pretraining-evaluations.py --perplexity
```

### TODO 1: Scoring a continuation

Perplexity tells you how well the model predicts ordinary text. 
To test knowledge or commonsense, you need a task that has a right answer. 
MMLU and HellaSwag are two benchmarks that give four candidate answers for every prompt. 
The pretrained base model you have wasn't trained on "picking" an answer for such a multiple-choice question, but it can tell you how *likely* each answer is as the continuation of the prompt. 
To evaluate the pretrained base model on these benchmarks, you will predict the answer that the model finds most likely, and count how often it is the correct one.

The score of a continuation $c = (c_1, \dots, c_T)$ (where each $c_i$ is a token) after a prompt $p$ is the **length-normalized log-likelihood**, the mean log-probability of its tokens:

$$
\text{score}(c \mid p) = \frac{1}{T} \sum_{t=1}^{T} \log P(c_t \mid p, c_1, \dots, c_{t-1})
$$

You divide by $T$ because every token adds a negative log-probability. Without the division, a long answer would almost always lose to a short one, even when it fits the prompt better.

Implement `normalized_continuation_log_likelihood` (starting from the `log_probs = ...` line).
Then read the given `choose_most_likely_continuation`. It scores every choice with your function and returns the index of the best one.

* Hint: The first continuation token is predicted by the logits of the *last prompt token*, not the logits of the first continuation token. An off-by-one mistake here still gives a number, but the *wrong* one.
* Hint #2: Read about `torch.gather`. You can also use plain tensor indexing.

Run the tests:

```
python test_2_5.py 1
```


### TODO 2: A zero-shot MMLU prompt

Look at a few rows of [MMLU](https://huggingface.co/datasets/cais/mmlu) first.
Your task is to convert each row in the dataset to a prompt, which the pre-trained model will have to complete (and the scoring function you implemented in TODO 1 will score). 
There are a few ways to convert a row to a prompt, and we will start with the most basic one: **zero-shot prompting**, where the model is given only the test question (with an optional prefix) and no solved examples ("zero-shot" == "no examples"). 

For instance, for the question "What is the unit of force?" with the subject `high_school_physics`, one might use one of the following templates:

* Question only: "What is the unit of force?"
* Question and a prefix: "Question: What is the unit of force?\nAnswer:"
* Question and a longer prefix: "Questions about high school physics. Answer directly.\n\nQuestion: What is the unit of force?\nAnswer:"

No template is the best for every model and task.

Implement `mmlu_prompt` for the zero-shot case, where `demonstrations` is empty. Your prompt must contain the test question. It must not end with a space or a newline, because `choose_most_likely_continuation` already adds a space before each choice. Try a few templates (including your own), and keep the one that gives the best results.

Run the tests:

```
python test_2_5.py 2
```

Once they pass, run the zero-shot MMLU evaluation:

```
python lab-2-5-pretraining-evaluations.py --mmlu
```

### TODO 3: A few-shot MMLU prompt

A zero-shot prompt has one main disadvantage: it does not show the model what an answer should look like. 

In **few-shot prompting**, you put a few solved examples (also called demonstrations / shots) before the test question, and the model continues the pattern it sees in the context. 
This ability is called **in-context learning** (see the GPT-3 paper and the rest of the "Further reading" section).

Extend `mmlu_prompt` to support the given `demonstrations` (taken from MMLU's `dev` split). 
Put the demonstrations before the test question, in the order given. 
Each demonstration should use the same template as the test question (otherwise the entire point of giving the examples doesn't exist), followed by the **text** of its correct choice.

Run the tests:

```
python test_2_5.py 3
```

Once they pass, run the few-shot evaluation:

```
python lab-2-5-pretraining-evaluations.py --mmlu-fewshot
```

Compare the accuracy with your 0-shot run.

**Question:** In the above evaluations, we score the answer **text** rather than the letters A/B/C/D. Do you think this matters?

**Answer:**
we think that it matters, because scoring answer text directly evaluates the likelihood of the semantic answer, while scoring letters also requires the model to understand the multiple choice format and associate each answer with its corresponding letter also letter scoring may introduce position or letter biases, whereas text scoring may be influenced by answer length, tokenization, and token frequency. therefore the choice of scoring method can affect the measured accuracy, even when evaluating the same model on the same questions.

### TODO 4: HellaSwag

Next task: **Natural langauge inference** (NLI).
Instead of checking the model's factual knowledge in various domains (as in MMLU), NLI benchmarks test whether a model can pick a plausible continuation of an everyday situation.
[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) is such a benchmark: each row describes the start of a scene and gives four possible endings.

Look at a few rows of HellaSwag. 
Like MMLU, each row has a prompt and four candidates, so you can reuse your scoring from TODO 1.
The prompt template is given in `hellaswag_context` (no need to change it).

Implement `evaluate_hellaswag`: for each of the first `config.hellaswag_examples` rows, choose the most likely ending with `choose_most_likely_continuation`, and return the fraction of rows where it is the correct one.
The given `print` at the end of the function uses the names `correct`, `examples` and `accuracy`, so define them in your code.

Run the tests:

```
python test_2_5.py 4
```

Once they pass, run the evaluation:

```
python lab-2-5-pretraining-evaluations.py --hellaswag
```

Compare the accuracy with random guessing (25%).

### TODO 5: GSM8K with direct answers

In MMLU and HellaSwag the model chooses from a fixed set of answers. This is quite limited: in many tasks, the model must write the answer itself. 
**GSM8K** (Grade School Math, 8K questions) is such a benchmark of math word problems, which was a frontier benchmark until about 2022.

Look at a few rows of [GSM8K](https://huggingface.co/datasets/openai/gsm8k). 
Note the format of the `answer` field: it contains a worked solution, and ends with `#### <final number>`.

You will first make the model answer **directly**, without showing any work, and use few-shot demonstrations to show it this format.

Implement the direct-answer case of `gsm8k_prompt` (`chain_of_thought=False`). 
As in TODO 3, put the demonstrations before the test question, in the order given. 
Each demonstration answers with **its final number only**. 
For example, the row with the question `"A box holds 4 pens. How many pens are in 3 boxes?"` and the answer `"There are 4 * 3 = <<4*3=12>>12 pens.\n#### 12"` can become `"Question: A box holds 4 pens. How many pens are in 3 boxes?\nAnswer: The answer is 12.\n\n"`.

Then implement `evaluate_gsm8k`. For each test question:
1. Build the prompt with `gsm8k_prompt`.
2. Generate a greedy completion (no sampling) of at most `config.max_new_tokens` tokens with `model.generate`, and decode only the new tokens.
3. Extract the predicted number, and compare it with the dataset's final number.

Note that a pretrained base model does not know when to stop generating tokens. Often, after it answers, it continues the few-shot pattern and invents a new question with its own answer (or generates other strings that make sense according to its next-token loss), so you should take that into consideration.

The given `print` at the end of the function uses the names `correct` and `accuracy`, so define them in your code.

* Hint: Use the given functions `last_number` and `final_gsm8k_number`.

After you're done implementing, run the tests:

```
python test_2_5.py 5
```

Once they pass, run the evaluation:

```
python lab-2-5-pretraining-evaluations.py --gsm8k
```

Expect a low accuracy (we did say this was the simpler case). TODO 6 deals with this.

### TODO 6: GSM8K with chain of thought

Solving a *multi-step* mathematical problem (even simple ones such as GSM-8K) requires, as the name suggests, *multiple steps*.
Pre-trained language models (especially small ones, like the one you are evaluating) are often not capable of doing multiple computations in a single forward pass (which was the setup in the previous TODO), and thus lead to very weak performance.

**Chain-of-thought** (CoT) prompting gives the model "time to think": the model writes the intermediate steps as text before the final number (giving it multiple forward passes to generate state which leads to the answer).
Since the model is not trained to reason step by step at any point, it will have to be nudged to use a step-by-step format. You will do so in two ways:
- Each demonstration shows its full worked solution.
- The prompt ends with "Let's think step by step.", so the model's answer starts after this phrase (the trick from [Kojima et al.](https://arxiv.org/abs/2205.11916)).

Implement the chain-of-thought case of `gsm8k_prompt` (`chain_of_thought=True`). 
For the row from TODO 5, the demonstration can become `"Question: A box holds 4 pens. How many pens are in 3 boxes?\nAnswer: There are 4 * 3 = <<4*3=12>>12 pens.\n#### 12\n\n"`.

Make sure your `evaluate_gsm8k` also handles the new, longer completions.

Run the tests:

```
python test_2_5.py 6
```

Once they pass, run the evaluation (it takes a minute or more even on a GPU, because the answers are longer):

```
python lab-2-5-pretraining-evaluations.py --gsm8k-cot
```

Compare the accuracy with your direct-answer run from TODO 5.

### TODO 7 (EXTRA): Effect of demonstrations on CoT

Now check how much the model depends on the demonstrations.
Set `gsm8k_num_fewshot` to `0` in `Config`, and run both GSM8K evaluations again:

```
python lab-2-5-pretraining-evaluations.py --gsm8k --gsm8k-cot
```

If we want a model to reason step by step without being shown examples, we need to **train** it to produce chain-of-thought outputs. This is beyond the scope of this lab, but we will get there in the next segment!


Without demonstrations, direct prompting achieved 10% accuracy, while CoT prompting achieved 30%. With two demonstrations, direct prompting achieved 3.33%, while CoT achieved 43.33%. These results show that CoT improves performance even without demonstrations, but providing worked examples further improves its accuracy on our evaluation subset.

### TODO 8: Connection between perplexity and downstream evaluation

Look at all the values you got in this lab: the WikiText-2 perplexity, MMLU 0-shot and 5-shot, HellaSwag, and GSM8K direct and chain of thought.

**Question:** Compare the perplexity with the task scores. What does the perplexity tell you about how the model does on these tasks, and what doesn't it tell you? Will lower perplexity be correlated with higher performance on the benchmarks?

**Answer:**
Our model achieved a perplexity of 15.42 on WikiText-2, 30% on both zero-shot and five-shot MMLU, and 48% on HellaSwag. On GSM8K, the accuracy increased from 3.33% with direct answers to 43.33% with chain-of-thought prompting.

Perplexity tells us how well the model predicts the next token, but it does not necessarily tell us how well it can solve specific tasks. We can see this in our GSM8K results, where changing only the prompt significantly improved accuracy while perplexity remained the same.

I would expect lower perplexity to generally correlate with better downstream performance, since better language modeling can help with downstream tasks. However, this is not guaranteed, as performance also depends on the task, prompting strategy, and reasoning abilities of the model.


## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* Was the lab too long or too short?
* Were the instructions clear?
* Was it clear (at least after you completed the lab) what the points of the exercises were?

**Answer:**
* decent, the way that you broke each step is very good
* yes
* yes it was very clear
## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.

## Further reading

- How are pre-trained models able to perform ICL (in-context learning from few-shot examples)? Which mechanisms do they develop that allow them to do so? Have an in-depth read at ["In-context Learning and Induction Heads"](https://arxiv.org/abs/2209.11895)
- When a model generates a chain-of-thought to answer a question, is the chain-of-thought a *true* explanation of the computations the model does? Often, no! Read ["Language Models Don't Always Say What They Think"](https://arxiv.org/abs/2305.04388), ["Measuring Faithfulness in Chain-of-Thought Reasoning"](https://arxiv.org/abs/2307.13702), and many more related papers.
