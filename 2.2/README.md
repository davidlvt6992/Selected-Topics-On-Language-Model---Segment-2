# Lab 2-2: Data cleaning and data mixing

After fitting scaling laws in the previous exercise, you should know exactly how many tokens your compute-optimal model needs at scale.
Next comes the obligatory question: **which** tokens are you going to use for training?

This question is arguably the most important question when training language models, since data is the biggest lever in training.
Unfortunately, it is also the least documented part of it (In open-weight LM releases, information on architecture and training is often published, but data is usually kept hidden and proprietary, since data curation can lead to a large effect on downstream performance).
Some common sources for data across different models are publicly available: Common Crawl (extracted from HTML files of publicly available website); Wikipedia; books from Project Gutenberg and other collections; code from GitHub; papers from arXiv, PubMed Central, Nature and other publications; StackExchange and Reddit-linked pages for general QA; legal and government text like court opinions and patents; and much more.

Unfortunately, these sources are noisy and unbalanced. To turn them into a ready-for-training dataset, you need a pipeline of extraction, cleaning (deduplication, decontamination), and balanced mixing between different sources.

In this lab, you will work (in a small scale) on these two issues: data cleaning and data mixing.
Each of the two parts in this lab has its own files, and **part b (mixing) does not depend on anything from part a (cleaning)**.

Before class, read the short sections 3.2, 3.3, 3.5 and 3.8 of the [following survey paper](https://arxiv.org/abs/2402.16827), to familiarize yourself with standard cleaning methods (heuristic filters, deduplication, quality scoring) which you will use in this lab, and to understand data mixing. 

If you want to see how real pre-training datasets are built, the following public datasets document their full curation process (collection, cleaning and mixing). We recommend that you look at one or two of them:
* [The Pile](https://pile.eleuther.ai/)
* [Dolma](https://arxiv.org/abs/2402.00159) - the training corpus of the OLMo (truly) open models.
* [C4](https://huggingface.co/datasets/allenai/c4) - the T5 paper (linked from the dataset card) describes the cleaning rules in Section 2.2.
* [FineWeb](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)


## Setup

This lab uses these files:

- `agents.md` — a guidelines file for coding agents. Keep it included with the code at all times.
- `README.md` — this file, containing instructions and questions for both parts.
- `lab-2-2-a-data-selection.py` — the part a lab. Edit the code in this file.
- `dirty_dataset.jsonl.gz` — the dirty candidate pool, one JSON object per line. The lab script loads it. You do not need to unpack it.
- `test_2_2_a.py` — basic checks for your part a implementations.
- `lab-2-2-b-data-mixing.py` — the part b lab. Edit the code in this file.
- `mixing_api.py` — the simulated training API. You do not need to open it, nor read it.
- `test_2_2_b.py` — basic checks for your part b implementations.

## Part a: Data cleaning

### Goal

You want to run a training run with real data, so you asked the pre-training data team for your tokens. 
To your surprise, they give you a heaping pile of internet garbage: cookie banners, "Read more Read less" menus, the same spam page copied a thousand times, and somewhere in between, the text you actually want.
Training on this pile as is means wasting tokens on data that isn't really good. That's not something we want.
Remember: The compute budget is fixed (every token the model reads during training is used compute, and junk tokens burn that compute budget).
In this part you'll work on this problem: You'll write cleaning strategies, each one turning the dirty pool into a smaller clean pool, and then train the same model on the **same number of tokens** from each cleaned pool, and observe the validation loss.

The question you will be answering: given a fixed compute budget, how does data quality affect training?


### Running

To run the tests:

```
python test_2_2_a.py 2      # check TODO 2
python test_2_2_a.py        # check everything
```

These tests are basic and non-comprehensive: they only check that your filtering functions return valid values.
They say nothing about whether your cleaning is any good.

To run the lab:

```
python lab-2-2-a-data-selection.py                              # every strategy
python lab-2-2-a-data-selection.py --strategies final_strategy  # only one of them
```

The first run downloads the TinyStories validation split.
A full run takes about a minute on a GPU (and considerably longer on a CPU; **you should work on a GPU**).

### TODOs
The code TODOs are marked `# TODO COMPLETE (N)` in `lab-2-2-a-data-selection.py`. Each one is specified by the docstring of the function it sits in. Do them in order.

#### TODO 1: Where dirty data comes from

Recall the lecture and the content you read about the sources of noise in web-scale pretraining corpora.

**Question:** Ideally, datasets would be full of clean training data. However, this is usually not the case. List 3 causes that would leave junk in a corpus that is scraped, extracted and assembled automatically. For each one, present an example for how the resulting documents would look like.

**Answer:**
1. Markups and Boilerplates :
    website headers, navigation bars, footers, copyright notices, cookie banners, ad copy, email signatures
    and standard legal disclaimers.
Examples in dirty_dataset :
- "404 Not Found"
- "Home | About | Contact | Login | Sign up | Subscribe | Privacy policy | Terms of service"
- stories inside html tags like <div class="story-body"> <p> ...

2. Duplicates : Duplicated wording and phrases that don't contribute to semantic meaning after seeing it for the first time.
E.G : "Written by:" segment in news articles, same exact URL addresses (or kind of the same url)
Examples in dirty_dataset :
- Same stories (Lily & Tom)
- Same wording prefix and suffix ("Once upon a time"). In this case, repetition might be useful to learn the correct distribution,
a lot of stories begin with "Once upon a time" but this can be learned without that many examples.

3. Quality : Gibberish, foul / curse words, advertisements & commercials (application dependent)
Examples in dirty_dataset :
- gibberish like "vnnqv tmruiop qwerwkvnn xzb"
- commercials in all caps "BUY NOW! LIMITED TIME OFFER! CLICK HERE..."
- broken chars like "â€œ" instead of quotes


#### TODO 2: Three cleaning strategies

Run the lab script once with the baseline only:
```
python lab-2-2-a-data-selection.py --strategies no_cleaning
```
This will print some sample documents from the dataset, and train a small model on the dirty dataset (`no_cleaning`).

Look at the printed sample documents (**you may (and should) also qualitatively look at entries at `dirty_dataset.jsonl.gz`**). 
Suggest three cleaning strategies, one per function, and implement `clean_strategy_one`, `clean_strategy_two` and `clean_strategy_three`. 
Each strategy should keep or drop whole documents (i.e. do not edit the text of a document), and act as a filter on the dataset.
Keep each strategy limited to a single idea, so that you can tell which idea worked.

After defining the functions, run a sanity test on all 3 strategies:
```
python test_2_2_a.py 2
```

**Question:** What are your three strategies (in one line each), and what do you expect each of them to remove? Which strategy do you expect to help the most?

**Answer:**
1. strategy one - remove commercials, files with more than 30% capital letters
2. strategy two - remove scraped web pages, files that have a navigation menu line (short items separated by | · • / », like "Home | About | Contact | ... | Terms of service") or html tags (404 pages and html stories also have them)
3. strategy three - length test, remove the smallest 10% of files by number of words

we expect strategy two to help the most, it removes the most files (~6000) and they have nothing to do with stories


#### TODO 3: Running the comparison

Run the lab script to test all of your 3 strategies against the baseline:
```
python lab-2-2-a-data-selection.py --strategies no_cleaning strategy_one strategy_two strategy_three
```
and read the results table. Note that `no_cleaning` trains on the dirty dataset and act as your baseline.

**Question:** Which strategy helped most, and which (if any) barely moved the loss? Was that what you expected?

**Answer:**
no_cleaning - 2.818
strategy_one - 2.771
strategy_two - 2.757
strategy_three - 2.804

strategy two helped the most (like we expected), then strategy one.
strategy three barely moved the loss, short files weren't really the problem, the long junk (commercials, gibberish) still passes the length test.

also - train loss went up when the data was cleaner (2.38 no cleaning, 2.82 strategy two) but valid loss went down,
junk like repeated commercials is easy to predict so the train loss looks good but it doesn't help on the real stories.


#### TODO 4: Getting a low validation loss

The given dataset was assembled the way a standard web corpus is assembled. 
After reading on cleaning strategies in real corpuses (as you should've done before the labs), implement `clean_final_strategy`. 
Incorporate your conclusions on strategy performance from the previous questions.
Your goal is to get a validation loss lower than the loss of each of your three earlier strategies (in the given token budget - do NOT increase the number of epochs).
As a rough target, try to get the validation loss below 2.7. **This target is not mandatory, but you can take it as a challenge.**
You may reuse and combine your earlier strategies.

Test it and run the complete training run to compare your final strategy to the baseline and your previous runs:
```
python test_2_2_a.py 4
python lab-2-2-a-data-selection.py
```

**Question:** What does your final strategy do, and how did the TODO 3 results lead you to it?

**Answer:**
combine strategy one and two (they worked) + some more filters, drop strategy three (didn't help)
removing a file if :
1. it has a navigation menu line or html tags anywhere in it (strategy two)
2. more than 30% capital letters (strategy one)
3. broken chars like "â€"
4. gibberish - less than 10% of the words are common words ("the", "and", "was"...)
5. doesn't end with . ! ? or a quote - cut in the middle
6. de-duplication, keep only the first copy

from TODO 3 - each strategy removes only one kind of junk, the pool still had gibberish, broken text and duplicates so we added filters for them.
keeps 9,898 files (still enough for the 2M tokens budget)
valid loss 2.650 - better than strategy two (2.757) and below 2.7


#### TODO 5: Open questions

**Question:** Which documents in the pool are ambiguous rather than obviously bad? Give an example for the **content** of such a document and explain.

**Answer:**
stories inside html, files that start with the header but have a real story inside :
"Home | About | ... | Terms of service <div class="story-body"> <p>Once upon a time, there was a girl called Jane. She was feeling very miserable..."
the story itself is exactly the kind of text we want, the problem is only the header and the tags around it.
we can't edit the text (only keep / drop files) so we drop it and lose a good story, if we keep it the model also learns the html.
(~1700 files like this in the pool)

also stories that are cut in the middle - the text is good, only the end is missing.

**Question:** Why is it important to compare cleaning strategies under the same token budget?

**Answer:**
if the budget is not the same, a strategy that keeps more data trains on more tokens = more compute,
so we can't tell if the loss went down because the data is cleaner or just because the model saw more tokens.
with the same budget the only thing that changes is which tokens go in, so the difference in the loss comes from the data quality.
also - in real training the compute is fixed, so the question is what's the best use of the same number of tokens.


## Part b: Data mixing

### Goal

The data team has learned their lesson. Your new training pool is clean, and they split it into five domains: `stories`, `wiki`, `math`, `code` and `web`.
We assume every document belongs to **exactly one** of them.
Now you have a new decision to make: how much of each domain should go into training?

Your compute budget is **still fixed**, so every token you spend on `web` is a token you do not spend on `math`.
The domains are **not** equally useful. Some are close to the text your model is evaluated on. Others teach skills that transfer to other domains (for example, code data is often credited with better reasoning).
A bad mix wastes the budget the same way junk data does: a model trained mostly on stories will be bad at math, even if the stories are really clean.
Because you can't afford to train a full-size model for every candidate mix, you have to test mixes cheaply and pick the best one.

A training mixture is defined by the weights given to each domain. 
Here we have five percentages (weights) that define how much documents of each domain go into training.
Your goal in this part is to find the optimal data mix to train on, to yield a minimal validation loss.

Similar to the scaling lab, you get a data-mixing API, which predicts a validation loss for a given domain mix. 

### Running

To run the tests:

```
python test_2_2_b.py 1      # check TODO 1
python test_2_2_b.py 2 3    # check several TODOs at once
python test_2_2_b.py        # check everything
```
These tests are basic and non-comprehensive, and grading uses wider tests.

Training is simulated, so a full run takes under a second on a CPU. No GPU is needed.

### TODOs

#### TODO 1: Hand-designed mixtures

Before you search for the best mixture, you should get a feeling for how much the mixture matters.
If moving 20% of the budget from `web` to `math` changes the loss by 0.001, the mixture barely matters. If it changes the loss by 0.1, it matters a lot.
Hand-design a first few mixtures to get this measurement, and to test your own intuitions about the domains.

Implement `make_hand_designed_mixes`. The `uniform` mixture (20% per domain) is given to you as the first entry, and serves as your baseline.
Add four mixtures of your own, and build each one with the given `make_mix` helper.

Keep each mixture limited to a single change, so that you can tell what helped.

Test your implementation, and then run the script:

```
python test_2_2_b.py 1
python lab-2-2-b-data-mixing.py
```

The script trains a small model on each of your mixtures and prints the validation loss of each one. It stops at the random search section until you implement TODO 2.


#### TODO 2: Random search

With your hand-designed mixtures, you tested only the handful of ideas you had.
You can think of each mixture as a point in a 5-d space: five non-negative weights. Your four mixtures are only four points in this space, and a good mixture can be far away from all of them.
To cover a broader range of the mixture space, let's sample many random mixtures.

Implement `sample_random_mixes`, which returns `num_mixes` random mixtures.
Think about how you sample before you write the code. The samples should cover the whole space evenly, and not cluster around the uniform mixture.

Once your function is implemented, test it:
```
python test_2_2_b.py 2
```

and run the lab script to use the random search function to find the best random-search mixture:
```
python lab-2-2-b-data-mixing.py
```

Make sure that the random search finds a mixture that is better than all of your hand-designed ones, othrwise you'll have to go back to your implementation and revise it to cover a wider area in the 5-d space.


**Question:** What can you learn about the loss from the mix which yielded better results than your original hard coded mixtures?

**Answer:**
best random mix - stories=0.02, wiki=0.00, math=0.42, code=0.46, web=0.10 , loss 2.5531 (best hand designed was web_to_math 2.6239)

math and code are almost all of the mix, in the hand designed mixes each one alone was the best and here both are high together
so maybe they help each other. stories and wiki are almost 0 so they dont help much for this validation set.
our hand designed mixes only changed one domain at a time so they couldnt get to a mix like this.


#### TODO 3: Predicting loss from a mixture

With random search, you should cover the space better than with your hand-designed mixtures, but you pay a full training run for every mixture you measure.
Also, even with 60 runs, you sample the 5-d space very sparsely (and imagine what would happen with even more data domains).
Instead, let's fit another prediction model (very meta, wow) to **predict the loss of a given mixture**, and fit this predictor on the ones you already computed (the mixtures found via random-search).

For this, implement `fit_mixture_model`, which will get a bunch of measured mixture results, and train a simple linear regression as your predictor, over the five domain weights. 

You have been given the 5-d features, returned from `make_feature_matrix`, and you can extract the resulting losses from the `results` arg. Use `np.linalg.lstsq` (or your other favorite linear regression solver) to fit the coefficients.
Keep `include_interactions=False` for now. You'll turn it on in TODO 4.

Once your function is implemented, test it:
```
python test_2_2_b.py 3
```

and run the lab script:
```
python lab-2-2-b-data-mixing.py
```

The script fits your model on 75% of the random mixtures and reports its error on the other 25%. Then it uses the model to pick the best of 10,000 new random mixtures.

Note that this model is additive: each domain adds its own amount to the loss, no matter what else is in the mixture.

**Question:** Look at the mixture your model selects. Why do you think an additive model end up recommending a mixture of this shape?

**Answer:**
the additive model picked stories=0.01, wiki=0.01, math=0.90, code=0.07, web=0.01 , loss 2.7228 (worse than uniform 2.7102)

the model is linear so each domain just adds its own amount to the loss. math got the best coefficient
so the model thinks more math = always better and puts almost everything on math.
but in reality its not like that, after some point more math doesnt help much (web_to_math with 40% was already good)
and math works better together with code (best random mix was ~40% math ~40% code), the additive model cant see that so it drops code.


#### TODO 4: Adding interactions

In reality, data domains are not independent of each other. 
Often, training on a combination of data domains can yield better results for each of these domains compared to training on each domain alone.
The reverse also happens: under a fixed token budget two domains can compete, and adding one can undo what the other taught during training. 
An additive model can't capture any of this.

So let's add interactions: one extra feature per pair of domains, the product of their weights (e.g. `math=0.4` and `code=0.3` give `math*code = 0.12`).
A negative learned coefficient for a pair means the two domains help each other, and a positive one means they compete. You have been given `make_feature_matrix`, which builds these features when `include_interactions=True`, so your fitting code stays the same.

Remove the `assert not include_interactions` from `fit_mixture_model`, and test it:
```
python test_2_2_b.py 4
```

and re-run the lab script:
```
python lab-2-2-b-data-mixing.py
```


**Question:** Which pairs got the strongest coefficients, and does the strongest one make sense to you? How does the mixture selected by the interaction model compare with the additive one and with uniform?

**Answer:**
strongest pairs - math*code -1.50 (by far), then wiki*math -0.59, stories*math -0.50, math*web -0.48. the only positive one is code*web +0.15
math*code makes sense, its what we saw in the random search (best mix was ~40% math ~40% code) and math and code are kind of the same skill (logic, step by step reasoning) so they help each other.

the interaction model picked stories=0.00, wiki=0.02, math=0.38, code=0.59, web=0.00 , loss 2.4961
much better than the additive one (2.7228) and uniform (2.7160), and also better than the best random mix (2.5531).
the additive model put everything on math, this one splits between math and code because now it knows they work together.
also the error on held-out went down a lot (MAE 0.035 -> 0.004) so the interactions really explain the loss.


#### TODO 5: Open questions

**Question:** Which domains were upweighted by the best mixture? Do you think this is global (i.e., will hold for other validation datasets)?

**Answer:**
math and code went up a lot (~0.38 math, ~0.59 code), stories wiki and web went down to almost 0.
i dont think its global, the best mix depends on what the validation set looks like. here math and code help the most,
but if the validation was stories (like tinystories in part a) the stories domain would probably be the most important.
the math*code helping each other might hold in other cases too, but the exact weights are only good for this validation set.

**Question:** What would change if a new domain were added to the training mix after the mixture was tuned?

**Answer:**
the mix was tuned for 5 domains so its not optimal anymore, we have to tune again.
the new domain takes some of the budget (fixed compute) so the other domains get less tokens,
and it can have interactions with the old domains (help them or compete with them) that we didnt measure.
so we need to run new mixes with the new domain and fit the model again (with more pairs now, 6 domains = 15 pairs instead of 10).


## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* Was the lab too long or too short?
* Were the instructions clear?
* Was it clear (at least after you completed the lab) what the points of the exercises were?

**Answer:**
- length was ok, part a took longer because of the training runs (needs a gpu, we ran it on mac mps)
- the point was clear after finishing, cleaning matters even with the same token budget and the mix matters a lot (math+code)
- would be nice to know what the validation set in part b is, we had to guess from the results

## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.
