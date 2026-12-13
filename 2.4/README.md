# Lab 2-4: Efficient attention

## Goal

Your model training plan is going great. You planned your model training with scaling laws, prepared and cleaned your data mix, and planned how you would (theoretically) parallelise your training run.

Alas, once you start your first training run, you get the feared OOM (out-of-memory) error during a backward pass on a long sequence. 
You don't have any more GPUs to split your model on, and you don't want to shorten the sequences you train on.
How can you avoid this terrible fate and still train your model?

FlashAttention comes to the rescue! 
As a reminder, ordinary attention builds the full `seq_len x seq_len` attention score matrix and derives the full attention-probability matrix from it, so its memory grows quadratically ($O(n^2)$) with the sequence length.
FlashAttention, in comparison, computes exactly the same output, but does so one small tile of queries against one small tile of keys at a time.
The tiles are merged together using an "online" softmax, without ever seeing a whole row of scores at once. The full attention matrix is never stored, so memory grows only linearly with the sequence length, and much less data moves between the GPU's slow main memory (HBM) and its fast on-chip memory (SRAM).

Before class, watch this [recommended visualized explanation](https://www.youtube.com/watch?v=gBMO1JZav44) by Jia-Bin Huang to get an intuitive understanding of the mechanism. For a more detailed walkthrough of the algorithm, read this [blog post](https://huggingface.co/blog/garg-aayush/flash-attention). You will likely need both to solve this lab.
If you really want to dive deep, you can read the [original paper of FlashAttention (v1)](https://arxiv.org/abs/2205.14135), but it's not mandatory.

Back to the real world (and this lab): you don't have any large GPUs. Still, you are going to implement a PyTorch-native version of the FlashAttention forward pass, check that it matches ordinary attention, and benchmark it with the functions we give you, to make sure it saves enough memory for your forward passes to succeed.

## Setup

This lab uses these files:

- `agents.md` — a guidelines file for coding agents. Keep it included with the code at all times.
- `README.md` — this file, containing instructions and questions.
- `lab-2-4-efficient-attention.py` — the lab. Edit the code in this file.
- `test_2_4.py` — basic tests for your implementations.

An important note: while the test file doesn't fully measure the amount of memory you use during a forward pass, the unseen tests will do so. So make sure not to allocate memory (especially not $O(n^2)$ memory) without reason in your implementation.

The full script runs in about 10 seconds on a laptop CPU. A GPU is not needed. It uses CUDA if it is available.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-2-4-efficient-attention.py`. Do them in order.

Before you start, read `reference_attention`, the standard implementation of scaled dot-product attention:

$$
C = \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V
$$

Here $Q$ has shape `(batch_size, query_len, head_dim)`, $K$ and $V$ have shape `(batch_size, key_len, head_dim)`, and $d$ is `head_dim`. The score matrix $Q K^T / \sqrt{d}$ and the probability matrix both have shape `(batch_size, query_len, key_len)`. These two matrices are the tensors that grow quadratically with the sequence length. Your tiled implementation must give the same output $C$ without ever creating them.

The `pytorch_scaled_dot_product_attention` baseline is a second reference. It calls PyTorch's built-in C++ implementation of attention.

The lab has three functions to implement:

- `flash_attention_forward` (TODO 1) — the tiled forward pass. It splits the queries and the keys into tiles, and calls the two helpers below for every pair of tiles.
- `causal_tile_mask` (TODO 2) — the causal mask of one tile.
- `online_softmax_update` (TODO 3) — merges one tile of scores into the running softmax result.

You will first implement the high-level code (TODO 1), and only then the two helpers that it calls (TODO 2 and TODO 3). This way you see the whole algorithm before you go into the details. The tests of TODO 1 replace the two helpers with dummy versions, so you can test TODO 1 before you implement the helpers. If you find it simpler to start from the helpers, you are welcome to do TODO 2 and TODO 3 first, and come back to TODO 1 after that.

### TODO 1: The tiled forward pass

Ordinary attention computes all `query_len x key_len` scores at once. FlashAttention cuts the work into small **tiles**. A **query tile** is a block of `block_size` consecutive queries. A **key tile** is a block of `block_size` consecutive keys, together with their values. The last tile along a sequence is shorter when the sequence length is not a multiple of `block_size`.

For example, with `query_len = key_len = 5` and `block_size = 2`, the tiles cover the positions `[0, 1]`, `[2, 3]` and `[4]`. For every query tile, you visit every key tile. That gives 3 x 3 = 9 score tiles, and none of them is larger than `2 x 2`.

Sounds simple and easy, right? Just iterate over all blocks and calculate their scores? Not exactly.
The problem is the softmax: to run softmax on one query row, you need all the scores of that row, but you see the row one key tile at a time (and you can't "save them on the side", because then you would again have the problem of quadratic memory blowup). 
To solve this, you keep a small **running state** for every query row in the query tile. After each key tile, you merge the new scores into the state. After the last key tile, the state gives the exact attention output for that row. The helper `online_softmax_update` (TODO 3) does this merge. In this TODO, you only call it.

Implement `flash_attention_forward`. The given code at the top of the function already validates the inputs, computes `scale` $= 1 / \sqrt{d}$ and allocates the output tensor `batched_C`.

Your function should:

1. Loop over the query tiles. Take the queries of the current tile out of `batched_Q`.
2. For every query tile, create the starting running state. It has three tensors (see the shapes below): `row_max` filled with `-inf`, and `row_sum` and `output_accumulator` filled with zeros. Create them with the same device and dtype as `batched_Q`.
3. Loop over the key tiles. Take the keys and the values of the current tile out of `batched_K` and `batched_V`. Visit every key tile, also when causal masking hides the whole tile (real FlashAttention kernels skip these tiles, but do not skip them in this lab).
4. Compute the score tile: the scaled dot products between the queries of the query tile and the keys of the key tile.
5. If `is_causal` is True, call `causal_tile_mask` to get the causal mask of this tile. Set every score where the mask is False to `-inf`.
6. Call `online_softmax_update` with the current state, the score tile and the value tile. Keep the state that it returns for the next key tile.
7. After the last key tile, divide the accumulator by `row_sum`. The result is the attention output of the query tile. Write it into the rows of `batched_C` that belong to the query tile.

Before you write the code, read the docstrings of `causal_tile_mask` and `online_softmax_update`. They give the full specification of what each helper receives and returns, including the shapes and the starting state.

* Hint #1: Only the score tile and the state may exist at one time. Do **not** build any tensor of shape `(batch_size, query_len, key_len)`, and do not build the full causal mask with `causal_mask`. The unseen tests measure the memory that your forward pass uses.
* Hint #2: The last tile along a sequence can be shorter than `block_size`. Pass the real tile sizes to `causal_tile_mask`.
* Hint #3: Whenever you divide tensors one by the other, make sure the dimensions that match between them line up in their shape (e.g. `row_sum` has one number per query row, and `output_accumulator` has `head_dim` numbers per query row; the dimension representing both of these should come in the same index in their shape).


Run the tests:

```
python test_2_4.py 1
```

The tests of TODO 1 do not use your helpers. They replace `causal_tile_mask` and `online_softmax_update` with dummy versions that record how your code calls them. The values in the test output do not look like attention (so you shouldn't use them for references). The tests check that you call the helpers with the right arguments, in the right order, and that you use what they return.

You cannot run the full script yet, because it needs the two helpers. You will run it in TODO 4.

### TODO 2: Causal masking of one tile

In causal attention, a query may only attend to keys at the same position or before it. `reference_attention` uses `causal_mask`, which builds the full `seq_len x seq_len` lower-triangular mask. You cannot use it in the tiled forward pass, because this mask is again a quadratic tensor. Instead, you build only the piece of the mask that belongs to the current tile.

Entry `[i, j]` of the tile mask compares two **global** positions: the position of query `query_start + i` and the position of key `key_start + j`. The entry is True when

$$
\text{query\_start} + i \geq \text{key\_start} + j
$$

A local lower-triangular mask of the tile is correct only for tiles on the diagonal. Here are three tiles from the example in TODO 1 (`block_size = 2`):

- Query tile `[2, 3]` with key tile `[0, 1]`: `causal_tile_mask(2, 0, 2, 2, device)` gives `[[True, True], [True, True]]`. All keys come before all queries, so nothing is masked.
- Query tile `[2, 3]` with key tile `[2, 3]`: `causal_tile_mask(2, 2, 2, 2, device)` gives `[[True, False], [True, True]]`. This tile is on the diagonal, so it is lower-triangular.
- Query tile `[2, 3]` with key tile `[4]`: `causal_tile_mask(2, 4, 2, 1, device)` gives `[[False], [False]]`. The key comes after both queries, so everything is masked.

Implement `causal_tile_mask`. It returns a boolean tensor of shape `(query_size, key_size)` on `device`.


Run the tests:

```
python test_2_4.py 2
```

### TODO 3: Online softmax

This TODO implements the merge step of TODO 1. 

Look at one query row. Instead of running a softmax on each row in the attention score matrix, and multiplying the values with the value matrix, you can rewrite the softmax output of a row as a weighted average of the value vectors:

$$
c_i = \frac{\sum_j e^{s_{ij}} v_j}{\sum_j e^{s_{ij}}}
$$

where $c_i$ is the output of query $i$, $s_{ij}$ is the attention score of query $i$ and key $j$ (a number), and $v_j$ is the value vector of key $j$. Both $c_i$ and $v_j$ are vectors of length `head_dim`.

Both sums in the equation run over all keys $j$, but you see the keys one tile at a time. 
You can add the terms of both sums tile by tile, and divide only at the end. This way, you keep the two sums of every query row $i$ as **a running state**: `row_sum` holds the denominator and `output_accumulator` holds the numerator.

There is one problem: $e^{s_{ij}}$ overflows for large scores (in `float32`, $e^{100}$ is already `inf`). The ordinary softmax avoids this because it subtracts the largest score $m_i$ of row $i$ from every score of the row before the exponent, and the result does not change. 

The **online softmax** (the function you're going to implement) does the same, but it does not know the largest score of the row in advance (because we can't go over the entire row in advance). 
Instead, in online softmax we keep the largest score of every row seen **so far** (that's what you will use the `row_max` variable for).
When a new tile contains a larger score $m_i'$ for row $i$ (and the old two sums of the row were computed with the old maximum $m_i$), you will rescale them with the factor $e^{m_i - m_i'}$, so that they use the new maximum (see the attached video for a visual explanation).

So to summarize, when you process query row $i$, and the processed tile includes the scores $s_{ij}$ and the values $v_j$ of its keys $j$:

$$
m_i' = \max\left(m_i, \max_j s_{ij}\right)
$$

$$
\ell_i' = e^{m_i - m_i'} \ell_i + \sum_j e^{s_{ij} - m_i'}
$$

$$
o_i' = e^{m_i - m_i'} o_i + \sum_j e^{s_{ij} - m_i'} v_j
$$

where $\ell_i$ is the running denominator of row $i$ (a number, stored in `row_sum`), and $o_i$ is the running numerator of row $i$ (a vector of length `head_dim`, stored in `output_accumulator`). Here $j$ runs only over the keys of the current tile. The primed symbols are the new values of the state. After the last tile, $o_i / \ell_i$ is exactly the softmax output $c_i$.

In the real function, every tensor has a batch dimension and a query-row dimension.

Implement `online_softmax_update` to merge a single score/value tile into a running iteration of a query row. 

* Hint: Read about `torch.maximum`, and how it differs from `torch.max`.
* Hint #2: The rescaling factor has one number per query row, and `output_accumulator` has `head_dim` numbers per query row. Make sure the shapes line up when you multiply them.

Run the tests:

```
python test_2_4.py 3
```

### TODO 4: Combining everything

Now `flash_attention_forward` runs with your own helpers. Run the tests of this TODO. They compare your full implementation with the expected attention outputs, for causal and non-causal attention, and for several tile sizes:

```
python test_2_4.py 4
```

Once all the tests pass, run the full script:

```
python lab-2-4-efficient-attention.py
```

The script prints three parts:

1. Correctness checks. All four checks should print `[PASS]`, with a max difference near `1e-7`.
2. The memory that the attention internal tensors take.
3. The forward-pass times of ordinary attention, your tiled attention and PyTorch's built-in `scaled_dot_product_attention`. Your tiled version is much slower than both, because it runs Python loops over the tiles.

Then answer the questions below.

**Question:** Say that you run the real CUDA-kernel-based FlashAttention implementation, which gives better performance than your PyTorch version. Under which settings will standard attention actually be faster than FlashAttention? Think about batch size and sequence length.

**Answer:**
standard attention may be faster for small batch sizes and short sequence lengths because in these settings the attention matrices are relatively small, so the overhead of tiling and online softmax may outweigh the benefits of reduced memory traffic , the exact performance crossover depends on the hardware and kernel implementation.

**Question:** Under which real-world setups might the case from the previous question apply (e.g. inference, training, finetuning, etc.)?

**Answer:**
this may occur during inference with short input sequences and small batch sizes, such as interactive applications serving individual users and it may also occur during training or fine tuning with short sequences and small batches where attention memory consumption is not a significant bottleneck.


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

In this lab you implemented the first version of FlashAttention. 
Since then, three more versions came out, each with its own improvements: 

Additional FlashAttention versions:
- FlashAttention-2: https://arxiv.org/abs/2307.08691
- FlashAttention-3: https://arxiv.org/abs/2407.08608
- FlashAttention-4: https://arxiv.org/abs/2603.05451

Official implementation:
- https://github.com/Dao-AILab/flash-attention
