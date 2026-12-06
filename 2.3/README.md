# Lab 2-3: Parallelism

## Goal

Say you collected enough data to train your LLM (lab 2-2), and you saved up some money (200,000$, give or take, this thing is expensive) to buy yourself a nice 8-GPU Nvidia H100 server node. 
You fitted your scaling laws (lab 2-1), figured out which target loss and performance you are aiming for, and realized you need a model that takes up 100GB of memory (for weights + activations, on average).
Alas, your new H100 only has 80GB of memory per GPU! What will you do now?

Parallelism comes to the rescue! You can split your data / your model in various ways across multiple GPUs, and fit your target model to memory across multiple GPUs.
There are several types of parallelism: data parallelism, model parallelism, tensor parallelism, sequence parallelism, and more. 
Each type of parallelism splits the workload differently, whether it’s the data or the model.

Before class, read about these types of parallelism (data, model, tensor, sequence). [This basic overview is a good place to do that](https://huggingface.co/docs/transformers/en/perf_train_gpu_many).

Going back to the real world, we don't have an 8-GPU H100 server to give out to each student. But we can understand the concepts of parallelism in a small scale. This is what you are going to do in this lab.

You will train a small two-layer Transformer, parallelising it in several ways: across replicas of the model (data parallelism), across layers (model parallleism), across individual weights and modules (tensor parallleism), and across token positions (sequence parallelism). 
The parallelism type changes where the modules and tensors exist (which device / GPU) and what has to be communicated between workers (devices / GPUs), but the end result of training remains the same (up to some small floating point error). 

Note: Since you are not expected to have access to a multi-GPU host, this is not a production distributed training stack. All "devices" are logical CPU workers by default, so the lab can run on a normal CPU-only laptop. You will implement every synchronization step as Python code and not as GPU-specific cuda code.
If you have more than one GPU, you *can* place the workers on real devices with flags such as `--model-parallel-devices cuda:0,cuda:1` or `--tensor-parallel-devices cuda:0,cuda:1`.

## Setup

This lab uses these files:

- `agents.md` — a guidelines file for coding agents. Keep it included with the code at all times.
- `README.md` — this file, containing instructions and questions.
- `lab-2-3-parallelism.py` — the lab. Edit the code in this file.
- `lab_2_3_parallelism_utils.py` — data and tokenizer loading, memory and communication cost estimates, printing helpers and argument parsing. Do not change anything in this file.
- `test_2_3.py` — basic tests for your implementations.

To run the tests:

```
python test_2_3.py 1        # check TODO 1
python test_2_3.py 1 2      # check TODO 1 and TODO 2
python test_2_3.py          # check everything
```

These tests are basic and non-comprehensive: they compare your parallel versions against the given single-device implementation on tiny inputs. Grading uses unseen tests.

## TODOs

The code TODOs are marked `# TODO COMPLETE (N)` in `lab-2-3-parallelism.py`. 
Throughout writing code, remember that parallelism changes where tensors exist (which node) and what they must communicate. **It should not change the model's output (too much)**.

### TODO 0: The single-device baseline

First, a parallelism-less (try to say that 5 times quickly) baseline: one model processes the full batch on one device. 
You have nothing to imeplemnt at this stage. Go over `TransformerLM`, `TransformerBlock`, `MultiHeadAttention` and `ordinary_training_step`, read them quickly before you start, because every later part has to reproduce exactly what they compute, and most parts are built by copying their weights into a sharded layout.

Run the baseline:

```
python lab-2-3-parallelism.py --parallelism none
```

### TODO 1: Data parallelism

Data parallelism is the simplest and most common type of parallelism. You use it when the entire model fits on one GPU, but you want to train faster.
You load a full copy of the model on every GPU, give each copy a different part of the batch, and let all copies work at the same time. With 8 GPUs, each GPU processes only 1/8 of the batch, so a training step takes roughly 1/8 of the time.

There is one problem. Each copy (a **replica**) sees different data, so each replica computes a different gradient. If every replica took an optimizer step with its own gradient, the replicas would drift apart, and after a few steps you would have 8 different models instead of one.
To keep the replicas in sync, the workers communicate once per step: they **average their gradients**, and every replica applies the same update (when the shards are exactly equal size, the average of the shard gradients is equal to the gradient of the full batch).

Implement `manual_data_parallel_step`. Read `ordinary_training_step` first: your function does the same work, but splits it across workers.
The function receives the main `model` and its optimizer. The replicas are already created for you at the top of the function by `make_data_parallel_worker_models`: one fresh copy of `model` per device in `config.data_parallel_devices`. Since they are fresh copies, all replicas start with the same weights.

Your function should:
1. Split the batch into `config.num_data_workers` equal shards along the batch dimension.
2. On every worker, run the worker's shard through its replica, compute the shard loss and backpropagate it.
3. Average the gradients of the replicas, and store the result as the gradients of the main `model`.
4. Take one optimizer step, and return the mean of the shard losses.

* Hint: Read about `torch.chunk`.
* Hint #2: The optimizer holds only the parameters of the main `model`, not those of the replicas. The replica gradients have no effect on training until you put them into `model`.
* Hint #3: Each replica lives on its own device. A module and its inputs must be on the same device, and you can only average tensors that are on the same device. The given `utils.loss_fn` moves the targets to the device of the logits for you.

In a real cluster, step 3 is a single collective operation over the network (an *all-reduce*). Here it is a plain Python loop. Either way, this is the communication cost of data parallelism: every step, every worker sends its full gradient, which has the same size as the model.

Run the test:
```
python test_2_3.py 1
```

and once it passes, run the script:
```
python lab-2-3-parallelism.py --parallelism data-parallel
```

Compare the output with your `--parallelism none` run from TODO 0. The losses and the perplexity should be identical, up to small floating point differences. Note that the tokens per second measure doesn't represent an increase in processing speed in real world settings (since you are not really distributing the data across GPUs).


### TODO 2: Model parallelism

Data parallelism does not help when the model itself does not fit on one GPU, since every worker holds a full replica.
In this case you can split the model across multiple GPUs (from here comes the name *model* parallelism).
The simplest split is by layers: put the first layers on one GPU, the next layers on a second GPU, and so on. Each group of layers on one device is a **stage**.
The forward pass runs the stages one after the other. When the hidden states reach the end of a stage, they are sent to the device of the next stage. In the backward pass, the gradients of these hidden states travel the same **boundary** (a boundary is the "gap" between two stages) in the opposite direction.
This is the communication cost of model parallelism: only the activations at the stage boundary cross between devices, and no weights or weight gradients.

This time you change how the model is *built*, not how the data is fed to it. The batch stays as one unit (moving between devices at the boundary), and the training step is the same `ordinary_training_step` as in TODO 0.

Your (small) model has two layers and two stages:
- Stage 0 includes the token embedding, the position embedding and the first Transformer block.
- Stage 1 includes the second Transformer block, the final layer norm and the LM head.

Implement the model in three parts:
1. In `ModelParallelTransformerLM.__init__`, build the same modules as `TransformerLM`, and put each module on the device of its stage. The two devices are in `config.model_parallel_devices`. Replace each `...` with the value or module it should hold, and keep the variable names.
2. In `ModelParallelTransformerLM.forward`, run the stage 0 modules, move the hidden states to stage 1, and run the stage 1 modules. The result must be identical to `TransformerLM.forward`.
3. Complete `build_model_parallel_lm_from_state` by copying the weights of a reference `TransformerLM` into your `ModelParallelTransformerLM`. Model parallelism only moves modules to other devices. It does not change any weight value. The function already builds both models and calls `load_state_dict` on every module of your model. Replace each `...` with the weights of the matching module in the reference model.

* Hint: Every tensor that a stage uses must be on the device of that stage. This includes tensors that you create inside `forward`, and not only the inputs.
* Hint #2: PyTorch autograd tracks device moves. If the forward pass is correct, the backward pass crosses the stage boundary on its own.

Test your implementation:
```
python test_2_3.py 2
```

Once it passes, run the script:
```
python lab-2-3-parallelism.py --parallelism model-parallel
```

As in TODO 1, the losses and the perplexity should be identical to your `--parallelism none` run, up to small floating point differences. Make sure this is true.

### TODO 3: Tensor parallelism

Model parallelism splits the model between layers, but every single layer *still* has to fit on one device. 
In large models, a single weight matrix (for example, the MLP of one block or the embedding layer) can be too large for one GPU.
In this case you can split *inside* the layers: each weight matrix is cut into slices, and every worker holds one slice of every matrix. This is **tensor parallelism**.

The important thing to note is that the split is *not* random. You have to cut the matrices so that each worker can compute its part without the slices of the other workers, and the parts combine with a single sum at the end.
For example, take the MLP of a block, $\text{MLP}(x) = \text{GELU}(x A + a) B + b$, with hidden width $d_{ff}$. 
The $d_{ff}$ hidden units are split between the workers: worker $i$ gets the columns $A_i$ of the up projection (and the matching entries $a_i$ of its bias), and the matching rows $B_i$ of the down projection. GELU works on each hidden unit separately, so:

$$
\text{MLP}(x) = \sum_{i} \text{GELU}(x A_i + a_i) B_i + b
$$

Each term of the sum needs only the slices of one worker. 
Attention splits the same way, by heads instead of hidden units (attention heads are independent of each other until the output projection, so each worker computes its own heads, applies its slice of the output projection, and the partial outputs are summed).
**Make sure this is clear before you continue**.

This sum across workers is exactly the negative point of tensor parallelism (it costs you time). 
In a real cluster it is an *all-reduce* of activation-sized tensors, twice per block in the forward pass (after the attention and after the MLP), and again in the backward pass. In this lab we'll use a plain Python `sum`.

The tensor-parallel attention is given to you: `TensorParallelAttention` and `copy_attention_weights_to_tensor_parallel`. Read them first. They show how to create per-worker layers, how to run each worker on its own device, how to sum the partial outputs, and how to copy slices of the reference weights into the workers.

Then implement the tensor-parallel MLP:
1. In `TensorParallelMLP.__init__`, set the sizes and create one up projection and one down projection per worker, each on the device of its worker. The devices are in `config.tensor_parallel_devices`. Replace each `...` with the value or module it should hold, and keep the variable names.
2. In `TensorParallelMLP.forward`, compute the partial output of every worker on its own device, and sum the partial outputs on `self.output_device`.
3. In `copy_mlp_weights_to_tensor_parallel`, copy the slice of each worker out of the reference MLP weights into the layers of that worker.

* Hint: Look at the bias $b$ in the equation above. It appears once, outside the sum. If every worker added it, the result would contain it once per worker.
* Hint #2: `nn.Linear` stores its weight with shape `(out_features, in_features)`, the transpose of $A$ and $B$ in the equation above. Check which dimension of each weight holds the hidden units (of dimension $d_{ff}$) before you slice it.

Run the tests:
```
python test_2_3.py 3
```

Once they pass, run the script:
```
python lab-2-3-parallelism.py --parallelism tensor-parallel
```

As before, the losses and the perplexity should be identical to your `--parallelism none` run, up to small floating point differences.

**Question:** Take two devices and a two-layer MLP. Tensor parallelism puts half of layer 1 and half of layer 2 on each device, so both devices work on every layer. Model parallelism would instead put layer 1 on device 0 and layer 2 on device 1. Both use two devices and both cut the parameters per device in half, so what does the tensor-parallel split give you over the model-parallel split? Think about what each device is doing while the other one is busy.

**Answer:**
From tensor parallelism we would get better hardware utilization.

Since we're splitting each layer between the devices, MLP computation happens in parallel.
The computation flow of tensor parallelism would roughly look like :

```text
                     ----> device_1 ----                         ----> device_1 ----
mlp1_x_activations --|                   |--> mlp2_x_activations --|                   |--> output
                     ----> device_2 ----                         ----> device_2 ----
```


So both devices are working in parallel while we "pay" by communicate the results 2 times to the output device.

In contrast, Model parallelism would split the entire model layout by the 2 devices.
Device 1 gets layer 1 and device 2 gets layer 2. While device 1 is working, device 2 sits idly by.
After device 1 finishes, its results are moved to device 2, and we start its computations.
The computation flow of model parallelism would roughly look like :

mlp1_x_activations ---> device 1 (device 2 is idle) ----> mlp2_x_activations ----> device 2 ----> output  

Pipeline scheduling across multiple microbatches can reduce model parallelism’s idle time but will still get some bubbles
(idle time for some devices).

**Note**:
This question was answered with the assumption of 2 MLP blocks. 
If the intended layout was 1 MLP block with 2 layer the answer is the same while aggregation happening only once
in tensor parallelism and the scheme would say L1/L2 instead of MLP1/MLP2.

### TODO 4: Sequence parallelism

Model parallelism and tensor parallelism split the weights between devices. Sometimes the weights fit on one GPU, but the activations do not. The activations of a language model grow with the sequence length, and modern LLMs train on sequences of many thousands of tokens.
In this case you can split the sequence: each worker gets a slice of the token positions, and holds the activations of its slice only. This is **sequence parallelism**.

This split works directly for **tokenwise** operations: operations that compute the output of each token from that token alone. 
A layer norm is tokenwise: it normalizes each token over its own hidden vector, and never looks at other tokens. So each worker can normalize its own slice of the sequence, and the slices combine by concatenation.
Not every operation in a Transformer block is tokenwise. Attention cannot be made sequence-parallel this way (think why, you will answer this in TODO 7). The MLP is tokenwise, but to keep the lab short you will not shard it. You only shard the layer norms.

The layer-norm weights are small, so you do not split them. Every worker keeps a full copy of them, as in data parallelism. So the workers never send weights or gradients of weights to each other. They only send hidden states.
Each layer norm receives the full hidden states on one device. It splits them into slices, and sends each slice to its worker. Each worker normalizes its slice and sends the result back. The slices are then concatenated into the full hidden states again.
This is the communication cost of sequence parallelism: at every layer norm, the full hidden states travel to the workers and back.

Implement `SequenceParallelLayerNorm`:
1. In `SequenceParallelLayerNorm.__init__`, create one layer norm per worker, each on the device of its worker. The devices are in `config.sequence_parallel_devices`. Replace each `...` with the value or module it should hold, and keep the variable names.
2. In `SequenceParallelLayerNorm.forward`, split the input along the sequence dimension, normalize every slice on its own worker, and gather the normalized slices into one tensor on `self.output_device`.

The given `copy_layer_norm_to_sequence_parallel` copies the reference weights into every worker's layer norm, and the given `SequenceParallelTransformerBlock` uses your module in place of `nn.LayerNorm`.

* Hint: Read about `torch.chunk` and `torch.cat`. Check which dimension of `x` is the sequence dimension.
* Hint #2: As in TODO 3, PyTorch registers the parameters of a list of modules only if you use `nn.ModuleList`.

Run the tests:
```
python test_2_3.py 4
```

Once they pass, run the script:
```
python lab-2-3-parallelism.py --parallelism sequence-parallel
```

As before, the losses and the perplexity should be identical to your `--parallelism none` run, up to small floating point differences.

### TODO 5: All of them at once

Each split you implemented solves a different problem. Data parallelism speeds up training, model and tensor parallelism split the weights, and sequence parallelism splits the activations (all of these to allow large models to fit into memory).
Large training runs have all of these problems *at once*, so they combine the splits. 
A common setup (often called *3D parallelism*) uses tensor parallelism between the GPUs of one server, model parallelism between servers, and data parallelism over many copies of the whole setup.

The splits work at different levels of the model, so they nest inside each other:
- Data parallelism is the outer level. It replicates the whole model and splits the batch.
- Model parallelism splits each replica into two stages, as in TODO 2.
- Inside each stage, tensor parallelism splits the attention and the MLP between workers, as in TODO 3.
- Sequence parallelism splits the layer norms between workers, as in TODO 4.

You will build one model that uses all four.
Data parallelism needs no extra work: `manual_data_parallel_step` from TODO 1 replicates whatever model it gets, so it works with this model too.
The tensor and sequence splits inside a block are also given: `TensorSequenceParallelTransformerBlock` is a Transformer block whose attention and MLP are tensor-parallel and whose layer norms are sequence-parallel. Read it before you start.
What is left is the model parallelism: arrange the parts into two stages.

Implement `AllParallelTransformerLM`:
1. In `AllParallelTransformerLM.__init__`, build the two stages with the same layout as in `ModelParallelTransformerLM` (TODO 2). Each Transformer block is now a `TensorSequenceParallelTransformerBlock`, and the final layer norm is a `SequenceParallelLayerNorm`. Replace each `...` with the value or module it should hold, and keep the variable names.
2. In `AllParallelTransformerLM.forward`, run stage 0, move the hidden states to stage 1, and run stage 1, as in TODO 2.

The given `build_all_parallel_lm_from_state` copies the reference weights into your model.

* Hint: Your `ModelParallelTransformerLM` from TODO 2 is a good starting point. Most of its code stays the same.
* Hint #2: The tensor-parallel and sequence-parallel modules place their worker layers by themselves. Your job is to tell each of them where its output should land. Look at the `output_device` argument of these modules.

Test your implementation:
```
python test_2_3.py 5
```

Once it passes, run the script:
```
python lab-2-3-parallelism.py --parallelism combined
```

As before, the losses and the perplexity should be identical to your `--parallelism none` run, up to small floating point differences.

### TODO 6: The systems comparison

Run everything and read the final table:

```
python test_2_3.py
python lab-2-3-parallelism.py
```

All six modes should reach the same validation loss up to numerical noise. 
What differs is the four estimated per-worker memory columns (`param`, `grad`, `opt`, `act`, in fp32 MB) and the estimated communication per training step (`comm`, in MB). 
The `tok/s` column is not informative as a speed measurement, since the workers are simulated on one machine, so it says nothing about a real distributed speedup (i.e. when you do this across GPUs).

**Note**: there are additional parallelism methods which we didn't touch in this lab. Some of them are instances of ones we implemented here (for example, pipeline parallelism as a specific case of model parallelism) as well as more advanced methods (e.g. [ZeRO](https://arxiv.org/abs/1910.02054) and graph parallelism). If this interests you further, the literature on this topic is abundant.


#### What happens to these numbers at scale

The model in this lab is tiny, so the absolute numbers look tiny and unimportant. 
With the default config, one activation tensor is `batch_size * block_size * embedding_size * 4 bytes = 16 * 64 * 128 * 4`, about 0.52 MB. 
Now put in the shape of a real training run — batch 256, sequence 2048, hidden 4096, fp16 (2 bytes instead of 4) — and the same tensor is `256 * 2048 * 4096 * 2 bytes`, about 4.29 GB.
If you increase the sequence size (modern LLMs support up to 100,000's of sequence positions), the batch size or the embedding size, these numbers go up even more.


**Question:** Based on the table you just produced and on your understanding of the five splits, write **one line** per parallelism saying when you would pick it: data parallelism, model parallelism, tensor parallelism, sequence parallelism, and the combination of all of them.

**Answer:**

Data parallelism: When the full model and its training state fit on each GPU, 
and we want higher training throughput by processing batch shards in parallel.

Model parallelism: When the whole model does not fit on one GPU but some layer of group of consecutive layers do, 
we distribute them across GPUs.

Tensor parallelism: When individual layers are too large for one GPU, or we want to parallel computation for that layer, 
and fast interconnects make splitting their computation across GPUs worthwhile.

Sequence parallelism: When activations won't fit on one GPU, particularly in long sequences, 
so we distribute token positions for **tokenwise** operations across several GPUs.

Combination: When we need several splits to fit the model and activations, 
while also using data-parallel replicas to increase training throughput.

## Lab debrief
**Question:** We're interested in any thoughts you have about this lab so that we can improve this lab for later years, and to inform later labs for this year. Please list any issues that arose or comments you have to improve the lab. Useful things to comment on include the following, but you're not restricted to these:
* Was the lab too long or too short?
* Were the instructions clear?
* Was it clear (at least after you completed the lab) what the points of the exercises were?

**Answer:**

## Submission

Collect all the files in this directory into a **flat** zip file (**NO** internal directories) and submit it via Gradescope.

## Further reading
- Interesting article by Horace He on how parallelism can cause pesky non-determinism in specific conditions: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
