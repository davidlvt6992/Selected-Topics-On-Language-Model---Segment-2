"""Lab 2-3: Parallelism for Transformer language-model training.

One small two-layer Transformer language model, split in several ways:

1. data parallelism: split the batch across model replicas;
2. model parallelism: split Transformer layers into stages;
3. tensor parallelism: split attention heads and MLP hidden dimensions;
4. sequence parallelism: split token positions for tokenwise layer norms;
5. a combined manual setup that uses all of the above.

The goal is not to build a production distributed training stack. The goal is
to make the core invariant visible:

    Parallelism changes where tensors live and what must communicate.
    It should not change the model's mathematical function.

By default all "devices" are logical CPU workers, so the lab runs on a normal
laptop. With multiple GPUs you can try flags such as
    --model-parallel-devices cuda:0,cuda:1
    --tensor-parallel-devices cuda:0,cuda:1
but the synchronization operations here remain simple Python copies/sums rather
than optimized distributed collectives.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import lab_2_3_parallelism_utils as utils


def causal_self_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    head_dim = q.size(-1)
    seq_len = q.size(-2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device))
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return probs @ v


def merge_attention_heads(x: torch.Tensor, output_size: int) -> torch.Tensor:
    """Undo the attention-head layout: [B, H, T, D] -> [B, T, H*D].

    This is in global scope because both ordinary attention and
    tensor-parallel attention need the same shape operation.
    """
    batch_size, _, seq_len, _ = x.shape
    return x.transpose(1, 2).contiguous().view(batch_size, seq_len, output_size)


def project_local_qkv(
    x: torch.Tensor,
    qkv_layer: nn.Linear,
    heads_per_worker: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one tensor-parallel worker's local Q/K/V heads.

    In the reference model, one Q/K/V projection produces all heads. In tensor
    parallelism, each worker owns only a subset of heads, so its local Q/K/V
    projection is smaller. This helper keeps that local-head reshape explicit
    and shared by the tensor-parallel attention code.
    """
    batch_size, seq_len, _ = x.shape
    qkv = qkv_layer(x).view(batch_size, seq_len, 3, heads_per_worker, head_dim)
    q, k, v = qkv.unbind(dim=2)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention with one combined Q/K/V projection."""

    def __init__(self, embedding_size: int, num_heads: int):
        super().__init__()
        assert embedding_size % num_heads == 0
        self.embedding_size = embedding_size
        self.num_heads = num_heads
        self.head_dim = embedding_size // num_heads
        self.qkv = nn.Linear(embedding_size, 3 * embedding_size)
        self.output = nn.Linear(embedding_size, embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embedding_size = x.shape
        qkv = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attention_output = causal_self_attention(q, k, v)
        attention_output = merge_attention_heads(attention_output, embedding_size)
        return self.output(attention_output)


class TransformerBlock(nn.Module):
    def __init__(self, embedding_size: int, hidden_size: int, num_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(embedding_size)
        self.attention = MultiHeadAttention(embedding_size, num_heads)
        self.ln2 = nn.LayerNorm(embedding_size)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        block_size: int,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(block_size, embedding_size)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embedding_size, hidden_size, num_heads)
                for _ in range(num_layers)
            ]
        )
        self.ln = nn.LayerNorm(embedding_size)
        self.lm_head = nn.Linear(embedding_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(
            positions
        ).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln(x))


class ModelParallelTransformerLM(nn.Module):
    """Two-stage layer split for a two-layer Transformer LM."""

    def __init__(self, vocab_size: int, config: utils.Config):
        """Build the same modules as `TransformerLM`, as two stages.

        Stage 0 owns the token embedding, the position embedding and the first
        Transformer block. Stage 1 owns the second Transformer block, the final
        layer norm and the LM head. Each stage lives entirely on its own
        device.

        Args:
            vocab_size: size of the vocabulary.
            config: `model_parallel_devices[0]` is stage 0's device and
                `model_parallel_devices[1]` is stage 1's device;
                `embedding_size`, `hidden_size`, `num_heads` and `block_size`
                describe the model.

        Returns nothing. Fills in `stage0_device`, `stage1_device`,
        `stage0_token_embedding`, `stage0_position_embedding`, `stage0_block`,
        `stage1_block`, `stage1_ln` and `stage1_lm_head`.
        """
        super().__init__()
        assert config.num_layers == 2
        self.stage0_device = torch.device(config.model_parallel_devices[0])
        self.stage1_device = torch.device(config.model_parallel_devices[1])

        self.stage0_token_embedding = nn.Embedding(
            vocab_size,
            config.embedding_size
        ).to(self.stage0_device)

        self.stage0_position_embedding = nn.Embedding(
            config.block_size,
            config.embedding_size
        ).to(self.stage0_device)

        self.stage0_block = TransformerBlock(
            config.embedding_size,
            config.hidden_size,
            config.num_heads
        ).to(self.stage0_device)


        self.stage1_block = TransformerBlock(
            config.embedding_size,
            config.hidden_size,
            config.num_heads
        ).to(self.stage1_device)

        self.stage1_ln = nn.LayerNorm(
            config.embedding_size
        ).to(self.stage1_device)

        self.stage1_lm_head = nn.Linear(
            config.embedding_size,
            vocab_size
        ).to(self.stage1_device)


    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run stage 0 modules, cross the stage boundary, then run stage 1 modules.

        Args:
            input_ids: token ids of shape [batch_size, seq_len], on any device.

        Returns:
            Logits of shape [batch_size, seq_len, vocab_size] on stage 1's
            device, equal to what `TransformerLM.forward` returns for the same
            weights and inputs.
        """
        input_ids = input_ids.to(self.stage0_device)
        positions = torch.arange(input_ids.size(1), device=self.stage0_device)
        x = self.stage0_token_embedding(input_ids) + self.stage0_position_embedding(
            positions
        ).unsqueeze(0)
        stage0_output = self.stage0_block(x).to(self.stage1_device)
        stage1_output = self.stage1_block(stage0_output)
        return self.stage1_lm_head(self.stage1_ln(stage1_output))

class TensorParallelAttention(nn.Module):
    """Attention heads split across tensor-parallel workers."""

    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        config: utils.Config,
        output_device: torch.device | str | None = None,
    ):
        """Build one Q/K/V shard and one output shard per worker.

        Every worker owns `num_heads // config.num_tensor_workers` of the
        attention heads, so its Q/K/V projection maps `embedding_size` to three
        times its local head width, and its output projection maps that local
        head width back to `embedding_size`. The output projection's bias is
        not sharded: it is a single parameter on the output device, because the
        per-worker partial outputs get summed.

        Args:
            embedding_size: model width.
            num_heads: total number of attention heads.
            config: `num_tensor_workers` shards, one per device in
                `tensor_parallel_devices`.
            output_device: where the summed output lands. Defaults to
                `config.device`.

        Returns nothing. Fills in `output_device`, `worker_devices`,
        `heads_per_worker`, `head_dim`, `local_hidden_size`, `qkv_layers`,
        `output_layers` and `output_bias`.
        """
        super().__init__()
        assert num_heads % config.num_tensor_workers == 0
        self.output_device = torch.device(
            config.device if output_device is None else output_device
        )
        self.worker_devices = [
            torch.device(name) for name in config.tensor_parallel_devices
        ]
        self.heads_per_worker = num_heads // config.num_tensor_workers
        self.head_dim = embedding_size // num_heads
        self.local_hidden_size = self.heads_per_worker * self.head_dim

        self.qkv_layers = nn.ModuleList(
            [
                nn.Linear(embedding_size, 3 * self.local_hidden_size).to(device)
                for device in self.worker_devices
            ]
        )
        # The output bias is added once after the sum, so the per-worker
        # output projections have no bias.
        self.output_layers = nn.ModuleList(
            [
                nn.Linear(self.local_hidden_size, embedding_size, bias=False).to(device)
                for device in self.worker_devices
            ]
        )
        self.output_bias = nn.Parameter(
            torch.zeros(embedding_size, device=self.output_device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute attention with each worker handling its own heads.

        Args:
            x: hidden states of shape [batch_size, seq_len, embedding_size].

        Returns:
            The attention output of shape [batch_size, seq_len,
            embedding_size] on `self.output_device`, equal to what
            `MultiHeadAttention.forward` returns for the same weights.
        """
        partial_outputs = []
        for device, qkv_layer, output_layer in zip(
            self.worker_devices, self.qkv_layers, self.output_layers
        ):
            local_x = x.to(device)
            q, k, v = project_local_qkv(
                local_x, qkv_layer, self.heads_per_worker, self.head_dim
            )
            local_attention = causal_self_attention(q, k, v)
            local_attention = merge_attention_heads(
                local_attention, self.local_hidden_size
            )
            partial_outputs.append(output_layer(local_attention).to(self.output_device))

        # This sum stands in for an all-reduce.
        return sum(partial_outputs) + self.output_bias


class TensorParallelMLP(nn.Module):
    """MLP hidden dimension split across tensor-parallel workers."""

    def __init__(
        self,
        embedding_size: int,
        hidden_size: int,
        config: utils.Config,
        output_device: torch.device | str | None = None,
    ):
        """Build one up-projection shard and one down-projection shard per worker.

        Every worker owns `hidden_size // config.num_tensor_workers` of the MLP
        hidden units, so its up projection maps `embedding_size` to that local
        hidden width and its down projection maps the local hidden width back
        to `embedding_size`. The down projection's bias is not sharded: it is a
        single parameter on the output device, because the per-worker partial
        outputs get summed.

        Args:
            embedding_size: model width.
            hidden_size: total MLP hidden width.
            config: `num_tensor_workers` shards, one per device in
                `tensor_parallel_devices`.
            output_device: where the summed output lands. Defaults to
                `config.device`.

        Returns nothing. Fills in `output_device`, `worker_devices`,
        `hidden_per_worker`, `up_layers`, `down_layers` and `down_bias`.
        """
        super().__init__()
        assert hidden_size % config.num_tensor_workers == 0

        self.output_device = torch.device(
            config.device if output_device is None else output_device
        )

        self.worker_devices = [
            torch.device(name) for name in config.tensor_parallel_devices
        ]

        self.hidden_per_worker = hidden_size // config.num_tensor_workers

        self.up_layers = nn.ModuleList(
            [
                nn.Linear(embedding_size, self.hidden_per_worker).to(device)
                for device in self.worker_devices
            ]
        )

        self.gelu = nn.GELU()

        self.down_layers = nn.ModuleList(
            [
                nn.Linear(self.hidden_per_worker, embedding_size, bias=False).to(device)
                for device in self.worker_devices
            ]
        )

        self.down_bias = nn.Parameter(
            torch.zeros(embedding_size, device=self.output_device)
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the MLP with each worker handling its own hidden units.

        The activation between the two projections is GELU, as in
        `TransformerBlock`.

        Args:
            x: hidden states of shape [batch_size, seq_len, embedding_size].

        Returns:
            The MLP output of shape [batch_size, seq_len, embedding_size] on
            `self.output_device`, equal to what the reference
            `nn.Sequential(Linear, GELU, Linear)` MLP returns for the same
            weights.
        """
        partial_outputs = []
        for device, up_layer, down_layer in zip(
                self.worker_devices, self.up_layers, self.down_layers
        ):
            local_x = x.to(device)
            local_pre_activation = up_layer(local_x)
            local_post_activation = self.gelu(local_pre_activation)
            local_down_projection = down_layer(local_post_activation)
            partial_outputs.append(local_down_projection.to(self.output_device))

        return sum(partial_outputs) + self.down_bias





class TensorParallelTransformerBlock(nn.Module):
    """Transformer block whose attention and MLP are tensor-parallel."""

    def __init__(
        self, config: utils.Config, output_device: torch.device | str | None = None
    ):
        super().__init__()
        device = torch.device(config.device if output_device is None else output_device)
        self.ln1 = nn.LayerNorm(config.embedding_size).to(device)
        self.attention = TensorParallelAttention(
            config.embedding_size, config.num_heads, config, device
        )
        self.ln2 = nn.LayerNorm(config.embedding_size).to(device)
        self.mlp = TensorParallelMLP(
            config.embedding_size, config.hidden_size, config, device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TensorParallelTransformerLM(nn.Module):
    """Reference LM layout with tensor-parallel Transformer blocks."""

    def __init__(self, vocab_size: int, config: utils.Config):
        super().__init__()
        self.device = torch.device(config.device)
        self.token_embedding = nn.Embedding(vocab_size, config.embedding_size).to(
            self.device
        )
        self.position_embedding = nn.Embedding(
            config.block_size, config.embedding_size
        ).to(self.device)
        self.blocks = nn.ModuleList(
            [TensorParallelTransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln = nn.LayerNorm(config.embedding_size).to(self.device)
        self.lm_head = nn.Linear(config.embedding_size, vocab_size).to(self.device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.to(self.device)
        positions = torch.arange(input_ids.size(1), device=self.device)
        x = self.token_embedding(input_ids) + self.position_embedding(
            positions
        ).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln(x))


class SequenceParallelLayerNorm(nn.Module):
    """Layer norm over sequence shards.

    Layer norm normalizes each token independently over the hidden dimension,
    so each sequence shard can be normalized independently and concatenated.
    """

    def __init__(
        self,
        embedding_size: int,
        config: utils.Config,
        output_device: torch.device | str | None = None,
    ):
        """Build one layer-norm replica per sequence worker.

        The activations are sharded, but the layer-norm weights are small, so
        every worker keeps a full replica of them on its own device.

        Args:
            embedding_size: the normalized dimension.
            config: one worker per device in `sequence_parallel_devices`.
            output_device: where the gathered output lands. Defaults to
                `config.device`.

        Returns nothing. Fills in `output_device`, `worker_devices` and
        `layer_norms`.
        """
        super().__init__()

        self.output_device = torch.device(
            config.device if output_device is None else output_device
        )

        self.worker_devices = [
            torch.device(name) for name in config.sequence_parallel_devices
        ]
        self.layer_norms = nn.ModuleList(
            [
                nn.LayerNorm(embedding_size).to(device)
                for device in self.worker_devices
             ]
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each sequence shard on its own worker.

        Args:
            x: hidden states of shape [batch_size, seq_len, embedding_size].
                `seq_len` divides evenly by the number of workers.

        Returns:
            The normalized hidden states, same shape as `x`, on
            `self.output_device`, equal to what a single
            `nn.LayerNorm(embedding_size)` with the same weights returns for
            the whole sequence.
        """
        partial_norms = []
        num_of_workers = len(self.worker_devices)
        shards_x = x.chunk(num_of_workers, dim=1) # [B, T, ed] -> [B, T / num_of_workers, ed] tuple of num_of_workers
        for device, layer_norm , x in zip(
                self.worker_devices, self.layer_norms, shards_x
        ):
            local_x = x.to(device)
            local_norm = layer_norm(local_x)
            partial_norms.append(local_norm.to(self.output_device))

        norm = torch.cat(partial_norms, dim=1)
        return norm


class SequenceParallelTransformerBlock(nn.Module):
    """Transformer block with sequence-parallel tokenwise layer norms."""

    def __init__(
        self, config: utils.Config, output_device: torch.device | str | None = None
    ):
        super().__init__()
        device = torch.device(config.device if output_device is None else output_device)
        self.ln1 = SequenceParallelLayerNorm(config.embedding_size, config, device)
        self.attention = MultiHeadAttention(config.embedding_size, config.num_heads).to(
            device
        )
        self.ln2 = SequenceParallelLayerNorm(config.embedding_size, config, device)
        self.mlp = nn.Sequential(
            nn.Linear(config.embedding_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.embedding_size),
        ).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Full attention still sees the full sequence. Sharding attention over
        # sequence positions requires context/KV communication, not just local
        # layer norms.
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SequenceParallelTransformerLM(nn.Module):
    """Reference LM layout with sequence-parallel Transformer blocks."""

    def __init__(self, vocab_size: int, config: utils.Config):
        super().__init__()
        self.device = torch.device(config.device)
        self.token_embedding = nn.Embedding(vocab_size, config.embedding_size).to(
            self.device
        )
        self.position_embedding = nn.Embedding(
            config.block_size, config.embedding_size
        ).to(self.device)
        self.blocks = nn.ModuleList(
            [SequenceParallelTransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln = SequenceParallelLayerNorm(config.embedding_size, config)
        self.lm_head = nn.Linear(config.embedding_size, vocab_size).to(self.device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.to(self.device)
        positions = torch.arange(input_ids.size(1), device=self.device)
        x = self.token_embedding(input_ids) + self.position_embedding(
            positions
        ).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln(x))


class TensorSequenceParallelTransformerBlock(nn.Module):
    """Transformer block combining tensor-parallel projections and sequence-parallel norms."""

    def __init__(
        self, config: utils.Config, output_device: torch.device | str | None = None
    ):
        super().__init__()
        device = torch.device(config.device if output_device is None else output_device)
        self.ln1 = SequenceParallelLayerNorm(config.embedding_size, config, device)
        self.attention = TensorParallelAttention(
            config.embedding_size, config.num_heads, config, device
        )
        self.ln2 = SequenceParallelLayerNorm(config.embedding_size, config, device)
        self.mlp = TensorParallelMLP(
            config.embedding_size, config.hidden_size, config, device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class AllParallelTransformerLM(nn.Module):
    """Manual composition of DP-compatible replicas, MP stages, TP, and SP."""

    def __init__(self, vocab_size: int, config: utils.Config):
        """Build the two model-parallel stages out of combined-parallel parts.

        The stages are split exactly as in `ModelParallelTransformerLM`, but
        every Transformer block is a `TensorSequenceParallelTransformerBlock`
        and the final norm is a `SequenceParallelLayerNorm`. Data parallelism
        needs nothing here: `manual_data_parallel_step` replicates whatever
        model it is given.

        Args:
            vocab_size: size of the vocabulary.
            config: `model_parallel_devices` for the two stages, plus the
                tensor- and sequence-parallel settings used by the blocks.

        Returns nothing. Fills in `stage0_device`, `stage1_device`,
        `stage0_token_embedding`, `stage0_position_embedding`, `stage0_block`,
        `stage1_block`, `stage1_ln` and `stage1_lm_head`.
        """
        super().__init__()
        assert config.num_layers == 2

        # TODO implement: read the two stage devices out of the config.
        self.stage0_device = torch.device(config.model_parallel_devices[0])
        self.stage1_device = torch.device(config.model_parallel_devices[1])

        # TODO implement: put the two embeddings of stage 0 on stage 0's
        # device, as in ModelParallelTransformerLM.
        self.stage0_token_embedding = nn.Embedding(vocab_size, config.embedding_size).to(self.stage0_device)
        self.stage0_position_embedding = nn.Embedding(config.block_size, config.embedding_size).to(self.stage0_device)

        # TODO implement: build one combined-parallel block per stage, telling
        # each block which stage device its output belongs on.
        self.stage0_block = TensorSequenceParallelTransformerBlock(config, self.stage0_device)
        self.stage1_block = TensorSequenceParallelTransformerBlock(config, self.stage1_device)

        # TODO implement: build the final sequence-parallel layer norm and the
        # LM head of stage 1 on stage 1's device.
        self.stage1_ln = SequenceParallelLayerNorm(config.embedding_size, config, self.stage1_device)
        self.stage1_lm_head = nn.Linear(config.embedding_size, vocab_size).to(self.stage1_device)


    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the two stages, with tensor and sequence sharding inside each.

        Args:
            input_ids: token ids of shape [batch_size, seq_len], on any device.

        Returns:
            Logits of shape [batch_size, seq_len, vocab_size] on stage 1's
            device, equal to what `TransformerLM.forward` returns for the same
            weights and inputs.
        """
        input_ids = input_ids.to(self.stage0_device)
        positions = torch.arange(input_ids.size(1), device=self.stage0_device)
        x = self.stage0_token_embedding(input_ids) + self.stage0_position_embedding(
            positions
        ).unsqueeze(0)
        stage0_output = self.stage0_block(x).to(self.stage1_device)
        stage1_output = self.stage1_block(stage0_output)
        return self.stage1_lm_head(self.stage1_ln(stage1_output))


# Build parallel models from the same reference weights. This lets us test
# whether each parallel version computes the same logits.
def build_reference_model(vocab_size: int, config: utils.Config) -> TransformerLM:
    return TransformerLM(
        vocab_size=vocab_size,
        embedding_size=config.embedding_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        block_size=config.block_size,
    ).to(config.device)


def copy_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def build_reference_model_from_state(
    initial_state: dict[str, torch.Tensor],
    vocab_size: int,
    config: utils.Config,
) -> TransformerLM:
    model = build_reference_model(vocab_size, config)
    model.load_state_dict(initial_state)
    return model


def build_model_parallel_lm_from_state(
    initial_state: dict[str, torch.Tensor],
    vocab_size: int,
    config: utils.Config,
) -> ModelParallelTransformerLM:
    """Build the layer-split model carrying the reference model's weights.

    Model parallelism moves modules to other devices; it does not change any
    weight value.

    Args:
        initial_state: the state dict of a `TransformerLM`, as returned by
            `copy_model_state`.
        vocab_size: size of the vocabulary.
        config: the lab configuration.

    Returns:
        A `ModelParallelTransformerLM` that returns the same logits as
        `build_reference_model_from_state(initial_state, vocab_size, config)`.
    """
    reference_model = build_reference_model_from_state(
        initial_state, vocab_size, config
    )
    model = ModelParallelTransformerLM(vocab_size, config)
    model.stage0_token_embedding.load_state_dict(reference_model.token_embedding.state_dict())
    model.stage0_position_embedding.load_state_dict(reference_model.position_embedding.state_dict())
    model.stage0_block.load_state_dict(reference_model.blocks[0].state_dict())
    model.stage1_block.load_state_dict(reference_model.blocks[1].state_dict())
    model.stage1_ln.load_state_dict(reference_model.ln.state_dict())
    model.stage1_lm_head.load_state_dict(reference_model.lm_head.state_dict())
    return model


def build_tensor_parallel_lm_from_state(
    initial_state: dict[str, torch.Tensor],
    vocab_size: int,
    config: utils.Config,
) -> TensorParallelTransformerLM:
    """Build the tensor-sharded model from reference weights.

    Tensor parallelism changes the representation of individual matrices, so
    this wiring depends on your weight-splitting functions.
    """
    reference_model = build_reference_model_from_state(
        initial_state, vocab_size, config
    )
    model = TensorParallelTransformerLM(vocab_size, config)
    model.token_embedding.load_state_dict(reference_model.token_embedding.state_dict())
    model.position_embedding.load_state_dict(
        reference_model.position_embedding.state_dict()
    )
    for reference_block, parallel_block in zip(reference_model.blocks, model.blocks):
        parallel_block.ln1.load_state_dict(reference_block.ln1.state_dict())
        parallel_block.ln2.load_state_dict(reference_block.ln2.state_dict())
        copy_attention_weights_to_tensor_parallel(
            reference_block.attention, parallel_block.attention, config
        )
        copy_mlp_weights_to_tensor_parallel(
            reference_block.mlp, parallel_block.mlp, config
        )
    model.ln.load_state_dict(reference_model.ln.state_dict())
    model.lm_head.load_state_dict(reference_model.lm_head.state_dict())
    return model


def build_sequence_parallel_lm_from_state(
    initial_state: dict[str, torch.Tensor],
    vocab_size: int,
    config: utils.Config,
) -> SequenceParallelTransformerLM:
    """Build the sequence-sharded model from reference weights.

    Layer norm weights are replicated across workers; token positions are
    sharded.
    """
    reference_model = build_reference_model_from_state(
        initial_state, vocab_size, config
    )
    model = SequenceParallelTransformerLM(vocab_size, config)
    model.token_embedding.load_state_dict(reference_model.token_embedding.state_dict())
    model.position_embedding.load_state_dict(
        reference_model.position_embedding.state_dict()
    )
    for reference_block, parallel_block in zip(reference_model.blocks, model.blocks):
        copy_layer_norm_to_sequence_parallel(reference_block.ln1, parallel_block.ln1)
        parallel_block.attention.load_state_dict(reference_block.attention.state_dict())
        copy_layer_norm_to_sequence_parallel(reference_block.ln2, parallel_block.ln2)
        parallel_block.mlp.load_state_dict(reference_block.mlp.state_dict())
    copy_layer_norm_to_sequence_parallel(reference_model.ln, model.ln)
    model.lm_head.load_state_dict(reference_model.lm_head.state_dict())
    return model


def build_all_parallel_lm_from_state(
    initial_state: dict[str, torch.Tensor],
    vocab_size: int,
    config: utils.Config,
) -> AllParallelTransformerLM:
    """Build the combined manual-parallel model from reference weights."""
    reference_model = build_reference_model_from_state(
        initial_state, vocab_size, config
    )
    model = AllParallelTransformerLM(vocab_size, config)
    model.stage0_token_embedding.load_state_dict(
        reference_model.token_embedding.state_dict()
    )
    model.stage0_position_embedding.load_state_dict(
        reference_model.position_embedding.state_dict()
    )
    copy_block_weights_to_tensor_sequence_parallel(
        reference_model.blocks[0], model.stage0_block, config
    )
    copy_block_weights_to_tensor_sequence_parallel(
        reference_model.blocks[1], model.stage1_block, config
    )
    copy_layer_norm_to_sequence_parallel(reference_model.ln, model.stage1_ln)
    model.stage1_lm_head.load_state_dict(reference_model.lm_head.state_dict())
    return model


def copy_layer_norm_to_sequence_parallel(
    source: nn.LayerNorm, target: SequenceParallelLayerNorm
) -> None:
    """Replicate one layer norm's parameters across sequence-parallel workers."""
    for layer_norm in target.layer_norms:
        layer_norm.load_state_dict(source.state_dict())


def copy_block_weights_to_tensor_sequence_parallel(
    reference_block: TransformerBlock,
    parallel_block: TensorSequenceParallelTransformerBlock,
    config: utils.Config,
) -> None:
    """Copy a reference block into a block using tensor and sequence sharding."""
    copy_layer_norm_to_sequence_parallel(reference_block.ln1, parallel_block.ln1)
    copy_attention_weights_to_tensor_parallel(
        reference_block.attention, parallel_block.attention, config
    )
    copy_layer_norm_to_sequence_parallel(reference_block.ln2, parallel_block.ln2)
    copy_mlp_weights_to_tensor_parallel(reference_block.mlp, parallel_block.mlp, config)


def copy_attention_weights_to_tensor_parallel(
    reference_attention: MultiHeadAttention,
    parallel_attention: TensorParallelAttention,
    config: utils.Config,
) -> None:
    """Split the reference attention weights across tensor-parallel workers.

    Worker `i` receives heads `i * heads_per_worker` up to
    `(i + 1) * heads_per_worker`, and nothing else. In the reference module the
    Q/K/V weight rows are laid out as [3, num_heads, head_dim] and the output
    weight columns as [num_heads, head_dim], the same layout that
    `MultiHeadAttention.forward` reads. The output bias belongs to the sum, so
    it is copied once, unsplit.

    Args:
        reference_attention: the dense attention module to read from.
        parallel_attention: the sharded attention module to fill in.
        config: `num_heads`, `embedding_size` and `num_tensor_workers`.

    Returns nothing. Overwrites `parallel_attention`'s shard parameters so that
    it computes the same function as `reference_attention`.
    """
    head_dim = config.embedding_size // config.num_heads
    heads_per_worker = config.num_heads // config.num_tensor_workers
    qkv_weight = reference_attention.qkv.weight.detach().view(
        3,
        config.num_heads,
        head_dim,
        config.embedding_size,
    )
    qkv_bias = reference_attention.qkv.bias.detach().view(3, config.num_heads, head_dim)
    output_weight = reference_attention.output.weight.detach().view(
        config.embedding_size,
        config.num_heads,
        head_dim,
    )

    for worker_index in range(config.num_tensor_workers):
        start = worker_index * heads_per_worker
        end = start + heads_per_worker
        device = parallel_attention.worker_devices[worker_index]
        parallel_attention.qkv_layers[worker_index].weight.data.copy_(
            qkv_weight[:, start:end]
            .reshape(
                3 * heads_per_worker * head_dim,
                config.embedding_size,
            )
            .to(device)
        )
        parallel_attention.qkv_layers[worker_index].bias.data.copy_(
            qkv_bias[:, start:end].reshape(3 * heads_per_worker * head_dim).to(device)
        )
        parallel_attention.output_layers[worker_index].weight.data.copy_(
            output_weight[:, start:end]
            .reshape(
                config.embedding_size,
                heads_per_worker * head_dim,
            )
            .to(device)
        )

    parallel_attention.output_bias.data.copy_(
        reference_attention.output.bias.detach().to(parallel_attention.output_device)
    )


def copy_mlp_weights_to_tensor_parallel(
    reference_mlp: nn.Sequential,
    parallel_mlp: TensorParallelMLP,
    config: utils.Config,
) -> None:
    """Split the reference MLP hidden dimension across tensor-parallel workers.

    Worker `i` receives hidden units `i * hidden_per_worker` up to
    `(i + 1) * hidden_per_worker`: those rows of the up projection (weight and
    bias) and the matching columns of the down projection. The down bias
    belongs to the sum, so it is copied once, unsplit.

    Args:
        reference_mlp: the dense `nn.Sequential(Linear, GELU, Linear)` to read
            from.
        parallel_mlp: the sharded MLP to fill in.
        config: `hidden_size` and `num_tensor_workers`.

    Returns nothing. Overwrites `parallel_mlp`'s shard parameters so that it
    computes the same function as `reference_mlp`.
    """

    hidden_per_worker = config.hidden_size // config.num_tensor_workers
    up_projection = 0
    down_projection = 2 # 1 is for the GELU

    for worker_index in range(config.num_tensor_workers):
        start = worker_index * hidden_per_worker
        end = start + hidden_per_worker
        device = parallel_mlp.worker_devices[worker_index]

        # up_layer weights
        parallel_mlp.up_layers[worker_index].weight.data.copy_(
            reference_mlp[up_projection].weight[start:end, :]
            .to(device)
        )

        # up_layer biases
        parallel_mlp.up_layers[worker_index].bias.data.copy_(
            reference_mlp[up_projection].bias[start:end]
            .to(device)
        )

        # down_layer weights
        parallel_mlp.down_layers[worker_index].weight.data.copy_(
            reference_mlp[down_projection].weight[:, start:end]
            .to(device)
        )

    # down_layer biases
    parallel_mlp.down_bias.data.copy_(
        reference_mlp[down_projection].bias.detach().to(parallel_mlp.output_device)
    )


def ordinary_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor],
    config: utils.Config,
) -> float:
    input_ids, targets = batch
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids.to(next(model.parameters()).device))
    loss = utils.loss_fn(logits, targets)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def manual_data_parallel_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor],
    config: utils.Config,
) -> float:
    """Run one training step with the batch split across model replicas.

    Every logical worker holds a replica of the model and an equal shard of the
    batch. When the step is done, `model` holds the weights that
    `ordinary_training_step` would have produced from the whole batch, and
    `model.grad` holds the averaged worker gradients.

    This is intentionally inefficient: it makes the worker structure visible on
    one machine instead of using optimized distributed collectives.

    Args:
        model: the model whose gradients, weights and optimizer state are updated.
        optimizer: the optimizer over `model`'s parameters.
        batch: an (input_ids, targets) pair, both of shape
            [batch_size, block_size].
        config: `num_data_workers` replicas, one per device in
            `data_parallel_devices`.

    Returns:
        The mean of the per-worker shard losses, which for equal shards is the
        loss of the whole batch.
    """
    # Given: one replica of the model per logical worker.
    worker_models = make_data_parallel_worker_models(
        model, config.data_parallel_devices
    )
    input_ids, targets = batch # B, T, 1

    input_shards = input_ids.chunk(config.num_data_workers, dim=0) # B, T, 1 -> # B // num_data_workers, T, 1
    target_shards = targets.chunk(config.num_data_workers, dim=0) # B, T, 1 ->  # B // num_data_workers, T, 1

    shard_losses = []
    partial_gradients = []

    optimizer.zero_grad(set_to_none=True) # setting gradients to zero

    for worker_model, input_shard, target_shard, device_name in zip(
        worker_models,
        input_shards,
        target_shards,
        config.data_parallel_devices,
    ):
        # on every worker, zero out gradients, run the worker's shard through its replica, compute the shard loss and backpropagate it to get grad.
        worker_model.zero_grad(set_to_none=True)
        worker_input = input_shard.to(device_name)
        worker_target = target_shard.to(device_name)
        worker_logits = worker_model(worker_input)
        worker_loss = utils.loss_fn(worker_logits, worker_target)
        worker_loss.backward()

        # storing worker grads and losses
        worker_grads =  [param.grad for param in worker_model.parameters()]
        partial_gradients.append(worker_grads)
        shard_losses.append(worker_loss.item())

    # setting model grad as the avg gradients from all workers and doing optimization step
    for param, worker_grads in zip(model.parameters(), zip(*partial_gradients)): # partial_gradients : [worker1_grads, worker2_grads...]
        param.grad = torch.stack(
            [grad.detach().to(param.device) for grad in worker_grads]
        ).mean(dim=0)

    optimizer.step()


    return sum(shard_losses) / len(shard_losses)


def make_data_parallel_worker_models(
    model: nn.Module, device_names: list[str]
) -> list[nn.Module]:
    """Create explicit data-parallel replicas for the logical workers."""
    # This helper keeps combined-parallel training from accidentally moving
    # internally placed model/tensor/sequence shards.
    worker_models = []
    for device_name in device_names:
        worker_model = copy.deepcopy(model)
        if not uses_internal_device_placement(worker_model):
            worker_model = worker_model.to(device_name)
        worker_models.append(worker_model)
    return worker_models


def uses_internal_device_placement(model: nn.Module) -> bool:
    """True when submodules already manage their own device placement."""
    return isinstance(
        model,
        (
            ModelParallelTransformerLM,
            TensorParallelTransformerLM,
            SequenceParallelTransformerLM,
            AllParallelTransformerLM,
        ),
    )


def train_and_evaluate(
    mode: str,
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    step_fn: Callable[
        [
            nn.Module,
            torch.optim.Optimizer,
            tuple[torch.Tensor, torch.Tensor],
            utils.Config,
        ],
        float,
    ],
    config: utils.Config,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    train_losses = []
    tokens_seen = 0
    start_time = time.perf_counter()

    for step, batch in enumerate(train_loader):
        if step >= config.num_steps:
            break
        loss = step_fn(model, optimizer, batch, config)
        train_losses.append(loss)
        tokens_seen += batch[0].numel()

    elapsed = max(time.perf_counter() - start_time, 1e-9)
    valid_loss = evaluate(model, valid_loader)
    memory = utils.estimate_memory_mb(mode, model, config)
    communication_mb = utils.estimate_communication_mb(mode, model, config)
    return {
        "mode": mode,
        "train_loss": sum(train_losses) / len(train_losses),
        "valid_loss": valid_loss,
        "valid_ppl": math.exp(valid_loss),
        "tokens_per_second": tokens_seen / elapsed,
        "memory": memory,
        "total_memory_mb": sum(memory.values()),
        "communication_mb": communication_mb,
    }


@torch.no_grad()
def evaluate(model: nn.Module, valid_loader: DataLoader) -> float:
    model.eval()
    losses = []
    for input_ids, targets in valid_loader:
        logits = model(input_ids.to(next(model.parameters()).device))
        losses.append(float(utils.loss_fn(logits, targets).item()))
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    """Read this first: it is the lab narrative from data to final comparison.

    The data and model setup always runs. --parallelism selects which of the
    parallelism parts run after it; only --parallelism all prints the final
    systems comparison.
    """
    config = utils.parse_args()
    utils.set_seed(config.seed)
    selected = config.parallelism
    results = []

    print("# Part 1: Data and tokenizer")
    train_texts, valid_texts = utils.load_tinystories_texts(config)
    tokenizer = utils.TinyStoriesBPETokenizer(
        train_texts, vocab_size=config.tokenizer_vocab_size
    )
    train_ids = utils.tokenize_texts(train_texts, tokenizer, config.max_train_tokens)
    valid_ids = utils.tokenize_texts(valid_texts, tokenizer, config.max_valid_tokens)
    train_loader = utils.make_dataloader(
        train_ids, config.block_size, config.batch_size, shuffle=False
    )
    valid_loader = utils.make_dataloader(
        valid_ids, config.block_size, config.batch_size, shuffle=False
    )
    utils.print_data_summary(
        train_texts, valid_texts, train_ids, valid_ids, tokenizer, config
    )

    print("# Part 2: Shared Transformer LM setup")
    reference_model = build_reference_model(tokenizer.vocab_size, config)
    initial_state = copy_model_state(reference_model)
    batch = utils.peek_batch(train_loader)
    utils.print_model_summary(reference_model, config)
    utils.print_batch_shapes(batch)

    if selected in {"none", "all"}:
        print("# Part 3: No parallelism baseline")
        no_parallel_result = train_and_evaluate(
            mode="no_parallelism",
            model=build_reference_model_from_state(
                initial_state, tokenizer.vocab_size, config
            ),
            train_loader=train_loader,
            valid_loader=valid_loader,
            step_fn=ordinary_training_step,
            config=config,
        )
        utils.print_training_result(no_parallel_result)
        results.append(no_parallel_result)

    if selected in {"data-parallel", "all"}:
        print("# Part 4: Data parallelism")
        data_parallel_result = train_and_evaluate(
            mode="data_parallel",
            model=build_reference_model_from_state(
                initial_state, tokenizer.vocab_size, config
            ),
            train_loader=train_loader,
            valid_loader=valid_loader,
            step_fn=manual_data_parallel_step,
            config=config,
        )
        utils.print_training_result(data_parallel_result)
        results.append(data_parallel_result)

    if selected in {"model-parallel", "all"}:
        print("# Part 5: Model parallelism")
        model_parallel_result = train_and_evaluate(
            mode="model_parallel",
            model=build_model_parallel_lm_from_state(
                initial_state, tokenizer.vocab_size, config
            ),
            train_loader=train_loader,
            valid_loader=valid_loader,
            step_fn=ordinary_training_step,
            config=config,
        )
        utils.print_training_result(model_parallel_result)
        results.append(model_parallel_result)

    if selected in {"tensor-parallel", "all"}:
        print("# Part 6: Tensor parallelism")
        tensor_parallel_result = train_and_evaluate(
            mode="tensor_parallel",
            model=build_tensor_parallel_lm_from_state(
                initial_state, tokenizer.vocab_size, config
            ),
            train_loader=train_loader,
            valid_loader=valid_loader,
            step_fn=ordinary_training_step,
            config=config,
        )
        utils.print_training_result(tensor_parallel_result)
        results.append(tensor_parallel_result)

    if selected in {"sequence-parallel", "all"}:
        print("# Part 7: Sequence parallelism")
        sequence_parallel_result = train_and_evaluate(
            mode="sequence_parallel",
            model=build_sequence_parallel_lm_from_state(
                initial_state, tokenizer.vocab_size, config
            ),
            train_loader=train_loader,
            valid_loader=valid_loader,
            step_fn=ordinary_training_step,
            config=config,
        )
        utils.print_training_result(sequence_parallel_result)
        results.append(sequence_parallel_result)

    if selected in {"combined", "all"}:
        print("# Part 8: Combining manual parallelisms")
        all_parallel_result = train_and_evaluate(
            mode="all_manual_parallelisms",
            model=build_all_parallel_lm_from_state(
                initial_state, tokenizer.vocab_size, config
            ),
            train_loader=train_loader,
            valid_loader=valid_loader,
            step_fn=manual_data_parallel_step,
            config=config,
        )
        utils.print_training_result(all_parallel_result)
        results.append(all_parallel_result)

    if selected == "all":
        print("# Part 9: Systems comparison")
        systems_table = utils.make_parallelism_summary_table(results)
        utils.print_parallelism_summary_table(systems_table)


if __name__ == "__main__":
    main()
