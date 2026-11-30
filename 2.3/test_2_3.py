#!/usr/bin/env python3
"""Tests for lab 2-3. Usage: python test_2_3.py [todo_number ...]"""

import importlib.util
import sys
from pathlib import Path

import torch

LAB_PATH = Path(__file__).resolve().parent / "lab-2-3-parallelism.py"

VOCAB_SIZE = 23
TOLERANCE = 1e-5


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
        print(
            f"  [FAIL] {name}\n         expected {expected!r}\n         got      {got!r}"
        )
    return ok


def check_raises(name, fn, exc_type, message_substring):
    try:
        fn()
    except exc_type as error:
        if message_substring in str(error):
            print(f"  [PASS] {name}")
            return True
        print(
            f"  [FAIL] {name}\n         expected message containing {message_substring!r}\n         got      {str(error)!r}"
        )
        return False
    except Exception as error:
        print(
            f"  [FAIL] {name}\n         expected {exc_type.__name__}, got {type(error).__name__}: {error}"
        )
        return False
    print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, nothing raised")
    return False


def at_most(got, expected):
    return got <= expected


def make_config(lab, **overrides):
    """A small CPU-only config, so the whole suite runs in seconds."""
    settings = dict(
        device="cpu",
        block_size=8,
        batch_size=4,
        embedding_size=32,
        hidden_size=64,
        num_heads=4,
        num_layers=2,
        num_data_workers=2,
        num_tensor_workers=2,
        num_sequence_workers=2,
        data_parallel_devices=["cpu", "cpu"],
        model_parallel_devices=["cpu", "cpu"],
        tensor_parallel_devices=["cpu", "cpu"],
        sequence_parallel_devices=["cpu", "cpu"],
    )
    settings.update(overrides)
    return lab.utils.Config(**settings)


def second_device():
    """A real second device when the machine has one, so placement checks bite."""
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def device_name(device):
    return str(torch.device(device))


def forward_output_device(module, inputs):
    module.eval()
    with torch.no_grad():
        return device_name(module(inputs).device)


def make_batch(config, seed=0):
    generator = torch.Generator().manual_seed(seed)
    shape = (config.batch_size, config.block_size)
    input_ids = torch.randint(0, VOCAB_SIZE, shape, generator=generator)
    targets = torch.randint(0, VOCAB_SIZE, shape, generator=generator)
    return input_ids, targets


def make_hidden_states(config, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        config.batch_size,
        config.block_size,
        config.embedding_size,
        generator=generator,
    )


def make_initial_state(lab, config):
    lab.utils.set_seed(0)
    return lab.copy_model_state(lab.build_reference_model(VOCAB_SIZE, config))


def max_parameter_difference(left, right):
    max_diff = 0.0
    for left_parameter, right_parameter in zip(left.parameters(), right.parameters()):
        diff = (
            (left_parameter.detach().cpu() - right_parameter.detach().cpu())
            .abs()
            .max()
            .item()
        )
        max_diff = max(max_diff, diff)
    return max_diff


def max_output_difference(reference_module, parallel_module, inputs):
    reference_module.eval()
    parallel_module.eval()
    with torch.no_grad():
        reference_output = reference_module(inputs)
        parallel_output = parallel_module(inputs)
    parallel_output = parallel_output.to(reference_output.device)
    return float((reference_output - parallel_output).abs().max().item())


def parallel_lm_logit_difference(lab, build_fn, config):
    """Largest logit gap between the reference LM and a parallel rebuild of it."""
    initial_state = make_initial_state(lab, config)
    reference_model = lab.build_reference_model_from_state(
        initial_state, VOCAB_SIZE, config
    )
    parallel_model = build_fn(initial_state, VOCAB_SIZE, config)
    input_ids, _ = make_batch(config)
    return max_output_difference(reference_model, parallel_model, input_ids)


def data_parallel_step(lab, config):
    """Run one ordinary step and one data-parallel step from the same weights."""
    initial_state = make_initial_state(lab, config)
    batch = make_batch(config)
    reference_model = lab.build_reference_model_from_state(
        initial_state, VOCAB_SIZE, config
    )
    parallel_model = lab.build_reference_model_from_state(
        initial_state, VOCAB_SIZE, config
    )
    reference_loss = lab.ordinary_training_step(
        reference_model,
        torch.optim.SGD(reference_model.parameters(), lr=0.01),
        batch,
        config,
    )
    parallel_loss = lab.manual_data_parallel_step(
        parallel_model,
        torch.optim.SGD(parallel_model.parameters(), lr=0.01),
        batch,
        config,
    )
    return {
        "reference_loss": reference_loss,
        "parallel_loss": parallel_loss,
        "parameter_difference": max_parameter_difference(
            reference_model, parallel_model
        ),
    }


def data_parallel_loss_gap(lab, config):
    step = data_parallel_step(lab, config)
    return abs(step["parallel_loss"] - step["reference_loss"])


def data_parallel_gradient_devices(lab, config):
    """Where the averaged gradients end up after one data-parallel step."""
    initial_state = make_initial_state(lab, config)
    model = lab.build_reference_model_from_state(initial_state, VOCAB_SIZE, config)
    lab.manual_data_parallel_step(
        model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        make_batch(config),
        config,
    )
    return sorted(
        {
            device_name(parameter.grad.device)
            for parameter in model.parameters()
            if parameter.grad is not None
        }
    )


def todo_1(lab):
    """TODO 1: manual_data_parallel_step"""
    config = make_config(lab)
    wide = make_config(
        lab, batch_size=8, num_data_workers=4, data_parallel_devices=["cpu"] * 4
    )
    split = make_config(lab, data_parallel_devices=["cpu", second_device()])
    return [
        check(
            "Test that manual_data_parallel_step with two workers updates the parameters exactly like ordinary_training_step",
            lambda: data_parallel_step(lab, config)["parameter_difference"],
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that manual_data_parallel_step with two workers returns the loss of the full batch",
            lambda: data_parallel_loss_gap(lab, config),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that manual_data_parallel_step with more workers still updates the parameters exactly like ordinary_training_step",
            lambda: data_parallel_step(lab, wide)["parameter_difference"],
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that manual_data_parallel_step with more workers still returns the loss of the full batch",
            lambda: data_parallel_loss_gap(lab, wide),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that manual_data_parallel_step puts the averaged gradients on the main model's device",
            lambda: data_parallel_gradient_devices(lab, split),
            [device_name(split.device)],
        ),
    ]


def stage_parameter_count(lab, config, stage):
    model = lab.ModelParallelTransformerLM(VOCAB_SIZE, config)
    modules = {
        0: [
            model.stage0_token_embedding,
            model.stage0_position_embedding,
            model.stage0_block,
        ],
        1: [model.stage1_block, model.stage1_ln, model.stage1_lm_head],
    }[stage]
    return sum(lab.utils.count_parameters(module) for module in modules)


def model_parallel_logits_device(lab, config):
    model = lab.ModelParallelTransformerLM(VOCAB_SIZE, config)
    input_ids, _ = make_batch(config)
    return forward_output_device(model, input_ids)


def todo_2(lab):
    """TODO 2: ModelParallelTransformerLM and build_model_parallel_lm_from_state"""
    config = make_config(lab)
    split = make_config(lab, model_parallel_devices=["cpu", second_device()])
    reference = lab.build_reference_model(VOCAB_SIZE, config)
    stage0_reference = (
        lab.utils.count_parameters(reference.token_embedding)
        + lab.utils.count_parameters(reference.position_embedding)
        + lab.utils.count_parameters(reference.blocks[0])
    )
    stage1_reference = (
        lab.utils.count_parameters(reference.blocks[1])
        + lab.utils.count_parameters(reference.ln)
        + lab.utils.count_parameters(reference.lm_head)
    )
    return [
        check(
            "Test that stage 0 of ModelParallelTransformerLM holds the parameters of the embeddings and the first block",
            lambda: stage_parameter_count(lab, config, 0),
            stage0_reference,
        ),
        check(
            "Test that stage 1 of ModelParallelTransformerLM holds the parameters of the second block, the final layer norm and the LM head",
            lambda: stage_parameter_count(lab, config, 1),
            stage1_reference,
        ),
        check(
            "Test that the model built by build_model_parallel_lm_from_state returns the same logits as the reference model",
            lambda: parallel_lm_logit_difference(
                lab, lab.build_model_parallel_lm_from_state, config
            ),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that ModelParallelTransformerLM.forward returns the logits on the device of stage 1",
            lambda: model_parallel_logits_device(lab, split),
            device_name(split.model_parallel_devices[1]),
        ),
    ]


def tensor_parallel_mlp(lab, config):
    lab.utils.set_seed(0)
    reference = torch.nn.Sequential(
        torch.nn.Linear(config.embedding_size, config.hidden_size),
        torch.nn.GELU(),
        torch.nn.Linear(config.hidden_size, config.embedding_size),
    )
    parallel = lab.TensorParallelMLP(config.embedding_size, config.hidden_size, config)
    lab.copy_mlp_weights_to_tensor_parallel(reference, parallel, config)
    return reference, parallel


def tensor_parallel_mlp_shapes(lab, config):
    _, parallel = tensor_parallel_mlp(lab, config)
    return [len(parallel.up_layers), tuple(parallel.up_layers[0].weight.shape)]


def tensor_parallel_mlp_difference(lab, config):
    reference, parallel = tensor_parallel_mlp(lab, config)
    return max_output_difference(reference, parallel, make_hidden_states(config))


def tensor_parallel_output_devices(lab, config, output_device):
    lab.utils.set_seed(0)
    attention = lab.TensorParallelAttention(
        config.embedding_size, config.num_heads, config, output_device
    )
    mlp = lab.TensorParallelMLP(
        config.embedding_size, config.hidden_size, config, output_device
    )
    hidden_states = make_hidden_states(config)
    return [
        forward_output_device(attention, hidden_states),
        forward_output_device(mlp, hidden_states),
    ]


def todo_3(lab):
    """TODO 3: tensor-parallel MLP"""
    config = make_config(lab)
    wide = make_config(lab, num_tensor_workers=4, tensor_parallel_devices=["cpu"] * 4)
    output_device = second_device()
    return [
        check(
            "Test that TensorParallelMLP has one up-projection layer per worker, each holding an equal share of the hidden units",
            lambda: tensor_parallel_mlp_shapes(lab, config),
            [2, (config.hidden_size // 2, config.embedding_size)],
        ),
        check(
            "Test that TensorParallelMLP, after copying the weights in, returns the same output as the ordinary MLP",
            lambda: tensor_parallel_mlp_difference(lab, config),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that the model built by build_tensor_parallel_lm_from_state returns the same logits as the reference model",
            lambda: parallel_lm_logit_difference(
                lab, lab.build_tensor_parallel_lm_from_state, config
            ),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that the model built by build_tensor_parallel_lm_from_state with more workers still returns the reference logits",
            lambda: parallel_lm_logit_difference(
                lab, lab.build_tensor_parallel_lm_from_state, wide
            ),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that TensorParallelAttention and TensorParallelMLP return their summed outputs on output_device",
            lambda: tensor_parallel_output_devices(lab, config, output_device),
            [device_name(output_device)] * 2,
        ),
    ]


def sequence_parallel_layer_norm(lab, config):
    lab.utils.set_seed(0)
    reference = torch.nn.LayerNorm(config.embedding_size)
    reference.weight.data.copy_(torch.randn(config.embedding_size))
    reference.bias.data.copy_(torch.randn(config.embedding_size))
    parallel = lab.SequenceParallelLayerNorm(config.embedding_size, config)
    lab.copy_layer_norm_to_sequence_parallel(reference, parallel)
    return reference, parallel


def sequence_parallel_layer_norm_difference(lab, config):
    reference, parallel = sequence_parallel_layer_norm(lab, config)
    return max_output_difference(reference, parallel, make_hidden_states(config))


def sequence_parallel_layer_norm_shape(lab, config):
    _, parallel = sequence_parallel_layer_norm(lab, config)
    with torch.no_grad():
        return tuple(parallel(make_hidden_states(config)).shape)


def sequence_parallel_layer_norm_device(lab, config, output_device):
    lab.utils.set_seed(0)
    parallel = lab.SequenceParallelLayerNorm(
        config.embedding_size, config, output_device
    )
    return forward_output_device(parallel, make_hidden_states(config))


def todo_4(lab):
    """TODO 4: SequenceParallelLayerNorm"""
    config = make_config(lab)
    wide = make_config(
        lab, num_sequence_workers=4, sequence_parallel_devices=["cpu"] * 4
    )
    output_device = second_device()
    return [
        check(
            "Test that SequenceParallelLayerNorm has one layer-norm copy per sequence worker",
            lambda: len(sequence_parallel_layer_norm(lab, config)[1].layer_norms),
            2,
        ),
        check(
            "Test that SequenceParallelLayerNorm, after copying the weights in, returns the same output as an ordinary LayerNorm",
            lambda: sequence_parallel_layer_norm_difference(lab, config),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that SequenceParallelLayerNorm.forward returns a tensor of the same shape as its input",
            lambda: sequence_parallel_layer_norm_shape(lab, config),
            (config.batch_size, config.block_size, config.embedding_size),
        ),
        check(
            "Test that SequenceParallelLayerNorm with more sequence workers still matches an ordinary LayerNorm",
            lambda: sequence_parallel_layer_norm_difference(lab, wide),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that the model built by build_sequence_parallel_lm_from_state returns the same logits as the reference model",
            lambda: parallel_lm_logit_difference(
                lab, lab.build_sequence_parallel_lm_from_state, config
            ),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that SequenceParallelLayerNorm returns the gathered output on output_device",
            lambda: sequence_parallel_layer_norm_device(lab, config, output_device),
            device_name(output_device),
        ),
    ]


def all_parallel_module_types(lab, config):
    model = lab.AllParallelTransformerLM(VOCAB_SIZE, config)
    return [
        type(model.stage0_block).__name__,
        type(model.stage1_block).__name__,
        type(model.stage1_ln).__name__,
    ]


def all_parallel_logits_device(lab, config):
    model = lab.AllParallelTransformerLM(VOCAB_SIZE, config)
    input_ids, _ = make_batch(config)
    return forward_output_device(model, input_ids)


def todo_5(lab):
    """TODO 5: AllParallelTransformerLM"""
    config = make_config(lab)
    split = make_config(lab, model_parallel_devices=["cpu", second_device()])
    return [
        check(
            "Test that AllParallelTransformerLM uses TensorSequenceParallelTransformerBlock in both stages and SequenceParallelLayerNorm as the final norm",
            lambda: all_parallel_module_types(lab, config),
            [
                "TensorSequenceParallelTransformerBlock",
                "TensorSequenceParallelTransformerBlock",
                "SequenceParallelLayerNorm",
            ],
        ),
        check(
            "Test that the model built by build_all_parallel_lm_from_state returns the same logits as the reference model",
            lambda: parallel_lm_logit_difference(
                lab, lab.build_all_parallel_lm_from_state, config
            ),
            TOLERANCE,
            at_most,
        ),
        check(
            "Test that AllParallelTransformerLM.forward returns the logits on the device of stage 1",
            lambda: all_parallel_logits_device(lab, split),
            device_name(split.model_parallel_devices[1]),
        ),
    ]


TODOS = {
    1: ("data parallelism", todo_1),
    2: ("model parallelism", todo_2),
    3: ("tensor parallelism", todo_3),
    4: ("sequence parallelism", todo_4),
    5: ("all parallelisms combined", todo_5),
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
