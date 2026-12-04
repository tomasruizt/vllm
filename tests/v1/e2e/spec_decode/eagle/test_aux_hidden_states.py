# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target auxiliary hidden states, as drafters read them, against Transformers.

Aux layer L is the residual stream entering decoder layer L (L = 0 is the
embedding, L = num_hidden_layers the output of the last layer). Targets with
several residual streams (hyper-connections) hand over their mean.
"""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from vllm import SamplingParams
from vllm.config import ModelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
    load_hidden_states,
)
from vllm.platforms import current_platform

PROMPT = "The capital of France is Paris, and the capital of Spain is"


@pytest.mark.parametrize(
    ("model", "engine_kwargs"),
    [
        pytest.param("Qwen/Qwen3-0.6B", {}, id="qwen3"),
        pytest.param(
            "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
            {
                "language_model_only": True,
                # vLLM's QSA top-k needs k >= 512, i.e. all blocks of the prompt.
                "hf_overrides": {"text_config": {"indexer_budget": 2048}},
            },
            id="qwen4_exp",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="NVIDIA Qwen4Exp"
            ),
        ),
    ],
)
def test_aux_hidden_states_match_transformers(
    vllm_runner, tmp_path, model: str, engine_kwargs: dict
) -> None:
    config = AutoConfig.from_pretrained(model)
    ModelConfig._apply_dict_overrides(config, engine_kwargs.get("hf_overrides", {}))
    hf_model = AutoModelForCausalLM.from_pretrained(
        model, config=config, dtype=torch.bfloat16
    )
    num_layers = hf_model.config.num_hidden_layers
    aux_layers = list(range(num_layers + 1))
    with vllm_runner(
        model,
        dtype="bfloat16",
        block_size=None,
        enforce_eager=True,
        gpu_memory_utilization=0.5,
        speculative_config={
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {"eagle_aux_hidden_state_layer_ids": aux_layers}
            },
        },
        kv_transfer_config={
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {"shared_storage_path": str(tmp_path)},
        },
        **engine_kwargs,
    ) as vllm_model:
        token_ids = vllm_model.llm.get_tokenizer()(PROMPT).input_ids
        output = vllm_model.llm.generate(
            {"prompt_token_ids": token_ids}, SamplingParams(max_tokens=1)
        )[0]
    saved = load_hidden_states(output.kv_transfer_params["hidden_states_path"])
    expected: list[torch.Tensor] = _transformers_residual_streams(
        hf_model.cuda(), token_ids
    )
    assert len(expected) == len(aux_layers)
    for layer, actual in zip(aux_layers, saved["hidden_states"].unbind(1)):
        # Per token, bf16 drift stays below 3% through 28 layers, while a
        # wrong tap is off by over 100%.
        diff = actual.float() - expected[layer]
        error = diff.norm(dim=-1) / expected[layer].norm(dim=-1)
        assert error.max() < 0.05, f"aux layer {layer}: relative error {error}"


def _transformers_residual_streams(
    model: PreTrainedModel, token_ids: list[int]
) -> list[torch.Tensor]:
    """The input of every decoder layer and the output of the last one,
    averaged over the residual streams."""
    layers = model.get_decoder().layers
    hidden_size = model.config.get_text_config().hidden_size
    states: list[torch.Tensor] = []

    def record_input(_module, args, kwargs) -> None:
        states.append(args[0] if args else kwargs["hidden_states"])

    def record_output(_module, _args, output) -> None:
        states.append(output[0] if isinstance(output, tuple) else output)

    hooks = [
        layers[0].register_forward_pre_hook(record_input, with_kwargs=True),
        *(layer.register_forward_hook(record_output) for layer in layers),
    ]
    with torch.no_grad():
        model(input_ids=torch.tensor([token_ids], device=model.device))
    for hook in hooks:
        hook.remove()
    return [
        state[0].reshape(len(token_ids), -1, hidden_size).mean(-2).float().cpu()
        for state in states
    ]
