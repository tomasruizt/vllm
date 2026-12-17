# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp auxiliary hidden states, as drafters read them, against Transformers.

`hc_mean` at layer L is the residual entering decoder layer L, averaged over the
hyper-connection streams (L = num_hidden_layers is the last layer's output).
`hc_mix` at layer L is the output of layer L's attention HC mixer (the final HC
mixer for L = num_hidden_layers). A wrong tap costs DFlash2 most of its
acceptance length, so check both against the reference implementation.
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
    load_hidden_states,
)
from vllm.platforms import current_platform

MODEL = "inference-optimization/Qwen3.8-Flash-Next-0.2B-A0.2B"
PROMPT = "The capital of France is Paris, and the capital of Spain is"

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Qwen4Exp aux capture is GPU-only"
)


@pytest.mark.parametrize("tap", ["hc_mean", "hc_mix"])
def test_aux_hidden_states_match_transformers(vllm_runner, tmp_path, tap: str):
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    aux_layers = list(range(hf_model.config.get_text_config().num_hidden_layers + 1))
    draft_hf_config = {
        "eagle_aux_hidden_state_layer_ids": aux_layers,
        "aux_hidden_state": tap,
    }
    with vllm_runner(
        MODEL,
        dtype="bfloat16",
        block_size=None,
        enforce_eager=True,
        gpu_memory_utilization=0.5,
        language_model_only=True,
        speculative_config={
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {"hf_config": draft_hf_config},
        },
        kv_transfer_config={
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {"shared_storage_path": str(tmp_path)},
        },
    ) as vllm_model:
        token_ids = vllm_model.llm.get_tokenizer()(PROMPT).input_ids
        output = vllm_model.llm.generate(
            {"prompt_token_ids": token_ids}, SamplingParams(max_tokens=1)
        )[0]
    saved = load_hidden_states(output.kv_transfer_params["hidden_states_path"])
    expected = _transformers_aux_states(hf_model.cuda(), token_ids, tap)
    assert len(expected) == len(aux_layers)
    for layer, actual in zip(aux_layers, saved["hidden_states"].unbind(1)):
        # Per token, bf16 drift stays within a few percent, while a wrong tap
        # is off by far more.
        diff = actual.float() - expected[layer]
        error = diff.norm(dim=-1) / expected[layer].norm(dim=-1)
        assert error.max() < 0.05, f"{tap} layer {layer}: relative error {error}"


def _transformers_aux_states(
    model: PreTrainedModel, token_ids: list[int], tap: str
) -> list[torch.Tensor]:
    """The reference value of `tap` at every aux layer, at native width."""
    decoder = model.get_decoder()
    hidden_size = model.config.get_text_config().hidden_size
    states: list[torch.Tensor] = []

    def record_input(_module, args, kwargs) -> None:
        states.append(args[0] if args else kwargs["hidden_states"])

    def record_output(_module, _args, output) -> None:
        states.append(output[0] if isinstance(output, tuple) else output)

    if tap == "hc_mean":
        first = decoder.layers[0]
        hooks = [first.register_forward_pre_hook(record_input, with_kwargs=True)]
        hooks += [
            layer.register_forward_hook(record_output) for layer in decoder.layers
        ]
    else:
        mixers = [layer.attn_hyper_connection for layer in decoder.layers]
        mixers.append(decoder.hyper_connection_mixer)
        hooks = [mixer.register_forward_hook(record_output) for mixer in mixers]
    with torch.no_grad():
        model(input_ids=torch.tensor([token_ids], device=model.device))
    for hook in hooks:
        hook.remove()
    return [
        state[0].reshape(len(token_ids), -1, hidden_size).mean(-2).float().cpu()
        for state in states
    ]
