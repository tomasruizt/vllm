# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extracted hidden states of real models against Transformers.

Aux layer L is the residual stream entering decoder layer L (L = 0 is the
embedding, L = num_hidden_layers the output of the last layer), averaged over
the streams of hyper-connection models. Qwen4Exp can instead hand over the
output of the attention HC mixer of layer L (`aux_hidden_state: hc_mix`).
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from tests.utils import create_new_process_for_each_test
from vllm import LLM, SamplingParams

from .test_extraction import get_and_check_output

QWEN4_EXP = "inference-optimization/Qwen3.8-Flash-Next-0.2B-A0.2B"
PROMPT = "The capital of France is Paris, and the capital of Spain is"


@pytest.mark.parametrize(
    ("model", "draft_hf_config", "engine_kwargs"),
    [
        pytest.param("Qwen/Qwen3-0.6B", {}, {}, id="qwen3"),
        pytest.param(
            QWEN4_EXP,
            {"aux_hidden_state": "hc_mean"},
            {"language_model_only": True},
            id="qwen4_exp-hc_mean",
        ),
        pytest.param(
            QWEN4_EXP,
            {"aux_hidden_state": "hc_mix"},
            {"language_model_only": True},
            id="qwen4_exp-hc_mix",
        ),
    ],
)
@create_new_process_for_each_test()
def test_extracted_hidden_states_match_transformers(
    tmp_path, model: str, draft_hf_config: dict, engine_kwargs: dict
):
    hf_model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
    layer_ids = list(range(hf_model.config.get_text_config().num_hidden_layers + 1))
    llm = LLM(
        model=model,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=256,
        # Leave room for the Transformers reference on the same GPU.
        gpu_memory_utilization=0.4,
        speculative_config={
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {
                    "eagle_aux_hidden_state_layer_ids": layer_ids,
                    **draft_hf_config,
                }
            },
        },
        kv_transfer_config={
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {"shared_storage_path": str(tmp_path)},
        },
        **engine_kwargs,
    )
    output = llm.generate([PROMPT], SamplingParams(max_tokens=1, temperature=0.0))[0]
    hidden_size = llm.llm_engine.model_config.get_hidden_size()
    expected_shape = (len(output.prompt_token_ids), len(layer_ids), hidden_size)
    token_ids, hidden_states = get_and_check_output(output, expected_shape)

    tap = draft_hf_config.get("aux_hidden_state", "hc_mean")
    expected = _transformers_aux_states(hf_model.cuda(), token_ids, tap)
    assert_hidden_states_close(hidden_states, torch.stack(expected, dim=1))


def assert_hidden_states_close(
    actual: torch.Tensor, expected: torch.Tensor, rtol: float = 0.05
) -> None:
    """Check the relative error of each token's hidden state, per layer.

    bf16 drift stays below 3%, while a wrong tap is off by 100% or more. Unlike
    check_embeddings_close(), this catches states that differ mostly in scale
    (e.g. Qwen4Exp hc_mean vs hc_mix).
    """
    assert actual.shape == expected.shape
    error = (actual.float() - expected).norm(dim=-1) / expected.norm(dim=-1)
    worst = error.amax(dim=0)
    assert (worst < rtol).all(), f"max relative error per layer: {worst.tolist()}"


def _transformers_aux_states(
    model: PreTrainedModel, token_ids: torch.Tensor, tap: str
) -> list[torch.Tensor]:
    """The reference value of `tap` at every aux layer, at native width."""
    decoder = model.get_decoder()
    hidden_size = model.config.get_text_config().hidden_size
    states: list[torch.Tensor] = []

    def record_input(_module, args, kwargs) -> None:
        states.append(args[0] if args else kwargs["hidden_states"])

    def record_output(_module, _args, output) -> None:
        states.append(output[0] if isinstance(output, tuple) else output)

    if tap == "hc_mix":
        mixers = [layer.attn_hyper_connection for layer in decoder.layers]
        mixers.append(decoder.hyper_connection_mixer)
        hooks = [mixer.register_forward_hook(record_output) for mixer in mixers]
    else:
        first = decoder.layers[0]
        hooks = [first.register_forward_pre_hook(record_input, with_kwargs=True)]
        hooks += [
            layer.register_forward_hook(record_output) for layer in decoder.layers
        ]
    with torch.no_grad():
        model(input_ids=token_ids[None].to(model.device))
    for hook in hooks:
        hook.remove()
    return [
        state[0].reshape(len(token_ids), -1, hidden_size).mean(-2).float().cpu()
        for state in states
    ]
