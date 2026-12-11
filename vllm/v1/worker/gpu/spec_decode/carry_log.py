# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate-0 measurement (not for upstream): log, for each decode step, the
drafts and the carry the next block would get, so that both can be compared
offline against the committed tokens. Enabled by VLLM_CARRY_LOG=<path>."""

import json
import os

import torch

from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.carry import TopKCarry


def make_carry_logger(
    vllm_config, mask_token_id: int | None, device: torch.device
) -> "CarryLogger | None":
    path = os.environ.get("VLLM_CARRY_LOG")
    spec = vllm_config.speculative_config
    if not path or spec is None:
        return None
    top_k = int(os.environ.get("VLLM_CARRY_TOP_K", "8"))
    carry = TopKCarry(
        top_k,
        mask_token_id if mask_token_id is not None else -1,
        True,
        vllm_config.scheduler_config.max_num_seqs,
        spec.num_speculative_tokens,
        vllm_config.scheduler_config.max_num_batched_tokens,
        device,
    )
    return CarryLogger(carry, path)


class CarryLogger:
    def __init__(self, carry: TopKCarry, path: str) -> None:
        self.carry = carry
        self.file = open(path, "a")  # noqa: SIM115

    def observe(self, logits: torch.Tensor) -> None:
        self.carry.observe(logits)

    def log(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        n = input_batch.num_reqs
        row_ends = input_batch.cu_num_logits[1 : n + 1]
        token_ids, probs, is_carry = self.carry.block_rows(row_ends, num_rejected[:n])
        last_rows = input_batch.logits_indices[row_ends.long() - 1]
        last_pos = input_batch.positions[last_rows]
        # The new pending token sits right after the last accepted position.
        pending_pos = (last_pos - num_rejected[:n] + 1).tolist()
        rejected = num_rejected[:n].tolist()
        drafts = draft_tokens[:n].tolist()
        top_ids = token_ids.tolist()
        top_probs = probs.half().float().tolist()
        carried = is_carry.tolist()
        for i, req_id in enumerate(input_batch.req_ids[:n]):
            row = {
                "req_id": req_id,
                "pending_pos": pending_pos[i],
                "num_rejected": rejected[i],
                "drafts": drafts[i],
                "is_carry": carried[i],
                "carry_ids": top_ids[i],
                "carry_probs": [[round(p, 4) for p in ps] for ps in top_probs[i]],
            }
            self.file.write(json.dumps(row) + "\n")
        self.file.flush()
