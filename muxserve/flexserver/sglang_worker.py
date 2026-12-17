"""The SGLang engine for the original MuxServe runtime.

This file replaces what MuxServe-vLLM did inside one P/D rank and nothing else:

  * PipeWorker + MuxServe's vLLM LLaMA (flexserver/models/llama.py)
      -> SGLang's model for the checkpoint (LlamaForCausalLM for the LLaMA family), built
         by SGLang's own ModelRunner; muxserve/models/<family>.py says where its parts are;
  * vLLM's head-wise PagedAttention (layers/attention.py, MuxServe branch)
      -> HeadwiseAttention below. The K/V store and the decode attention are
         MuxServe-vLLM's own head-wise ops (sglang.kernels.ops.attention.headwise
         in the SGLang fork), called as PagedAttention.forward calls them, on the
         KV pool the original FlexStore hands out (only those kernels read that
         layout). The prompt attention is SGLang's
         default for this GPU: FlashInfer's ragged causal prefill, as
         SGLang's FlashInferAttnBackend runs a prompt without a cached prefix;
  * GreedySampler (flexserver/sampler.py) -> greedy_sample below, same steps;
  * model_loader.load_from_server -> FlexStoreModelLoader below: the same
    FlexStore "weight" request and the same rebuild_cuda_tensor of each
    parameter, mapped into SGLang's model.

Everything SGLang decides is left to SGLang: its ServerArgs get only what the
original's command line fixes (the model, the TP size, the per-batch token
limit as SGLang's chunked prefill size, ports) and are resolved
by SGLang for this machine. The CUDA-graph configuration (decode FULL graphs at
SGLang's batch sizes, prefill BREAKABLE graphs at SGLang's token buckets), the
attention backend and the TP all-reduce are read from that resolution. A prefill
rank uses only the prefill graphs and a decode rank only the decode graphs,
SGLang's own rule for disaggregated prefill/decode servers.

Everything around it -- the C++ batch scheduler, FlexStore KV allocation, the
shared-memory step protocol, the TP broadcast of each step, ADBS -- is the
original code, unchanged (sglang_runtime.py ports LLMRuntime line by line).
"""
from __future__ import annotations

import contextlib
import itertools
import os
import time
from types import SimpleNamespace
from typing import List

import numpy as np
import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from muxserve.logger import get_logger
from muxserve.models import family_of

logger = get_logger()

# MuxServe's longest request, prompt plus output: its workloads keep to 2048 tokens
# (workload_utils drops longer ones) and its HTTP entry refuses longer ones (MAX_CONTEXT_TOKENS).
# The decode CUDA graphs are captured for this context, not for the model's own limit: the
# head-wise decode kernel keeps 4 bytes of shared memory per context token, and Llama 3.x's
# 131072 tokens (512 KB) do not fit in an A100 block (163 KB).
MAX_REQUEST_TOKENS = 2048


class InputMetadata:
    """The fields of vLLM 0.2.0's InputMetadata that MuxServe's head-wise path
    reads (slot_mapping [tokens, layers, heads], block_tables [layers, tokens,
    heads, blocks]); the counts are computed exactly as vLLM does."""

    def __init__(self, prompt_lens: List[int], slot_mapping: torch.Tensor,
                 context_lens: torch.Tensor, max_context_len: int,
                 block_tables: torch.Tensor) -> None:
        if slot_mapping.ndim != 3:
            raise RuntimeError("MuxServe's head-wise slot mapping is "
                               "[tokens, layers, heads]")
        self.prompt_lens = prompt_lens
        self.slot_mapping = slot_mapping
        self.context_lens = context_lens
        self.max_context_len = max_context_len
        self.block_tables = block_tables
        self.num_prompts = len(prompt_lens)
        self.num_prompt_tokens = sum(prompt_lens)
        self.num_generation_tokens = context_lens.shape[0]
        self.num_valid_tokens = slot_mapping.shape[0]
        # Qwen3.5's linear-attention state slot of each request (sglang_runtime.pipeline_step) and,
        # for a captured decode batch, its one-token query offsets.
        self.state_slots = None
        self.query_start_loc = None
        assert self.block_tables.shape[1] == self.num_generation_tokens
        assert context_lens.shape[0] == self.num_generation_tokens


class RaggedPrefill:
    """SGLang's default prompt attention on this GPU (FlashInferAttnBackend,
    extend without a cached prefix): one FlashInfer ragged prefill wrapper on
    SGLang's workspace size, planned once per step from the prompt lengths
    (qo_indptr = kv_indptr, as SGLang plans it) and run causally per layer."""

    def __init__(self, num_qo_heads: int, num_kv_heads: int, head_dim: int,
                 dtype: torch.dtype, device: torch.device) -> None:
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper
        from sglang.srt.environ import envs
        self.workspace = torch.empty(envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                                     dtype=torch.uint8, device=device)
        self.wrapper = BatchPrefillWithRaggedKVCacheWrapper(self.workspace, "NHD",
                                                            backend="auto")
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

    def plan(self, prompt_lens: List[int]) -> None:
        lens = torch.tensor(prompt_lens, dtype=torch.int32, device=self.device)
        qo_indptr = torch.zeros(len(prompt_lens) + 1, dtype=torch.int32,
                                device=self.device)
        qo_indptr[1:] = torch.cumsum(lens, dim=0)
        self.wrapper.begin_forward(qo_indptr, qo_indptr, self.num_qo_heads,
                                   self.num_kv_heads, self.head_dim,
                                   q_data_type=self.dtype)

    def run(self, q, k, v, scale: float, logits_soft_cap: float) -> torch.Tensor:
        return self.wrapper.forward(q, k, v, causal=True, sm_scale=scale,
                                    logits_soft_cap=logits_soft_cap)


class HeadwiseAttention:
    """MuxServe-vLLM's PagedAttention.forward, head-wise branch, as an SGLang
    attention backend (RadixAttention calls forward with SGLang's q/k/v)."""

    # Qwen3-MoE asks the backend's KV pool whether RoPE may also write the K/V into it
    # (models/utils.py enable_fused_set_kv_buffer: pool.dtype bfloat16). There is no SGLang pool
    # here; this answer is "no", so forward() stores the K/V as for the other models.
    token_to_kv_pool = SimpleNamespace(dtype=None)

    def __init__(self, key_cache: torch.Tensor, value_cache: torch.Tensor,
                 num_heads: int, num_kv_heads: int,
                 prefill: RaggedPrefill = None, linear=None) -> None:
        from sglang.kernels.ops.attention import headwise
        self.ops = headwise
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.block_size = value_cache.shape[-1]
        self.prefill = prefill
        # The linear-attention layers' backend (Qwen3.5; linear_attention below), else None.
        self.linear = linear
        # PagedAttention.__init__: head_mapping, built once.
        self.head_mapping = torch.repeat_interleave(
            torch.arange(num_kv_heads, dtype=torch.int32, device=key_cache.device),
            num_heads // num_kv_heads)

    def forward(self, q=None, k=None, v=None, layer=None, forward_batch=None,
                save_kv_cache=True, **kwargs):
        if "mixed_qkv" in kwargs:  # a linear-attention layer (RadixLinearAttention)
            return self.linear.forward(layer, forward_batch, **kwargs)
        if kwargs or not save_kv_cache:
            raise RuntimeError(f"Unsupported attention options {sorted(kwargs)}")
        meta: InputMetadata = forward_batch.input_metadata
        num_heads, num_kv_heads = layer.tp_q_head_num, layer.tp_k_head_num
        head_size = layer.head_dim
        query = q.view(-1, num_heads, head_size)
        key = k.view(-1, num_kv_heads, head_size)
        value = v.view(-1, num_kv_heads, head_size)
        output = torch.empty_like(query)

        # Prompt run: SGLang's default prompt attention (FlashInfer ragged).
        num_prompt_tokens = meta.num_prompt_tokens
        if num_prompt_tokens > 0:
            assert meta.num_generation_tokens == 0
            output[:num_prompt_tokens] = self.prefill.run(
                query[:num_prompt_tokens].contiguous(), key[:num_prompt_tokens],
                value[:num_prompt_tokens], layer.scaling, layer.logit_cap)

        # Store this step's K/V in the head-wise blocks FlexStore allocated.
        num_valid_tokens = meta.num_valid_tokens
        if num_valid_tokens > 0:
            self.ops.headwise_reshape_and_cache(
                key[:num_valid_tokens], value[:num_valid_tokens], self.key_cache,
                self.value_cache, meta.slot_mapping[:, layer.layer_id, :])

        # Decoding run: the head-wise single-query kernel over the block table.
        if meta.num_generation_tokens > 0:
            assert num_prompt_tokens == 0
            self.ops.single_query_cached_kv_headwise_attention(
                output[num_prompt_tokens:num_valid_tokens],
                query[num_prompt_tokens:num_valid_tokens], self.key_cache,
                self.value_cache, self.head_mapping, layer.scaling,
                meta.block_tables[layer.layer_id], meta.context_lens,
                self.block_size, meta.max_context_len, None)

        return output.view(-1, num_heads * head_size)

    def scratch(self, key_cache, value_cache, num_heads, num_kv_heads):
        """The same attention on other pools (_scratch_attention)."""
        return HeadwiseAttention(key_cache, value_cache, num_heads, num_kv_heads, self.prefill,
                                 None if self.linear is None else self.linear.scratch())


class _ForwardBatch:
    """What SGLang's layers read from a forward batch on this path."""

    def __init__(self, forward_mode, input_metadata: InputMetadata):
        self.forward_mode = forward_mode
        self.input_metadata = input_metadata
        self.mha_return_lse = False
        # SGLang ForwardBatch's default (no context parallelism). Qwen3-MoE's LayerCommunicator
        # reads it (should_use_reduce_scatter); LLaMA's layers never do.
        self.attn_cp_metadata = None
        # SGLang ForwardBatch's default (no two-batch overlap: tbo_split_seq_index None).
        # Qwen3-MoE's model forward (Qwen2MoeModel.forward) reads it.
        self.can_run_tbo = False


def _scratch_attention(attention: HeadwiseAttention, num_heads: int,
                       num_kv_heads: int) -> HeadwiseAttention:
    """A one-block pool of the real layout: capture warm-ups run for real and
    write K/V, so they write here instead of into FlexStore's pool."""
    key = attention.key_cache
    value = attention.value_cache
    return attention.scratch(key.new_zeros((1, *key.shape[1:])),
                             value.new_zeros((1, *value.shape[1:])),
                             num_heads, num_kv_heads)


class TritonPrefill:
    """SGLang's Triton prompt-attention plan (TritonAttnBackend.init_forward_metadata, extend
    without a cached prefix): the query offsets, an empty prefix, the longest prompt."""

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def plan(self, prompt_lens: List[int]) -> None:
        lens = torch.tensor(prompt_lens, dtype=torch.int32, device=self.device)
        self.qo_indptr = torch.zeros(len(prompt_lens) + 1, dtype=torch.int32, device=self.device)
        self.qo_indptr[1:] = torch.cumsum(lens, dim=0)
        self.kv_indptr = torch.zeros_like(self.qo_indptr)
        self.kv_indices = torch.empty(0, dtype=torch.int64, device=self.device)
        self.max_len = max(prompt_lens)
        self.prompt_lens = prompt_lens


def triton_decode_splits(model_config, tensor_parallel_size: int, gpu_id: int) -> SimpleNamespace:
    """TritonAttnBackend's decode split settings (its __init__), what its get_num_kv_splits
    reads."""
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.utils import get_bool_env_var, get_device_core_count, get_int_env_var
    kernel = get_exec().kernel
    splits = SimpleNamespace(
        num_head=model_config.get_max_num_attention_heads() // tensor_parallel_size,
        num_kv_head=model_config.get_num_kv_heads(tensor_parallel_size),
        device_core_count=get_device_core_count(gpu_id),
        static_kv_splits=get_bool_env_var("SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS", "false"),
        max_kv_splits=kernel.triton_attention_num_kv_splits,
        enable_deterministic=get_exec().deterministic.enable_deterministic_inference,
        split_tile_size=kernel.triton_attention_split_tile_size)
    if splits.enable_deterministic:
        splits.split_tile_size = get_int_env_var("SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE", 256)
        splits.static_kv_splits = False
    if splits.split_tile_size is not None:
        splits.max_kv_splits = (model_config.context_len + splits.split_tile_size - 1
                                ) // splits.split_tile_size
    return splits


class TritonAttention(HeadwiseAttention):
    """SGLang's Triton attention (TritonAttnBackend: extend without a cached prefix, and decode),
    the backend SGLang resolves for gpt-oss and Gemma 4 on this GPU, on FlexStore's blocks. A
    block holds one (layer, KV head) x 32 tokens, as for the head-wise path; here a block's rows
    are token-major, so the pool read as [blocks x 32, head size] is a token-indexed K (V)
    buffer and slot = block x 32 + offset is its row. The decode kernel runs once per KV head, on
    that head's query group and rows; a layer with a smaller head size (Gemma 4's sliding layers)
    uses the first columns of a row."""

    def __init__(self, key_cache, value_cache, num_heads, num_kv_heads, prefill: TritonPrefill,
                 first_layer, splits: SimpleNamespace, linear=None) -> None:
        super().__init__(key_cache, value_cache, num_heads, num_kv_heads, prefill, linear)
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
        from sglang.srt.layers.attention.triton_backend import (TritonAttnBackend,
                                                                logit_capping_mod)
        self.decode_attention_fwd = decode_attention_fwd
        self.extend_attention_fwd = extend_attention_fwd
        self.get_num_kv_splits = TritonAttnBackend.get_num_kv_splits
        self.logit_capping_mod = logit_capping_mod
        head_size = value_cache.shape[1]
        self.k_rows = key_cache.view(-1, head_size)
        self.v_rows = value_cache.view(-1, head_size)
        self.first_layer = first_layer
        self.splits = splits
        self.num_kv_splits = None

    def scratch(self, key_cache, value_cache, num_heads, num_kv_heads):
        return TritonAttention(key_cache, value_cache, num_heads, num_kv_heads, self.prefill,
                               self.first_layer, self.splits,
                               None if self.linear is None else self.linear.scratch())

    def forward(self, q=None, k=None, v=None, layer=None, forward_batch=None,
                save_kv_cache=True, **kwargs):
        if "mixed_qkv" in kwargs:
            return self.linear.forward(layer, forward_batch, **kwargs)
        sinks = kwargs.pop("sinks", None)  # gpt-oss
        if kwargs:
            raise RuntimeError(f"Unsupported attention options {sorted(kwargs)}")
        meta: InputMetadata = forward_batch.input_metadata
        num_heads, num_kv_heads = layer.tp_q_head_num, layer.tp_k_head_num
        dk, dv = layer.qk_head_dim, layer.v_head_dim
        k_rows, v_rows = self.k_rows[:, :dk], self.v_rows[:, :dv]
        # This layer's rows of this step's tokens; Gemma 4's KV-shared layers carry the layer id
        # of the layer whose K/V they read.
        slots = meta.slot_mapping[:, layer.layer_id, :num_kv_heads]
        if save_kv_cache and k is not None:
            num_valid_tokens = meta.num_valid_tokens
            k_rows[slots] = k.view(-1, num_kv_heads, dk)[:num_valid_tokens]
            v_rows[slots] = v.view(-1, num_kv_heads, dv)[:num_valid_tokens]
        # Padded rows stay zero: they go on through the MoE router (gpt-oss).
        output = q.new_zeros((q.shape[0], num_heads * dv))
        logit_cap = self.logit_capping_mod(layer.logit_capping_method, layer.logit_cap)
        window = layer.sliding_window_size
        window = window if window is not None and window > -1 else -1

        num_prompt_tokens = meta.num_prompt_tokens
        if num_prompt_tokens > 0:
            assert meta.num_generation_tokens == 0
            tokens = num_prompt_tokens
            if k is None:  # a KV-shared layer: the K/V its source layer stored in this step
                k, v = k_rows[slots[:tokens]], v_rows[slots[:tokens]]
            plan = self.prefill
            self.extend_attention_fwd(
                q[:tokens].view(tokens, num_heads, dk),
                k.view(-1, num_kv_heads, dk)[:tokens].contiguous(),
                v.view(-1, num_kv_heads, dv)[:tokens].contiguous(),
                output[:tokens].view(tokens, num_heads, dv),
                k_rows.unsqueeze(1), v_rows.unsqueeze(1),  # no cached prefix: never read
                plan.qo_indptr, plan.kv_indptr, plan.kv_indices, None, True, None,
                plan.max_len, 1.0, 1.0, layer.scaling, logit_cap=logit_cap,
                sliding_window_size=window, sinks=sinks, window_kv_offsets=None,
                xai_temperature_len=layer.xai_temperature_len, page_size=1,
                extend_seq_lens_cpu=plan.prompt_lens)

        bs = meta.num_generation_tokens
        if bs > 0:
            assert num_prompt_tokens == 0
            device = q.device
            context_lens = meta.context_lens
            if layer is self.first_layer:  # once per step, from the full lengths, as SGLang does
                self.num_kv_splits = torch.empty((bs, ), dtype=torch.int32, device=device)
                self.get_num_kv_splits(self.splits, self.num_kv_splits, context_lens)
            # The tokens each request attends to (the last `window` ones in a sliding layer, as
            # update_sliding_window_buffer) and their rows, packed as SGLang's kv_indptr /
            # kv_indices; fixed shapes, so a CUDA graph captures it.
            lens = context_lens.long()
            if window > -1:
                lens = torch.clamp(lens, max=window)
            starts = context_lens.long() - lens
            kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
            kv_indptr[1:] = torch.cumsum(lens, dim=0)
            tables = meta.block_tables[layer.layer_id]  # [requests, KV heads, blocks]
            num_blocks = tables.shape[-1]
            offsets = torch.arange(num_blocks * self.block_size, device=device)
            tokens = starts[:, None] + offsets[None, :]
            blocks = torch.clamp(tokens // self.block_size, max=num_blocks - 1)
            unused = bs * offsets.shape[0]
            destinations = torch.where(offsets[None, :] < lens[:, None],
                                       kv_indptr[:-1, None].long() + offsets[None, :], unused)
            query = q[:bs].view(bs, num_heads, dk)
            out = output[:bs].view(bs, num_heads, dv)
            group = num_heads // num_kv_heads
            for head in range(num_kv_heads):
                rows = (tables[:, head, :].long().gather(1, blocks) * self.block_size
                        + tokens % self.block_size)
                kv_indices = torch.zeros(unused + 1, dtype=torch.int64, device=device)
                kv_indices.scatter_(0, destinations.flatten(), rows.flatten())
                heads = slice(head * group, (head + 1) * group)
                self.decode_attention_fwd(
                    query[:, heads], k_rows.unsqueeze(1), v_rows.unsqueeze(1), out[:, heads],
                    kv_indptr, kv_indices,
                    torch.empty((bs, group, self.splits.max_kv_splits, dv), dtype=torch.float32,
                                device=device),
                    torch.empty((bs, group, self.splits.max_kv_splits), dtype=torch.float32,
                                device=device),
                    self.num_kv_splits, self.splits.max_kv_splits, layer.scaling, 1.0, 1.0,
                    logit_cap=logit_cap, sinks=None if sinks is None else sinks[heads],
                    xai_temperature_len=layer.xai_temperature_len, enable_lean=False)
        return output


def linear_attention(states: List[torch.Tensor], layer_ids: List[int]):
    """SGLang's GDN linear-attention backend (GDNAttnBackend.forward_extend / forward_decode with
    the kernels SGLang resolves) on the state FlexStore keeps: `states` = [conv window, recurrent
    state], each [linear layers, slots, ...], `layer_ids` the layer id of each linear layer."""
    from sglang.srt.layers.attention.linear.gdn_backend import (GDNAttnBackend,
                                                                GDNKernelDispatcher)
    from sglang.srt.layers.attention.linear.utils import resolve_linear_attn_backends
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

    class LinearAttention(GDNAttnBackend):

        def __init__(self, states, layer_ids):
            # Not GDNAttnBackend.__init__ (it builds on SGLang's model runner and pools): only what
            # forward_extend / forward_decode read. On this GPU (A100) SGLang has no FlashInfer
            # prefill default for GDN (flashinfer_gdn_prefill_default), so none is passed.
            self.states = states
            self.layer_ids = layer_ids
            self.index = {layer_id: i for i, layer_id in enumerate(layer_ids)}
            backends = resolve_linear_attn_backends()
            self.kernel_dispatcher = GDNKernelDispatcher(backends.decode, backends.prefill,
                                                         backends.verify)
            self.mis_metadata = None
            self.req_to_token_pool = self  # mamba2_layer_cache below
            self.forward_metadata = None
            self.meta = None

        def mamba2_layer_cache(self, layer_id):
            conv, temporal = (state[self.index[layer_id]] for state in self.states)
            return SimpleNamespace(conv=[conv], temporal=temporal, replayssm_d=None,
                                   replayssm_k=None, replayssm_g=None, replayssm_rawv=None)

        def scratch(self):
            return LinearAttention([state.new_zeros((state.shape[0], 1, *state.shape[2:]))
                                    for state in self.states], self.layer_ids)

        def prepare(self, meta, forward_mode, rows: int, decode: bool):
            """This step's metadata, once per step: each request's slot and query offsets."""
            slots = meta.state_slots
            device = slots.device
            if decode:
                if slots.shape[0] < rows:  # eager: the batch is padded to a multiple of 8
                    slots = torch.nn.functional.pad(slots, (0, rows - slots.shape[0]),
                                                    value=-1)  # SGLang's PAD_SLOT_ID: skipped
                query_start_loc = meta.query_start_loc
                if query_start_loc is None:
                    query_start_loc = torch.arange(rows + 1, dtype=torch.int32, device=device)
                batch_size = rows
            else:
                lens = torch.tensor(meta.prompt_lens, dtype=torch.int32, device=device)
                query_start_loc = torch.zeros(len(meta.prompt_lens) + 1, dtype=torch.int32,
                                              device=device)
                query_start_loc[1:] = torch.cumsum(lens, dim=0)
                batch_size = len(meta.prompt_lens)
            self.forward_metadata = ForwardMetadata(query_start_loc=query_start_loc,
                                                    mamba_cache_indices=slots)
            self.batch = SimpleNamespace(
                forward_mode=forward_mode, batch_size=batch_size, mamba_track_mask=None,
                extend_prefix_lens=torch.zeros(batch_size, dtype=torch.int32, device=device),
                extend_seq_lens_cpu=meta.prompt_lens, spec_info=None)
            self.meta = meta

        def forward(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            meta = forward_batch.input_metadata
            decode = forward_batch.forward_mode.is_decode()
            rows = (mixed_qkv[0] if isinstance(mixed_qkv, tuple) else mixed_qkv).shape[0]
            if meta is not self.meta:
                self.prepare(meta, forward_batch.forward_mode, rows, decode)
            if decode:
                return self.forward_decode(layer, self.batch, mixed_qkv, a, b, **kwargs)
            # A prompt starts from a cleared state (SGLang clears a slot when it hands it out).
            slots = self.forward_metadata.mamba_cache_indices
            for state in self.states:
                state[self.index[layer.layer_id]][slots] = 0
            tokens = meta.num_prompt_tokens
            if rows > tokens and "linear_attn_output" not in kwargs:
                # Eager: the batch is padded to a multiple of 8. Run the real tokens and keep the
                # padding zero, as SGLang's _linear_attention_with_output_impl does.
                output = mixed_qkv.new_zeros((1, rows, layer.num_v_heads, layer.head_v_dim))
                real = output[:, :tokens]
                ret = self.forward_extend(layer, self.batch, mixed_qkv[:tokens],
                                          a.narrow(0 if a.ndim == 2 else 1, 0, tokens),
                                          b.narrow(0 if b.ndim == 2 else 1, 0, tokens),
                                          linear_attn_output=real)
                if ret.data_ptr() != real.data_ptr():
                    real.copy_(ret)
                return output
            return self.forward_extend(layer, self.batch, mixed_qkv, a, b, **kwargs)

    return LinearAttention(states, layer_ids)


# SGLang's decode CUDA graph (DecodeCudaGraphRunner, FULL backend, its default):
# the model's whole decode forward captured per batch size, at the batch sizes
# SGLang resolves for this machine (cuda_graph_config.decode.bs), largest first
# on SGLang's global graph pool, inside graph_capture() (graph-mode TP
# all-reduce), model_capture_mode() and freeze_gc, two warm-ups per size. A
# batch runs on the smallest captured size that holds it; larger ones eagerly, as
# does one with a longer context than the graphs' (MAX_REQUEST_TOKENS).


class _GraphMetadata:
    """InputMetadata of a captured decode batch: views of static buffers."""

    def __init__(self, graphs, bs: int):
        self.prompt_lens = []
        self.num_prompts = 0
        self.num_prompt_tokens = 0
        self.num_generation_tokens = bs
        self.num_valid_tokens = bs
        self.slot_mapping = graphs.slots[:bs]
        self.block_tables = graphs.tables[:, :bs]
        self.context_lens = graphs.context_lens[:bs]
        self.max_context_len = graphs.max_context
        self.state_slots = graphs.state_slots[:bs]
        self.query_start_loc = graphs.query_start_loc[:bs + 1]


class DecodeGraphs:

    def __init__(self, worker, sizes: List[int], max_context: int):
        from sglang.srt.distributed.parallel_state import graph_capture
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.forward_context import (ForwardContext,
                                                               forward_context)
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
        from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
        from sglang.srt.model_executor.runner_utils.pool import (
            get_or_create_global_graph_capture_stream,
            get_or_create_global_graph_memory_pool)

        self.allocate(sizes, worker.num_hidden_layers, worker.num_kv_heads,
                      worker.attention.block_size, max_context,
                      worker.attention.key_cache.device)
        scratch = ForwardContext(attn_backend=_scratch_attention(
            worker.attention, worker.num_heads, worker.num_kv_heads))
        real = ForwardContext(attn_backend=worker.attention)
        pool = get_or_create_global_graph_memory_pool(torch.cuda)
        tic = time.perf_counter()
        with torch.inference_mode(), model_capture_mode(), freeze_gc(False), \
                graph_capture(stream=get_or_create_global_graph_capture_stream()) as context:
            for bs in reversed(self.sizes):
                batch = _ForwardBatch(ForwardMode.DECODE, _GraphMetadata(self, bs))
                with forward_context(scratch):
                    for _ in range(2):
                        torch.cuda.synchronize()
                        worker.tp_group.barrier()
                        worker.decoder(self.input_ids[:bs], self.positions[:bs], batch)
                graph = torch.cuda.CUDAGraph()
                with forward_context(real):
                    with torch.cuda.graph(graph, pool=pool, stream=context.stream):
                        out = worker.decoder(self.input_ids[:bs], self.positions[:bs], batch)
                self.graphs[bs], self.outputs[bs] = graph, out
        torch.cuda.synchronize()
        logger.info(f"Captured SGLang decode CUDA graphs for batch sizes {self.sizes} "
                    f"in {time.perf_counter() - tic:.1f} s")

    def allocate(self, sizes, num_layers, num_heads, block_size, max_context, device):
        self.sizes = sorted(sizes)
        self.max_bs = self.sizes[-1]
        self.max_context = max_context
        self.input_ids = torch.zeros(self.max_bs, dtype=torch.int64, device=device)
        self.positions = torch.zeros(self.max_bs, dtype=torch.int64, device=device)
        self.slots = torch.zeros((self.max_bs, num_layers, num_heads), dtype=torch.int64,
                                 device=device)
        self.tables = torch.zeros((num_layers, self.max_bs, num_heads,
                                   (max_context + block_size - 1) // block_size),
                                  dtype=torch.int32, device=device)
        self.context_lens = torch.ones(self.max_bs, dtype=torch.int32, device=device)
        # Linear-attention state slots (-1 on padded rows: SGLang's PAD_SLOT_ID, skipped) and the
        # one-token query offsets.
        self.state_slots = torch.full((self.max_bs, ), -1, dtype=torch.int32, device=device)
        self.query_start_loc = torch.arange(self.max_bs + 1, dtype=torch.int32, device=device)
        self.graphs, self.outputs = {}, {}

    def run(self, input_tensor, positions, meta: InputMetadata) -> torch.Tensor:
        bs = meta.num_generation_tokens
        size = next(s for s in self.sizes if s >= bs)
        self.input_ids[:bs].copy_(input_tensor[:bs])
        self.positions[:bs].copy_(positions[:bs])
        self.slots[:bs].copy_(meta.slot_mapping)
        self.tables[:, :bs, :, :meta.block_tables.shape[-1]].copy_(meta.block_tables)
        self.context_lens[:bs].copy_(meta.context_lens)
        if size > bs:
            # Padding to the captured size, as SGLang pads a decode batch. SGLang
            # points padded rows at a reserved dummy slot of its own KV pool; the
            # original FlexStore pool has none, so padded rows repeat the last
            # request: they store exactly its K/V again and their outputs are
            # dropped.
            self.input_ids[bs:size] = self.input_ids[bs - 1]
            self.positions[bs:size] = self.positions[bs - 1]
            self.slots[bs:size] = self.slots[bs - 1]
            self.tables[:, bs:size] = self.tables[:, bs - 1:bs]
            self.context_lens[bs:size] = self.context_lens[bs - 1]
        if meta.state_slots is not None:
            self.state_slots[:bs].copy_(meta.state_slots)
            self.state_slots[bs:size] = -1
        self.graphs[size].replay()
        return self.outputs[size][:bs]


# SGLang's prefill CUDA graph (its BREAKABLE backend, the default on CUDA): per
# token bucket (cuda_graph_config.prefill.bs, as SGLang resolves it for this
# machine) everything but attention is captured as graph segments; at each
# attention the replay breaks out and runs it eagerly on the live batch, which
# SGLang's attention op reads from its piecewise forward context. The same
# machinery is used here (BreakableCUDAGraphCapture, enable_breakable_cuda_graph,
# set_tc_piecewise_forward_context, RadixAttention's breakable op), with one
# output buffer for all buckets as in SGLang's BreakableCudaGraphBackend.
# Attention runs on the real tokens only (global_num_token_non_padded_cpu), so
# the padded tail of a bucket never writes KV; larger prefills run eagerly.


class _PrefillForwardBatch(_ForwardBatch):
    """The ForwardBatch fields SGLang's breakable attention op reads."""

    def __init__(self, extend_mode, input_metadata, num_tokens: int, out_cache_loc):
        super().__init__(extend_mode, input_metadata)
        self.global_num_token_non_padded_cpu = num_tokens
        self.out_cache_loc = out_cache_loc  # only sliced by the op, never used here
        self.positions = None


def _scratch_prompt_metadata(tokens: int, layers: int, heads: int, device) -> InputMetadata:
    """One prompt of `tokens` tokens whose K/V all go to slot 0 (scratch pool)."""
    meta = InputMetadata([tokens],
                         torch.zeros((tokens, layers, heads), dtype=torch.int64, device=device),
                         torch.zeros((0,), dtype=torch.int32, device=device), 0,
                         torch.zeros((layers, 0, heads, 0), dtype=torch.int32, device=device))
    meta.state_slots = torch.zeros((1, ), dtype=torch.int32, device=device)
    return meta


class PrefillGraphs:

    def __init__(self, forward_fn, attention_layers, attention: HeadwiseAttention,
                 scratch: HeadwiseAttention, sizes, num_layers: int, num_heads: int,
                 capture_scope, barrier):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            BreakableCUDAGraph, BreakableCUDAGraphCapture, enable_breakable_cuda_graph)
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
            set_tc_piecewise_forward_context)

        self._forward_context = forward_context
        self._enable = enable_breakable_cuda_graph
        self._set_context = set_tc_piecewise_forward_context
        self._extend = ForwardMode.EXTEND
        device = attention.key_cache.device
        self.sizes = sorted(sizes)
        self.max_tokens = self.sizes[-1]
        self.layers = attention_layers
        self.real = ForwardContext(attn_backend=attention)
        self.input_ids = torch.zeros(self.max_tokens, dtype=torch.int64, device=device)
        self.positions = torch.zeros(self.max_tokens, dtype=torch.int64, device=device)
        self.out_cache_loc = torch.zeros(self.max_tokens, dtype=torch.int64, device=device)
        self.graphs, self.outputs = {}, {}
        self.out_buffer = None
        scratch_context = ForwardContext(attn_backend=scratch)
        tic = time.perf_counter()
        with torch.inference_mode(), capture_scope() as scope, enable_breakable_cuda_graph():
            for tokens in reversed(self.sizes):
                meta = _scratch_prompt_metadata(tokens, num_layers, num_heads, device)
                batch = _PrefillForwardBatch(self._extend, meta, tokens, self.out_cache_loc)
                scratch.prefill.plan(meta.prompt_lens)
                with forward_context(scratch_context), set_tc_piecewise_forward_context(
                        batch, self.layers, None, [], [], num_tokens=tokens, raw_num_tokens=tokens):
                    # Two warm-ups per bucket, as SGLang's breakable backend does.
                    for _ in range(2):
                        torch.cuda.synchronize()
                        barrier()
                        warm = forward_fn(self.input_ids[:tokens], self.positions[:tokens], batch)
                    if self.out_buffer is None:  # largest bucket first
                        self.out_buffer = warm.new_empty((self.max_tokens, *warm.shape[1:]))
                    del warm
                    graph = BreakableCUDAGraph()
                    with BreakableCUDAGraphCapture(cuda_graph=graph, pool=scope.pool,
                                                   stream=scope.stream, barrier_fn=barrier):
                        out = forward_fn(self.input_ids[:tokens], self.positions[:tokens], batch)
                        self.out_buffer[:tokens].copy_(out)
                    del out
                self.graphs[tokens] = graph
                self.outputs[tokens] = self.out_buffer[:tokens]
        torch.cuda.synchronize()
        logger.info(f"Captured SGLang breakable prefill CUDA graphs for {len(self.sizes)} buckets "
                    f"{self.sizes[0]}..{self.max_tokens} tokens in {time.perf_counter() - tic:.1f} s")

    def run(self, input_tensor, positions, meta: InputMetadata) -> torch.Tensor:
        """Replays the bucket of this step; the prompt attention must already
        be planned for it (SGLang plans before the replay too)."""
        tokens = meta.num_prompt_tokens
        bucket = next(size for size in self.sizes if size >= tokens)
        self.input_ids[:tokens].copy_(input_tensor[:tokens])
        self.input_ids[tokens:bucket].zero_()
        self.positions[:tokens].copy_(positions[:tokens])
        self.positions[tokens:bucket].zero_()
        batch = _PrefillForwardBatch(self._extend, meta, tokens, self.out_cache_loc)
        with self._forward_context(self.real), self._set_context(
                batch, self.layers, None, [], [], num_tokens=bucket, raw_num_tokens=tokens), \
                self._enable():
            self.graphs[bucket].replay()
        return self.outputs[bucket][:tokens]


@contextlib.contextmanager
def _sglang_prefill_capture_scope():
    """SGLang's prefill capture environment (PrefillCudaGraphRunner.capture):
    frozen GC, graph-mode TP all-reduce on the global capture stream, its
    global graph memory pool (capture mode comes from the breakable flag)."""
    from sglang.srt.distributed.parallel_state import graph_capture
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
    from sglang.srt.model_executor.runner_utils.pool import (
        get_or_create_global_graph_capture_stream, get_or_create_global_graph_memory_pool)
    with freeze_gc(False), \
            graph_capture(stream=get_or_create_global_graph_capture_stream()) as context:
        yield SimpleNamespace(stream=context.stream,
                              pool=get_or_create_global_graph_memory_pool(torch.cuda))


def greedy_sample(lm_head_weight: torch.Tensor, hidden_states: torch.Tensor,
                  input_metadata: InputMetadata, vocab_size: int,
                  tp_group, suppress_token_ids: torch.Tensor = None) -> List[int]:
    """flexserver/sampler.py GreedySampler.forward with vLLM's _get_logits
    (matmul, TP all-gather, cut to vocab_size)."""
    if input_metadata.num_prompts > 0:
        assert input_metadata.num_generation_tokens == 0
        indices = np.cumsum(input_metadata.prompt_lens) - 1
        indices = torch.tensor(indices, dtype=torch.int,
                               device=hidden_states.device)
        hidden_states = hidden_states.index_select(0, indices)

    logits = torch.matmul(hidden_states, lm_head_weight.t())
    logits = tp_group.all_gather(logits, dim=-1)
    logits = logits[:, :vocab_size]
    if suppress_token_ids is not None:  # Gemma 4 12B: SGLang's forward gives them the lowest logit
        logits.index_fill_(1, suppress_token_ids, torch.finfo(logits.dtype).min)

    if input_metadata.num_prompts > 0:
        num_tokens = input_metadata.num_prompts
    if input_metadata.num_generation_tokens > 0:
        num_tokens = input_metadata.num_generation_tokens
    next_tokens = torch.argmax(logits, dim=-1)
    next_tokens = next_tokens.cpu().numpy().tolist()
    return next_tokens[:num_tokens]


def _local_rope_caches(model) -> int:
    """FlexStore lends parameters only. Each RoPE cos/sin cache is computed
    here on this rank's GPU, exactly as SGLang's RotaryEmbedding computes it
    when the model is built on the GPU."""
    device = torch.device("cuda", torch.cuda.current_device())
    count = 0
    with torch.device(device):
        for module in model.modules():
            cache = getattr(module, "cos_sin_cache", None)
            if (not isinstance(cache, torch.Tensor) or cache.device.type != "meta"
                    or not hasattr(module, "_compute_cos_sin_cache")):
                continue
            computed = module._compute_cos_sin_cache()
            if computed.shape != cache.shape or computed.dtype != cache.dtype:
                raise RuntimeError("Local RoPE cache differs from the model's")
            module.register_buffer("cos_sin_cache", computed, persistent=False)
            count += 1
    return count


def flexstore_model_loader(tcp_client, model_name):
    from sglang.srt.model_loader.loader import BaseModelLoader

    class FlexStoreModelLoader(BaseModelLoader):
        """model_loader.load_from_server for an SGLang model: build the model
        on the meta device (no memory), ask FlexStore for this rank's weights
        and map every parameter onto FlexStore's CUDA memory."""

        def download_model(self, model_config) -> None:
            pass

        def load_model(self, *, model_config, device_config):
            from sglang.srt.model_loader.loader import (
                DefaultModelLoader, _get_quantization_config, _initialize_model)
            from sglang.srt.model_loader.utils import set_default_torch_dtype
            from sglang.srt.weight_cache.ipc_loader import IpcModelLoader

            quant_config = _get_quantization_config(model_config,
                                                    self.load_config)
            family = family_of(model_config.hf_config)
            # Parts SGLang builds but does not load for text (vision / audio towers).
            not_served = getattr(family, "NOT_SERVED", ())
            with set_default_torch_dtype(model_config.dtype):
                with torch.device("meta"):
                    model = _initialize_model(model_config, self.load_config,
                                              quant_config)

            rank = torch.distributed.get_rank()
            logger.info(f"Asking FlexStore for {model_name} rank {rank} weights")
            tcp_client.send_pyobj(["weight", [rank, model_name]])
            data = tcp_client.recv_pyobj()

            params = {name: param for name, param in model.named_parameters()
                      if not name.startswith(not_served)}
            # Buffers loaded from the checkpoint (Gemma 4's layer_scalar).
            params.update({name: buffer for name, buffer in model.named_buffers()
                           if name in data and name not in params})
            if set(params) != set(data):
                raise RuntimeError(
                    "FlexStore weights differ from SGLang's parameters: only "
                    f"FlexStore {sorted(set(data) - set(params))[:8]}, only "
                    f"SGLang {sorted(set(params) - set(data))[:8]}")
            for name, param in params.items():
                tensor = rebuild_cuda_tensor(torch.Tensor, **data[name])
                if (not tensor.is_cuda or tensor.shape != param.shape
                        or tensor.dtype != param.dtype):
                    raise RuntimeError(
                        f"{name}: FlexStore {tuple(tensor.shape)} "
                        f"{tensor.dtype} vs SGLang {tuple(param.shape)} "
                        f"{param.dtype}")
                IpcModelLoader._set_module_tensor(
                    model, name, tensor, is_param=isinstance(param, torch.nn.Parameter))
            ropes = _local_rope_caches(model)
            # What SGLang computes while building / loading and FlexStore does not serve.
            materialize = getattr(family, "materialize", None)
            if materialize is not None:
                materialize(model)
            if quant_config is not None:
                # SGLang's step after loading a quantized model (gpt-oss: its MXFP4 experts are
                # repacked for the MoE kernel).
                DefaultModelLoader.postprocess_weights(
                    model, torch.device("cuda", torch.cuda.current_device()))
            left = [name for name, tensor in itertools.chain(
                model.named_parameters(), model.named_buffers())
                    if tensor.device.type == "meta" and not name.startswith(not_served)]
            if left:
                raise RuntimeError(f"Tensors left on meta: {left[:8]}")
            logger.info(f"Mapped {len(params)} FlexStore tensors, computed "
                        f"{ropes} RoPE caches")
            return model.eval()

    return FlexStoreModelLoader


class SGLangWorker:
    """Builds SGLang's model on this rank (SGLang's own ModelRunner does the
    distributed setup and the model build) and runs one forward per step."""

    def __init__(self, model_path: str, model_name: str,
                 tensor_parallel_size: int, local_rank: int, tcp_client,
                 max_num_batched_tokens: int, decode_graphs: bool = False,
                 prefill_graphs: bool = False, dtype: str = "auto") -> None:
        torch.cuda.set_device(local_rank)
        # torch.distributed.launch already serves the rendezvous store on
        # MASTER_ADDR:MASTER_PORT; SGLang joins it like the original (env://).
        os.environ["SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE"] = "env://"
        # SGLang's FlashInfer workspace (default 384 MB per process) at 128 MB,
        # FlashInfer's own recommended size: six rank processes share the
        # ~12.6 GB FlexStore leaves on each 40 GB GPU, and 6 x 384 MB does not
        # fit next to the CUDA graphs. Only the temporary space shrinks; the
        # kernels and the computation are SGLang's default ones.
        os.environ.setdefault("SGLANG_FLASHINFER_WORKSPACE_SIZE", str(128 * 1024 * 1024))

        from sglang.srt.arg_groups.overrides import (attention_backends_of,
                                                     resolved_view, resolving_view)
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.distributed import get_tp_group
        from sglang.srt.distributed.parallel_state_wrapper import ParallelState
        from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
        from sglang.srt.layers.moe import initialize_moe_config
        from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
        from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.runtime_context import get_exec, get_model, publish
        from sglang.srt.server_args import ServerArgs
        from sglang.srt.utils import configure_logger

        master_port = int(os.environ["MASTER_PORT"])
        tp_rank = int(os.environ["RANK"])
        # Only what the original's command line fixes; SGLang resolves the rest
        # for this machine. The original's per-batch token limit
        # (--max-num-batched-tokens, 2048: the scheduler never sends a larger
        # prefill) is SGLang's chunked prefill size, from which SGLang derives
        # its prefill CUDA-graph buckets. Each model group has its own
        # MASTER_PORT, so the ports derived from it never collide between groups.
        server_args = ServerArgs(model_path=model_path, dtype=dtype,
                                 tp_size=tensor_parallel_size,
                                 chunked_prefill_size=max_num_batched_tokens,
                                 port=master_port + 1000, nccl_port=master_port)
        server_args.resolve_once()
        server_args.check_server_args()
        publish(server_args, role="scheduler")
        initialize_moe_config()
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        configure_logger(server_args, prefix=f" {model_name} TP{tp_rank}")

        cfg = resolving_view(server_args)
        model_config = ModelConfig.from_server_args(server_args)
        attn_tp_rank, attn_tp_size, attn_dp_rank, attn_dp_size = (
            compute_dp_attention_world_info(cfg.enable_dp_attention, tp_rank,
                                            cfg.tp_size, cfg.dp_size,
                                            cfg.attn_cp_size))
        ps = ParallelState(
            tp_rank=tp_rank, tp_size=cfg.tp_size, pp_rank=0, pp_size=1,
            dp_rank=None, dp_size=cfg.dp_size, attn_tp_rank=attn_tp_rank,
            attn_tp_size=attn_tp_size, attn_cp_rank=0,
            attn_cp_size=cfg.attn_cp_size, attn_dcp_rank=tp_rank % cfg.dcp_size,
            attn_dcp_size=cfg.dcp_size, attn_dp_rank=attn_dp_rank,
            attn_dp_size=attn_dp_size,
            moe_ep_rank=tp_rank // (cfg.tp_size // cfg.ep_size),
            moe_ep_size=cfg.ep_size, moe_dp_rank=None,
            moe_dp_size=cfg.moe_dp_size, gpu_id=local_rank)

        # Only the model build: SGLang's KV pool, attention backends and CUDA
        # graphs are never created by ModelRunner here (alloc_memory_pool etc.
        # are not called); KV lives in FlexStore and attention is
        # HeadwiseAttention. SGLang takes a loader class as the load format.
        with get_model().override(
                load_format=flexstore_model_loader(tcp_client, model_name)):
            self.model_runner = ModelRunner(
                model_config=model_config,
                mem_fraction_static=cfg.mem_fraction_static, gpu_id=local_rank,
                ps=ps, nccl_port=master_port, server_args=server_args)
        self.model = self.model_runner.model
        self.hf_config = model_config.hf_config
        # The language model's config (a multimodal checkpoint keeps it in text_config).
        text_config = self.hf_config.get_text_config()
        self.vocab_size = text_config.vocab_size
        self.num_hidden_layers = text_config.num_hidden_layers
        # Where SGLang's model keeps its parts: the model family's (muxserve/models/), e.g.
        # model.model, model.model.layers[i].self_attn.attn, model.lm_head for LLaMA.
        family = family_of(self.hf_config)
        self.decoder = family.decoder(self.model)
        self.attention_layers = family.attention_layers(self.model)
        self.lm_head_weight = family.lm_head_weight(self.model)
        # The first attention layer (Qwen3.5 starts with linear-attention layers, which have none).
        attn = next(layer for layer in self.attention_layers if hasattr(layer, "tp_k_head_num"))
        self.first_attention_layer = attn
        # Qwen3.5's linear-attention layers, whose state FlexStore keeps (empty for other models).
        self.linear_layer_ids = [layer.layer_id for layer in self.attention_layers
                                 if not hasattr(layer, "tp_k_head_num")]
        # Tokens SGLang never samples (Gemma 4 12B's suppress_token_ids), else None.
        suppress = getattr(self.model, "suppress_token_ids", None)
        self.suppress_token_ids = (torch.tensor(suppress, dtype=torch.long, device="cuda")
                                   if suppress else None)
        self.tensor_parallel_size = tensor_parallel_size
        self.local_rank = local_rank
        self.num_heads = attn.tp_q_head_num
        self.num_kv_heads = attn.tp_k_head_num
        self.head_dim = attn.head_dim
        self.max_context = min(model_config.context_len, MAX_REQUEST_TOKENS)  # decode graphs'
        self.tp_group = get_tp_group()
        self.attention = None

        # SGLang's resolution for this machine.
        prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
        graph_config = get_exec().graph.cuda_graph_config
        self.decode_graph_config = graph_config.decode
        self.prefill_graph_config = graph_config.prefill
        logger.info(
            f"SGLang configuration resolved for this machine: attention prefill "
            f"{prefill_backend} / decode {decode_backend}; decode CUDA graph "
            f"{graph_config.decode.backend} batch sizes {graph_config.decode.bs}; "
            f"prefill CUDA graph {graph_config.prefill.backend} token buckets "
            f"{graph_config.prefill.bs}; custom all-reduce "
            f"{'off' if cfg.disable_custom_all_reduce else 'on'}")
        if prefill_backend not in ("flashinfer", "triton"):
            raise RuntimeError(f"SGLang resolved prefill attention {prefill_backend!r}; "
                               "this engine implements its FlashInfer and Triton paths only")
        self.prefill_backend = prefill_backend
        # A prefill rank uses the prefill graphs, a decode rank the decode
        # graphs (SGLang's rule for disaggregated prefill / decode servers).
        self.capture_decode_graphs = (decode_graphs and
                                      self._graph_enabled(graph_config.decode, "full"))
        self.capture_prefill_graphs = (prefill_graphs and
                                       self._graph_enabled(graph_config.prefill, "breakable"))
        self.decode_graphs = None
        self.prefill_graphs = None

    @staticmethod
    def _graph_enabled(phase_config, implemented: str) -> bool:
        backend = str(phase_config.backend)
        if backend == "disabled":
            return False
        if backend != implemented:
            raise RuntimeError(f"SGLang resolved CUDA graph backend {backend!r}; "
                               f"this engine implements {implemented!r} for this phase")
        return True

    def set_cache(self, key_cache: torch.Tensor, value_cache: torch.Tensor,
                  states: List[torch.Tensor] = None):
        from sglang.srt.model_executor.forward_context import ForwardContext
        linear = None if states is None else linear_attention(states, self.linear_layer_ids)
        if self.prefill_backend == "triton":
            self.attention = TritonAttention(
                key_cache, value_cache, self.num_heads, self.num_kv_heads,
                TritonPrefill(key_cache.device), self.first_attention_layer,
                triton_decode_splits(self.model_runner.model_config, self.tensor_parallel_size,
                                     self.local_rank), linear)
        else:
            prefill = RaggedPrefill(self.num_heads, self.num_kv_heads, self.head_dim,
                                    self.model_runner.dtype, key_cache.device)
            self.attention = HeadwiseAttention(key_cache, value_cache, self.num_heads,
                                               self.num_kv_heads, prefill, linear)
        self.forward_context = ForwardContext(attn_backend=self.attention)
        if self.capture_decode_graphs:
            self.decode_graphs = DecodeGraphs(self, self.decode_graph_config.bs,
                                              self.max_context)
        if self.capture_prefill_graphs:
            self.prefill_graphs = PrefillGraphs(
                self.decoder, self.attention_layers,
                self.attention,
                _scratch_attention(self.attention, self.num_heads, self.num_kv_heads),
                self.prefill_graph_config.bs, self.num_hidden_layers, self.num_kv_heads,
                _sglang_prefill_capture_scope, self.tp_group.barrier)

    def _prepare_inputs_metadata(self, prompt_lens: List[int],
                                 slot_mapping: torch.Tensor,
                                 context_lens: torch.Tensor,
                                 max_context_len: int,
                                 block_tables: torch.Tensor) -> InputMetadata:
        return InputMetadata(prompt_lens, slot_mapping, context_lens,
                             max_context_len, block_tables)

    @torch.inference_mode()
    def pure_forward(self, input_tensor: torch.Tensor, positions: torch.Tensor,
                     input_metadata: InputMetadata) -> List[int]:
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.forward_context import forward_context

        prompt_tokens = input_metadata.num_prompt_tokens
        if prompt_tokens > 0:
            # SGLang plans the prompt attention per batch, before the forward
            # or the graph replay.
            self.attention.prefill.plan(input_metadata.prompt_lens)
            graphs = self.prefill_graphs
            if graphs is not None and prompt_tokens <= graphs.max_tokens:
                hidden_states = graphs.run(input_tensor, positions, input_metadata)
            else:
                with forward_context(self.forward_context):
                    hidden_states = self.decoder(
                        input_tensor, positions,
                        _ForwardBatch(ForwardMode.EXTEND, input_metadata))
        else:
            graphs = self.decode_graphs
            if (graphs is not None and input_metadata.num_generation_tokens <= graphs.max_bs
                    and input_metadata.max_context_len <= graphs.max_context):
                hidden_states = graphs.run(input_tensor, positions, input_metadata)
            else:
                with forward_context(self.forward_context):
                    hidden_states = self.decoder(
                        input_tensor, positions,
                        _ForwardBatch(ForwardMode.DECODE, input_metadata))
        return greedy_sample(self.lm_head_weight, hidden_states,
                             input_metadata, self.vocab_size, self.tp_group,
                             self.suppress_token_ids)
