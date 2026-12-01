"""GPU check of the head-wise decode attention op (sglang.kernels.ops.attention.headwise in the
SGLang fork) with the block tables the baseline gives it: one row of blocks per sequence and KV
head, [num_seqs, num_kv_heads, max_num_blocks_per_seq] (sglang_runtime.py builds [layers,
sequences, KV heads, blocks]; HeadwiseAttention passes one layer of it, from an eager step or from
the decode CUDA graph's buffer).

MuxServe-vLLM's own test of this op (tests/kernels/test_flexsm_attn.py, eaca02e) lays the tables
out the same way but ran 40 query heads on 40 KV heads only. Here, with its reference attention,
inputs and tolerance: its case and the head counts per GPU of the adapted models (TP 4, MHA and
GQA), 32 sequences of different lengths each, block sizes 16 and 32, and max_context_len both as
an eager step passes it (the batch's longest context) and as a decode graph does (2048, with the
graph's wider table).

The fork before the fix (56f2754) passes the MHA cases and fails the GQA ones: its decode kernel
strode over a sequence's rows by the query head count. From the repository root, in the server
environment, on one free GPU:

    set -a; . benchmark/xbench/.env; set +a
    PYTHONPATH="$SGLANG_FORK/python" CUDA_VISIBLE_DEVICES=0 "$MUXSERVE_ENV/bin/python" tests/suites/unit/headwise/test_decode_attention.py

Exit 0: every case equal to the reference; 1: a case differs.
"""
import random
import sys

import torch

from sglang.kernels.ops.attention.headwise import single_query_cached_kv_headwise_attention

NUM_SEQS = 32  # MuxServe-vLLM's NUM_GEN_SEQS
MAX_SEQ_LEN = 1024  # MuxServe-vLLM's MAX_SEQ_LEN: the last sequence's context, the longest
GRAPH_MAX_CONTEXT = 2048  # muxserve/flexserver/sglang_worker.py MAX_REQUEST_TOKENS
NUM_LAYERS = 32  # the table holds a model's layers; layer 0 is checked, so reads past it stay inside
BLOCK_SIZES = (16, 32)  # MuxServe-vLLM's test; MuxServe's default (--block-size)
ATOL, RTOL = 1e-3, 1e-5  # MuxServe-vLLM's tolerance

# (query heads, KV heads, head size, dtype) on one GPU of the TP-4 deployments, and the models.
CASES = (
    (40, 40, 128, torch.float16, "MuxServe-vLLM's test case"),
    (10, 10, 128, torch.float16, "LLaMA 13B, Llama 2 13B"),
    (3, 3, 64, torch.float16, "OPT 125M"),
    (8, 2, 128, torch.bfloat16, "Llama 3.1 8B"),
    (8, 2, 64, torch.bfloat16, "Llama 3.2 1B"),
    (10, 2, 128, torch.bfloat16, "Qwen3 14B"),
    (4, 2, 128, torch.bfloat16, "Qwen3 0.6B"),
)


def reference(query, key_cache, value_cache, table, context_lens, scale):
    """MuxServe-vLLM's ref_single_query_cached_kv_attention, read straight from the head-wise
    blocks: logits in float32, the softmax weights in the value dtype (as the kernel keeps them)."""
    num_seqs, num_heads, head_size = query.shape
    block_size = value_cache.shape[-1]
    out = torch.empty_like(query)
    for i in range(num_seqs):
        n = context_lens[i]
        blocks = table[i, :, :(n + block_size - 1) // block_size].long()  # [KV heads, blocks]
        # key block [head_size / x, block_size, x], value block [head_size, block_size]
        keys = key_cache[blocks].permute(0, 1, 3, 2, 4).reshape(blocks.shape[0], -1, head_size)
        values = value_cache[blocks].permute(0, 1, 3, 2).reshape(blocks.shape[0], -1, head_size)
        per_kv = num_heads // blocks.shape[0]
        keys = keys[:, :n].repeat_interleave(per_kv, dim=0).float()  # [heads, tokens, head_size]
        values = values[:, :n].repeat_interleave(per_kv, dim=0).float()
        logits = scale * torch.einsum("hd,hkd->hk", query[i].float(), keys)
        weights = torch.softmax(logits, dim=-1).to(value_cache.dtype).float()
        out[i] = torch.einsum("hk,hkd->hd", weights, values).to(query.dtype)
    return out


def run(query, key_cache, value_cache, head_mapping, scale, table, context_lens, block_size,
        max_context_len):
    out = torch.empty_like(query)
    single_query_cached_kv_headwise_attention(out, query, key_cache, value_cache, head_mapping,
                                              scale, table, context_lens, block_size,
                                              max_context_len, None)
    torch.cuda.synchronize()
    return out


@torch.inference_mode()
def check(num_heads, num_kv_heads, head_size, dtype, block_size):
    """Max |difference| to the reference, eager and graph-style, and whether both are within."""
    scale = head_size ** -0.5
    lens = [random.randint(1, MAX_SEQ_LEN) for _ in range(NUM_SEQS)]
    lens[-1] = MAX_SEQ_LEN
    context_lens = torch.tensor(lens, dtype=torch.int, device="cuda")
    max_blocks = (MAX_SEQ_LEN + block_size - 1) // block_size

    # The head-wise pool: one block per (layer, KV head, block_size tokens), as FlexStore cuts it.
    num_blocks = NUM_SEQS * num_kv_heads * max_blocks
    x = 16 // torch.tensor([], dtype=dtype).element_size()
    key_cache = torch.empty((num_blocks, head_size // x, block_size, x), dtype=dtype,
                            device="cuda").uniform_(-scale, scale)
    value_cache = torch.empty((num_blocks, head_size, block_size), dtype=dtype,
                              device="cuda").uniform_(-scale, scale)
    # [layers, sequences, KV heads, blocks] as sglang_runtime.py builds it; layer 0's blocks are
    # all different, as FlexStore allocates them.
    tables = torch.randint(0, num_blocks, (NUM_LAYERS, NUM_SEQS, num_kv_heads, max_blocks),
                           dtype=torch.int32, device="cuda")
    tables[0] = torch.randperm(num_blocks, device="cuda").view(NUM_SEQS, num_kv_heads,
                                                                max_blocks).int()
    # The decode graph's buffer is as wide as GRAPH_MAX_CONTEXT; a step's tables fill its left part.
    graph_tables = torch.zeros((NUM_LAYERS, NUM_SEQS, num_kv_heads,
                                (GRAPH_MAX_CONTEXT + block_size - 1) // block_size),
                               dtype=torch.int32, device="cuda")
    graph_tables[..., :max_blocks].copy_(tables)

    query = torch.empty((NUM_SEQS, num_heads, head_size), dtype=dtype,
                        device="cuda").uniform_(-scale, scale)
    head_mapping = torch.repeat_interleave(  # HeadwiseAttention's (PagedAttention.__init__)
        torch.arange(num_kv_heads, dtype=torch.int32, device="cuda"), num_heads // num_kv_heads)

    expected = reference(query, key_cache, value_cache, tables[0], lens, scale)
    eager = run(query, key_cache, value_cache, head_mapping, scale, tables[0], context_lens,
                block_size, MAX_SEQ_LEN)
    graph = run(query, key_cache, value_cache, head_mapping, scale, graph_tables[0], context_lens,
                block_size, GRAPH_MAX_CONTEXT)
    diffs = [(out.float() - expected.float()).abs().max().item() for out in (eager, graph)]
    passed = all(torch.allclose(out, expected, atol=ATOL, rtol=RTOL) for out in (eager, graph))
    return diffs, passed


def main() -> int:
    random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False  # the reference in full float32
    failed = 0
    for num_heads, num_kv_heads, head_size, dtype, models in CASES:
        for block_size in BLOCK_SIZES:
            (eager, graph), passed = check(num_heads, num_kv_heads, head_size, dtype, block_size)
            failed += not passed
            print(f"{'ok  ' if passed else 'FAIL'}  {num_heads:2d} query / {num_kv_heads:2d} KV "
                  f"heads, head size {head_size:3d}, {str(dtype)[6:]:8s}, block {block_size}: "
                  f"max |diff| eager {eager:.1e}, graph {graph:.1e}  ({models})", flush=True)
    total = len(CASES) * len(BLOCK_SIZES)
    print(f"{total} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
