"""CPU check of muxserve/models/llama.py: each TP rank's block of qkv_proj / gate_up_proj is that
rank's q, k, v (gate, up) shard, in the per-rank order of SGLang's QKVParallelLinear and
MergedColumnParallelLinear, in the checkpoint's dtype; RoPE buffers and a tied lm_head are dropped.
Small random checkpoints in the shapes of the original's LLaMA (MHA, FP16) and of Llama 3.x
(GQA, BF16, tied embedding). From the repository root, in the server environment (no GPU used):

    set -a; . benchmark/xbench/.env; set +a
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. "$MUXSERVE_ENV/bin/python" tests/suites/integration/models/llama/test_adapter.py
"""
from types import SimpleNamespace

import torch
from transformers import LlamaConfig

from muxserve.models import family_of, head_dim, kv_heads_per_rank, llama


def small_config(heads, kv_heads, tie):
    return LlamaConfig(architectures=["LlamaForCausalLM"], hidden_size=32 * heads,
                       intermediate_size=96 * heads, num_attention_heads=heads,
                       num_key_value_heads=kv_heads, num_hidden_layers=2, vocab_size=64,
                       tie_word_embeddings=tie)


def checkpoint(config, dtype):
    generator = torch.Generator().manual_seed(0)

    def tensor(*shape):
        return torch.randn(*shape, generator=generator).to(dtype)

    hidden, inter, dim = config.hidden_size, config.intermediate_size, head_dim(config)
    weights = {"model.embed_tokens.weight": tensor(config.vocab_size, hidden),
               "model.norm.weight": tensor(hidden)}
    for layer in range(config.num_hidden_layers):
        p = f"model.layers.{layer}."
        weights.update({
            p + "self_attn.q_proj.weight": tensor(config.num_attention_heads * dim, hidden),
            p + "self_attn.k_proj.weight": tensor(config.num_key_value_heads * dim, hidden),
            p + "self_attn.v_proj.weight": tensor(config.num_key_value_heads * dim, hidden),
            p + "self_attn.o_proj.weight": tensor(hidden, config.num_attention_heads * dim),
            p + "self_attn.rotary_emb.inv_freq": torch.ones(dim // 2),
            p + "mlp.gate_proj.weight": tensor(inter, hidden),
            p + "mlp.up_proj.weight": tensor(inter, hidden),
            p + "mlp.down_proj.weight": tensor(hidden, inter),
            p + "input_layernorm.weight": tensor(hidden),
            p + "post_attention_layernorm.weight": tensor(hidden),
        })
    # A tied checkpoint may still save lm_head.weight; SGLang skips it.
    weights["lm_head.weight"] = (weights["model.embed_tokens.weight"] if config.tie_word_embeddings
                                 else tensor(config.vocab_size, hidden))
    return weights


def check(config, dtype, tp):
    assert family_of(config) is llama
    weights = checkpoint(config, dtype)
    out = llama.reshape_weights(weights, SimpleNamespace(tensor_parallel_size=tp), config)
    dim = head_dim(config)
    q = config.num_attention_heads // tp * dim
    kv = kv_heads_per_rank(config, tp) * dim
    inter = config.intermediate_size // tp
    for layer in range(config.num_hidden_layers):
        p = f"model.layers.{layer}."
        qkv, gate_up = out[p + "self_attn.qkv_proj.weight"], out[p + "mlp.gate_up_proj.weight"]
        assert qkv.dtype == dtype and gate_up.dtype == dtype
        for rank in range(tp):
            block = qkv[rank * (q + 2 * kv):(rank + 1) * (q + 2 * kv)]
            assert torch.equal(block[:q], weights[p + "self_attn.q_proj.weight"][rank * q:(rank + 1) * q])
            assert torch.equal(block[q:q + kv], weights[p + "self_attn.k_proj.weight"][rank * kv:(rank + 1) * kv])
            assert torch.equal(block[q + kv:], weights[p + "self_attn.v_proj.weight"][rank * kv:(rank + 1) * kv])
            block = gate_up[rank * 2 * inter:(rank + 1) * 2 * inter]
            assert torch.equal(block[:inter], weights[p + "mlp.gate_proj.weight"][rank * inter:(rank + 1) * inter])
            assert torch.equal(block[inter:], weights[p + "mlp.up_proj.weight"][rank * inter:(rank + 1) * inter])
        for name in ("self_attn.o_proj.weight", "mlp.down_proj.weight", "input_layernorm.weight"):
            assert torch.equal(out[p + name], weights[p + name])
    assert not any("rotary_emb" in name or "q_proj" in name or "gate_proj" in name for name in out)
    assert ("lm_head.weight" in out) == (not config.tie_word_embeddings)


def test_mha_fp16():
    """The original's models: LLaMA 7B-like heads (MHA), FP16, TP 4."""
    check(small_config(heads=8, kv_heads=8, tie=False), torch.float16, tp=4)


def test_gqa_bf16_tied():
    """Llama 3.x-like: 16 query heads, 8 KV heads (2 per rank), BF16, tied embedding, TP 4."""
    check(small_config(heads=16, kv_heads=8, tie=True), torch.bfloat16, tp=4)


if __name__ == "__main__":
    for test in (test_mha_fp16, test_gqa_bf16_tied):
        test()
        print(f"{test.__name__}: ok")
