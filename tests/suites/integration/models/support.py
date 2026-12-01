"""Shared by the families' CPU checks (<family>/test_adapter.py): small random checkpoints in Hugging
Face naming go through the family's reshape_weights and FlexStore's own split
(flexstore/manager.py WeightStorage, with its GPU copy kept on the CPU), and each TP rank's tensors
are compared with what SGLang's layers hold on that rank: names, shapes, dtypes and values, the
values derived from SGLang's weight loaders (QKVParallelLinear, MergedColumnParallelLinear,
RowParallelLinear, VocabParallelEmbedding) independently of muxserve/models/common.py.
"""
from types import SimpleNamespace

import torch

from muxserve.flexstore import manager

_to = torch.Tensor.to


def _cpu_to(self, *args, **kwargs):
    """WeightStorage copies each rank's piece to cuda:<rank>; here it stays on the CPU."""
    return _to(self, *[a for a in args if not (isinstance(a, str) and a.startswith("cuda"))], **kwargs)


generator = torch.Generator().manual_seed(0)


def rnd(*shape, dtype):
    return torch.randn(*shape, generator=generator).to(dtype)


def pad64(n):
    return -(-n // 64) * 64


# ---- what SGLang's layers hold on rank r -------------------------------------------------------

def ref_qkv(q, k, v, heads, kv, tp, r):
    hd = k.shape[0] // kv
    qs, ks = heads // tp * hd, max(1, kv // tp) * hd
    s = r // max(1, tp // kv)  # QKVParallelLinear: shard_id = tp_rank // num_kv_head_replicas
    return torch.cat([q[r * qs:(r + 1) * qs], k[s * ks:(s + 1) * ks], v[s * ks:(s + 1) * ks]])


def ref_col(w, tp, r):
    n = w.shape[0] // tp
    return w[r * n:(r + 1) * n]


def ref_row(w, tp, r):
    n = w.shape[1] // tp
    return w[:, r * n:(r + 1) * n]


def ref_vocab(w, tp, r):
    padded = torch.zeros((pad64(w.shape[0]), *w.shape[1:]), dtype=w.dtype)
    padded[:w.shape[0]] = w
    return ref_col(padded, tp, r)


def check(label, ckpt, cfg, tp, dtype, expected):
    job = SimpleNamespace(placement=[list(range(tp))], model_dtype=dtype, tensor_parallel_size=tp,
                          pipeline_parallel_size=1, model=label)
    sync, torch.cuda.synchronize, torch.Tensor.to = torch.cuda.synchronize, lambda: None, _cpu_to
    meta, manager.get_tensor_metadata = manager.get_tensor_metadata, lambda t: None
    try:
        storage = manager.WeightStorage(dict(ckpt), job, cfg, 0, tp)
    finally:
        torch.cuda.synchronize, torch.Tensor.to, manager.get_tensor_metadata = sync, _to, meta
    for r in range(tp):
        want, got = expected(r), storage.data[r]
        assert set(got) == set(want), (label, r, sorted(set(got) ^ set(want))[:6])
        for name, value in want.items():
            assert got[name].shape == value.shape, (label, r, name, got[name].shape, value.shape)
            assert got[name].dtype == dtype, (label, r, name, got[name].dtype)
            assert torch.equal(got[name], value.to(dtype)), (label, r, name)
    print(f"{label}: ok (TP{tp}, {len(storage.data[0])} tensors per rank)")


# ---- Qwen3 checkpoints (LLaMA-style names) ------------------------------------------------------

def qwen_cfg(arch, **kw):
    cfg = SimpleNamespace(architectures=[arch], num_hidden_layers=2, vocab_size=128, **kw)
    cfg.head_dim = kw.get("head_dim", cfg.hidden_size // cfg.num_attention_heads)
    return cfg


def qwen_ckpt(cfg, dtype):
    h, H, kv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    w = {"model.embed_tokens.weight": rnd(cfg.vocab_size, h, dtype=dtype), "model.norm.weight": rnd(h, dtype=dtype)}
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        a = p + "self_attn."
        w[a + "q_proj.weight"], w[a + "o_proj.weight"] = rnd(H * hd, h, dtype=dtype), rnd(h, H * hd, dtype=dtype)
        w[a + "k_proj.weight"], w[a + "v_proj.weight"] = rnd(kv * hd, h, dtype=dtype), rnd(kv * hd, h, dtype=dtype)
        w[a + "q_norm.weight"], w[a + "k_norm.weight"] = rnd(hd, dtype=dtype), rnd(hd, dtype=dtype)
        w[p + "input_layernorm.weight"] = rnd(h, dtype=dtype)
        w[p + "post_attention_layernorm.weight"] = rnd(h, dtype=dtype)
        m = p + "mlp."
        w[m + "gate_proj.weight"] = rnd(cfg.intermediate_size, h, dtype=dtype)
        w[m + "up_proj.weight"] = rnd(cfg.intermediate_size, h, dtype=dtype)
        w[m + "down_proj.weight"] = rnd(h, cfg.intermediate_size, dtype=dtype)
    # A tied checkpoint may still save lm_head.weight; SGLang skips it.
    w["lm_head.weight"] = (w["model.embed_tokens.weight"] if cfg.tie_word_embeddings
                           else rnd(cfg.vocab_size, h, dtype=dtype))
    return w


def qwen_expected(w, cfg, tp):
    H, kv = cfg.num_attention_heads, cfg.num_key_value_heads

    def at(r):
        e = {"model.embed_tokens.weight": ref_vocab(w["model.embed_tokens.weight"], tp, r),
             "model.norm.weight": w["model.norm.weight"]}
        if not cfg.tie_word_embeddings:
            e["lm_head.weight"] = ref_vocab(w["lm_head.weight"], tp, r)
        for l in range(cfg.num_hidden_layers):
            p = f"model.layers.{l}."
            a, m = p + "self_attn.", p + "mlp."
            e[a + "qkv_proj.weight"] = ref_qkv(w[a + "q_proj.weight"], w[a + "k_proj.weight"],
                                               w[a + "v_proj.weight"], H, kv, tp, r)
            e[a + "o_proj.weight"] = ref_row(w[a + "o_proj.weight"], tp, r)
            e[a + "q_norm.weight"], e[a + "k_norm.weight"] = w[a + "q_norm.weight"], w[a + "k_norm.weight"]
            for n in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                e[p + n] = w[p + n]
            e[m + "gate_up_proj.weight"] = torch.cat([ref_col(w[m + "gate_proj.weight"], tp, r),
                                                      ref_col(w[m + "up_proj.weight"], tp, r)])
            e[m + "down_proj.weight"] = ref_row(w[m + "down_proj.weight"], tp, r)
        return e
    return at
