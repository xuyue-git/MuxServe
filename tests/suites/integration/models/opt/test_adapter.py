"""CPU check of muxserve/models/opt.py (OPTForCausalLM: OPT 125M ... 30B): decoder.* checkpoint
names, a bias on every layer, the vocabulary padded to a multiple of 64, project_in / project_out
and no final layer norm (350M), and two-digit layer numbers next to fc1 / fc2 in the names. How it
checks: tests/suites/integration/models/support.py. From the repository root, in the server
environment (no GPU used):

    set -a; . benchmark/xbench/.env; set +a
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. "$MUXSERVE_ENV/bin/python" tests/suites/integration/models/opt/test_adapter.py
"""
from types import SimpleNamespace

import torch

from muxserve.models import family_of, opt
from tests.suites.integration.models.support import check, ref_col, ref_qkv, ref_row, ref_vocab, rnd


def opt_cfg(**kw):
    cfg = SimpleNamespace(architectures=["OPTForCausalLM"], num_hidden_layers=12, vocab_size=100,
                          max_position_embeddings=30, tie_word_embeddings=True,
                          _remove_final_layer_norm=False, **kw)
    cfg.get_text_config = lambda: cfg  # as a text-only Hugging Face config answers
    return cfg


def opt_ckpt(cfg, dtype, prefix):
    h, f, wd = cfg.hidden_size, cfg.ffn_dim, cfg.word_embed_proj_dim
    d = prefix + "decoder."
    w = {d + "embed_tokens.weight": rnd(cfg.vocab_size, wd, dtype=dtype),
         d + "embed_positions.weight": rnd(cfg.max_position_embeddings + 2, h, dtype=dtype)}
    if wd != h:
        w[d + "project_in.weight"], w[d + "project_out.weight"] = rnd(h, wd, dtype=dtype), rnd(wd, h, dtype=dtype)
    if cfg.do_layer_norm_before:
        w[d + "final_layer_norm.weight"], w[d + "final_layer_norm.bias"] = rnd(h, dtype=dtype), rnd(h, dtype=dtype)
    for l in range(cfg.num_hidden_layers):
        p = d + f"layers.{l}."
        for x in ("q", "k", "v", "out"):
            w[p + f"self_attn.{x}_proj.weight"], w[p + f"self_attn.{x}_proj.bias"] = rnd(h, h, dtype=dtype), rnd(h, dtype=dtype)
        w[p + "fc1.weight"], w[p + "fc1.bias"] = rnd(f, h, dtype=dtype), rnd(f, dtype=dtype)
        w[p + "fc2.weight"], w[p + "fc2.bias"] = rnd(h, f, dtype=dtype), rnd(h, dtype=dtype)
        for n in ("self_attn_layer_norm", "final_layer_norm"):
            w[p + n + ".weight"], w[p + n + ".bias"] = rnd(h, dtype=dtype), rnd(h, dtype=dtype)
    w["lm_head.weight"] = w[d + "embed_tokens.weight"]
    return w


def opt_expected(w, cfg, tp, prefix):
    H = cfg.num_attention_heads
    src = lambda n: w[prefix + n]

    def at(r):
        e = {"model.decoder.embed_tokens.weight": ref_vocab(src("decoder.embed_tokens.weight"), tp, r),
             "model.decoder.embed_positions.weight": src("decoder.embed_positions.weight")}
        if cfg.word_embed_proj_dim != cfg.hidden_size:
            for n in ("project_in.weight", "project_out.weight"):
                e["model.decoder." + n] = src("decoder." + n)
        if cfg.do_layer_norm_before:
            for n in ("weight", "bias"):
                e["model.decoder.final_layer_norm." + n] = src("decoder.final_layer_norm." + n)
        for l in range(cfg.num_hidden_layers):
            p, q = f"model.decoder.layers.{l}.", f"decoder.layers.{l}."
            for n in ("weight", "bias"):
                e[p + f"self_attn.qkv_proj.{n}"] = ref_qkv(src(q + f"self_attn.q_proj.{n}"),
                                                           src(q + f"self_attn.k_proj.{n}"),
                                                           src(q + f"self_attn.v_proj.{n}"), H, H, tp, r)
                e[p + f"fc1.{n}"] = ref_col(src(q + f"fc1.{n}"), tp, r)
                for ln in ("self_attn_layer_norm", "final_layer_norm"):
                    e[p + f"{ln}.{n}"] = src(q + f"{ln}.{n}")
            e[p + "self_attn.out_proj.weight"] = ref_row(src(q + "self_attn.out_proj.weight"), tp, r)
            e[p + "fc2.weight"] = ref_row(src(q + "fc2.weight"), tp, r)
            # RowParallelLinear keeps the whole bias and adds it on rank 0 only.
            e[p + "self_attn.out_proj.bias"], e[p + "fc2.bias"] = src(q + "self_attn.out_proj.bias"), src(q + "fc2.bias")
        return e
    return at


def test_opt_125m_like():
    """12 heads, pre-LN, vocab 100 padded to 128; 12 layers, so layers.10 / 11 fc1 / fc2 names
    carry two numbers; checkpoint names without the model. prefix."""
    cfg = opt_cfg(hidden_size=48, num_attention_heads=12, ffn_dim=96, word_embed_proj_dim=48,
                  do_layer_norm_before=True)
    assert family_of(cfg) is opt
    w = opt_ckpt(cfg, torch.float16, "")
    check("OPT 125M-like, decoder.* names, vocab padded, FP16", w, cfg, 4, torch.float16, opt_expected(w, cfg, 4, ""))


def test_opt_350m_like():
    """Narrower embedding with project_in / project_out, post-LN, no final layer norm."""
    cfg = opt_cfg(hidden_size=64, num_attention_heads=16, ffn_dim=128, word_embed_proj_dim=32,
                  do_layer_norm_before=False)
    assert family_of(cfg) is opt
    w = opt_ckpt(cfg, torch.float16, "model.")
    check("OPT 350M-like, project_in/out, no final norm, FP16", w, cfg, 4, torch.float16,
          opt_expected(w, cfg, 4, "model."))


if __name__ == "__main__":
    for test in (test_opt_125m_like, test_opt_350m_like):
        test()
