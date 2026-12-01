"""CPU check of muxserve/models/qwen3.py (Qwen3ForCausalLM: Qwen3 0.6B, 14B): the head size
from config.json (not hidden_size // heads), q/k norm, tied output projection. How it checks:
tests/suites/integration/models/support.py. From the repository root, in the server environment
(no GPU used):

    set -a; . benchmark/xbench/.env; set +a
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. "$MUXSERVE_ENV/bin/python" tests/suites/integration/models/qwen3/test_adapter.py
"""
import torch

from muxserve.models import family_of, qwen3
from tests.suites.integration.models.support import check, qwen_cfg, qwen_ckpt, qwen_expected


def test_qwen3_head_dim():
    """Qwen3-0.6B-like: head_dim from config.json, not hidden_size // heads; q/k norm; tied."""
    cfg = qwen_cfg("Qwen3ForCausalLM", hidden_size=64, num_attention_heads=16, num_key_value_heads=8,
                   head_dim=16, intermediate_size=64, tie_word_embeddings=True)
    assert family_of(cfg) is qwen3
    w = qwen_ckpt(cfg, torch.bfloat16)
    check("Qwen3, head_dim != hidden/heads, q/k norm, tied, BF16", w, cfg, 4, torch.bfloat16,
          qwen_expected(w, cfg, 4))


if __name__ == "__main__":
    test_qwen3_head_dim()
