"""CPU check of muxserve/models/__init__.py, which every family shares: a checkpoint's family is
picked by config.json `architectures` (an unknown one is refused), and the KV heads per GPU, which
FlexStore, the scheduler and the runtime all allocate with. From the repository root, in the server
environment (no GPU used):

    set -a; . benchmark/xbench/.env; set +a
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. "$MUXSERVE_ENV/bin/python" tests/suites/integration/models/test_registry.py
"""
from types import SimpleNamespace

from muxserve.models import family_of, kv_heads_per_rank, llama, opt, qwen3


def test_family_of():
    for architecture, family in (("LlamaForCausalLM", llama), ("Qwen3ForCausalLM", qwen3),
                                 ("OPTForCausalLM", opt)):
        assert family_of(SimpleNamespace(architectures=[architecture])) is family, architecture
    print("test_family_of: ok")


def test_unknown_family():
    try:
        family_of(SimpleNamespace(architectures=["FalconForCausalLM"]))  # no family file
    except RuntimeError as error:
        assert "LlamaForCausalLM" in str(error)
    else:
        raise AssertionError("an unknown architecture must be refused")
    print("test_unknown_family: ok")


def test_kv_heads_per_rank():
    assert kv_heads_per_rank(SimpleNamespace(num_key_value_heads=8, num_attention_heads=40), 4) == 2
    assert kv_heads_per_rank(SimpleNamespace(num_attention_heads=32), 4) == 8  # OPT
    assert kv_heads_per_rank(SimpleNamespace(num_key_value_heads=2, num_attention_heads=8), 4) == 1
    for kv in (3, 6):
        try:
            kv_heads_per_rank(SimpleNamespace(num_key_value_heads=kv, num_attention_heads=12), 4)
        except RuntimeError:
            continue
        raise AssertionError(f"{kv} KV heads on TP 4 must be refused")
    print("test_kv_heads_per_rank: ok")


if __name__ == "__main__":
    for test in (test_family_of, test_unknown_family, test_kv_heads_per_rank):
        test()
