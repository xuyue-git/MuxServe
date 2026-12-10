"""Model families: one file per architecture, as CrossPool keeps one SGLang adapter per
architecture (src/xpool/integrations/sglang/models/), picked by config.json `architectures`.

A family file says what MuxServe needs to know about its architecture, and nothing else:

  ARCHITECTURES        the config.json `architectures` it serves;
  COL_SPLIT, ROW_SPLIT, PRE_PROCESS_WEIGHTS, POST_PROCESS_WEIGHTS
                       how FlexStore splits the parameters over the TP ranks (flexstore/manager.py);
  reshape_weights(weights, job_config, model_config)
                       the checkpoint tensors -> the parameters of SGLang's model (FlexStore);
  decoder(model), attention_layers(model), lm_head_weight(model)
                       where the SGLang worker finds the decoder stack, its attention layers and
                       the output projection (flexserver/sglang_worker.py).

A model of a family listed here needs no code, only a deployment yaml; a new family is one more
file, added to FAMILIES. Whether a model really works is checked per model, not per family
(benchmark/models/README.md). The families after LLaMA share common.py.
"""
from muxserve.models import gemma4, gpt_oss, llama, opt, qwen3, qwen3_5, qwen3_moe

FAMILIES = (llama, qwen3, qwen3_moe, opt, gpt_oss, qwen3_5, gemma4)


def family_of(hf_config):
    """The family file for a checkpoint's config.json."""
    architectures = tuple(getattr(hf_config, "architectures", None) or ())
    for family in FAMILIES:
        if any(name in family.ARCHITECTURES for name in architectures):
            return family
    supported = sorted(name for family in FAMILIES for name in family.ARCHITECTURES)
    raise RuntimeError(f"No MuxServe model family for architectures {list(architectures)}; "
                       f"supported: {supported} (muxserve/models/)")


def kv_heads_per_rank(hf_config, tensor_parallel_size: int) -> int:
    """KV heads on one TP rank. The head-wise KV blocks hold one KV head each, and a GQA model has
    fewer KV heads than query heads. sglang_runtime (the C++ batch scheduler's heads) uses this
    count too; for the original's models (MHA) it equals num_attention_heads // TP."""
    total = getattr(hf_config, "num_key_value_heads", None)
    if total is None:
        total = hf_config.num_attention_heads
    if total % tensor_parallel_size and tensor_parallel_size % total:
        raise RuntimeError(f"{total} KV heads do not split over TP {tensor_parallel_size}")
    # Fewer KV heads than ranks (Gemma 4 E2B): one copy per rank, as common.qkv splits them.
    return max(total // tensor_parallel_size, 1)


def head_dim(hf_config) -> int:
    """The attention head size: config.json `head_dim`, else hidden_size // num_attention_heads
    (128 for the original's LLaMA models, 64 for Llama 3.2 1B, 128 for Qwen3-0.6B whose
    hidden_size // heads is 64)."""
    size = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads
    return max(size, getattr(hf_config, "global_head_dim", None) or 0)
