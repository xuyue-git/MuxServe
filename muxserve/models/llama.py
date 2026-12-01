"""LLaMA family (LlamaForCausalLM): LLaMA, Llama 2, Llama 3.x.

FlexStore's part is the original's code from flexstore/manager.py (WeightStorage.__init__'s split
lists and WeightStorage.reshape_weights), moved here; the changes are marked "Changed:". It
concatenates q/k/v into SGLang's qkv_proj and gate/up into gate_up_proj per TP rank, the layout of
SGLang's QKVParallelLinear and MergedColumnParallelLinear; k/v are split by KV head, so GQA
checkpoints (Llama 3.x) get their fewer KV heads. The worker's part is where SGLang's
LlamaForCausalLM keeps the decoder stack, the attention layers and the output projection.
"""
import copy
from typing import Dict

import torch
from transformers import PretrainedConfig

ARCHITECTURES = ("LlamaForCausalLM",)

'''
VocabParallelEmbedding: column [vocab, hidden]
lm_head: column [vocab, hidden]

input_layernorm: no tp
post_attn_layernorm: no tp
MLP:
    gate_up_proj: column [interm*2, hidden]
    down_proj: row [hidden, interm]
Attn:
    qkv_proj: column [head_dim*(num_q_heads+num_kv_heads), hidden]
    o_proj: row [num_heads*head_dim, hidden]
'''
# for tensor parallel
COL_SPLIT = ["qkv_proj", "gate_up_proj", "embed_tokens", "lm_head"]
ROW_SPLIT = ["down_proj", "o_proj"]

# for pipeline parallel
PRE_PROCESS_WEIGHTS = ["model.embed_tokens.weight"]
POST_PROCESS_WEIGHTS = ["model.norm.weight", "lm_head.weight"]


def _not_a_parameter(name: str, model_config: PretrainedConfig) -> bool:
    """Checkpoint tensors SGLang's LlamaForCausalLM.load_weights skips: RoPE buffers saved by old
    checkpoints, and lm_head.weight when the output projection is the embedding (Llama 3.2 1B,
    tie_word_embeddings). The original skipped rotary_emb.inv_freq only."""
    if "rotary_emb.inv_freq" in name:
        return True
    if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
        return True
    return bool(getattr(model_config, "tie_word_embeddings", False)) and "lm_head.weight" in name


def reshape_weights(weights: Dict[str, torch.Tensor], job_config,
                    model_config: PretrainedConfig) -> Dict[str, torch.Tensor]:
    '''
    For Llama, this method will cat [w_q,w_k,w_v] and [w_gate, w_up]
    '''
    tp_size = job_config.tensor_parallel_size
    weights_copy = copy.deepcopy(weights)

    q_proj_shard_size = (model_config.hidden_size // tp_size)
    num_kv_heads_replicas = max(
        1, tp_size // model_config.num_key_value_heads)
    num_kv_heads_per_gpu = max(
        1, model_config.num_key_value_heads // tp_size)
    kv_proj_shard_size = (model_config.hidden_size //
                          model_config.num_attention_heads *
                          num_kv_heads_per_gpu)
    attn_weight_specs = [
        # (weight_name, shard_size, offset)
        ("q_proj", q_proj_shard_size, 0),
        ("k_proj", kv_proj_shard_size, q_proj_shard_size),
        ("v_proj", kv_proj_shard_size,
         q_proj_shard_size + kv_proj_shard_size),
    ]
    per_rank_qkv_proj_size = q_proj_shard_size + kv_proj_shard_size * 2
    gate_up_shard_size = model_config.intermediate_size // tp_size
    per_rank_gate_up_proj_size = gate_up_shard_size * 2
    # print(f"tp_size: {tp_size}")
    # print(f"q_proj_shard_size: {q_proj_shard_size}")
    # print(f"kv_proj_shard_size: {kv_proj_shard_size}")
    # print(f"per_rank_qkv_proj_size: {per_rank_qkv_proj_size}")
    # print(f"per_rank_gate_up_proj_size: {per_rank_gate_up_proj_size}")
    for name, loaded_weight in weights.items():
        # Changed: also the RoPE caches and a tied lm_head, as SGLang skips them.
        if _not_a_parameter(name, model_config):
            del weights_copy[name]
            continue

        # q_proj: [q_num_heads*head_dim, hidden], k/v_proj: [k/v_num_heads*head_dim, hidden]
        # cat qkv along the 1st dim: [(2*kv_num_heads+q_num_heads)*head_dim, hidden]
        is_attn_weight = False
        for wname, shard_size, offset in attn_weight_specs:
            if wname not in name:
                continue
            cat_weight_name = name.replace(wname, "qkv_proj")
            # 1. initialization
            if cat_weight_name not in weights_copy:
                # Changed: the checkpoint's dtype (was torch.float16, which a BF16 checkpoint
                # would be rounded to).
                weights_copy[cat_weight_name] = torch.empty(
                    ((q_proj_shard_size + 2 * kv_proj_shard_size) *
                     tp_size, model_config.hidden_size),
                    dtype=loaded_weight.dtype)

            # 2. copy values
            cat_weight = weights_copy[cat_weight_name]
            for tp_rank in range(tp_size):
                if wname in ["k_proj", "v_proj"]:
                    shard_id = tp_rank // num_kv_heads_replicas
                else:
                    shard_id = tp_rank
                # print(
                #     f"### copy from {name}: [{shard_size * shard_id}:{shard_size*(shard_id+1)}] to "
                #     f"{cat_weight_name} [{offset+(tp_rank*per_rank_qkv_proj_size)}:"
                #     f"{offset+shard_size+(tp_rank*per_rank_qkv_proj_size)}]\n"
                # )
                cat_weight[offset +
                           (tp_rank * per_rank_qkv_proj_size):offset +
                           shard_size +
                           (tp_rank * per_rank_qkv_proj_size)].copy_(
                               loaded_weight[shard_size *
                                             shard_id:shard_size *
                                             (shard_id + 1)])
            del weights_copy[name]
            is_attn_weight = True
            break
        if is_attn_weight:
            continue

        # gate_proj: [intermediate_size, hidden], up_proj: [intermediate_size, hidden]
        # cat `gate_proj` and `up_proj` along the 1st dim
        is_gate_up_weight = False
        for stride_id, wname in enumerate(["gate_proj", "up_proj"]):
            if wname not in name:
                continue
            cat_weight_name = name.replace(wname, "gate_up_proj")
            # 1. initialization
            if cat_weight_name not in weights_copy:
                # Changed: the checkpoint's dtype (was torch.float16).
                weights_copy[cat_weight_name] = torch.empty(
                    (loaded_weight.shape[0] * 2,
                     loaded_weight.shape[1]),
                    dtype=loaded_weight.dtype)

            # 2. copy values
            cat_weight = weights_copy[cat_weight_name]
            shard_size = gate_up_shard_size
            for tp_rank in range(tp_size):
                # print(
                #     f"### copy from {name}: [{shard_size * tp_rank}:{shard_size*(tp_rank+1)}] to "
                #     f"{cat_weight_name} [{stride_id*shard_size + tp_rank*shard_size*2}:"
                #     f"{(stride_id+1)*shard_size+tp_rank*shard_size*2}]\n"
                # )
                cat_weight[stride_id * shard_size +
                           (tp_rank * per_rank_gate_up_proj_size):
                           (stride_id + 1) * shard_size +
                           (tp_rank *
                            per_rank_gate_up_proj_size)].copy_(
                                loaded_weight[shard_size *
                                              tp_rank:shard_size *
                                              (tp_rank + 1)])
            del weights_copy[name]
            is_gate_up_weight = True
            break
        if is_gate_up_weight:
            continue

    return weights_copy


# --- The SGLang worker (flexserver/sglang_worker.py) -------------------------------------------

def decoder(model):
    """The decoder stack: forward(input_ids, positions, forward_batch) -> hidden states."""
    return model.model


def attention_layers(model):
    """Each decoder layer's attention (SGLang RadixAttention), in layer order."""
    return [layer.self_attn.attn for layer in model.model.layers]


def lm_head_weight(model):
    """The output projection (the embedding when tied: SGLang sets lm_head = embed_tokens)."""
    return model.lm_head.weight
