"""本地 SmolLM2-135M，在第 15 号层修改缩放和归一化。原权重文件保持不变。"""
from types import MethodType

import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from examples.model_llama import build as standard


def gated_forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
    if self.training or attention_mask is None or kwargs.get("past_key_values") is not None:
        raise ValueError("示例仅接受无缓存的因果推理")
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    q, k, v = [proj(hidden_states).view(shape).transpose(1, 2)
               for proj in (self.q_proj, self.k_proj, self.v_proj)]
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    k, v = (repeat_kv(t, self.num_key_value_groups) for t in (k, v))
    scores = (q @ k.transpose(2, 3)) * self.scaling + attention_mask
    weights = torch.sigmoid(scores)
    context = (weights @ v).transpose(1, 2).contiguous()
    return self.o_proj(context.reshape(*hidden_states.shape[:-1], -1)), weights


def modify(model, index):
    attn = model.model.layers[index].self_attn
    attn.scaling *= 1.5
    attn.forward = MethodType(gated_forward, attn)


def build():
    case = standard()
    modify(case["model"], 15)
    return case
