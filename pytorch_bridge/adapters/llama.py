"""本地 Llama 结构的单文件 safetensors。每段文本留出最后一个词元作为预测标签。"""
from pathlib import Path
import re

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from transformers.models.llama.modeling_llama import (LlamaConfig, LlamaForCausalLM,
                                                       apply_rotary_pos_emb, repeat_kv)

from verify import load
from ..diagnose import check, LLAMA_TRANSFORMERS
from ..probe import DTYPES, digest, probe

QUESTION = "pytorch_bridge/adapters/llama.json"
QUESTION_SHA256 = "395ab2f55404a339db88c5f3dd1bc28e563f75f0b4f1e20d62295c292b24060f"
PACKAGES = ("transformers", "safetensors", "tokenizers")


def sources(plan):
    path = Path(plan["checkpoint"])
    return [path, Path(plan["data"]), path.with_name("config.json"), path.with_name("tokenizer.json")]


def samples(plan):
    _, data, _, tokenizer = sources(plan)
    encoder = Tokenizer.from_file(str(tokenizer))
    encoder.no_padding()
    encoder.no_truncation()
    rows = []
    for row in load(data):
        tokens = encoder.encode(row["text"], add_special_tokens=False).ids
        check(len(tokens) >= 3, "每段文本至少需要两个输入词元和一个标签")
        rows.append((row["id"], tokens[:-1], tokens[-1]))
    return rows


def configure(plan):
    check(plan["environment"]["packages"]["transformers"] in LLAMA_TRANSFORMERS,
          f"此适配器核对过的 transformers 版本为 {LLAMA_TRANSFORMERS}，请用 deps --install 安装测试版本")
    config = load(sources(plan)[2])
    check(config["model_type"] == "llama" and not config.get("rope_interleaved"),
          "仅支持 Llama 的非交错旋转位置编码")
    h, kv = config["num_attention_heads"], config["num_key_value_heads"]
    check(h >= kv > 0 and h % kv == 0, "查询头与键值头分组不符")
    dim = config.get("head_dim", config["hidden_size"] // h)
    site = plan["site"]
    pos = re.fullmatch(r"model\.layers\.(\d+)", site["layer"])
    check(pos and int(pos[1]) < config["num_hidden_layers"], "请用 model.layers.层号 指定解码层")
    site.update(heads=h, kv_heads=kv, head_dim=dim, scoring="softmax", softmax_dtype="fp32",
                proj="self_attn.o_proj", task="next_token", classes=config["vocab_size"],
                position="RoPE", mask="causal", attention="eager")
    rows = samples(plan)
    plan["ids"] = [i for i, _, _ in rows]
    plan["labels"] = [y for _, _, y in rows]
    plan["tokens"] = [tokens for _, tokens, _ in rows]
    check(rows and len(set(plan["ids"])) == len(rows), "重复或空样本")
    for tokens in plan["tokens"]:
        query = len(tokens) - 1 if site["query"] == -1 else site["query"]
        check(0 <= site["target"] <= query < len(tokens) <= config["max_position_embeddings"]
              and query >= 1, "目标被遮蔽、位置越界或无干扰键")
    plan["model"] = dict(name="LlamaForCausalLM", layers=config["num_hidden_layers"],
                         trained=None, weights="local safetensors")


def prepared(plan, dtype):
    checkpoint, _, config, _ = sources(plan)
    cfg = LlamaConfig.from_dict(load(config))
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    model = LlamaForCausalLM(cfg).to(dtype=DTYPES[dtype])
    state = load_file(str(checkpoint), device="cpu")
    if cfg.tie_word_embeddings:
        emb = state["model.embed_tokens.weight"]
        check(torch.equal(emb, state.setdefault("lm_head.weight", emb)), "绑定的词向量与输出权重不同")
    model.load_state_dict(state, strict=True)
    rows = samples(plan)
    data = [([i], (torch.tensor([tokens]),), torch.tensor([label])) for i, tokens, label in rows]
    return model.eval(), data


def expected_tensors(plan, dtype):
    model, data = prepared(plan, dtype)
    tensors = ((str((ids, i)), t) for ids, args, y in data for i, t in enumerate((*args, y)))
    return dict(state_sha256=digest(model.state_dict().items()), inputs_sha256=digest(tensors))


def measure(plan, dtype):
    model, data = prepared(plan, dtype)
    site, device = plan["site"], plan["environment"]["device"]
    batches = [(ids, (x.to(device),), y.to(device)) for ids, (x,), y in data]
    model = model.to(device)
    attn = model.get_submodule(site["layer"]).self_attn
    extra = dict(attn=attn, q=attn.q_proj, k=attn.k_proj, v=attn.v_proj, rotary=model.model.rotary_emb)

    def extract(taps):
        # 使用该次前向实际产生的旋转因子、独立投影和注意力权重，核对重建分数与投影输入。
        q, k, v = [taps[key][1].unflatten(-1, (-1, site["head_dim"])).transpose(1, 2) for key in "qkv"]
        q, k = apply_rotary_pos_emb(q, k, *taps["rotary"][1])
        groups = site["heads"] // site["kv_heads"]
        k, v = repeat_kv(k, groups), repeat_kv(v, groups)
        scores = (q @ k.transpose(-1, -2)) * attn.scaling
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
        return q, k, v, scores.masked_fill(mask, -torch.inf), taps["attn"][1][1]

    raw = probe(model, batches, site, dtype, logits=lambda out: out.logits[:, -1, :],
                extra=extra, extract=extract)
    raw["model"] = plan["model"]
    return raw
