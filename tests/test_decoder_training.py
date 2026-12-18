"""无需下载权重。真实结构用微型随机尺寸，另有本地 checkpoint 端到端示例。"""
from importlib.util import find_spec
import unittest

if find_spec("torch"):
    import torch

    from examples.model_adamw import example
    from tools.model_audit import capture, check
    from tools.model_graph import Unsupported
    from tools.model_lean import DIFFERENT, FINITE, UNKNOWN, generate

    def run_case(case):
        runner, graph, gaps = capture(case)
        return check(case, runner, graph, graph, gaps)

    class Training(unittest.TestCase):
        def test_adam_coupled_and_adamw(self):
            for adam in (True, False):
                c = example("cpu", None)
                if adam:
                    c["optimizer"] = torch.optim.Adam(c["model"].parameters(), lr=.007, weight_decay=.04,
                                                       betas=(.8, .96))
                r = run_case(c)
                self.assertEqual(r["level"], FINITE, r["counterexamples"][:2] or r["gaps"])
                checks = {x["node"] for x in r["steps"][1]["checks"]}
                self.assertTrue({"exp_avg/0.weight", "exp_avg_sq/0.weight", "state_step/0.weight"} <= checks)
                self.assertEqual("max_exp_avg_sq/0.weight" in checks, not adam)

        def test_wrong_adamw_state(self):
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "step"):
                c = example("cpu", None)
                def corrupt(opt, *args):
                    opt.state[c["model"][0].weight][key].add_(.01)
                c["optimizer"].register_step_post_hook(corrupt)
                r = run_case(c)
                self.assertEqual(r["level"], DIFFERENT, key)
                name = "state_step" if key == "step" else key
                self.assertIn(name + "/0.weight", [x["node"] for x in r["steps"][0]["failed"]])

        def test_weight_decay_change(self):
            case = example("cpu", None)
            before = capture(case)[1]
            case["optimizer"].param_groups[0]["weight_decay"] = 0
            runner, after, gaps = capture(case)
            r = check(case, runner, before, after, gaps)
            self.assertEqual(r["level"], DIFFERENT)
            self.assertEqual(r["steps"], [])
            self.assertIn("optimizer.weight_decay", [d["field"] for d in r["changes"]])

        def test_autocast_and_scale(self):
            r = run_case(example("cpu", "bf16"))
            self.assertEqual(r["level"], FINITE, r["gaps"] or r["counterexamples"][:2])
            self.assertEqual([x["forward_dtype"] for x in r["steps"]], ["torch.bfloat16"] * 2)
            self.assertIn("scale", [x["node"] for x in r["steps"][1]["checks"]])

        def test_overflow_is_not_a_valid_step(self):
            c = example("cpu", "bf16")
            c["model"][0].weight.register_hook(lambda g: torch.full_like(g, float("inf")))
            r = run_case(c)
            self.assertEqual(r["level"], UNKNOWN)
            self.assertEqual(r["steps"], [])
            self.assertIn("非有限", r["gaps"][0])

    @unittest.skipUnless(find_spec("transformers"), "需要可选解码器依赖")
    class Decoder(unittest.TestCase):
        @staticmethod
        def make(family="llama"):
            from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
            ck, mk = ((LlamaConfig, LlamaForCausalLM) if family == "llama" else (Qwen2Config, Qwen2ForCausalLM))
            torch.manual_seed(20)
            cfg = ck(vocab_size=23, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, use_cache=False,
                     tie_word_embeddings=family == "llama")
            cfg._attn_implementation = "eager"
            return dict(model=mk(cfg).eval(), inputs=(torch.tensor([[2, 1, 6, 4]]),))

        def test_real_layer_types(self):
            for family in ("llama", "qwen2"):
                case = self.make(family)
                runner, graph, gaps = capture(case)
                result = check(case, runner, graph, graph, gaps)
                self.assertEqual(result["level"], FINITE, result["gaps"] or result["counterexamples"][:2])
                self.assertEqual(len(result["tests"]), 4)
                self.assertEqual(graph["graphs"]["4"]["operators"]["_softmax.default"], 2)
                spec, _, goals, mapping = generate(graph, graph)
                self.assertIn("List.ofFn p.layers", spec)
                self.assertIn("Goal.mask", spec)
                self.assertIn("group", goals)
                self.assertEqual(mapping["weights"]["lm_head.weight"] == "model.embed_tokens.weight",
                                 family == "llama")

        def test_bad_scale_even_when_first_snapshot_is_bad(self):
            case = self.make()
            case["model"].model.layers[0].self_attn.scaling = 1.
            r = run_case(case)
            self.assertEqual(r["level"], DIFFERENT, r["gaps"])
            self.assertIn("weights/0", [x["node"] for x in r["counterexamples"]])
            self.assertIn("score_scale/0", [x["node"] for x in r["counterexamples"]])
            g = capture(case)[1]
            with self.assertRaises(Unsupported):
                generate(g, g)

        def test_rotary_parameters_reconstructed_from_theta(self):
            case = self.make()
            case["model"].model.rotary_emb.inv_freq.zero_()
            r = run_case(case)
            self.assertEqual(r["level"], DIFFERENT, r["gaps"])

        def test_unknown_aten_and_unsupported_options(self):
            case = self.make()
            case["model"].model.layers[0].register_forward_hook(lambda m, args, y: y.atan())
            self.assertIn("atan.default", " ".join(capture(case)[2]))
            case["model"].config.use_cache = True
            with self.assertRaises(Unsupported):
                capture(case)

        def test_decoder_frozen_or_untied(self):
            case = self.make()
            g = capture(case)[1]
            case["model"].model.layers[0].self_attn.q_proj.weight.requires_grad_(False)
            runner, actual, gaps = capture(case)
            result = check(case, runner, g, actual, gaps)
            self.assertEqual(result["level"], DIFFERENT)
            self.assertTrue(any(x["field"].endswith("q_proj.weight.role") for x in result["changes"]))
            case["model"].lm_head.weight = torch.nn.Parameter(case["model"].lm_head.weight.detach().clone())
            with self.assertRaises(Unsupported):
                capture(case)
