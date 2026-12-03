"""V4.1 prefill consumes main's real pybind input fields and ragged bounds."""

import gc
import os
import unittest
import weakref
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.ops.compute_ops import (
    PyAttentionInputs,
    PyContextParallelParams,
    PyModelInputs,
    PyModelOutputs,
)


class NativePrefillInputsTest(unittest.TestCase):
    def test_saved_cp_metadata_does_not_retain_request_inputs(self):
        from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer
        from rtp_llm.models_py.modules.dsv41.transformer import (
            V4Transformer as V41Transformer,
        )

        for transformer in (V4Transformer, V41Transformer):
            with self.subTest(transformer=transformer.__module__):
                lengths = torch.tensor([2, 3], dtype=torch.int32)
                metadata = PyContextParallelParams()
                metadata.prefill_actual_input_lengths_cpu = lengths
                attention = PyAttentionInputs()
                attention.context_parallel_info = metadata
                inputs = PyModelInputs()
                inputs.attention_inputs = {"swa_kv": attention}
                inputs_ref = weakref.ref(inputs)
                model = SimpleNamespace()
                transformer.set_cp_info(
                    model,
                    inputs.attention_inputs["swa_kv"].context_parallel_info,
                    2,
                    0,
                    True,
                )
                inputs.attention_inputs["swa_kv"].context_parallel_info.prefill_actual_input_lengths_cpu = torch.tensor([7])
                self.assertEqual(
                    inputs.attention_inputs["swa_kv"].context_parallel_info.prefill_actual_input_lengths_cpu.tolist(),
                    [7],
                )
                del inputs
                gc.collect()
                self.assertIsNone(inputs_ref())
                self.assertEqual(
                    model._cp_info.prefill_actual_input_lengths_cpu.data_ptr(),
                    lengths.data_ptr(),
                )
                self.assertEqual(
                    (model._cp_size, model._cp_rank, model._kv_cache_sharded),
                    (2, 0, True),
                )
                transformer.set_cp_info(model, None, 1, 0)
                self.assertIsNone(model._cp_info)

    @unittest.skipUnless(
        torch.cuda.is_available(), "native attention factory needs CUDA"
    )
    def test_native_positions_and_missing_host_boundaries(self):
        from rtp_llm.models_py.modules.dsv41.prefill import forward

        for explicit in (False, True):
            for empty_host_bounds in (False, True):
                attention = PyAttentionInputs()
                attention.is_prefill = True
                attention.input_lengths = torch.tensor([2, 3], dtype=torch.int32)
                attention.prefix_lengths = torch.tensor([0, 9], dtype=torch.int32)
                attention.cu_seqlens = torch.tensor(
                    [] if empty_host_bounds else [0, 2, 5], dtype=torch.int32
                )
                attention.cu_seqlens_device = torch.tensor(
                    [0, 2, 5], dtype=torch.int32, device="cuda"
                )
                inputs = PyModelInputs()
                inputs.input_ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
                inputs.attention_inputs = {"swa_kv": attention}
                expected = torch.tensor([0, 1, 9, 10, 11])
                if explicit:
                    inputs.combo_position_ids = expected
                model = SimpleNamespace(set_cp_info=Mock())
                with patch.object(
                    forward, "forward_layers",
                    return_value=PyModelOutputs(torch.zeros(5, 4)),
                ) as layers:
                    output = forward.forward_prefill(model, None, None, inputs)
                torch.testing.assert_close(layers.call_args.args[3].long(), expected)
                self.assertEqual(layers.call_args.args[4].tolist(), [0, 2, 5])
                self.assertEqual(tuple(output.hidden_states.shape), (5, 4))

    @unittest.skipUnless(torch.cuda.is_available(), "native model imports need CUDA")
    def test_prefill_workspace_uses_local_attention_heads(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_base_model import (
            DeepSeekV4Model,
            Dsv4SharedRuntimeBufferStore,
        )

        transformer = SimpleNamespace(
            layers=[SimpleNamespace(attn=SimpleNamespace(n_heads=16))],
            _bind_prefill_workspace_dims=Mock(),
        )
        owner = SimpleNamespace(
            v4=transformer,
            _v4_args=SimpleNamespace(n_heads=64, head_dim=512),
            _prefill_cp_size=1,
            _resolve_prefill_q_token_capacity=lambda: 128,
        )
        with patch.object(
            Dsv4SharedRuntimeBufferStore, "mtp_hidden_requested", return_value=False
        ), patch.object(
            Dsv4SharedRuntimeBufferStore,
            "get_or_create",
            return_value=SimpleNamespace(bind=Mock()),
        ):
            DeepSeekV4Model._bind_runtime_buffers(owner, torch.device("cpu"))
        transformer._bind_prefill_workspace_dims.assert_called_once_with(
            128, 8192, 0, 0, 0
        )


class PrefillCaptureTest(unittest.TestCase):
    """Exercise both production block bodies with distinguishable CPU residual lanes."""

    @staticmethod
    def block(i):
        from rtp_llm.models_py.modules.dsv41.block import AttentionFP8, Block

        layer = Block.__new__(Block)
        torch.nn.Module.__init__(layer)
        layer.layer_id = i
        layer.engram_hashes = layer.engram_token_mask = None
        layer.engram = None
        if i == 1:
            layer.engram = lambda x, *args: x + x.new_tensor([[20], [60]])
        layer.attn = AttentionFP8.__new__(AttentionFP8)
        torch.nn.Module.__init__(layer.attn)
        layer.attn.v41_config = {}
        layer.attn._shared_attention = {"layers": {}}
        layer.attn.can_fuse_prefill_attn_norm_input_quant = Mock(return_value=False)
        layer.attn.forward = lambda x, *args, **kwargs: x
        pre = lambda x: (x[:, 0], None, None)
        attn_post = lambda y, x, *args: x + x.new_tensor([[2], [6]])
        ffn_post = lambda y, x, *args: x
        layer.attn_hc = SimpleNamespace(pre=pre, post=attn_post)
        layer.ffn_hc = SimpleNamespace(pre=pre, post=ffn_post)
        layer._prefill_fast_hc_impls_cached = (pre, pre, attn_post, ffn_post)
        layer.attn_norm = torch.nn.Identity()
        layer.attn_norm.weight = torch.ones(2)
        layer.ffn_norm = torch.nn.Identity()
        layer.ffn = lambda x, ids: x
        layer._try_mega_mhc = lambda *args: None
        layer._cp_sync_after_attn_done = True
        layer._forward_prefill_fast_fp8 = Mock(wraps=layer._forward_prefill_fast_fp8)
        return layer

    def run_prefill(self, fast, selected, requested):
        from rtp_llm.models_py.model_desc import deepseek_v41_base_model as model
        from rtp_llm.models_py.modules.dsv41.prefill import forward

        config = SimpleNamespace(
            num_layers=3, vocab_size=16, inter_size=8, ckpt_path="",
            gen_num_per_cycle=1, capture_aux_hidden_layer_ids=(),
            hidden_state_capture_layer_ids=selected,
        )
        args = SimpleNamespace(
            world_size=1, n_layers=3, n_heads=1, head_dim=2, q_lora_rank=2,
            o_groups=1, n_routed_experts=1, n_activated_experts=1, window_size=3,
            hc_mult=2, compress_ratios=[1, 1, 1], score_func="softmax",
            route_scale=1, swiglu_limit=1, fp8_kv_cache=True, v41_config={},
        )
        with patch.object(model, "_args_from_model_config", return_value=args):
            owner = model.DeepSeekV4Model(config, None, None, None, 1)
        ids = torch.tensor([3, 7, 9])
        embed = lambda ids: torch.stack((ids, ids + 1), dim=-1).float()
        v4 = SimpleNamespace(
            args=args, layers=[self.block(i) for i in range(3)], embed=embed,
            hc_mult=2, fp8_kv_cache=True, set_cp_info=Mock(), _propagate_cp_ctx=Mock(),
            _has_visual_tokens=False, capture_aux_hidden_layer_ids=(),
            _prefill_ws_q_dim=2, _prefill_ws_full_rows=0, _prefill_ws_main_w=0,
            _prefill_ws_idx_w=0, swa_bounded_replay=False,
            _mtp_hidden_buffer=torch.empty(3, 4), _mtp_last_hidden_buffer=None,
            _hc_head_reduce=Mock(side_effect=lambda h: h[:, 0]),
            norm=Mock(side_effect=lambda h: 3 * h),
        )
        v4._write_mtp_hidden_buffer = lambda h, **kw: v4._mtp_hidden_buffer.copy_(h)
        owner.v4, owner.kv_cache = v4, object()
        inputs = SimpleNamespace(
            input_ids=ids, combo_position_ids=torch.tensor([0, 1, 0]),
            attention_inputs=SimpleNamespace(
                is_prefill=True, cu_seqlens=torch.tensor([0, 2, 3]),
                cu_seqlens_device=None, input_lengths_device=None,
                input_lengths=torch.tensor([2, 1]),
            ),
            multimodal_inputs=SimpleNamespace(multimodal_features=[]),
            capture_hidden_states=requested,
            need_all_logits=False, need_all_hidden_states=False,
        )
        with ExitStack() as stack:
            env = {"DSV4_PREFILL_FAST_PATH": str(int(fast)), "DSV41_CED": "1"}
            stack.enter_context(patch.dict(os.environ, env))
            for name in (
                "PrefillWorkspace", "build_and_propagate_prefill_meta_fp8",
                "clear_prefill_meta_shared_fp8", "build_block_tables_batched",
                "create_tagged_cache_store_writer", "host_block_tables",
            ):
                stack.enter_context(patch.object(forward, name, return_value=None))
            plan = stack.enter_context(patch.object(forward.CEDPlan, "create", return_value=None))
            result = owner.forward(inputs)
        self.assertEqual(plan.call_count, int(not requested))
        self.assertEqual(
            [b._forward_prefill_fast_fp8.call_count for b in v4.layers],
            [int(fast), 0, int(fast)],
        )
        v4.norm.assert_called_once()
        v4._hc_head_reduce.assert_called_once()
        base = embed(ids)
        torch.testing.assert_close(result.hidden_states, 3 * (base + 26))
        mtp = torch.cat((base + 26, base + 78), -1)
        torch.testing.assert_close(result.mtp_target_hidden_states, mtp)
        return result, base

    def test_pre_block_post_engram_lane_mean_in_configured_order(self):
        for fast in (False, True):
            with self.subTest(fast=fast):
                result, base = self.run_prefill(fast, (2, 1, 0), True)
                expected = torch.cat((base + 48, base + 44, base, result.hidden_states), -1)
                torch.testing.assert_close(result.captured_hidden_states, expected)
                self.assertIsNone(result.capture_error)

    def test_disabled_and_missing_layer_with_mtp(self):
        result, _ = self.run_prefill(True, (2, 1, 0), False)
        self.assertIsNone(result.captured_hidden_states)
        self.assertIsNone(result.capture_error)
        result, _ = self.run_prefill(True, (0, 7), True)
        self.assertIsNone(result.captured_hidden_states)
        self.assertIn("did not visit configured layers [7]", result.capture_error)


if __name__ == "__main__":
    unittest.main()
