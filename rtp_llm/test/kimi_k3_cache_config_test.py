import unittest
from dataclasses import replace
from unittest.mock import patch

from rtp_llm.models.kimi_k3.kimi_k3 import KimiK3, KimiK3ModelConfig, KimiK3Mtp
from rtp_llm.models.kimi_k3.kimi_k31 import KimiK31, KimiK31Mtp
from rtp_llm.ops import (
    CPRotateMethod,
    DataType,
    HybridAttentionType,
    KVCacheConfig,
    KvCacheDataType,
    KVCacheSpecType,
    ParallelismConfig,
    RoleType,
    TpCacheTransferMode,
)
from rtp_llm.utils.model_weight import W


class KimiK3MainCacheConfigTest(unittest.TestCase):
    def test_target_and_draft_select_compact_from_the_same_config(self):
        for model_type in ("kimi_k3", "kimi_k3_mtp"):
            with self.subTest(model_type=model_type):
                config = KimiK3ModelConfig()
                config.model_type = model_type
                self.assertTrue(config.use_page_rr_kv_cache)

    def test_compact_only_model_rejects_disabling_page_rr(self):
        for owner in (KimiK3, KimiK3Mtp):
            with self.subTest(owner=owner.__name__):
                config = KimiK3ModelConfig()
                config.use_page_rr_kv_cache = False
                with self.assertRaisesRegex(
                    ValueError, "requires compact local PageRR"
                ):
                    owner._post_build_model_config(config)

    def test_hybrid_schedule_builds_separate_main_cache_groups(self):
        config = KimiK3ModelConfig()
        config.num_layers = 4
        KimiK3._parse_hybrid_attention_config(
            {"linear_attn_config": {"kda_layers": [1, 2, 3], "full_attn_layers": [4]}},
            config,
        )
        KimiK3._post_build_model_config(config)

        self.assertEqual(
            config.hybrid_attention_config.hybrid_attention_types,
            [
                HybridAttentionType.LINEAR,
                HybridAttentionType.LINEAR,
                HybridAttentionType.LINEAR,
                HybridAttentionType.NONE,
            ],
        )
        self.assertEqual(
            [descs[0].tag for descs in config.kv_cache_spec_descs],
            ["linear", "linear", "linear", "full"],
        )
        self.assertEqual(
            [descs[0].cache_type for descs in config.kv_cache_spec_descs],
            [
                KVCacheSpecType.LINEAR,
                KVCacheSpecType.LINEAR,
                KVCacheSpecType.LINEAR,
                KVCacheSpecType.MLA,
            ],
        )
        self.assertEqual(
            [descs[0].tp_transfer_mode for descs in config.kv_cache_spec_descs],
            [TpCacheTransferMode.LINEAR_QKV] * 3 + [TpCacheTransferMode.LEGACY],
        )

    def test_model_precision_uses_fp8_cache_config_and_preserves_bf16_draft(self):
        for model_type in ("kimi_k3", "kimi_k3_mtp"):
            quantizations = ("", "FP8_PER_BLOCK") if model_type == "kimi_k3" else ("",)
            for enabled in (None, False, True):
                for quantization in quantizations:
                    with self.subTest(
                        model_type=model_type,
                        fp8_kv_cache=enabled,
                        quantization=quantization,
                    ):
                        config = KimiK3ModelConfig()
                        config.model_type = model_type
                        # ModelFactory sets the draft role before precision setup.
                        config.is_mtp = model_type == "kimi_k3_mtp"
                        config.config_dtype = "bfloat16"
                        config.quantization = quantization
                        cache_config = None
                        if enabled is not None:
                            cache_config = KVCacheConfig()
                            cache_config.fp8_kv_cache = int(enabled)
                        config.init_precision_config(cache_config, "BF16")
                        expect_fp8 = bool(enabled) and model_type == "kimi_k3"
                        self.assertEqual(config.attn_config.mla_fp8_compute, expect_fp8)
                        self.assertEqual(
                            config.attn_config.kv_cache_dtype,
                            KvCacheDataType.FP8 if expect_fp8 else KvCacheDataType.BASE,
                        )
                        self.assertEqual(config.data_type, DataType.TYPE_BF16)
                        self.assertEqual(
                            config.attention_projection_quant_config is not None,
                            quantization == "FP8_PER_BLOCK",
                        )

    def test_kda_replay_cache_uses_per_channel_gate(self):
        config = KimiK3ModelConfig()
        KimiK3._parse_attention_config(
            {
                "num_attention_heads": 96,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "kv_lora_rank": 512,
                "v_head_dim": 128,
                "linear_attn_config": {"num_heads": 96, "head_dim": 128},
            },
            config,
        )

        linear = config.linear_attention_config
        self.assertEqual(linear.linear_key_head_dim, 128)
        self.assertEqual(linear.linear_value_head_dim, 128)
        self.assertEqual(linear.linear_num_value_heads, 96)
        # KDA's forget gate has one value per key channel, not per head.
        self.assertTrue(linear.replay_vector_gate)


class KimiK3MtpMediaTokenConfigTest(unittest.TestCase):
    def setUp(self):
        backend = patch.dict("os.environ", {"KIMI_K3_KDA_PREFILL_BACKEND": "rtp"})
        backend.start()
        self.addCleanup(backend.stop)

    @staticmethod
    def _checkpoint_config():
        return {
            "model_type": "kimi_k3",
            "text_config": {
                "model_type": "kimi_linear",
                "num_hidden_layers": 4,
                "num_nextn_predict_layers": 1,
                "hidden_size": 64,
                "vocab_size": 128,
                "max_position_embeddings": 128,
                "intermediate_size": 32,
                "num_attention_heads": 8,
                "q_lora_rank": 32,
                "kv_lora_rank": 32,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 8,
                "num_experts": 16,
                "num_experts_per_token": 2,
                "moe_intermediate_size": 32,
                "routed_expert_hidden_size": 32,
                "num_shared_experts": 1,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "attn_res_block_size": 4,
                "mla_use_nope": True,
                "mla_use_output_gate": True,
                "linear_attn_config": {
                    "num_heads": 8,
                    "head_dim": 8,
                    "gate_lower_bound": -5.0,
                    "kda_layers": [1, 2, 3],
                    "full_attn_layers": [4, 5],
                },
                "quantization_config": {
                    "format": "mxfp4-pack-quantized",
                    "config_groups": {
                        "group_0": {"weights": {"num_bits": 4, "group_size": 32}}
                    },
                },
            },
        }

    def test_capture_capability_and_dispatch_follow_loaded_model_identity(self):
        from types import SimpleNamespace

        import torch
        from torch import nn

        from rtp_llm.models_py.model_desc import kimi_k3, kimi_k3_mtp
        from rtp_llm.ops.compute_ops import PyAttentionInputs

        parallel = ParallelismConfig()
        parallel.role_type = RoleType.PDFUSION
        hidden = torch.ones(1, 2)
        weights = SimpleNamespace(
            weights=[{key: hidden for key in (W.mla_kv_b_w, "kimi_k3.mtp.enorm", "kimi_k3.mtp.hnorm")}]
            * 4,
            get_global_weight=lambda _: hidden,
        )
        attn = PyAttentionInputs()
        attn.is_prefill = True
        inputs = SimpleNamespace(input_ids=torch.ones(1), attention_inputs=attn)

        def layers(*args, capture=None, **kwargs):
            if capture is not None:
                capture.capture_layer(0, hidden)
            return hidden

        for owner in (KimiK3, KimiK31, KimiK3Mtp, KimiK31Mtp):
            with self.subTest(owner=owner.MODEL_TYPE):
                checkpoint = self._checkpoint_config()
                checkpoint["model_type"] = owner.HF_MODEL_TYPE
                text = checkpoint["text_config"]
                draft = issubclass(owner, KimiK3Mtp)
                if not draft:
                    text["linear_attn_config"]["full_attn_layers"] = [4]
                if owner is KimiK31:
                    text["dsa_config"] = dict(
                        dsa_layers=[4], index_num_heads=32, index_head_dim=128,
                        index_topk=512, index_rope_dim=0, index_k_norm_type="layernorm",
                        index_topk_freq=1, index_skip_topk_offset=1,
                    )
                config = owner._from_config_json(checkpoint)
                self.assertEqual(config.model_type, owner.MODEL_TYPE)
                config.hidden_state_capture_layer_ids = [0]
                # Use the loader's real descriptor selection and constructor;
                # omit checkpoint-sized layers and the GPU workspace allocation.
                loader = SimpleNamespace(_build_python_model=lambda cls, **_: cls(
                    config, parallel, weights, 1, max_moe_tokens=4,
                    prefill_kv_workspace_budget_bytes=1024,
                ))
                with (
                    patch.object(kimi_k3, "Embedding", return_value=nn.Identity()),
                    patch.object(kimi_k3, "KimiK3DecoderLayer", return_value=nn.Identity()),
                    patch.object(kimi_k3.KimiK3Model, "_setup_dsa"),
                    patch.object(kimi_k3, "RMSNorm", return_value=nn.Identity()),
                    patch.object(kimi_k3_mtp, "RMSNorm", return_value=nn.Identity()),
                    patch.object(kimi_k3_mtp.LinearFactory, "create_linear_from_weights", return_value=nn.Identity()),
                ):
                    model = owner._create_python_model(loader)
                self.assertIs(type(model), kimi_k3_mtp.KimiK3MtpModel if draft else kimi_k3.KimiK3Model)
                self.assertIs(model.supports_hidden_state_capture, owner is KimiK31)
                model._query_layout = None
                model._forward_layers = layers
                model._project_local_mtp_input = lambda _: hidden
                for requested in (False, True):
                    inputs.capture_hidden_states = requested
                    outputs = model(inputs, object())
                    torch.testing.assert_close(outputs.hidden_states, hidden)
                    if draft:
                        torch.testing.assert_close(outputs.mtp_target_hidden_states, hidden)
                    else:
                        self.assertIsNone(outputs.mtp_target_hidden_states)
                    if requested and owner is KimiK31:
                        torch.testing.assert_close(outputs.captured_hidden_states, torch.cat((hidden, hidden), -1))
                    else:
                        self.assertIsNone(outputs.captured_hidden_states)

    def test_media_token_is_retained_without_configuring_vit(self):
        for media_token_id in (0, 17, 127):
            with self.subTest(media_token_id=media_token_id):
                checkpoint = self._checkpoint_config()
                checkpoint["media_placeholder_token_id"] = media_token_id
                # Draft token restoration needs no vision processor config or files.
                checkpoint["vision_config"] = {"vt_hidden_size": 8}
                config = KimiK3Mtp._from_config_json(checkpoint)

                self.assertEqual(
                    config.mm_related_params.special_token_ids["image_token_index"],
                    media_token_id,
                )
                self.assertEqual(
                    config.k3_runtime_config.media_placeholder_token_id, media_token_id
                )
                self.assertFalse(config.mm_model_config.is_multimodal)
                self.assertNotIn("vision_config", config.mm_related_params.config)
                self.assertTrue(config.is_mtp)

    def test_text_only_checkpoint_does_not_require_media_token(self):
        config = KimiK3Mtp._from_config_json(self._checkpoint_config())

        self.assertNotIn(
            "image_token_index", config.mm_related_params.special_token_ids
        )
        self.assertIsNone(config.k3_runtime_config.media_placeholder_token_id)
        self.assertFalse(config.mm_model_config.is_multimodal)
        self.assertTrue(config.is_mtp)

    def test_media_token_must_be_an_integer_vocabulary_id(self):
        for media_token_id in (-1, 128, 1.5, True, False, "17"):
            with self.subTest(media_token_id=media_token_id):
                checkpoint = self._checkpoint_config()
                checkpoint["media_placeholder_token_id"] = media_token_id
                with self.assertRaisesRegex(ValueError, "media_placeholder_token_id"):
                    KimiK3Mtp._from_config_json(checkpoint)

    def test_outer_media_token_takes_precedence_over_text_config(self):
        checkpoint = self._checkpoint_config()
        checkpoint["media_placeholder_token_id"] = 17
        checkpoint["text_config"]["media_placeholder_token_id"] = 3
        config = KimiK3Mtp._from_config_json(checkpoint)
        self.assertEqual(config.k3_runtime_config.media_placeholder_token_id, 17)
        self.assertEqual(
            config.mm_related_params.special_token_ids["image_token_index"], 17
        )


class KimiK3MtpMediaTokenPairingTest(unittest.TestCase):
    def setUp(self):
        backend = patch.dict("os.environ", {"KIMI_K3_KDA_PREFILL_BACKEND": "rtp"})
        backend.start()
        self.addCleanup(backend.stop)

    @staticmethod
    def _pair(target_id=None, draft_id=None, *, runtime_id=None):
        target_config = KimiK3ModelConfig()
        draft = KimiK3Mtp._from_config_json(
            KimiK3MtpMediaTokenConfigTest._checkpoint_config()
        )
        for config, media_id in ((target_config, target_id), (draft, draft_id)):
            config.vocab_size = 128
            config.input_vocab_size = 128
            config.hidden_size = 64
            config.data_type = "bf16"
            config.enable_fp32_lm_head = False
            config.mm_model_config.is_multimodal = False
            if media_id is not None:
                config.mm_related_params.special_token_ids["image_token_index"] = (
                    media_id
                )
        draft.k3_runtime_config = replace(
            draft.k3_runtime_config, media_placeholder_token_id=runtime_id
        )
        target = object.__new__(KimiK3)
        target.model_config = target_config
        target.model_config.mm_model_config.is_multimodal = target_id is not None
        return target, draft

    def test_target_fills_missing_runtime_or_special_media_id_without_enabling_vit(
        self,
    ):
        for media_id in (0, 17):
            for special_id, runtime_id in (
                (None, None),
                (media_id, None),
                (None, media_id),
                (media_id, media_id),
            ):
                with self.subTest(
                    media_id=media_id, special_id=special_id, runtime_id=runtime_id
                ):
                    target, draft = self._pair(
                        media_id, special_id, runtime_id=runtime_id
                    )
                    aliases = KimiK3Mtp.speculative_weight_alias_names(target, draft)
                    self.assertEqual(aliases, (W.embedding, W.lm_head))
                    self.assertEqual(
                        draft.mm_related_params.special_token_ids["image_token_index"],
                        media_id,
                    )
                    self.assertEqual(
                        draft.k3_runtime_config.media_placeholder_token_id, media_id
                    )
                    self.assertFalse(draft.mm_model_config.is_multimodal)

    def test_explicit_none_special_id_can_inherit_target_media_token(self):
        target, draft = self._pair(target_id=17)
        draft.mm_related_params.special_token_ids["image_token_index"] = None
        aliases = KimiK3Mtp.speculative_weight_alias_names(target, draft)
        self.assertEqual(aliases, (W.embedding, W.lm_head))
        self.assertEqual(draft.k3_runtime_config.media_placeholder_token_id, 17)
        self.assertEqual(
            draft.mm_related_params.special_token_ids["image_token_index"], 17
        )

    def test_text_only_pair_keeps_weight_aliases_without_media_id_or_vit(self):
        target, draft = self._pair()
        aliases = KimiK3Mtp.speculative_weight_alias_names(target, draft)
        self.assertEqual(aliases, (W.embedding, W.lm_head))
        self.assertIsNone(draft.k3_runtime_config.media_placeholder_token_id)
        for config in (target.model_config, draft):
            self.assertNotIn(
                "image_token_index", config.mm_related_params.special_token_ids
            )
            self.assertFalse(config.mm_model_config.is_multimodal)

    def test_mismatched_runtime_or_special_id_fails_without_partial_inheritance(self):
        for target_id, other_id in ((0, 17), (17, 0)):
            for special_id, runtime_id in (
                (other_id, None),
                (None, other_id),
                (target_id, other_id),
                (other_id, target_id),
            ):
                with self.subTest(
                    target_id=target_id, special_id=special_id, runtime_id=runtime_id
                ):
                    target, draft = self._pair(
                        target_id, special_id, runtime_id=runtime_id
                    )
                    original_ids = dict(draft.mm_related_params.special_token_ids)
                    original_runtime = draft.k3_runtime_config
                    with self.assertRaisesRegex(ValueError, "media"):
                        KimiK3Mtp.speculative_weight_alias_names(target, draft)
                    self.assertEqual(
                        draft.mm_related_params.special_token_ids, original_ids
                    )
                    self.assertIs(draft.k3_runtime_config, original_runtime)

    def test_existing_draft_media_ids_must_be_integer_vocabulary_ids(self):
        for target_id, invalid_id in (
            (0, False),
            (1, True),
            (17, 17.0),
            (17, "17"),
            (17, -1),
            (17, 128),
        ):
            for source in ("special", "runtime"):
                with self.subTest(
                    target_id=target_id, invalid_id=invalid_id, source=source
                ):
                    target, draft = self._pair(
                        target_id,
                        invalid_id if source == "special" else target_id,
                        runtime_id=invalid_id if source == "runtime" else target_id,
                    )
                    original_ids = dict(draft.mm_related_params.special_token_ids)
                    original_runtime = draft.k3_runtime_config
                    with self.assertRaisesRegex(ValueError, "media"):
                        KimiK3Mtp.speculative_weight_alias_names(target, draft)
                    self.assertEqual(
                        draft.mm_related_params.special_token_ids, original_ids
                    )
                    self.assertIs(draft.k3_runtime_config, original_runtime)

    def test_target_media_id_is_validated_before_inheritance(self):
        for media_id in (-1, 128, 1.5, True, False, "17"):
            with self.subTest(media_id=media_id):
                target, draft = self._pair(target_id=media_id)
                original_runtime = draft.k3_runtime_config
                with self.assertRaisesRegex(ValueError, "media"):
                    KimiK3Mtp.speculative_weight_alias_names(target, draft)
                self.assertNotIn(
                    "image_token_index", draft.mm_related_params.special_token_ids
                )
                self.assertIs(draft.k3_runtime_config, original_runtime)


class KimiK31MtpParallelismTest(unittest.TestCase):
    def test_independent_parallelism_preserves_device_and_kv_ownership(self):
        for role, tp_size, dp_size, query_cp in (
            (RoleType.PREFILL, 8, 1, True),
            (RoleType.PDFUSION, 8, 1, True),
            (RoleType.DECODE, 4, 2, False),
        ):
            with self.subTest(role=role, tp_size=tp_size, dp_size=dp_size):
                target = ParallelismConfig()
                preserved = {
                    "role_type": role,
                    "tp_size": tp_size,
                    "dp_size": dp_size,
                    "ep_size": 8,
                    "world_size": 8,
                    "local_world_size": 8,
                    "local_rank": 7,
                    "tp_rank": 7 % tp_size,
                    "dp_rank": 7 // tp_size,
                    "ep_rank": 7,
                    "world_rank": 7,
                }
                for field, value in preserved.items():
                    setattr(target, field, value)
                cp = target.prefill_cp_config
                cp.method = (
                    CPRotateMethod.ALL_GATHER if query_cp else CPRotateMethod.DISABLED
                )
                cp.kv_cache_sharded, cp.prefill_cp_size, cp.preserve_tp_layout = (
                    True,
                    8,
                    query_cp,
                )
                original_cp = {
                    field: getattr(cp, field)
                    for field in (
                        "method",
                        "kv_cache_sharded",
                        "prefill_cp_size",
                        "preserve_tp_layout",
                        "comm_buffer_size",
                    )
                }

                draft = KimiK31Mtp.speculative_parallelism_config(target)

                self.assertIsNot(draft, target)
                self.assertIsNot(draft.prefill_cp_config, cp)
                for field, value in preserved.items():
                    self.assertEqual(getattr(draft, field), value, field)
                    self.assertEqual(getattr(target, field), value, field)
                self.assertEqual(
                    draft.prefill_cp_config.method, CPRotateMethod.DISABLED
                )
                self.assertFalse(draft.prefill_cp_config.is_enabled())
                self.assertFalse(draft.prefill_cp_config.preserve_tp_layout)
                self.assertTrue(draft.prefill_cp_config.kv_cache_sharded)
                self.assertEqual(draft.prefill_cp_config.prefill_cp_size, 8)
                for field, value in original_cp.items():
                    self.assertEqual(
                        getattr(target.prefill_cp_config, field), value, field
                    )
                self.assertEqual(target.prefill_cp_config.is_enabled(), query_cp)


if __name__ == "__main__":
    unittest.main()
