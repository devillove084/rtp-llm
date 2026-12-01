"""Real TP transport for non-Query-CP sparse Prefill (including PDFUSION)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import (
    destroy_distributed_environment,
    init_distributed_environment,
)
from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_page_rr_impl import (
    PageRRSparseMlaOp,
)
from rtp_llm.models_py.modules.kimi_k3.dsa import KimiK31DSA
from rtp_llm.ops.compute_ops import PyAttentionInputs
from rtp_llm.ops import HybridAttentionType, NcclCommConfig, ParallelismConfig, RoleType
from rtp_llm.test.utils.port_util import PortManager


def _check_capture_preflight(rank, parallel, device):
    model = KimiK3Model.__new__(KimiK3Model)
    torch.nn.Module.__init__(model)
    model._query_layout = None
    model.prefill_query_cp = False
    model._return_mtp_target_hidden = True
    model.norm = lambda hidden: hidden * 2
    model.tp_size = 2
    model.layers = [SimpleNamespace(layer_type=HybridAttentionType.LINEAR)]
    model.kv_cache = SimpleNamespace(get_layer_cache_groups=lambda _: [SimpleNamespace(tag="linear")])
    model._get_fmha_group_tags = lambda: ("full", "indexer_kv")
    model.dsa_workspace = SimpleNamespace()
    model.weight = model.fmha_config = None
    model.config = SimpleNamespace(hidden_state_capture_layer_ids=[0])
    model._init_capture_context(model._capture_canonical_layer, model._capture_canonical_final)
    model.parallelism_config = parallel

    def batch():
        groups = {}
        for i, tag in enumerate(("linear", "full", "indexer_kv")):
            attn = PyAttentionInputs()
            attn.is_prefill = True
            attn.input_lengths = torch.tensor([1, 3])
            attn.prefix_lengths = torch.tensor([0, 4])
            # Physical IDs and table widths may differ by group and owner.
            attn.kv_cache_kernel_block_id = torch.full((2, i + rank + 1), i + rank)
            groups[tag] = attn
        return SimpleNamespace(
            attention_inputs=groups, input_ids=torch.ones(4, device=device),
            prefill_padding_tokens=0, capture_hidden_states=True,
        )

    def stale_indexer(inputs, device_offsets):
        indexer = inputs.attention_inputs["indexer_kv"]
        indexer.cu_seqlens = torch.tensor([0, 2, 4])
        indexer.cu_seqlens_device = torch.tensor(device_offsets, device=device)

    module = "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_page_rr_impl"
    with patch(module + ".SparseMlaPageRRImpl") as impl, patch.object(
        torch.distributed, "all_gather_object", wraps=torch.distributed.all_gather_object
    ) as vote:
        prepared = object()
        check = unittest.TestCase()
        for fault in ("linear", "indexer_kv", "input_lengths", "prefix_lengths", "cu_seqlens", "rank_segments",
                      "wire", "stale_and_wire", "device_offsets", "primary_indexer", "is_prefill",
                      "is_target_verify", "is_draft_extend", "is_cuda_graph", "is_warmup"):
            with check.subTest(fault=fault):
                inputs = batch()
                groups = inputs.attention_inputs
                impl.prepare_tp_prefill.return_value = (prepared, (2, 4), (128,))
                if rank == 1:
                    if fault in ("linear", "indexer_kv"):
                        del groups[fault]
                    elif fault == "input_lengths":
                        groups["linear"].input_lengths = torch.tensor([2, 2])
                    elif fault == "prefix_lengths":
                        groups["linear"].prefix_lengths = torch.tensor([4, 0])
                    elif fault == "cu_seqlens":
                        groups["linear"].cu_seqlens = torch.tensor([0, 2, 4])
                    elif fault == "rank_segments":
                        for attn in groups.values():
                            attn.input_lengths = torch.tensor([2, 2])
                    elif fault in ("device_offsets", "primary_indexer"):
                        stale_indexer(inputs, [0, 2, 4] if fault == "device_offsets" else [0, 1, 4])
                        if fault == "primary_indexer":
                            inputs.attention_inputs = {"indexer_kv": groups["indexer_kv"], **groups}
                    elif fault in ("wire", "stale_and_wire"):
                        if fault == "stale_and_wire":
                            stale_indexer(inputs, [0, 1, 4])
                        impl.prepare_tp_prefill.return_value = (prepared, (2, 4), (64,))
                    else:
                        setattr(groups["linear"], fault, fault != "is_prefill")
                mismatch = fault in ("rank_segments", "wire", "stale_and_wire")
                with check.assertRaisesRegex(ValueError, "geometry differs" if mismatch else "rank 1"):
                    model._prepare_dsa_tp_batch(inputs)
                vote.assert_called_once()
                impl.assert_not_called()
                vote.reset_mock()
        impl.prepare_tp_prefill.return_value = (prepared, (2, 4), (128,))
        hidden = torch.arange(4, device=device).reshape(4, 1).float()

        def layers(_, inputs, fmha, capture=None):
            if capture is not None:
                capture.capture_layer(0, hidden)
            return hidden

        model._forward_layers = Mock(side_effect=layers)
        # One stale mirror disables taps on *both* ranks, without changing the
        # serving/MTP output. The next admitted batch captures normally.
        for stale in (True, False):
            inputs = batch()
            if rank == 1 and stale:
                stale_indexer(inputs, [0, 1, 4])
            fmha = model.prepare_fmha_impl(inputs)
            output = model.forward(inputs, fmha)
            vote.assert_called_once()
            check.assertEqual(impl.call_count, 2)
            for call in impl.call_args_list:
                check.assertIs(call.kwargs["prepared_prefill"], prepared)
            impl.reset_mock()
            torch.testing.assert_close(output.hidden_states, 2 * hidden)
            torch.testing.assert_close(output.mtp_target_hidden_states, hidden)
            tap = model._forward_layers.call_args.kwargs.get("capture")
            if stale:
                check.assertIsNone(tap)
                check.assertIn("rank 1: stale non-primary indexer_kv", output.capture_error)
                check.assertIsNone(output.captured_hidden_states)
            else:
                check.assertIsNotNone(tap)
                check.assertIsNone(output.capture_error)
                torch.testing.assert_close(output.captured_hidden_states, torch.cat((hidden, 2 * hidden), -1))
            vote.reset_mock()
        # A soft diagnostic cannot override a vote or payload transport failure.
        inputs = batch()
        if rank == 1:
            stale_indexer(inputs, [0, 1, 4])
        for boundary in (impl, vote):
            failure = RuntimeError("transport failed")
            boundary.side_effect = failure
            with check.assertRaises(RuntimeError) as caught:
                model.prepare_fmha_impl(inputs)
            check.assertIs(caught.exception, failure)
            vote.assert_called_once()
            boundary.side_effect = None
            vote.reset_mock()
        for fatal in (torch.OutOfMemoryError("preflight allocation"), ValueError("CUDA error: illegal address")):
            impl.prepare_tp_prefill.side_effect = fatal
            with check.assertRaises(type(fatal)) as caught:
                model._prepare_dsa_tp_batch(batch())
            check.assertIs(caught.exception, fatal)
            vote.assert_not_called()


def _prefill_layout_worker(rank, port):
    torch.cuda.set_device(rank)
    parallel = ParallelismConfig()
    parallel.world_size = parallel.tp_size = parallel.local_world_size = 2
    parallel.world_rank = parallel.local_rank = rank
    parallel.role_type = RoleType.PDFUSION
    parallel.prefill_cp_config.kv_cache_sharded = True
    init_distributed_environment(
        parallel,
        NcclCommConfig(nccl_ip="127.0.0.1"),
        port,
        timeout=60,
    )
    try:
        _check_capture_preflight(rank, parallel, torch.device("cuda", rank))
        op = PageRRSparseMlaOp(
            num_heads=4,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            page_size=128,
            softmax_extra_scale=1.0,
            top_k=8,
            parallelism_config=parallel,
            workspace_owner=SimpleNamespace(
                prefill_query_cp=False, sfa_metadata_free=False
            ),
        )
        full = (
            torch.arange(8 * 8 * 16, dtype=torch.float32, device=f"cuda:{rank}")
            .reshape(8, 8, 16)
            .bfloat16()
        )
        head_shard = full[:, rank * 4 : (rank + 1) * 4].contiguous()
        row_shard = op._prefill(head_shard)
        torch.testing.assert_close(
            row_shard, full[rank * 4 : (rank + 1) * 4], rtol=0, atol=0
        )
        restored = op.communicator.restore_queries(row_shard)
        torch.testing.assert_close(restored, head_shard, rtol=0, atol=0)
        noncontiguous = full[:, rank * 4 : (rank + 1) * 4]
        torch.testing.assert_close(
            op._prefill(noncontiguous), row_shard, rtol=0, atol=0
        )
        # Attention V-up may change the output width; inverse transport must
        # depend on the actual output rather than the query's feature width.
        restored_values = op.communicator.restore_queries(
            row_shard[..., :8].contiguous()
        )
        torch.testing.assert_close(restored_values, head_shard[..., :8], rtol=0, atol=0)
        empty = op._prefill(head_shard[:0])
        assert empty.shape == (0, 8, 16)
        assert op.communicator.restore_queries(empty).shape == (0, 4, 16)
        query_cp = PageRRSparseMlaOp(
            num_heads=8,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            page_size=128,
            softmax_extra_scale=1.0,
            top_k=8,
            parallelism_config=parallel,
            workspace_owner=SimpleNamespace(
                prefill_query_cp=True,
                sfa_metadata_free=False,
                sfa_use_fp8=False,
                mega_a2a=False,
            ),
        )
        query_cp.plan(SimpleNamespace(is_prefill=False), None)
        partial = torch.full(
            (2, 8, 8), 2 + rank * 4, dtype=torch.bfloat16, device="cuda"
        )
        lse = torch.full((2, 8), 0.0 if rank == 0 else 1.5849625, device="cuda")
        lengths = torch.tensor(
            [3, 3 if rank == 0 else 0], dtype=torch.int32, device="cuda"
        )
        merged = query_cp.communicator.combine(partial, lse, lengths, output_dim=8)
        expected = torch.tensor([5.0, 2.0], dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(
            merged, expected[None, :, None].expand(8, 2, 8), rtol=0, atol=0.03125
        )
        # Fix values at the sparse-attention boundary; run the real output gate
        # and replicated projection path, including its final request-row layout.
        attention = object.__new__(KimiK31DSA)
        torch.nn.Module.__init__(attention)
        attention.prologue = "test"
        attention.prefill_query_cp = True
        attention.tp_size, attention.tp_rank = 2, rank
        attention._fp8_output_gate = False
        attention.output = torch.nn.Identity()
        values = merged.transpose(0, 1).reshape(2, 64).contiguous()
        attention._decode_prologue = lambda *_: (values, torch.zeros_like(values))
        actual = attention(
            values,
            {"full": SimpleNamespace(workspace_owner=None)},
            None,
            attention_inputs=SimpleNamespace(valid_token_mask=None),
            metadata=SimpleNamespace(query_layout=None, outer_layout=None),
        )
        torch.testing.assert_close(
            actual, (expected[rank] / 2).expand(1, 64), rtol=0, atol=0.03125
        )
        torch.cuda.synchronize()
    finally:
        destroy_distributed_environment()


class KimiK31PrefillLayoutTest(unittest.TestCase):
    def test_sparse_prefill_head_to_query_and_inverse_transport(self):
        self.assertGreaterEqual(torch.cuda.device_count(), 2, "requires two CI GPUs")
        ports, locks = PortManager().get_consecutive_ports(1)
        try:
            mp.spawn(_prefill_layout_worker, args=(ports[0],), nprocs=2, join=True)
        finally:
            for lock in locks:
                lock.__exit__(None, None, None)


if __name__ == "__main__":
    unittest.main()
