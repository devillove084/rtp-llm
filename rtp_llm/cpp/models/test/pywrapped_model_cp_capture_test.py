"""Request-local capture recovery across the native CP split/restore boundary."""

import os
import tempfile
import time
import unittest
from datetime import timedelta
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

import torch
import torch.distributed as dist

from rtp_llm.device.device_type import is_hip, is_ppu


def _rank(rank, rendezvous):
    from rtp_llm.cpp.models.test import (
        pywrapped_model_cache_store_integration_test as fixture,
    )

    torch.cuda.set_device(rank)
    fixture._extension.init_exec_ctx(rank)
    assert fixture._extension.get_device_id() == torch.cuda.current_device() == rank
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    gathers = []

    def broadcast(tensors, root, mode):
        assert mode == 0 and root == 0
        for tensor in tensors:
            # Startup and owner submission frames live on CPU; NCCL does not.
            staged = tensor.cuda(rank)
            dist.broadcast(staged, src=root)
            tensor.copy_(staged)

    def reduce(tensor, op, mode, dest):
        assert mode == 0 and dest is None
        staged = tensor.cuda(rank)
        dist.all_reduce(staged, op={2: dist.ReduceOp.MAX, 3: dist.ReduceOp.MIN}[op])
        return staged.to(tensor.device)

    def gather(recv, mode, send, inplace):
        assert mode == 0 and len(recv) == 1 and recv[0].device.index == rank
        output = recv[0]
        if inplace:  # LM head: the native caller placed this rank's shard in recv.
            assert not send
            output = output.view(-1)
            local = output.chunk(2)[rank].clone()
            gathers.append("logits")
        else:  # CP: gather the actual rank-local canonical or packed rows.
            (local,) = send
            assert local.size(0) == 4  # Each request pads to four tokens, split across two ranks.
            gathers.append(local.shape[1])
        dist.all_gather_into_tensor(output, local)

    def unexpected(*args):
        raise AssertionError("unexpected point-to-point operation")

    try:
        fixture._install_fake_torchspec_modules()
        os.environ[fixture._MOONCAKE_STORE_KEY_NAMESPACE_ENV] = "TestActor"
        os.environ["MOONCAKE_ASYNC_PUT_POOL_SIZE"] = "2"
        fixture.register_comm_ops(broadcast, reduce, gather, unexpected, unexpected)
        model = fixture.CaptureContextForwardModel(
            failure_stage="hook" if rank else "", layer_ids=(1, 0)
        )
        result = fixture.run_scenario(model, "capture_cp_recovery", forward_count=3)
        assert model.capture_flags == [True, False, True]
        assert result["forward_capture_error_codes"] == [
            fixture.ExceptionType.EXECUTION_EXCEPTION, 0, 0
        ]
        reason = (
            "injected transient hook failure" if rank
            else "recoverable hidden-state capture failure on another TP rank"
        )
        assert reason in result["forward_capture_error_messages"][0]
        assert result["serving_device_healthy"] and not result["capture_fatal"]
        assert gathers == [1, "logits", 1, "logits", 3, 1, "logits"], gathers

        ids = torch.arange(1, 6)
        final = (ids + 30).half().unsqueeze(1)
        assert len(result["forward_hidden_states"]) == len(result["forward_logits"]) == 3
        for hidden, logits in zip(result["forward_hidden_states"], result["forward_logits"]):
            torch.testing.assert_close(hidden, final)
            torch.testing.assert_close(logits, final[[1, 4]].float().expand(-1, 4))
        stores = fixture._FakeEagleMooncakeStore.instances
        assert len(stores) == int(rank == 0)
        if rank == 0:
            assert result["capture_admissions"] == [True, False, True]
            assert result["forward_capture_inflight_samples"][:2] == [0, 0]
            assert result["forward_capture_inflight_bytes"][:2] == [0, 0]
            (batch,) = stores[0].put_batch_calls
            assert batch["request_ids"] == ["rtp_TestActor_2501", "rtp_TestActor_2502"]
            assert batch["capture_metadata"] == {"capture_layer_ids": [1, 0]}
            assert batch["lengths"] == [2, 3] and len(stores[0].puts) == 2
            aux = torch.stack((ids + 20, ids + 10), dim=1).bfloat16()
            for put, rows in zip(stores[0].puts, (slice(0, 2), slice(2, 5))):
                torch.testing.assert_close(put["input_ids"], ids[rows])
                torch.testing.assert_close(put["hidden_states"], aux[rows])
                torch.testing.assert_close(put["last_hidden_states"], final[rows].bfloat16())
    finally:
        fixture.clear_comm_ops()
        dist.destroy_process_group()


class PyWrappedModelCPCaptureTest(unittest.TestCase):
    @unittest.skipIf(is_hip() or is_ppu(), "requires NVIDIA NCCL")
    def test_rank_local_hook_failure_preserves_generation_and_next_capture(self):
        if torch.cuda.device_count() < 2 and int(os.environ.get("GPU_COUNT", "0")) < 2:
            self.skipTest("requires two CUDA devices")
        self.assertGreaterEqual(torch.cuda.device_count(), 2)
        self.assertTrue(dist.is_nccl_available())
        ctx = get_context("spawn")
        children = []
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            try:
                for rank in range(2):
                    child = ctx.Process(target=_rank, args=(rank, rendezvous))
                    child.start()
                    children.append(child)
                deadline = time.monotonic() + 180
                pending = {child.sentinel: rank for rank, child in enumerate(children)}
                while pending:
                    ready = wait(pending, timeout=max(0, deadline - time.monotonic()))
                    if not ready:
                        self.fail(f"CP ranks {list(pending.values())} timed out")
                    for sentinel in ready:
                        rank = pending.pop(sentinel)
                        child = children[rank]
                        child.join()
                        self.assertEqual(child.exitcode, 0, f"CP rank {rank} failed")
            finally:
                for child in children:
                    if child.is_alive():
                        child.terminate()
                for child in children:
                    child.join(timeout=5)
                    if child.is_alive():
                        child.kill()
                        child.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
