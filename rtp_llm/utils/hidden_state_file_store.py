"""Mounted-file transport for RTP capture, synchronous on the publisher worker.

A committed <key>.capture is a single immutable little-endian file: magic,
uint32 LE metadata length, capture marker JSON v1, then dense raw
payloads in _FIELDS order (no padding). Magic v2 keeps the same JSON v1
header and wraps just the tensor bytes in one checksummed, content-sized
Zstandard frame. Auxiliary and scale columns retain capture_layer_ids order.
Mixed v3 stores ordered per-slot fields; its marker declares raw or zstd.

Visibility is per request, not transactional across a batch. hf3fs FuseOps
implements write, file fsync and hardLink, rejects rename flags and does not
register fsyncdir. Link a closed, fsynced file without replacing any name.
This is a publication receipt, NOT a guarantee of directory-entry, replica or
power-loss durability. A killed writer can leave an unlisted .pending-* file.
"""

import argparse
import hashlib
import json
import logging
import os
import stat
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from itertools import chain
from pathlib import Path
from threading import Lock
from uuid import uuid4

import torch

from rtp_llm.utils import hidden_state_file_codec as wire
from rtp_llm.utils.hidden_state_capture_trace import mark, span
from rtp_llm.utils.hidden_state_file_contract import (
    MAX_CAPTURE_METADATA_BYTES,
    quantize_aux_hidden_states,
    encode_capture_metadata,
    is_store_key,
)

_MAGIC = b"RTPHS\x01"
_ZSTD_MAGIC = b"RTPHS\x02"
# The publisher defaults to a 1 GiB in-flight quota. A larger authorized
# request can still run, but never alongside another staged request.
_STAGE_BUDGET = 1 << 30
_DEFAULT_MAX_SAMPLE_BYTES = 1 << 30
_SUFFIX = ".capture"


def _filename(key):
    if not is_store_key(key):
        raise ValueError(f"invalid capture key: {key!r}")
    return key + _SUFFIX


def _require_hf3fs(fd):
    # Match the mount of the opened directory, not a pathname prefix. All file
    # operations stay relative to this fd even if the mountpoint is replaced.
    with open(f"/proc/self/fdinfo/{fd}") as info:
        mount_id = next((s.split()[1] for s in info if s.startswith("mnt_id:")), None)
    with open("/proc/self/mountinfo") as mounts:
        for entry in mounts:
            if entry.split(" ", 1)[0] == mount_id:
                fs_type = entry.split(" - ", 1)[1].split()[0]
                if fs_type == "fuse.hf3fs":
                    return
                raise ValueError(f"capture root requires fuse.hf3fs, found {fs_type}")
    raise RuntimeError("cannot identify capture root mount")


class _CaptureRoot:
    def __init__(self, root, *, local_protocol=False, io_workers=2, io_depth=2):
        if type(local_protocol) is not bool:
            raise TypeError("local_protocol must be a boolean")
        if not local_protocol:
            # The publisher constructs FileCaptureStore(root); its local test
            # must opt in independently of the chosen directory name.
            env = "RTP_HIDDEN_STATE_CAPTURE_3FS_LOCAL_PROTOCOL_TEST_ONLY"
            switch = os.environ.get(env, "0")
            if switch not in ("0", "1"):
                raise ValueError(f"{env} must be 0 or 1")
            local_protocol = switch == "1"
        if any(type(n) is not int or n <= 0 for n in (io_workers, io_depth)):
            raise ValueError("io_workers and io_depth must be positive integers")
        self.io_workers = io_workers
        self.io_depth = io_depth
        if sys.byteorder != "little":
            raise RuntimeError("capture files require a little-endian host")
        self.root = Path(root).absolute()
        self.local_protocol = local_protocol
        with self._directory():
            pass  # Fail at initialization rather than admitting work to a bad root.

    @contextmanager
    def _directory(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if not self.local_protocol:
                _require_hf3fs(fd)
            yield fd
        finally:
            os.close(fd)


def _write_all(file, view):
    while len(view):
        written = file.write(view)
        if not written:
            raise OSError("short capture write")
        view = view[written:]


class CaptureBatchError(RuntimeError):
    """After drain, __cause__ belongs to failed_key; additional_errors holds the
    remaining original exceptions in request order, not formatted diagnostics.
    """

    def __init__(self, batch_id, keys, count, cause, receipts, additional_errors=()):
        self.additional_errors = tuple(additional_errors)
        self.committed_keys = tuple(keys[:count])
        self.uncommitted_keys = tuple(r['key'] for r in receipts if r['status'] in ('failed', 'not_attempted'))
        self.failed_key = keys[count]
        super().__init__(f"batch {batch_id}: committed {count}/{len(keys)}, "
                         f"first unconfirmed key {self.failed_key}: {cause}")


class _HashingWriter:
    """Hash the encoded bytes, including header and compression trailer, before link."""
    def __init__(self, out):
        self.out = out
        self.digest = hashlib.sha256()

    def write(self, data):
        _write_all(self.out, memoryview(data))
        self.digest.update(data)
        return len(data)


def _discard(directory, temp):
    try:
        os.unlink(temp, dir_fd=directory)
    except OSError:
        # A private alias is not a failed commit. Preserve the original result.
        logging.getLogger(__name__).warning("Could not remove capture staging file %s", temp, exc_info=True)


def _batch_keys(request_ids):
    keys = list(request_ids)
    for key in keys:
        _filename(key)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("put_batch requires nonempty unique request keys")
    return keys


def _stage(fields, index, key, logical, codec):
    result = {}
    with span("file.stage", [key], logical_bytes=logical, codec=codec):
        for field, values in fields.items():
            tensor = values[index].detach()
            if tensor.device.type != "cpu":
                with span("file.d2h", [key], field=field, logical_bytes=tensor.nbytes, codec=codec):
                    tensor = tensor.to("cpu", non_blocking=False, memory_format=torch.contiguous_format)
            result[field] = tensor.contiguous()
    return result


class FileCaptureStore(_CaptureRoot):
    def __init__(self, root, *, local_protocol=False, io_workers=2, io_depth=2,
                 compression="none", compression_level=1):
        if compression not in ("none", "zstd"):
            raise ValueError("compression must be 'none' or 'zstd'")
        if type(compression_level) is not int or not -131072 <= compression_level <= 22:
            raise ValueError("invalid Zstandard compression_level")
        self._put_lock = Lock()
        self.compression = compression
        self.compression_level = compression_level
        super().__init__(root, local_protocol=local_protocol, io_workers=io_workers, io_depth=io_depth)

    def _prepare(self, directory, key, marker, tensors, logical, magic=None):
        """CPU-only pool task. Return ownership of a closed private file, never a key."""
        codec = self.compression
        keys = [key]
        temp = ".pending-" + uuid4().hex
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as out:
                prefix = wire.HEADER.pack(magic or (_MAGIC if codec == "none" else _ZSTD_MAGIC), len(marker)) + marker
                sink = _HashingWriter(out)
                sink.write(prefix)
                if codec == "zstd":
                    import zstandard

                    params = zstandard.ZstdCompressionParameters.from_level(
                        self.compression_level, source_size=logical, write_checksum=True, write_content_size=True
                    )
                    if params.window_log > wire.MAX_WINDOW_LOG:
                        params = zstandard.ZstdCompressionParameters.from_level(
                            self.compression_level, source_size=logical, window_log=wire.MAX_WINDOW_LOG,
                            write_checksum=True, write_content_size=True,
                        )
                    compressor = zstandard.ZstdCompressor(compression_params=params)
                    stream = compressor.stream_writer(sink, size=logical, closefd=False, write_return_read=True)
                else:
                    stream = nullcontext(sink)
                with span("file.encode_write", keys, codec=codec, logical_bytes=logical):
                    with stream as payload:
                        for field, tensor in tensors.items():
                            with span("file.payload_write", keys, field=field, codec=codec, logical_bytes=tensor.nbytes):
                                _write_all(payload, wire.tensor_bytes(tensor))
                expected = len(prefix) + (stream.tell() if codec == "zstd" else logical)
                with span("file.fsync", keys, codec=codec, file_bytes=expected):
                    out.flush()
                    os.fsync(out.fileno())
                staged = os.fstat(out.fileno())
                if staged.st_size != expected:
                    raise OSError("capture file size mismatch after fsync")
            return temp, staged, sink.digest.hexdigest()
        except BaseException:
            _discard(directory, temp)
            raise

    def _commit(self, directory, key, prepared, logical, receipt):
        temp, staged, digest = prepared
        try:
            receipt.update(status='unknown', file_sha256=digest)
            os.link(temp, key + _SUFFIX, src_dir_fd=directory, dst_dir_fd=directory)
        except OSError:
            # A lost link reply is neither a failure nor proof of ownership. Keep
            # this attempt's private name alive while checking the exact final key.
            if not self._linked(directory, key, staged, digest):
                raise
        finally:
            _discard(directory, temp)
        receipt["status"] = "confirmed"
        try:
            mark("file.committed", [key], codec=self.compression, file_bytes=staged.st_size, logical_bytes=logical)
        except Exception:
            # The link already succeeded. A trace failure cannot turn this key
            # into the first uncommitted key in a partial batch receipt.
            logging.getLogger(__name__).warning("Could not trace committed capture %s", key, exc_info=True)

    @staticmethod
    def _linked(directory, key, staged, digest):
        try:
            fd = os.open(_filename(key), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, 'rb') as src:
                final = os.fstat(fd)
                if not (stat.S_ISREG(final.st_mode) and staged.st_ino and final.st_size == staged.st_size
                        and os.path.samestat(staged, final)):
                    return False
                check = hashlib.sha256()
                for block in iter(lambda: src.read(1 << 20), b''):
                    check.update(block)
                return check.hexdigest() == digest and os.path.samestat(
                    final, os.stat(_filename(key), dir_fd=directory, follow_symlinks=False))
        except OSError:
            return False

    def put_batch(self, batch_id, request_ids, hidden_states, input_ids,
                  last_hidden_states, *, capture_metadata, hidden_states_scale=None):
        """Return keyed producer receipts; a partial failure exposes per-key file_receipts."""
        keys = _batch_keys(request_ids)
        fields = dict(hidden_states=hidden_states, input_ids=input_ids, last_hidden_states=last_hidden_states)
        if hidden_states_scale is not None:
            fields["hidden_states_scale"] = hidden_states_scale
        if any(len(values) != len(keys) for values in fields.values()):
            raise ValueError("put_batch requires one tensor per field per request")

        receipts, markers, sizes = [], [], []
        for i in range(len(keys)):
            receipt = {"shapes": {k: v[i].shape for k, v in fields.items()},
                       "dtypes": {k: v[i].dtype for k, v in fields.items()}}
            markers.append(encode_capture_metadata(capture_metadata, receipt))
            receipts.append(receipt)
            sizes.append(sum(v[i].nbytes for v in fields.values()))

        self._publish(batch_id, keys, fields, markers, sizes, self._prepare, receipts)
        return receipts

    def put_mixed_batch(self, batch_id, request_ids, packed, input_ids, lengths, *, aux_layers):
        """Publish BF16 [sum T,(L+1)H] and per-request int64 [T] in declared slot order.

        The last H columns are the BF16 final. The synchronous caller owns the
        inputs until return/drain; CUDA inputs must be ready on its current stream.
        Return ordered wire-field shapes/dtypes (legacy receipts for uniform BF16/FP8).
        """
        keys = _batch_keys(request_ids)
        plan = wire.validate_layers(aux_layers)
        lengths = list(lengths)
        if (len(lengths) != len(keys) or len(input_ids) != len(keys)
                or any(type(t) is not int or t <= 0 for t in lengths)):
            raise ValueError("expected one positive length and ID tensor per key")
        if (not isinstance(packed, torch.Tensor) or packed.layout != torch.strided or packed.ndim != 2
                or packed.dtype != torch.bfloat16 or packed.size(0) != sum(lengths)):
            raise ValueError("expected packed BF16 [sum(lengths),(L+1)*H]")
        width, remainder = divmod(packed.size(1), len(plan) + 1)
        if not width or remainder:
            raise ValueError("invalid packed auxiliary/final width")
        for ids, t in zip(input_ids, lengths):
            if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64 or ids.shape != (t,):
                raise ValueError("expected one int64 [T] input_ids tensor per key")
        fields = dict(packed=packed.split(lengths), input_ids=input_ids)
        kinds = {s['dtype'] for s in plan}
        legacy = kinds in ({'bf16'}, {'fp8_e4m3'})
        codec = 'raw' if self.compression == 'none' else 'zstd'
        markers, sizes, reservations, receipts = [], [], [], []
        for t in lengths:
            if legacy:
                fp8 = kinds == {'fp8_e4m3'}
                specs = [('hidden_states', [t, width * len(plan)], torch.float8_e4m3fn if fp8 else torch.bfloat16),
                         ('input_ids', [t], torch.int64), ('last_hidden_states', [t, width], torch.bfloat16)]
                if fp8:
                    specs.append(('hidden_states_scale', [t, len(plan)], torch.float32))
            else:
                doc = wire.mixed_metadata(plan, t, width, codec)
                specs = wire.field_specs(doc)
            receipt = dict(shapes={k: torch.Size(shape) for k, shape, _ in specs},
                           dtypes={k: dtype for k, _, dtype in specs})
            if legacy:
                marker = encode_capture_metadata({'capture_layer_ids': [s['layer_id'] for s in plan]}, receipt)
            else:
                marker = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode('utf8')
                if len(marker) > MAX_CAPTURE_METADATA_BYTES:
                    raise ValueError("v3 header exceeds 64 KiB")
            size = sum(receipt['shapes'][k].numel() * dtype.itemsize for k, _, dtype in specs)
            markers.append(marker)
            sizes.append(size)
            # Reserve both staged BF16 input and the wire tensors before D2H.
            reservations.append(size + t * (packed.size(1) * 2 + 8))
            receipts.append(receipt)

        def prepare(directory, key, marker, cpu, logical):
            source, ids = cpu['packed'], cpu['input_ids']
            if legacy:
                final = source[:, -width:].contiguous()
                aux = source[:, :-width]
                tensors = dict(hidden_states=aux, input_ids=ids, last_hidden_states=final)
                if kinds == {'fp8_e4m3'}:
                    tensors['hidden_states'], tensors['hidden_states_scale'] = quantize_aux_hidden_states(aux, len(plan))
                else:
                    tensors['hidden_states'] = aux.contiguous()
                return self._prepare(directory, key, marker, tensors, logical)
            tensors = wire.encode_mixed_fields(source, ids, aux_layers=plan)
            return self._prepare(directory, key, marker, tensors, logical, wire.MAGIC)

        self._publish(batch_id, keys, fields, markers, sizes, prepare, receipts, reservations)
        return receipts

    @contextmanager
    def _publication_directory(self, evidence):
        # Keep the ledger outside the directory lifetime: open/mount checks
        # precede every link, and a close error cannot undo an existing link.
        try:
            with self._put_lock, self._directory() as directory:
                yield directory
        except BaseException as cause:
            cause.file_receipts = tuple(evidence)
            raise

    def _publish(self, batch_id, keys, fields, markers, sizes, prepare, receipts, reservations=None):
        evidence = []
        for key in keys:
            _, namespace, request_id = key.split('_')
            evidence.append(dict(key=key, namespace=namespace, request_id=int(request_id), status='not_attempted'))
        if reservations is None:
            reservations = sizes
        # C++ has one publisher worker. Keep the same staging bound if other
        # Python callers share this store instead of multiplying pools/budgets.
        with self._publication_directory(evidence) as directory:
            committed = 0
            pending = deque()
            reserved = 0
            admission_error = None

            def publish_oldest():
                nonlocal committed, reserved
                future = pending[0]
                error = future.exception()  # Keep ownership in pending until the worker is done.
                pending.popleft()
                if error is not None:
                    raise error
                self._commit(directory, keys[committed], future.result(), sizes[committed], evidence[committed])
                reserved -= reservations[committed]
                committed += 1

            serial = len(keys) == 1 or self.io_depth == 1
            try:
                with (nullcontext(None) if serial else ThreadPoolExecutor(
                    max_workers=min(len(keys), self.io_depth, self.io_workers)
                )) as pool:
                    for i, key in enumerate(keys):
                        # Reserve the slot AND bytes before allocating D2H memory.
                        while pending and (len(pending) >= self.io_depth or reserved + reservations[i] > _STAGE_BUDGET):
                            publish_oldest()
                        try:
                            cpu = _stage(fields, i, key, sizes[i], self.compression)
                            if pool is not None:
                                pending.append(pool.submit(prepare, directory, key, markers[i], cpu, sizes[i]))
                                reserved += reservations[i]
                            else:
                                self._commit(directory, key, prepare(directory, key, markers[i], cpu, sizes[i]), sizes[i], evidence[i])
                                committed += 1
                            del cpu
                        except BaseException as exc:
                            # Finish the admitted prefix before reporting this later failure.
                            admission_error = exc
                            break
                    while pending:
                        publish_oldest()
                    if admission_error is not None:
                        primary, admission_error = admission_error, None
                        raise primary
            except BaseException as cause:
                # Executor exit has joined every worker. The primary failure was
                # removed from the ledger; report every remaining failure in key order.
                others = []
                for future in pending:
                    if future.cancelled():
                        continue  # Never ran, so owns neither a file nor a worker exception.
                    error = future.exception()
                    if error is None:
                        _discard(directory, future.result()[0])
                    else:
                        others.append(error)
                if admission_error is not None:
                    others.append(admission_error)
                if committed == len(keys):
                    raise
                if evidence[committed]['status'] == 'not_attempted':
                    evidence[committed]['status'] = 'failed'  # Preparation failed before link.
                if len(keys) == 1:
                    raise
                raise CaptureBatchError(batch_id, keys, committed, cause, evidence, others) from cause
            for receipt, item in zip(receipts, evidence):
                receipt.update(item)


class FileCaptureReader(_CaptureRoot):
    """Limit decoded tensor bytes per sample (not compressed size or process RSS).

    Larger authorized captures require an explicit reader limit. Raising it
    does not raise the multi-sample prefetch budget: an oversized sample is
    decoded alone, just as it was staged alone by the writer.
    """

    def __init__(self, root, *, local_protocol=False, io_workers=2, io_depth=2,
                 max_sample_bytes=_DEFAULT_MAX_SAMPLE_BYTES):
        if type(max_sample_bytes) is not int or not 0 < max_sample_bytes <= sys.maxsize:
            raise ValueError("max_sample_bytes must be a positive host-sized integer")
        self.max_sample_bytes = max_sample_bytes
        super().__init__(root, local_protocol=local_protocol, io_workers=io_workers, io_depth=io_depth)

    def keys(self):
        with self._directory() as directory:
            return sorted(n[:-len(_SUFFIX)] for n in os.listdir(directory)
                          if n.endswith(_SUFFIX) and is_store_key(n[:-len(_SUFFIX)]))

    def _open(self, directory, key):
        fd = os.open(_filename(key), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        src = os.fdopen(fd, "rb")
        try:
            return src, *wire.read_header(src, os.fstat(fd).st_size, self.max_sample_bytes)
        except BaseException:
            src.close()
            raise

    @staticmethod
    def _decode(key, src, metadata, logical, size, codec):
        with src, span("file.decode_read", [key], logical_bytes=logical, file_bytes=size, codec=codec):
            return wire.read_payload(src, metadata, logical, size, codec)

    def read(self, key):
        """Read and verify one sample inline, without an executor."""
        with self._directory() as directory:
            return self._decode(key, *self._open(directory, key))

    def iter_read(self, keys):
        """Yield (key, sample) in order. Use prefetch() or close() on early exit."""
        keys = iter(keys)
        sentinel = object()
        first = next(keys, sentinel)
        if first is sentinel:
            return
        if self.io_depth == 1:
            for key in chain((first,), keys):
                yield key, self.read(key)
            return
        second = next(keys, sentinel)
        if second is sentinel:
            yield first, self.read(first)
            return
        pending = deque()
        reserved = 0
        with self._directory() as directory, ThreadPoolExecutor(max_workers=min(self.io_workers, self.io_depth)) as pool:
            for key in chain((first, second), keys):
                try:
                    plan = self._open(directory, key)
                except Exception:
                    # Preserve ordered delivery of the already admitted prefix.
                    while pending:
                        old_key, _, future = pending.popleft()
                        yield old_key, future.result()
                    raise
                src, _, logical, _, _ = plan
                try:
                    while pending and reserved + logical > _STAGE_BUDGET:
                        old_key, count, future = pending.popleft()
                        yield old_key, future.result()
                        reserved -= count
                        del future
                    pending.append((key, logical, pool.submit(self._decode, key, *plan)))
                    reserved += logical
                except BaseException:
                    src.close()  # Not submitted: this iterator still owns the fd.
                    raise
                if len(pending) == self.io_depth:
                    old_key, count, future = pending.popleft()
                    yield old_key, future.result()
                    reserved -= count
                    del future
            while pending:
                key, _, future = pending.popleft()
                yield key, future.result()
                del future

    def prefetch(self, keys):
        """Context-managed ordered iterator; exit joins all futures even after break."""
        return closing(self.iter_read(keys))


def main():
    parser = argparse.ArgumentParser(description="List capture keys, or verify/read samples in argument order")
    parser.add_argument("root", help="existing hf3fs directory")
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--all", action="store_true", help="read all committed keys instead of listing them")
    parser.add_argument("--io-workers", type=int, default=2)
    parser.add_argument("--io-depth", type=int, default=2)
    parser.add_argument("--max-sample-bytes", type=int, default=_DEFAULT_MAX_SAMPLE_BYTES,
                        help="decoded tensor byte limit per sample (default 1 GiB); raise for authorized larger samples")
    parser.add_argument("--local-protocol", action="store_true", help="test only: allow a non-hf3fs directory")
    args = parser.parse_intermixed_args()
    reader = FileCaptureReader(args.root, local_protocol=args.local_protocol, io_workers=args.io_workers,
                               io_depth=args.io_depth, max_sample_bytes=args.max_sample_bytes)
    if args.all and args.keys:
        parser.error("--all and explicit keys are mutually exclusive")
    if not args.keys and not args.all:
        print(json.dumps(reader.keys()))
        return
    with reader.prefetch(reader.keys() if args.all else args.keys) as samples:
        for key, sample in samples:
            del sample["tensors"]
            print(json.dumps(dict(key=key, **sample)))


if __name__ == "__main__":
    main()
