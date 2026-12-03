"""Portable CPU reference for the RTPHS v3 ordered auxiliary-slot wire.

read_capture takes a seekable binary stream, not a path: the caller owns open,
mount/locator authorization, digest verification and close. No RTP runtime is
needed. Ship hidden_state_file_contract.py alongside this file for legacy v1/v2
markers and the existing per-row E4M3FN encoder.
Only compressed captures need zstandard. Tensor payloads are little-endian.
"""

import json
import math
import struct
import sys
from functools import lru_cache

import torch

MAGIC = b"RTPHS\x03"
HEADER = struct.Struct("<6sI")
MAX_HEADER = 1 << 16
MAX_WINDOW_LOG = 27
DEFAULT_LIMIT = 1 << 30
LEGACY_FIELDS = ("hidden_states", "input_ids", "last_hidden_states", "hidden_states_scale")
_DTYPES = dict(bf16=torch.bfloat16, fp8_e4m3fn=torch.float8_e4m3fn, uint8=torch.uint8,
               float32=torch.float32, int64=torch.int64)
_E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)


@lru_cache(maxsize=1)
def _contract():
    if __package__:
        from . import hidden_state_file_contract
        return hidden_state_file_contract
    # A filename-based import does not put its directory on sys.path. Resolve
    # only the trusted sibling of this module, never a path from capture data.
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location('hidden_state_file_contract',
                                                  Path(__file__).with_name('hidden_state_file_contract.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_layers(layers):
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("expected nonempty ordered aux_layers")
    plan = []
    for slot in layers:
        if (not isinstance(slot, dict) or slot.keys() != {"layer_id", "dtype", "stage"}
                or type(slot['layer_id']) is not int or slot['layer_id'] < 0
                or slot['dtype'] not in ('bf16', 'fp8_e4m3', 'nvfp4')
                or not isinstance(slot['stage'], str) or not slot['stage'].strip()):
            raise ValueError("invalid layer_id/dtype/stage in aux_layers")
        plan.append({k: slot[k] for k in ('layer_id', 'dtype', 'stage')})
    if len({s['layer_id'] for s in plan}) != len(plan):
        raise ValueError("expected unique layer IDs")
    return plan


def mixed_metadata(plan, tokens, width, codec):
    if (any(type(n) is not int or not 0 < n <= sys.maxsize for n in (tokens, width))
            or codec not in ('raw', 'zstd')):
        raise ValueError("invalid v3 dimensions or codec")
    fields = []

    def add(name, dtype, shape):
        fields.append(dict(name=name, dtype=dtype, shape=shape, nbytes=math.prod(shape) * _DTYPES[dtype].itemsize))

    for i, slot in enumerate(plan):
        prefix = f's{i}.'
        if slot['dtype'] == 'nvfp4':
            if width % 16:
                raise ValueError("NVFP4 width must be divisible by 16")
            add(prefix + 'codes', 'uint8', [tokens, width // 2])
            add(prefix + 'block', 'uint8', [tokens, width // 16])
            add(prefix + 'g', 'float32', [])
        elif slot['dtype'] == 'fp8_e4m3':
            add(prefix + 'codes', 'fp8_e4m3fn', [tokens, width])
            add(prefix + 'scale', 'float32', [tokens])
        else:
            add(prefix + 'values', 'bf16', [tokens, width])
    add('input_ids', 'int64', [tokens])
    add('last_hidden_states', 'bf16', [tokens, width])
    return dict(version=2, profile='aux-slots-v1', codec=codec, aux_layers=plan,
                payload_bytes=sum(f['nbytes'] for f in fields), fields=fields)


def _unique(items):
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("duplicate JSON member in capture header")
    return obj


def _mixed_header(raw):
    try:
        doc = json.loads(raw.decode('utf8'), object_pairs_hook=_unique)
        t, h = doc['fields'][-1]['shape']
        expected = mixed_metadata(validate_layers(doc['aux_layers']), t, h, doc['codec'])
        # Dict equality alone accepts 1.0 and true as integer dimensions.
        if (doc != expected or type(doc['version']) is not int or type(doc['payload_bytes']) is not int or
                any(type(f['nbytes']) is not int or any(type(n) is not int for n in f['shape']) for f in doc['fields'])):
            raise ValueError("v3 field directory does not match aux_layers")
        return expected
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("invalid v3 capture header") from exc


def field_specs(metadata):
    if metadata['version'] == 2:
        return [(f['name'], f['shape'], _DTYPES[f['dtype']]) for f in metadata['fields']]
    return [(k, metadata['tensor_shapes'][k], getattr(torch, metadata['tensor_dtypes'][k]))
            for k in LEGACY_FIELDS if k in metadata['tensor_shapes']]


@lru_cache(maxsize=1)
def _tables():
    e4m3 = torch.arange(127, dtype=torch.uint8, device='cpu').view(torch.float8_e4m3fn).double()
    e2m1 = torch.tensor(_E2M1, dtype=torch.float64, device='cpu')
    return tuple((x[:-1] + x[1:]) * .5 for x in (e4m3, e2m1))


def _nearest_even(x, midpoints):
    idx = torch.searchsorted(midpoints, x.contiguous())
    tie = x == midpoints[idx.clamp_max(len(midpoints) - 1)]
    return (idx + ((idx % 2 == 1) & tie)).byte()


def _finite(x, label):
    if not torch.isfinite(x).all():
        raise ValueError(f"nonfinite {label}")
    return x


def _gradual_underflow():
    # PyTorch's flush-denormal flag is thread-local. Never change the caller's
    # rounding environment or reinterpret a nonzero BF16/FP32 value as zero.
    probe = torch.tensor(1, dtype=torch.int32, device='cpu').view(torch.float32)
    if probe.double().item() == 0:
        raise ValueError("NVFP4 reference requires gradual underflow (disable flush_denormal)")


def _rows(width):
    # Bound the int64 lookup indices and FP64 working set, independently of T.
    return max(1, (128 << 10) // width)


def encode_nvfp4(x):
    """One CPU BF16/FP32 [T,H] sample/slot -> packed bytes, block bytes, scalar FP32 g."""
    if (x.device.type != 'cpu' or x.dtype not in (torch.bfloat16, torch.float32)
            or x.ndim != 2 or not x.numel() or x.size(1) % 16):
        raise ValueError("NVFP4 requires CPU BF16/FP32 [T,H], H divisible by 16")
    _gradual_underflow()
    t, h = x.shape
    lo, hi = torch.aminmax(x)
    peak = _finite(torch.maximum(-lo, hi).double(), 'NVFP4 input')
    g = (peak / 2688).float() if peak else torch.ones_like(peak, dtype=torch.float32)
    if not g > 0:
        raise ValueError("NVFP4 global scale underflow")
    codes = x.new_empty((t, h // 2), dtype=torch.uint8)
    scales = x.new_empty((t, h // 16), dtype=torch.uint8)
    b_mid, q_mid = _tables()
    for start in range(0, t, _rows(h)):
        rows = slice(start, start + _rows(h))
        blocks = x[rows].double().unflatten(-1, (-1, 16))
        a = blocks.abs().amax(-1)
        # The ratios have at most 24-bit numerator and (24+4)-bit
        # denominator significands. FP64 distinguishes non-ties at the
        # dyadic midpoints; an intermediate FP32 division need not.
        b = _nearest_even(a / (6 * g.double()), b_mid)
        b.masked_fill_((a > 0) & (b == 0), 1)
        unit = b.view(torch.float8_e4m3fn).double() * g.double()
        q = _nearest_even(blocks.abs() / unit.masked_fill(unit == 0, 1).unsqueeze(-1), q_mid)
        q |= ((blocks < 0) & (q != 0)).byte() << 3
        q = q.flatten(1)
        codes[rows] = q[:, ::2] | (q[:, 1::2] << 4)
        scales[rows] = b
    return codes, scales, g


def decode_nvfp4(codes, block, g):
    _gradual_underflow()
    t, groups = block.shape
    if (not t or not groups or any(x.device.type != 'cpu' for x in (codes, block, g))
            or codes.shape != (t, groups * 8) or codes.dtype != torch.uint8 or block.dtype != torch.uint8
            or g.shape != () or g.dtype != torch.float32 or not (torch.isfinite(g) & (g > 0))):
        raise ValueError("invalid NVFP4 codes or scales")
    h = groups * 16
    out = codes.new_empty((t, h), dtype=torch.bfloat16)
    signed = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device='cpu')
    for start in range(0, t, _rows(h)):
        rows = slice(start, start + _rows(h))
        c, b = codes[rows], block[rows]
        q = torch.stack((c & 15, c >> 4), dim=-1).reshape(-1, groups, 16)
        if (b > 126).any() or (q == 8).any() or ((b == 0) & q.any(-1)).any():
            raise ValueError("invalid NVFP4 block scale, negative zero or nonzero code in zero block")
        vals = signed[q.long()]
        vals.mul_(b.view(torch.float8_e4m3fn).float().unsqueeze(-1)).mul_(g)
        out[rows] = _finite(vals.flatten(1).bfloat16(), 'NVFP4 reconstruction')
    return out


def encode_mixed_fields(packed, input_ids, *, aux_layers):
    """Encode one CPU BF16 sample into ordered v3 wire tensors (no container I/O)."""
    plan = validate_layers(aux_layers)
    if packed.device.type != 'cpu' or packed.dtype != torch.bfloat16 or packed.ndim != 2 or not packed.numel():
        raise ValueError("expected CPU BF16 [T,(L+1)*H]")
    width, remainder = divmod(packed.size(1), len(plan) + 1)
    if (not width or remainder or input_ids.device.type != 'cpu'
            or input_ids.dtype != torch.int64 or input_ids.shape != (packed.size(0),)):
        raise ValueError("invalid packed width or input_ids")
    tensors = {}
    for i, slot in enumerate(plan):
        x = packed.narrow(1, i * width, width)
        prefix = f's{i}.'
        if slot['dtype'] == 'nvfp4':
            tensors[prefix + 'codes'], tensors[prefix + 'block'], tensors[prefix + 'g'] = encode_nvfp4(x)
        elif slot['dtype'] == 'fp8_e4m3':
            if not torch.isfinite(x).all():
                raise ValueError("nonfinite FP8 input")
            tensors[prefix + 'codes'], scale = _contract().quantize_aux_hidden_states(x, 1)
            tensors[prefix + 'scale'] = scale.squeeze(-1)
        else:
            tensors[prefix + 'values'] = x.contiguous()
    tensors.update(input_ids=input_ids.contiguous(), last_hidden_states=packed[:, -width:].contiguous())
    return tensors


def decode_fp8(codes, scale):
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid FP8 scale")
    return _finite((codes.float() * scale.unsqueeze(-1)).bfloat16(), 'FP8 reconstruction')


def materialize(metadata, tensors):
    """Return BF16 auxiliary/final and int64 IDs; scales are applied once."""
    if metadata['version'] == 1:
        aux = tensors['hidden_states']
        if 'hidden_states_scale' in tensors:
            aux = decode_fp8(aux.unflatten(-1, (len(metadata['capture_layer_ids']), -1)),
                             tensors['hidden_states_scale']).flatten(1)
    else:
        layers = metadata['aux_layers']
        tokens, width = tensors['last_hidden_states'].shape
        aux = tensors['last_hidden_states'].new_empty((tokens, width * len(layers)))
        for i, layer in enumerate(layers):
            p = f's{i}.'
            if layer['dtype'] == 'bf16':
                values = tensors[p + 'values']
            elif layer['dtype'] == 'fp8_e4m3':
                values = decode_fp8(tensors[p + 'codes'], tensors[p + 'scale'])
            else:
                values = decode_nvfp4(tensors[p + 'codes'], tensors[p + 'block'], tensors[p + 'g'])
            aux.narrow(1, i * width, width).copy_(values)
    return dict(hidden_states=aux, input_ids=tensors['input_ids'], last_hidden_states=tensors['last_hidden_states'])


def tensor_bytes(tensor):
    # numpy need not support BF16/FP8: expose contiguous CPU storage as bytes.
    # Even contiguous unit-size dimensions may have arbitrary strides.
    flat = tensor.as_strided((tensor.numel(),), (1,))
    return memoryview(flat.view(torch.uint8).numpy())


def _exact(src, count):
    data = src.read(count)
    if len(data) == count:
        return data
    result = bytearray()
    while len(result) < count:
        if not data:
            raise ValueError("truncated capture file")
        result.extend(data)
        if len(result) < count:
            data = src.read(count - len(result))
    return bytes(result)


class _FrameInput:
    """Give read_to_iter a strict single-frame boundary despite its input read-ahead."""

    def __init__(self, src, encoded):
        self.src = src
        self.remaining = encoded

    def read(self, size):
        # read_to_iter stops at a completed frame *or* an empty read. Only the
        # former is success. Keep the last byte separate so a read containing
        # the frame end can never hide a trailing byte in decoder read-ahead.
        if self.remaining == 0:
            raise ValueError("truncated Zstandard frame")
        data = _exact(self.src, min(size, max(1, self.remaining - 1)))
        self.remaining -= len(data)
        return data


def _zstd_blocks(src, logical, encoded):
    import zstandard

    try:
        start = src.tell()
        header = _exact(src, min(encoded, 18))  # Maximum Zstandard frame header size; parsed by the library.
        params = zstandard.get_frame_parameters(header)
        if (not header.startswith(zstandard.FRAME_HEADER) or params.content_size != logical or
                not params.has_checksum or params.dict_id or params.window_size > 1 << MAX_WINDOW_LOG
                or logical > encoded * 32768):
            raise ValueError("invalid Zstandard frame size, checksum flag, dictionary or window")
        src.seek(start)
        source = _FrameInput(src, encoded)
        produced = 0
        for chunk in zstandard.ZstdDecompressor().read_to_iter(source, write_size=min(logical, 128 << 10)):
            produced += len(chunk)
            if produced > logical:
                raise ValueError("Zstandard payload exceeds tensor byte count")
            yield memoryview(chunk)
        if source.remaining or src.read(1):
            raise ValueError("trailing bytes after Zstandard frame")
        if produced != logical:
            raise ValueError("Zstandard payload length differs from tensor byte count")
    except zstandard.ZstdError as exc:
        raise ValueError(f"invalid Zstandard capture payload: {exc}") from exc


def read_header(src, size, max_sample_bytes):
    if sys.byteorder != 'little':
        raise RuntimeError("capture files require a little-endian host")
    magic, length = HEADER.unpack(_exact(src, HEADER.size))
    if magic not in (b'RTPHS\x01', b'RTPHS\x02', MAGIC) or not 0 < length <= MAX_HEADER:
        raise ValueError("invalid capture header")
    raw = _exact(src, length)
    if magic == MAGIC:
        metadata = _mixed_header(raw)
        codec = 'none' if metadata['codec'] == 'raw' else 'zstd'
    else:
        metadata = _contract().decode_capture_metadata(raw)
        if set(metadata['tensor_shapes']) - set(LEGACY_FIELDS):
            raise ValueError("unsupported capture tensor")
        codec = 'none' if magic == b'RTPHS\x01' else 'zstd'
    logical = sum(math.prod(shape) * dtype.itemsize for _, shape, dtype in field_specs(metadata))
    if logical > max_sample_bytes:
        raise ValueError(f"{logical} decoded tensor bytes exceed max_sample_bytes={max_sample_bytes}")
    encoded = size - src.tell()
    if encoded <= 0 or (codec == 'none' and encoded != logical):
        raise ValueError("capture file length does not match tensor metadata")
    return metadata, logical, size, codec


def read_payload(src, metadata, logical, size, codec):
    blocks = None
    if codec == "zstd":
        blocks = _zstd_blocks(src, logical, size - src.tell())
        block = next(blocks, None)  # Validate frame header before allocating tensors.
    tensors = {}
    for field, shape, dtype in field_specs(metadata):
        tensor = torch.empty(shape, device="cpu", dtype=dtype)
        view = tensor_bytes(tensor)
        while view:
            if blocks is None:
                n = src.readinto(view)
                if not n:
                    raise ValueError(f"truncated capture tensor: {field}")
            else:
                if block is None:
                    raise ValueError(f"truncated compressed capture tensor: {field}")
                n = min(len(view), len(block))
                view[:n] = block[:n]
                block = block[n:]
                if not block:
                    block = next(blocks, None)
            view = view[n:]
        tensors[field] = tensor
    if blocks is not None and block is not None:
        raise ValueError("excess decoded capture bytes")
    return dict(tensors=tensors, metadata=metadata, logical_bytes=logical, file_bytes=size, codec=codec)


def read_capture(src, *, max_sample_bytes=DEFAULT_LIMIT, max_materialized_bytes=DEFAULT_LIMIT):
    """Read a whole capture; return metadata, byte counts, codec and materialized tensors.

    The caller retains the stream. Limits cover wire tensors and returned tensors
    separately, not the peak process RSS including codec intermediates.
    """
    if any(type(n) is not int or not 0 < n <= sys.maxsize for n in (max_sample_bytes, max_materialized_bytes)):
        raise ValueError("invalid capture byte limit")
    size = src.seek(0, 2)
    src.seek(0)
    metadata, logical, size, codec = read_header(src, size, max_sample_bytes)
    if metadata['version'] == 2:
        tokens, width = metadata['fields'][-1]['shape']
        layers = len(metadata['aux_layers'])
    else:
        tokens, width = metadata['tensor_shapes']['last_hidden_states']
        layers = len(metadata['capture_layer_ids'])
    if tokens * (8 + (layers + 1) * width * 2) > max_materialized_bytes:
        raise ValueError("capture exceeds max_materialized_bytes")
    sample = read_payload(src, metadata, logical, size, codec)
    sample['tensors'] = materialize(metadata, sample['tensors'])
    return sample
