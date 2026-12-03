"""CPU-only RTPHS mixed-file integration and independent wire vectors."""

import hashlib
import importlib.util
import io
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rtp_llm.utils.hidden_state_file_contract import quantize_aux_hidden_states
from rtp_llm.utils.hidden_state_file_store import CaptureBatchError, FileCaptureReader, FileCaptureStore
from rtp_llm.utils import hidden_state_file_codec as wire


def plan(*kinds):
    return [dict(layer_id=9 - i, dtype=dtype, stage='block_output') for i, dtype in enumerate(kinds)]


class MixedCaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.key = 'rtp_A17_42'
        self.ids = torch.arange(11, 15, dtype=torch.int64)
        self.plan = plan('nvfp4', 'fp8_e4m3')
        self.plan[0]['layer_id'], self.plan[1]['layer_id'] = 7, 2
        self.packed = torch.tensor([2688, 112, 0], dtype=torch.bfloat16).repeat_interleave(16).expand(4, -1)

    def write(self, codec='none'):
        path = self.root / (self.key + '.capture')
        store = FileCaptureStore(self.root, local_protocol=True, compression=codec)
        receipt, = store.put_mixed_batch('b', [self.key], self.packed, [self.ids], [4], aux_layers=self.plan)
        return path, receipt

    @staticmethod
    def standalone():
        # The TS process may load this module by filename without an RTP package.
        spec = importlib.util.spec_from_file_location('standalone_codec', wire.__file__)
        codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(codec)
        return codec

    def test_design_golden_and_standalone_reader(self):
        path, receipt = self.write()
        raw = path.read_bytes()
        self.assertEqual(raw[:10], bytes.fromhex('5254504853038c020000'))
        self.assertEqual(len(raw), 942)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), '404a3de6a3d8acdcda5e611a86137579eda7c1225cb25491cbceeae6ceec8fee')
        self.assertEqual(receipt['shapes']['s0.g'], ())
        self.assertEqual(receipt['dtypes']['s1.codes'], torch.float8_e4m3fn)
        codec = self.standalone()
        with path.open('rb') as src:
            src.read()  # same handle, e.g. after digest verification
            sample = codec.read_capture(src, max_sample_bytes=280, max_materialized_bytes=416)
            self.assertFalse(src.closed)
        self.assertEqual(sample['metadata']['aux_layers'], self.plan)
        ts = sample['tensors']
        self.assertTrue(torch.equal(ts['input_ids'], self.ids))
        self.assertTrue(torch.equal(ts['last_hidden_states'], self.packed[:, -16:]))
        self.assertTrue(torch.equal(ts['hidden_states'], self.packed[:, :-16]))
        for kwargs in ({'max_sample_bytes': 279}, {'max_materialized_bytes': 415}):
            with patch.object(torch, 'empty', side_effect=AssertionError('allocated before size check')):
                with self.assertRaises(ValueError):
                    codec.read_capture(io.BytesIO(raw), **kwargs)

    def test_short_reads_and_eof(self):
        class ShortReader(io.BytesIO):
            def read(self, size):
                return super().read(min(size, 2))

        for i, compression in enumerate(('none', 'zstd')):
            with self.subTest(compression=compression):
                self.key = f'rtp_short_{i}'
                path, _ = self.write(compression)
                sample = wire.read_capture(ShortReader(path.read_bytes()))
                self.assertTrue(torch.equal(sample['tensors']['hidden_states'], self.packed[:, :-16]))
        for truncated in (b'', b'RTPHS', wire.HEADER.pack(wire.MAGIC, 10) + b'abc'):
            with self.subTest(truncated=truncated), self.assertRaisesRegex(ValueError, 'truncated capture file'):
                wire.read_capture(ShortReader(truncated))

    def test_scale_ownership_batch_boundaries_and_strides(self):
        kinds = ['nvfp4', 'bf16', 'nvfp4', 'fp8_e4m3', 'nvfp4']
        for index, compression in enumerate(('none', 'zstd')):
            layers = plan(*kinds)
            if index:
                layers.reverse()
            store = FileCaptureStore(self.root, local_protocol=True, compression=compression)
            keys = [f'rtp_s{index}_{i}' for i in range(2)]
            # Positive/negative per-sample/slot maxima, exact BF16/final and FP8 vectors.
            x = torch.empty(3, (len(layers)+1)*32, dtype=torch.bfloat16)[:, ::2]
            for i, layer in enumerate(layers):
                unit = {'bf16': -1.5, 'fp8_e4m3': 112., 'nvfp4': 2688.}[layer['dtype']]
                x[:, i*16:(i+1)*16] = (unit * 2**i) * torch.tensor([1., -4., 4.])[:, None]
            x[:, -16:] = torch.arange(48).reshape(3, 16)
            ids = [torch.tensor([12]), torch.tensor([21, 22])]
            store.put_mixed_batch('batch', keys, x, ids, [1, 2], aux_layers=layers)
            reader = FileCaptureReader(self.root, local_protocol=True)
            with reader.prefetch(keys) as samples:
                for j, (key, sample) in enumerate(samples):
                    self.assertEqual(sample['metadata']['aux_layers'], layers)
                    for i, layer in enumerate(layers):
                        if layer['dtype'] == 'nvfp4':
                            self.assertEqual(sample['tensors'][f's{i}.g'].item(), (1 if j == 0 else 4) * 2**i)
                    with (self.root / (key+'.capture')).open('rb') as src:
                        ts = wire.read_capture(src)['tensors']
                    expected = x[:1] if j == 0 else x[1:]
                    self.assertTrue(torch.equal(ts['hidden_states'], expected[:, :-16]))
                    self.assertTrue(torch.equal(ts['last_hidden_states'], expected[:, -16:]))
                    self.assertTrue(torch.equal(ts['input_ids'], ids[j]))

    def test_mixed_without_fp4_and_uniform_fp4(self):
        for i, kinds in enumerate((('fp8_e4m3', 'bf16'), ('nvfp4',), ('nvfp4', 'nvfp4'), ('nvfp4',) * 3)):
            with self.subTest(kinds=kinds):
                layers = plan(*kinds)
                key = f'rtp_alt_{i}'
                packed = torch.arange(1, len(layers)+2, dtype=torch.bfloat16).repeat_interleave(16).expand(4, -1)
                store = FileCaptureStore(self.root, local_protocol=True)
                store.put_mixed_batch('alt', [key], packed, [self.ids], [4], aux_layers=layers)
                with (self.root / (key+'.capture')).open('rb') as src:
                    self.assertEqual(src.read(6), wire.MAGIC)
                    result = wire.read_capture(src)
                self.assertEqual(result['metadata']['aux_layers'], layers)
                self.assertTrue(torch.equal(result['tensors']['hidden_states'], packed[:, :-16]))

    def test_uniform_legacy_bytes_and_scale_applied_once(self):
        for ci, compression in enumerate(('none', 'zstd')):
            for di, dtype in enumerate(('bf16', 'fp8_e4m3')):
                with self.subTest(codec=compression, dtype=dtype):
                    store = FileCaptureStore(self.root, local_protocol=True, compression=compression)
                    k1, k2 = [f'rtp_u{ci}{di}_{i}' for i in (1, 2)]
                    layers = plan(dtype, dtype)
                    store.put_mixed_batch('mix', [k1], self.packed, [self.ids], [4], aux_layers=layers)
                    aux = self.packed[:, :-16]
                    scales = None
                    if di:
                        aux, scale = quantize_aux_hidden_states(aux, 2)
                        scales = [scale]
                    store.put_batch('legacy', [k2], [aux], [self.ids], [self.packed[:, -16:]],
                                    capture_metadata={'capture_layer_ids': [9, 8]}, hidden_states_scale=scales)
                    raw = (self.root / (k1+'.capture')).read_bytes()
                    self.assertEqual(raw, (self.root / (k2+'.capture')).read_bytes())
                    self.assertEqual(raw[:6], b'RTPHS' + bytes([ci+1]))
                    self.assertTrue(torch.equal(self.standalone().read_capture(io.BytesIO(raw))['tensors']['hidden_states'],
                                                self.packed[:, :-16]))

    def test_nvfp4_midpoints_nibbles_and_subnormal(self):
        # g=1, b=1 in block 0. Equal midpoints go to the even code, never -0.
        values = [0., -.25, -.75, -1.25, 1.75, 2.5, 3.5, 5., -6., 6., .5, 1., 1.5, 2., 3., 4.]
        x = torch.tensor([values + [2688.]*16 + [2**-12]*16 + [0.]*16], dtype=torch.bfloat16)
        codes, blocks, g = wire.encode_nvfp4(x)
        self.assertEqual(codes[0,:8].tolist(), [0x00, 0xaa, 0x44, 0x66, 0x7f, 0x21, 0x43, 0x65])
        self.assertEqual(blocks.tolist(), [[0x38, 0x7e, 0x01, 0x00]])
        self.assertEqual(codes[0,24:].tolist(), [0]*8)
        self.assertEqual(g.item(), 1.)
        restored = wire.decode_nvfp4(codes, blocks, g)
        self.assertEqual(restored[0,:16].tolist(), [0., 0., -1., -1., 2., 2., 4., 4., -6., 6., .5, 1., 1.5, 2., 3., 4.])
        tiny = torch.full((1,16), 2**-130, dtype=torch.bfloat16)
        codes, blocks, g = wire.encode_nvfp4(tiny)
        self.assertTrue(0 < g.item() < torch.finfo(torch.float32).tiny)
        self.assertTrue(torch.equal(wire.decode_nvfp4(codes, blocks, g), tiny))
        codes, blocks, g = wire.encode_nvfp4(torch.zeros_like(tiny))
        self.assertEqual((codes.sum().item(), blocks.sum().item(), g.item()), (0, 0, 1.))

        with self.assertRaisesRegex(ValueError, 'underflow'):
            wire.encode_nvfp4(torch.full((1, 16), 2**-149, dtype=torch.float32))

    def test_corrupt_wire_rejected(self):
        path, _ = self.write()
        raw = path.read_bytes()
        offset = 662
        def replaced(start, data):
            return raw[:start] + data + raw[start+len(data):]
        invalid = [raw[:-1], raw + b'x', replaced(5, b'\x04'), replaced(6, struct.pack('<I', 65537)),
                   replaced(offset, b'\x78'), replaced(offset+32, b'\x80'), replaced(offset+32, b'\x00'),
                   replaced(offset+36, struct.pack('<f', float('nan'))), replaced(offset+36, struct.pack('<f', 0.)),
                   replaced(offset+40, b'\x7f'), replaced(offset+104, struct.pack('<f', -1.))]
        header = raw[10:offset]
        for before, after in ((b'"version":2',b'"version":2,"version":2'), (b'"s0.g"',b'"s1.g"'),
                              (b'"codec":"raw"',b'"codec":"zip"'), (b'"nvfp4"',b'"fp4"'),
                              (b'"shape":[4,8]',b'"shape":[4.0,8]'), (b'"payload_bytes":280',b'"payload_bytes":1')):
            altered = header.replace(before, after)
            self.assertNotEqual(altered, header)
            invalid.append(wire.HEADER.pack(wire.MAGIC,len(altered)) + altered + raw[offset:])
        for i, blob in enumerate(invalid):
            with self.subTest(i=i), self.assertRaises(ValueError):
                wire.read_capture(io.BytesIO(blob))
        self.key = 'rtp_Z_0'
        z = self.write('zstd')[0].read_bytes()
        for blob in (z[:-1], z + b'x', z[:-1]+bytes([z[-1]^1])):
            with self.assertRaises(ValueError):
                wire.read_capture(io.BytesIO(blob))

    def test_rejected_batch_and_partial_no_replace(self):
        store = FileCaptureStore(self.root, local_protocol=True)
        for layers, x, ids, lengths in ((self.plan, self.packed.float(), self.ids, [4]),
                                       (self.plan, self.packed, self.ids.int(), [4]),
                                       (self.plan, self.packed, self.ids, [3]),
                                       (self.plan, self.packed[:, :45], self.ids, [4]),
                                       ([self.plan[0]]*2, self.packed, self.ids, [4])):
            with self.assertRaises(ValueError):
                store.put_mixed_batch('a',[self.key], x, [ids], lengths, aux_layers=layers)
        self.assertFalse(list(self.root.iterdir()))
        keys = ['rtp_B_0', self.key, 'rtp_B_2']
        path, _ = self.write()
        original = path.read_bytes()
        with self.assertRaises(CaptureBatchError) as caught:
            store.put_mixed_batch('batch', keys, self.packed[:3]*2, [self.ids[:1]]*3, [1]*3, aux_layers=self.plan)
        self.assertEqual(caught.exception.committed_keys, tuple(keys[:1]))
        self.assertIsInstance(caught.exception.__cause__, FileExistsError)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual({p.stem for p in self.root.iterdir()}, set(keys[:2]))
        x = self.packed[:1].clone()
        x[0,0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            store.put_mixed_batch('bad', [keys[-1]], x, [self.ids[:1]], [1], aux_layers=self.plan)
        self.assertEqual({p.stem for p in self.root.iterdir()}, set(keys[:2]))
        with patch.dict(os.environ, RTP_HIDDEN_STATE_CAPTURE_3FS_LOCAL_PROTOCOL_TEST_ONLY='0'):
            with self.assertRaisesRegex(ValueError, 'requires fuse.hf3fs'):
                FileCaptureStore(self.root)


if __name__ == '__main__':
    unittest.main()
