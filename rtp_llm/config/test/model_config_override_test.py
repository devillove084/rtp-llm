import json
import os
import unittest
from unittest.mock import patch

from rtp_llm.config.model_config import ModelConfig, apply_layer_num_override
from rtp_llm.ops import HiddenStateCaptureDtype


class ModelConfigOverrideTest(unittest.TestCase):
    CAPTURE_LIMIT_DEFAULTS = {
        "hidden_state_capture_max_inflight_samples": 64,
        "hidden_state_capture_max_inflight_bytes": 1073741824,
        "hidden_state_capture_max_inflight_tokens": 131072,
        "hidden_state_capture_max_pending_batches": 8,
        "hidden_state_capture_poll_interval_ms": 1000,
    }

    def setUp(self) -> None:
        self.config = ModelConfig()
        self.config.num_layers = 8

    def test_capture_defaults_are_disabled(self) -> None:
        self.assertEqual(self.config.hidden_state_capture_layer_ids, [])
        self.assertEqual(
            self.config.hidden_state_capture_dtype, HiddenStateCaptureDtype.BF16
        )

        for name, default in self.CAPTURE_LIMIT_DEFAULTS.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(self.config, name), default)
                self.assertIn(f"{name}: {default}\n", self.config.to_string())

    def test_file_options_round_trip_without_enabling_capture(self) -> None:
        prefix = "hidden_state_capture_"
        defaults = dict(storage_dir=None, io_workers=2, io_depth=2, compression="none", compression_level=1)
        for name, value in defaults.items():
            self.assertEqual(getattr(self.config, prefix + name), value)
        for directory in ("/mnt/3fs/capture", ""):
            options = dict(storage_dir=directory, io_workers=1, io_depth=3, compression="zstd", compression_level=-2)
            self.config.apply_override_args(json.dumps({prefix + k: v for k, v in options.items()}))
            for name, value in options.items():
                self.assertEqual(getattr(self.config, prefix + name), value)
                self.assertIn(f"{prefix}{name}: {value}\n", self.config.to_string())
            self.assertEqual(self.config.hidden_state_capture_layer_ids, [])

    def test_invalid_file_options_are_atomic(self) -> None:
        for name, bad in dict(storage_dir=(None, 3, "\0"), io_workers=(True, 0, 2**63),
                              io_depth=(-1, False), compression=(None, "gzip"),
                              compression_level=(-131073, 23, True, 1.5)).items():
            for value in bad:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.config.apply_override_args(json.dumps({"hidden_state_capture_layer_ids": [2],
                                                                "hidden_state_capture_" + name: value}))
                self.assertEqual(self.config.hidden_state_capture_layer_ids, [])

    def test_capture_limit_overrides_round_trip_and_do_not_enable_capture(self) -> None:
        for name in self.CAPTURE_LIMIT_DEFAULTS:
            for value in (1, 17, 2**63 - 1):
                with self.subTest(name=name, value=value):
                    self.config.apply_override_args(json.dumps({name: value}))
                    self.assertEqual(getattr(self.config, name), value)
                    self.assertIn(f"{name}: {value}\n", self.config.to_string())
                    self.assertEqual(self.config.hidden_state_capture_layer_ids, [])

    def test_invalid_capture_limits_do_not_partially_update_capture_fields(
        self,
    ) -> None:
        self.config.hidden_state_capture_layer_ids = [7]
        for name in self.CAPTURE_LIMIT_DEFAULTS:
            for value in (0, -1, True, False, 1.5, "1", None, [], {}, 2**63):
                with self.subTest(name=name, value=value):
                    overrides = dict.fromkeys(self.CAPTURE_LIMIT_DEFAULTS, 17)
                    overrides.update(
                        hidden_state_capture_layer_ids=[6, 1, 4],
                        hidden_state_capture_dtype="fp8_e4m3",
                    )
                    overrides[name] = value
                    with self.assertRaisesRegex(
                        ValueError, f"^{name} must be a positive int64 integer$"
                    ):
                        self.config.apply_override_args(json.dumps(overrides))
                    self.assertEqual(self.config.hidden_state_capture_layer_ids, [7])
                    self.assertEqual(
                        self.config.hidden_state_capture_dtype,
                        HiddenStateCaptureDtype.BF16,
                    )
                    for limit_name, default in self.CAPTURE_LIMIT_DEFAULTS.items():
                        self.assertEqual(getattr(self.config, limit_name), default)

    def test_capture_override_preserves_layer_order(self) -> None:
        self.config.apply_override_args(
            '{"hidden_state_capture_layer_ids":[6,1,4],'
            '"hidden_state_capture_dtype":"fp8_e4m3"}'
        )

        self.assertEqual(self.config.hidden_state_capture_layer_ids, [6, 1, 4])
        self.assertEqual(
            self.config.hidden_state_capture_dtype,
            HiddenStateCaptureDtype.FP8_E4M3,
        )

    def test_aux_plan_uses_ordered_hook_ids_and_homogeneous_wire_dtype(self):
        self.config.hidden_size = 16
        with patch.dict(os.environ, RTP_HIDDEN_STATE_CAPTURE_3FS_DIR="/mnt/3fs/test"):
            for kinds, legacy_dtype in ((["nvfp4", "bf16", "nvfp4"], HiddenStateCaptureDtype.BF16),
                                        (["nvfp4"] * 3, HiddenStateCaptureDtype.BF16),
                                        (["nvfp4", "bf16", "nvfp4", "fp8_e4m3", "nvfp4"], HiddenStateCaptureDtype.BF16),
                                        (["fp8_e4m3"] * 3, HiddenStateCaptureDtype.FP8_E4M3),
                                        (["bf16"] * 3, HiddenStateCaptureDtype.BF16)):
                ids = [6, 2, 4, 0, 3][:len(kinds)]
                slots = [dict(layer_id=i, dtype=d) for i, d in zip(ids, kinds)]
                self.config.apply_override_args(json.dumps(dict(hidden_state_capture_aux_layers=slots)))
                self.assertEqual(self.config.hidden_state_capture_aux_layers, slots)
                self.assertEqual(self.config.hidden_state_capture_layer_ids, ids)
                self.assertEqual(self.config.hidden_state_capture_dtype, legacy_dtype)
            with self.assertRaisesRegex(ValueError, "Mooncake"):
                self.config.apply_override_args('{"hidden_state_capture_storage_dir":""}')
            self.config.apply_override_args('{"hidden_state_capture_layer_ids":[]}')
            self.assertEqual(self.config.hidden_state_capture_aux_layers, [])
            self.assertEqual(self.config.hidden_state_capture_layer_ids, [])

    def test_invalid_aux_plan_is_atomic(self):
        self.config.hidden_size = 16
        self.config.hidden_state_capture_layer_ids = [3]
        valid = [dict(layer_id=2, dtype="nvfp4")]
        for slots, options in [([], {}), (None, {}), ([{}], {}), ([dict(layer_id=True, dtype="bf16")], {}),
                               ([dict(layer_id=8, dtype="bf16")], {}), ([dict(layer_id=0, dtype="fp4")], {}),
                               (valid * 2, {}),
                               (valid, dict(hidden_state_capture_storage_dir="")),
                               (valid, dict(hidden_state_capture_layer_ids=[])),
                               (valid, dict(hidden_state_capture_dtype="bf16"))]:
            with self.subTest(slots=slots, options=options), self.assertRaises(ValueError):
                self.config.apply_override_args(json.dumps({"hidden_state_capture_aux_layers": slots,
                                                            "hidden_state_capture_storage_dir": "/mnt/3fs", **options}))
            self.assertEqual(self.config.hidden_state_capture_layer_ids, [3])
            self.assertEqual(self.config.hidden_state_capture_aux_layers, [])
            self.assertIsNone(self.config.hidden_state_capture_storage_dir)
        self.config.hidden_size = 15
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            self.config.apply_override_args(json.dumps(dict(hidden_state_capture_aux_layers=valid,
                                                           hidden_state_capture_storage_dir="/mnt/3fs")))

    def test_empty_layer_list_disables_capture(self) -> None:
        self.config.hidden_state_capture_layer_ids = [1]
        self.config.apply_override_args('{"hidden_state_capture_layer_ids":[]}')
        self.assertEqual(self.config.hidden_state_capture_layer_ids, [])

    def test_zero_layer_config_only_accepts_empty_capture_list(self) -> None:
        self.config.num_layers = 0

        self.config.apply_override_args('{"hidden_state_capture_layer_ids":[]}')
        self.assertEqual(self.config.hidden_state_capture_layer_ids, [])

        with self.assertRaisesRegex(ValueError, "out-of-range"):
            self.config.apply_override_args('{"hidden_state_capture_layer_ids":[0]}')

    def test_layer_override_precedes_capture_layer_validation(self) -> None:
        apply_layer_num_override(self.config, 4)

        self.config.apply_override_args('{"hidden_state_capture_layer_ids":[3]}')
        self.assertEqual(self.config.num_layers, 4)
        self.assertEqual(self.config.hidden_state_capture_layer_ids, [3])

        with self.assertRaisesRegex(ValueError, "out-of-range"):
            self.config.apply_override_args('{"hidden_state_capture_layer_ids":[4]}')
        self.assertEqual(self.config.hidden_state_capture_layer_ids, [3])

    def test_invalid_capture_layers_are_rejected(self) -> None:
        invalid_overrides = [
            ('{"hidden_state_capture_layer_ids":[1,1]}', "unique"),
            ('{"hidden_state_capture_layer_ids":[-1]}', "out-of-range"),
            ('{"hidden_state_capture_layer_ids":[8]}', "out-of-range"),
            ('{"hidden_state_capture_layer_ids":[true]}', "list of integers"),
            ('{"hidden_state_capture_layer_ids":"1,2"}', "list of integers"),
        ]
        for override, error in invalid_overrides:
            with self.subTest(override=override), self.assertRaisesRegex(
                ValueError, error
            ):
                self.config.apply_override_args(override)

    def test_invalid_capture_dtype_does_not_partially_update_layers(self) -> None:
        self.config.hidden_state_capture_layer_ids = [7]

        with self.assertRaises(ValueError) as context:
            self.config.apply_override_args(
                '{"hidden_state_capture_layer_ids":[6,1,4],'
                '"hidden_state_capture_dtype":"float16"}'
            )
        self.assertEqual(
            str(context.exception),
            "hidden_state_capture_dtype must be 'bf16' or 'fp8_e4m3'",
        )

        self.assertEqual(self.config.hidden_state_capture_layer_ids, [7])
        self.assertEqual(
            self.config.hidden_state_capture_dtype, HiddenStateCaptureDtype.BF16
        )

    def test_capture_dtype_override_round_trips_pybind_enum(self) -> None:
        dtype_by_name = {
            name.lower(): dtype
            for name, dtype in HiddenStateCaptureDtype.__members__.items()
        }
        self.assertEqual(set(dtype_by_name), {"bf16", "fp8_e4m3"})

        for dtype_name, expected_dtype in dtype_by_name.items():
            with self.subTest(dtype_name=dtype_name):
                self.config.apply_override_args(
                    f'{{"hidden_state_capture_dtype":"{dtype_name}"}}'
                )
                self.assertEqual(self.config.hidden_state_capture_dtype, expected_dtype)

    def test_capture_dtype_enum_round_trips_and_is_in_model_config_dump(
        self,
    ) -> None:
        for enum_name, dtype in HiddenStateCaptureDtype.__members__.items():
            with self.subTest(enum_name=enum_name):
                self.config.hidden_state_capture_dtype = dtype

                self.assertEqual(self.config.hidden_state_capture_dtype, dtype)
                self.assertIn(
                    f"hidden_state_capture_dtype: {enum_name.lower()}\n",
                    self.config.to_string(),
                )


if __name__ == "__main__":
    unittest.main()
