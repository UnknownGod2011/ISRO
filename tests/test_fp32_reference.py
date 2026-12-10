"""Exact frozen-state integrity and fail-closed producer regeneration tests."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from science import fp32_reference as ref, fp32_smoke as smoke


class FP32ReferenceTests(unittest.TestCase):
    def test_frozen_reference_is_exact_and_never_retrains(self):
        torch.manual_seed(77)
        before = torch.random.get_rng_state().clone()
        with patch.object(smoke, 'fit', side_effect=AssertionError('unexpected regeneration')):
            model, receipt = ref.load()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(smoke.state_digest(model), ref.STATE_SHA256)
        self.assertEqual(receipt['final_state_sha256'], ref.STATE_SHA256)
        self.assertEqual(receipt['initial_state_sha256'], ref.INITIAL_SHA256)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 12144)

    def test_changed_truncated_and_extended_payload_rejected(self):
        raw = ref.REFERENCE.read_bytes()
        changed = bytearray(raw)
        changed[0] ^= 1
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'reference.f32le'
            for content in (changed, raw[:-1], raw+b'\0'):
                path.write_bytes(content)
                with self.assertRaisesRegex(RuntimeError, 'payload hash/size mismatch'):
                    ref.load(path)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                ref.load(path)

    def test_state_digest_guard_is_independent_of_payload_hash(self):
        changed = bytearray(ref.REFERENCE.read_bytes())
        changed[0] ^= 1
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'reference.f32le'
            path.write_bytes(changed)
            with patch.object(ref, 'RAW_SHA256', hashlib.sha256(changed).hexdigest()):
                with self.assertRaisesRegex(RuntimeError, 'state digest mismatch'):
                    ref.load(path)

    def test_strict_regeneration_rejects_any_other_state(self):
        model, receipt = ref.load()
        # A valid but different tensor state cannot pass by altering a report.
        with torch.no_grad():
            model.decoder.bias[0] += .001
        with patch.object(smoke, 'fit', return_value=(model, receipt)):
            with self.assertRaisesRegex(RuntimeError, 'regeneration mismatch'):
                ref.verify_regeneration()
        # Conversely, exact state with an incorrect claimed digest also fails.
        model, receipt = ref.load()
        bad = dict(receipt, final_state_sha256='0'*64)
        with patch.object(smoke, 'fit', return_value=(model, bad)):
            with self.assertRaisesRegex(RuntimeError, 'regeneration mismatch'):
                ref.verify_regeneration()


if __name__ == '__main__':
    unittest.main()
