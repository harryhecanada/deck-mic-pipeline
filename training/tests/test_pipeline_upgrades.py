from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
PKG_DIR = SRC_DIR / "deck_wake_train"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

if np is None and "deck_wake_train" not in sys.modules:
    # Avoid eagerly importing features.py (which requires numpy) during pure-Python tests.
    pkg = types.ModuleType("deck_wake_train")
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules["deck_wake_train"] = pkg

from deck_wake_train.audit import audit_dataset  # noqa: E402
from deck_wake_train.classify import (  # noqa: E402
    apply_quarantine_mask,
    classify_heuristic,
    extract_timestamp_ms,
    find_wake_t_end,
)
from deck_wake_train.eval_streaming import count_triggers, evaluate_stream_scores  # noqa: E402
from deck_wake_train.mine_hard_negs import (  # noqa: E402
    _discover_wav_files,
    _is_masked,
    _output_clip_name,
    find_hard_negative_windows,
)


class TestClassifyUpgrades(unittest.TestCase):
    def test_extract_timestamp_ms(self) -> None:
        self.assertEqual(extract_timestamp_ms("utt_1700000001000_0001.wav"), 1700000001000.0)
        self.assertEqual(
            extract_timestamp_ms("clip.wav", {"metadata": {"timestamp_ms": 42000}}),
            42000.0,
        )

    def test_apply_quarantine_mask_preserves_wake(self) -> None:
        records = [
            {"wav": "utt_10000_001.wav", "label": "ambiguous"},
            {"wav": "utt_11500_002.wav", "label": "neg"},
            {"wav": "utt_11900_003.wav", "label": "hard_neg"},
            {"wav": "utt_11000_004.wav", "label": "wake"},
            {"wav": "utt_13000_005.wav", "label": "neg"},
        ]
        apply_quarantine_mask(records, window_ms=2000.0)
        by_wav = {r["wav"]: r["quarantined"] for r in records}
        self.assertTrue(by_wav["utt_11500_002.wav"])
        self.assertTrue(by_wav["utt_11900_003.wav"])
        self.assertFalse(by_wav["utt_11000_004.wav"])
        self.assertFalse(by_wav["utt_13000_005.wav"])

    def test_cjk_homophone_matching(self) -> None:
        res_exact = classify_heuristic("画画", "画画,huahua")
        self.assertEqual(res_exact["label"], "wake")

        res_homophone = classify_heuristic("花花", "画画")
        self.assertIn(res_homophone["label"], ("ambiguous", "hard_neg"))
        self.assertNotEqual(res_homophone["label"], "neg")

        res_single = classify_heuristic("说话", "画画")
        self.assertIn(res_single["label"], ("ambiguous", "hard_neg"))

        res_unrelated = classify_heuristic("hello world today", "画画")
        self.assertEqual(res_unrelated["label"], "neg")

    def test_find_wake_t_end(self) -> None:
        words = [
            {"word": "ok", "start": 0.1, "end": 0.3},
            {"word": "hey", "start": 0.4, "end": 0.6},
            {"word": "deck", "start": 0.65, "end": 0.95},
            {"word": "open", "start": 1.1, "end": 1.4},
        ]
        self.assertEqual(find_wake_t_end(words, "hey deck"), 0.95)
        self.assertIsNone(find_wake_t_end(words, "unknown"))

        cjk_words = [
            {"word": "花", "start": 0.2, "end": 0.45},
            {"word": "花", "start": 0.45, "end": 0.72},
        ]
        self.assertEqual(find_wake_t_end(cjk_words, "画画"), 0.72)


class TestAuditCLI(unittest.TestCase):
    def test_audit_updates_label_and_moves_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            amb_dir = root / "ambiguous"
            amb_dir.mkdir()
            wav_path = amb_dir / "utt_10000_001.wav"
            wav_path.write_bytes(b"RIFF")
            labels_path = root / "labels.jsonl"
            labels_path.write_text(
                json.dumps({"wav": wav_path.name, "label": "ambiguous", "transcript": "花花"}) + "\n",
                encoding="utf-8",
            )
            answers = iter(["y"])
            stats = audit_dataset(
                dataset_dir=root,
                target_labels={"ambiguous"},
                no_play=True,
                input_fn=lambda _prompt: next(answers),
            )
            self.assertEqual(stats["wake"], 1)
            self.assertTrue((root / "wake" / wav_path.name).exists())
            self.assertFalse(wav_path.exists())
            updated = json.loads(labels_path.read_text(encoding="utf-8").strip())
            self.assertEqual(updated["label"], "wake")
            self.assertTrue(updated["audited"])


class TestStreamingAndMining(unittest.TestCase):
    def test_count_triggers_patience_and_cooldown(self) -> None:
        probs = [0.2, 0.8, 0.85, 0.9, 0.9, 0.9, 0.2, 0.8, 0.85]
        # With patience=2 and cooldown=3 steps:
        # trigger at idx 2 (cooldown skips idx 3,4,5), then idx 6 resets, trigger at idx 8
        self.assertEqual(count_triggers(probs, threshold=0.7, patience=2, cooldown_steps=3), 2)
        # Single spike does not trigger when patience=2
        self.assertEqual(count_triggers([0.1, 0.9, 0.1, 0.9, 0.1], threshold=0.7, patience=2, cooldown_steps=2), 0)

    def test_eval_streaming_threshold_sweep(self) -> None:
        streams = [
            {"label": "wake", "probs": [0.1, 0.6, 0.65, 0.1], "duration_s": 1.0},
            {"label": "wake", "probs": [0.1, 0.9, 0.92, 0.2], "duration_s": 1.0},
            {"label": "neg", "probs": [0.1, 0.55, 0.58, 0.1], "duration_s": 1800.0},
        ]
        rows = evaluate_stream_scores(
            streams,
            thresholds=[0.5, 0.7],
            patience=2,
            cooldown_ms=1500.0,
        )
        self.assertEqual(len(rows), 2)
        low, high = rows
        self.assertEqual((low["tp"], low["fn"], low["fp"]), (2, 0, 1))
        self.assertEqual(low["frr"], 0.0)
        self.assertEqual(low["fa_per_hr"], 2.0)
        self.assertEqual((high["tp"], high["fn"], high["fp"]), (1, 1, 0))
        self.assertEqual(high["frr"], 0.5)
        self.assertEqual(high["fa_per_hr"], 0.0)

    def test_find_hard_negative_windows_refractory(self) -> None:
        # 80 ms per step -> 500 ms gap = ceil(500/80) = 7 steps
        probs = [0.05, 0.25, 0.30, 0.40, 0.10, 0.10, 0.10, 0.10, 0.35]
        hits = find_hard_negative_windows(probs, hop_frames=8, threshold=0.15, min_gap_ms=500.0)
        self.assertEqual(hits, [(8, 0.25), (64, 0.35)])

    def test_discover_wav_files_recursive_skips_excluded_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in (
                "neg",
                "hard_neg/sub",
                "wake",
                "wake_synth",
                "hard_neg_mined",
                "hard_neg_synth",
                "ambiguous",
            ):
                (root / d).mkdir(parents=True)
            for rel in (
                "root.wav",
                "neg/a.wav",
                "hard_neg/sub/b.wav",
                "wake/skip1.wav",
                "wake_synth/skip2.wav",
                "hard_neg_mined/skip3.wav",
                "hard_neg_synth/skip4.wav",
                "ambiguous/skip5.wav",
            ):
                (root / rel).write_bytes(b"RIFF")

            found = [p.relative_to(root).as_posix() for p in _discover_wav_files(root)]
            self.assertEqual(found, ["hard_neg/sub/b.wav", "neg/a.wav", "root.wav"])

    def test_discover_wav_files_uppercase_nested_excluded_and_out_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "mined_out"
            for d in ("neg", "neg/wake", "neg/.hidden", "mined_out", "hard_neg/sub"):
                (root / d).mkdir(parents=True)
            for rel in (
                "neg/upper.WAV",
                "neg/wake/a.wav",
                "neg/.hidden/secret.wav",
                "mined_out/self.wav",
                "hard_neg/sub/ok.wav",
            ):
                (root / rel).write_bytes(b"RIFF")

            found = [
                p.relative_to(root).as_posix()
                for p in _discover_wav_files(root, out_dir=out_dir)
            ]
            self.assertEqual(found, ["hard_neg/sub/ok.wav", "neg/upper.WAV"])

    def test_output_clip_name_disambiguates_colliding_stems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = {
                _output_clip_name(root / "clip1.wav", root, 0, 8),
                _output_clip_name(root / "neg" / "clip1.wav", root, 0, 8),
                _output_clip_name(root / "hard_neg" / "sub" / "clip1.wav", root, 0, 8),
            }
            self.assertEqual(len(names), 3)

    def test_is_masked_checks_basename_and_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "neg" / "clip1.wav"
            p2 = root / "hard_neg" / "clip1.wav"
            p3 = root / "other" / "clip2.wav"
            masked = {"neg/clip1.wav", "clip2.wav"}
            self.assertTrue(_is_masked(p1, root, masked))
            self.assertFalse(_is_masked(p2, root, masked))
            self.assertTrue(_is_masked(p3, root, masked))


class TestSynthHelpers(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy not installed")
    def test_voices_for_phrase_filters_by_script(self) -> None:
        from deck_wake_train.synth_dataset import _voices_for_phrase

        mixed_voices = [
            "zh-CN-XiaoxiaoNeural",
            "zh-CN-YunxiNeural",
            "en-US-AriaNeural",
            "en-US-GuyNeural",
        ]
        self.assertEqual(
            _voices_for_phrase("画画", mixed_voices),
            ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"],
        )
        # CJK Extension A (\u3400..\u4dbf) and Compatibility Ideographs (\uf900..\ufaff)
        self.assertEqual(
            _voices_for_phrase("\u3400", mixed_voices),
            ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"],
        )
        self.assertEqual(
            _voices_for_phrase("\uf900", mixed_voices),
            ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"],
        )
        self.assertEqual(
            _voices_for_phrase("huahua", mixed_voices),
            ["en-US-AriaNeural", "en-US-GuyNeural"],
        )
        # Fallback to full list when no matching script voices exist.
        self.assertEqual(
            _voices_for_phrase("画画", ["en-US-AriaNeural"]),
            ["en-US-AriaNeural"],
        )
        self.assertEqual(
            _voices_for_phrase("huahua", ["zh-CN-XiaoxiaoNeural"]),
            ["zh-CN-XiaoxiaoNeural"],
        )
        self.assertEqual(_voices_for_phrase("画画", []), [])


@unittest.skipIf(np is None, "numpy not installed")
class TestNumpyHelpers(unittest.TestCase):
    def test_silence_safe_rms_norm_and_gain_invariance(self) -> None:
        from deck_wake_train.features import (
            NORM_FLOOR_RMS,
            NORM_TARGET_RMS,
            WINDOW_SAMPLES,
            extract_dual_channel_features,
            normalize_stereo_rms,
        )

        rng = np.random.default_rng(7)
        t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / 16000.0
        sig_l = 0.03 * np.sin(2.0 * np.pi * 440.0 * t) + 0.005 * rng.standard_normal(WINDOW_SAMPLES).astype(np.float32)
        sig_r = 0.025 * np.sin(2.0 * np.pi * 440.0 * t + 0.4) + 0.005 * rng.standard_normal(WINDOW_SAMPLES).astype(np.float32)
        stereo = np.stack([sig_l, sig_r], axis=1).astype(np.float32)

        f_1x = extract_dual_channel_features(stereo)
        f_half = extract_dual_channel_features(stereo * 0.5)
        f_quarter = extract_dual_channel_features(stereo * 0.25)
        f_loud = extract_dual_channel_features(stereo * 2.0)

        np.testing.assert_allclose(f_1x, f_half, atol=1e-4)
        np.testing.assert_allclose(f_1x, f_quarter, atol=1e-4)
        np.testing.assert_allclose(f_1x, f_loud, atol=1e-4)

        # Silence below floor_rms must NOT be amplified to target_rms.
        silence = rng.normal(0.0, 0.0005, size=(WINDOW_SAMPLES, 2)).astype(np.float32)
        norm_sil = normalize_stereo_rms(silence, target_rms=NORM_TARGET_RMS, floor_rms=NORM_FLOOR_RMS)
        sil_rms = float(np.sqrt(np.mean(norm_sil**2)))
        self.assertLess(sil_rms, NORM_TARGET_RMS * 0.25)

        # Quiet range-level speech (~0.0038 RMS, above floor_rms=0.0025) must normalize to target_rms.
        quiet = stereo * (0.0038 / float(np.sqrt(np.mean(stereo**2))))
        f_quiet = extract_dual_channel_features(quiet)
        np.testing.assert_allclose(f_1x, f_quiet, atol=1e-4)

    def test_dc_offset_invariance(self) -> None:
        import importlib.machinery
        import importlib.util

        from deck_wake_train.features import (
            WINDOW_SAMPLES,
            extract_dual_channel_features,
            normalize_stereo_rms,
        )

        runtime_path = Path(__file__).resolve().parents[2] / "runtime" / "deck-wake-dualmic"
        loader = importlib.machinery.SourceFileLoader("deck_wake_dualmic_dc", str(runtime_path))
        spec = importlib.util.spec_from_loader("deck_wake_dualmic_dc", loader)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        rng = np.random.default_rng(17)
        t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / 16000.0
        sig_l = 0.015 * np.sin(2.0 * np.pi * 520.0 * t) + 0.002 * rng.standard_normal(WINDOW_SAMPLES).astype(np.float32)
        sig_r = 0.012 * np.sin(2.0 * np.pi * 520.0 * t + 0.3) + 0.002 * rng.standard_normal(WINDOW_SAMPLES).astype(np.float32)
        stereo = np.stack([sig_l, sig_r], axis=1).astype(np.float32)
        stereo = stereo - np.mean(stereo, axis=0, keepdims=True)

        dc_small = np.array([[-0.000269, -0.000271]], dtype=np.float32)
        dc_large = np.array([[0.015, -0.025]], dtype=np.float32)

        for dc in (dc_small, dc_large):
            biased = stereo + dc
            np.testing.assert_allclose(normalize_stereo_rms(stereo), normalize_stereo_rms(biased), atol=1e-5)
            np.testing.assert_allclose(
                extract_dual_channel_features(stereo, normalize=True),
                extract_dual_channel_features(biased, normalize=True),
                atol=5e-4,
            )
            np.testing.assert_allclose(
                extract_dual_channel_features(stereo, normalize=False),
                extract_dual_channel_features(biased, normalize=False),
                atol=5e-4,
            )
            np.testing.assert_allclose(
                mod.extract_dual_channel_features(biased, normalize=True),
                extract_dual_channel_features(stereo, normalize=True),
                atol=5e-4,
            )

        # Pure DC signal must collapse to zero after DC removal (not trip RMS floor/norm).
        dc_only = np.broadcast_to(dc_large, (WINDOW_SAMPLES, 2)).copy()
        self.assertLess(float(np.sqrt(np.mean(normalize_stereo_rms(dc_only) ** 2))), 1e-6)

    def test_runtime_feature_and_trigger_parity(self) -> None:
        import importlib.machinery
        import importlib.util

        from deck_wake_train.features import WINDOW_SAMPLES, extract_dual_channel_features

        runtime_path = Path(__file__).resolve().parents[2] / "runtime" / "deck-wake-dualmic"
        loader = importlib.machinery.SourceFileLoader("deck_wake_dualmic", str(runtime_path))
        spec = importlib.util.spec_from_loader("deck_wake_dualmic", loader)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        rng = np.random.default_rng(99)
        stereo = rng.normal(0.0, 0.02, size=(WINDOW_SAMPLES, 2)).astype(np.float32)
        np.testing.assert_allclose(
            extract_dual_channel_features(stereo),
            mod.extract_dual_channel_features(stereo),
            atol=1e-6,
        )

        st = mod.TriggerState(threshold=0.7, patience=2, cooldown_steps=3)
        fired = [st.step(p) for p in [0.1, 0.8, 0.1, 0.8, 0.85, 0.9, 0.9, 0.9, 0.1, 0.8, 0.85]]
        self.assertEqual(fired.count(True), 2)
        self.assertTrue(fired[4])
        self.assertTrue(fired[10])

    def test_mix_with_ambient_snr(self) -> None:
        from deck_wake_train.synth_dataset import mix_with_ambient

        rng = np.random.default_rng(123)
        n = 16000
        sig = np.full((n, 2), 0.1, dtype=np.float32)
        amb = rng.normal(0.0, 0.5, size=(n, 2)).astype(np.float32)
        mixed = mix_with_ambient(sig, amb, snr_db=10.0, rng=rng)
        self.assertEqual(mixed.shape, (n, 2))
        self.assertEqual(mixed.dtype, np.float32)

        added_noise = mixed - sig
        sig_pow = float(np.mean(sig**2))
        noise_pow = float(np.mean(added_noise**2))
        measured_snr = 10.0 * np.log10(sig_pow / noise_pow)
        self.assertAlmostEqual(measured_snr, 10.0, delta=0.5)


@unittest.skipIf(torch is None or np is None, "torch/numpy not installed")
class TestTrainUpgrades(unittest.TestCase):
    def test_chronological_split_and_quarantine_exclusion(self) -> None:
        from deck_wake_train.train import collect_items, split_items

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("neg", "wake", "wake_synth"):
                (root / name).mkdir()
            for name in (
                "neg/utt_1000_1.wav",
                "neg/utt_2000_2.wav",
                "neg/utt_3000_3.wav",
                "wake/utt_4000_4.wav",
                "wake_synth/synth_0.wav",
            ):
                (root / name).write_bytes(b"RIFF")

            labels_path = root / "labels.jsonl"
            labels_path.write_text(
                json.dumps({"wav": "utt_2000_2.wav", "label": "neg", "quarantined": True}) + "\n",
                encoding="utf-8",
            )

            items = collect_items(root, include_synth=True)
            names = [p.name for p, *_ in items]
            self.assertNotIn("utt_2000_2.wav", names)
            self.assertIn("synth_0.wav", names)

            train_items, val_items = split_items(items, val_split=0.34, seed=42, split_mode="chronological")
            val_names = [p.name for p, *_ in val_items]
            train_names = [p.name for p, *_ in train_items]
            self.assertEqual(val_names, ["utt_4000_4.wav"])
            self.assertIn("synth_0.wav", train_names)

    def test_t_end_jitter_and_spec_augment_shape(self) -> None:
        from deck_wake_train.train import StereoWakeDataset, apply_spec_augment

        feats = np.ones((5, 40, 140), dtype=np.float32)
        aug = apply_spec_augment(feats, max_freq_mask=6, max_time_mask=12, num_masks=2, rng=np.random.default_rng(7))
        self.assertEqual(aug.shape, feats.shape)
        self.assertTrue(np.any(aug == 0.0))

        ds = StereoWakeDataset([], window_frames=98, augment=True, jitter_ms=150.0)
        cropped = ds._crop_or_pad(feats, t_end=1.1)
        self.assertEqual(cropped.shape, (5, 40, 98))

        audio_long = np.zeros((32000, 2), dtype=np.float32)
        cropped_audio = ds._crop_or_pad_audio(audio_long, t_end=1.1)
        self.assertEqual(cropped_audio.shape, (ds.window_samples, 2))
        audio_short = np.zeros((8000, 2), dtype=np.float32)
        padded_audio = ds._crop_or_pad_audio(audio_short, t_end=None)
        self.assertEqual(padded_audio.shape, (ds.window_samples, 2))

    def test_focal_loss_forward_backward(self) -> None:
        from deck_wake_train.train import FocalLoss

        criterion = FocalLoss(gamma=2.0, fp_penalty=5.0, reduction="none")
        logits = torch.tensor([[0.1, 1.2], [0.1, 1.2]], requires_grad=True)
        targets = torch.tensor([0, 1], dtype=torch.long)
        losses = criterion(logits, targets)
        self.assertEqual(losses.shape, (2,))
        self.assertGreater(float(losses[0].item()), float(losses[1].item()))
        losses.mean().backward()
        self.assertIsNotNone(logits.grad)

    def test_resample_stereo_speed_and_dataset_aug(self) -> None:
        import soundfile as sf
        from deck_wake_train.features import SAMPLE_RATE, WINDOW_SAMPLES
        from deck_wake_train.train import StereoWakeDataset, resample_stereo_speed

        rng = np.random.default_rng(11)
        audio = rng.normal(0.0, 0.02, size=(SAMPLE_RATE, 2)).astype(np.float32)
        faster = resample_stereo_speed(audio, 1.25)
        slower = resample_stereo_speed(audio, 0.80)
        self.assertEqual(faster.shape, (int(round(SAMPLE_RATE / 1.25)), 2))
        self.assertEqual(slower.shape, (int(round(SAMPLE_RATE / 0.80)), 2))
        self.assertEqual(faster.dtype, np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "utt_1000_0001.wav"
            sf.write(str(wav), audio, SAMPLE_RATE, subtype="PCM_16")
            amb = rng.normal(0.0, 0.001, size=(SAMPLE_RATE * 2, 2)).astype(np.float32)
            ds = StereoWakeDataset(
                [(wav, 1, 1.0, "wake_synth")],
                window_frames=98,
                augment=True,
                ambient_audio=amb,
                ambient_prob=1.0,
                ambient_snr_min=15.0,
                ambient_snr_max=25.0,
                speed_prob=1.0,
                speed_min=0.75,
                speed_max=1.30,
            )
            x, y, w, src = ds[0]
            self.assertEqual(tuple(x.shape), (5, 40, 98))
            self.assertEqual((y, w, src), (1, 1.0, "wake_synth"))
            self.assertTrue(torch.isfinite(x).all())



if __name__ == "__main__":
    unittest.main()
