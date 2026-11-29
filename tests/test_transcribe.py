"""Tests for scripts/transcribe.py (Issue #1: raw-waveform transcription).

Run from the repository root with the dedicated venv::

    ~/workspace/builds/ziyu-wang/venv/bin/python -m pytest tests/ -v

The checkpoint smoke test needs the released bundle; point it at the
downloaded checkpoints with MUSIC_JEPA_CKPT_ROOT (it skips otherwise).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.transcribe import (  # noqa: E402
    FPS,
    N_MELS,
    extract_log_mel,
    load_bundle,
    load_features,
    merge_boundary_notes,
    notes_to_midi,
    plan_windows,
    rollout,
)

SR = 16000


def _sine(freq, seconds, amplitude=0.5, sr=SR):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# Log-mel extraction
# ---------------------------------------------------------------------------

def test_extract_log_mel_shape_and_range():
    y = _sine(440.0, 2.5)
    mel = extract_log_mel(y)
    assert mel.shape == (N_MELS, 251)  # center=True: 1 + 40000 // 160
    assert mel.dtype == np.float32
    assert float(mel.min()) >= -80.0
    assert float(mel.max()) == pytest.approx(0.0, abs=1e-4)  # ref=max


def test_extract_log_mel_db_ref_option():
    # With ref=1.0 the dB values are absolute (10*log10 of the mel power),
    # so the max is NOT forced to 0 — it equals 10*log10 of the peak mel
    # power. With ref=max the max is 0 by construction. (A quiet signal
    # does not keep the max below 0 under ref=1.0: the STFT sums over the
    # window, so even a 0.01-amplitude sine has mel power above 1.0.)
    import librosa

    y = _sine(440.0, 1.0, amplitude=0.01)
    mel_max = extract_log_mel(y, db_ref="max")
    mel_1 = extract_log_mel(y, db_ref="1.0")
    assert mel_1.shape == (N_MELS, 101)
    assert float(mel_1.min()) >= -80.0
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=2048, hop_length=160, n_mels=229, power=2.0)
    assert float(mel_1.max()) == pytest.approx(
        10 * np.log10(float(S.max())), abs=1e-3)
    assert float(mel_max.max()) == pytest.approx(0.0, abs=1e-4)


def test_extract_log_mel_bad_db_ref():
    with pytest.raises(ValueError, match="db_ref"):
        extract_log_mel(_sine(440.0, 0.5), db_ref="rms")


# ---------------------------------------------------------------------------
# Window planning: predicted halves tile the real audio exactly once
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_frames", [1, 100, 199, 200, 201, 400, 401,
                                      600, 601, 1000, 1234])
def test_window_plan(n_frames):
    windows = plan_windows(n_frames)
    assert len(windows) >= 1
    for start, end in windows:
        assert end - start == 400
    covered = np.zeros(n_frames, dtype=int)
    for start, _ in windows:
        # Predicted half of window `start` covers real frames
        # [start, start + 200): the half begins at padded start + 200,
        # which is real frame `start`.
        lo, hi = start, min(start + 200, n_frames)
        covered[lo:hi] += 1
    assert (covered == 1).all()


# ---------------------------------------------------------------------------
# Boundary merging
# ---------------------------------------------------------------------------

def test_merge_boundary_notes():
    notes = [(60, 0.0, 10.0, 80.0), (60, 10.0, 20.0, 90.0)]
    assert merge_boundary_notes(notes) == [(60, 0.0, 20.0, 80.0)]  # gap 0
    notes = [(60, 0.0, 10.0, 80.0), (60, 11.0, 20.0, 90.0)]
    assert merge_boundary_notes(notes) == [(60, 0.0, 20.0, 80.0)]  # gap 1
    notes = [(60, 0.0, 10.0, 80.0), (60, 12.0, 20.0, 90.0)]
    assert merge_boundary_notes(notes) == notes  # gap 2: no merge
    notes = [(60, 0.0, 10.0, 80.0), (64, 10.0, 20.0, 90.0)]
    assert merge_boundary_notes(notes) == notes  # different pitch
    assert merge_boundary_notes([]) == []


# ---------------------------------------------------------------------------
# MIDI writing
# ---------------------------------------------------------------------------

def test_notes_to_midi(tmp_path):
    import pretty_midi

    notes = [(60, 0.0, 50.0, 80.0), (64, 25.0, 75.0, 90.0),
             (67, 50.0, 100.0, 70.0)]
    pedal = np.zeros(100, dtype=np.float32)
    pedal[10:61] = 100.0  # down from frame 10 to 60
    out = tmp_path / "out.mid"
    notes_to_midi(notes, pedal, out)

    pm = pretty_midi.PrettyMIDI(str(out))
    assert len(pm.instruments) == 1
    inst = pm.instruments[0]
    assert [n.pitch for n in inst.notes] == [60, 64, 67]
    assert [n.start for n in inst.notes] == pytest.approx([0.0, 0.25, 0.5])
    assert [n.end for n in inst.notes] == pytest.approx([0.5, 0.75, 1.0])
    assert [n.velocity for n in inst.notes] == [80, 90, 70]
    # CC64 on 64-crossings only: down at frame 10 (0.10 s), up at 61 (0.61 s).
    # pretty_midi quantises times to MIDI ticks (220 ticks/quarter at
    # 120 BPM), so 0.61 s lands on 0.60909 s — allow tick tolerance.
    assert [(c.number, c.value) for c in inst.control_changes] == [(64, 127), (64, 0)]
    assert [c.time for c in inst.control_changes] == pytest.approx([0.10, 0.61], abs=0.005)


def test_notes_to_midi_no_pedal(tmp_path):
    import pretty_midi

    out = tmp_path / "out.mid"
    notes_to_midi([(60, 0.0, 10.0, 100.0)], None, out)
    pm = pretty_midi.PrettyMIDI(str(out))
    assert len(pm.instruments[0].notes) == 1
    assert pm.instruments[0].control_changes == []


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------

def test_load_features_layouts(tmp_path):
    mel = np.full((229, 50), -40.0, dtype=np.float32)
    p = tmp_path / "mel229.npy"
    np.save(p, mel)
    assert load_features(p).shape == (229, 50)
    full = np.full((249, 50), -40.0, dtype=np.float32)
    p2 = tmp_path / "mel249.npy"
    np.save(p2, full)
    got = load_features(p2)
    assert got.shape == (229, 50)  # first 229 rows: mel only, no MFCCs
    with pytest.raises(ValueError, match="229"):
        bad = tmp_path / "bad.npy"
        np.save(bad, np.zeros((100, 50), dtype=np.float32))
        load_features(bad)


# ---------------------------------------------------------------------------
# Rollout wiring with random weights (no checkpoints)
# ---------------------------------------------------------------------------

def _random_bundle():
    from src.utils.config import load_config
    from src.jepa.models.music_jepa import SpJepaEmaLit
    from src.jepa.models.inverse_model import PrInversePredictorLit
    from src.jepa.models.action_dae import PrDaeLit
    from src.jepa.models.action_decoder import PianoRollVitDecoderTranscriptionLit

    jepa = SpJepaEmaLit(load_config(str(PROJECT_ROOT / "configs" / "jepa"
                                        / "music_jepa.yaml")))
    jepa.eval()
    inverse = PrInversePredictorLit(
        state_enc=jepa.model.state_student,
        action_enc=jepa.model.action_student,
        cfg=load_config(str(PROJECT_ROOT / "configs" / "bundle"
                            / "inverse_model.yaml")),
    )
    inverse.eval()
    dae = PrDaeLit(
        state_enc=jepa.model.state_student,
        action_enc=jepa.model.action_student,
        inv_pred=inverse.model,
        cfg=load_config(str(PROJECT_ROOT / "configs" / "bundle"
                            / "action_dae.yaml")),
    )
    dae.eval()
    decoder = PianoRollVitDecoderTranscriptionLit(
        low_level_enc=jepa.model.action_student,
        cfg=load_config(str(PROJECT_ROOT / "configs" / "bundle"
                            / "action_decoder.yaml")),
    )
    decoder.eval()
    return {"jepa": jepa, "inverse": inverse, "dae": dae, "decoder": decoder}


def test_rollout_random_weights():
    rng = np.random.default_rng(0)
    mel = (-80.0 + 80.0 * rng.random((229, 600))).astype(np.float32)
    bundle = _random_bundle()
    notes, pedal = rollout(mel, bundle, device="cpu")
    assert pedal.shape == (600,)
    assert ((pedal >= 0) & (pedal <= 127)).all()
    for pitch, onset, offset, vel in notes:
        assert 21 <= pitch <= 108
        assert 0.0 <= onset < 600.0
        assert onset < offset <= 600.0
        assert 0.0 <= vel <= 127.0
    # Same wiring without the DAE must also run.
    notes_no_dae, _ = rollout(mel, bundle, device="cpu", use_dae=False)
    assert isinstance(notes_no_dae, list)


# ---------------------------------------------------------------------------
# Smoke test with the released checkpoints (skipped when absent)
# ---------------------------------------------------------------------------

def _ckpt_root():
    env = os.environ.get("MUSIC_JEPA_CKPT_ROOT")
    if env:
        return Path(env)
    return PROJECT_ROOT / "checkpoints"


def _piano_clip(seconds=4.0, sr=SR):
    """4 s synthetic piano-like clip: C4/E4/G4 arpeggio, 0.5 s apart.

    Each note is a harmonic stack with exponential decay. Sine stacks are
    out-of-distribution for a piano model, so the note count is reported,
    not asserted — the test only checks that the pipeline runs end to end
    and writes a parseable MIDI file.
    """
    y = np.zeros(int(seconds * sr), dtype=np.float32)
    freqs = [261.63, 329.63, 392.00]  # C4, E4, G4
    amps = [1.0, 0.5, 0.25, 0.125]
    for i, f in enumerate(freqs):
        start = int(i * 0.5 * sr)
        dur = int(1.5 * sr)
        t = np.arange(dur, dtype=np.float32) / sr
        env = np.exp(-t / 0.4)
        note = sum(a * np.sin(2.0 * np.pi * f * (h + 1) * t)
                   for h, a in enumerate(amps))
        note = (note * env).astype(np.float32)
        y[start:start + dur] += note[:max(0, len(y) - start)]
    peak = np.max(np.abs(y))
    return (y / peak * 0.9).astype(np.float32)


@pytest.mark.skipif(
    not (_ckpt_root() / "music_jepa" / "model.ckpt").exists(),
    reason="released checkpoints absent (set MUSIC_JEPA_CKPT_ROOT)",
)
def test_smoke_with_checkpoints(tmp_path, monkeypatch):
    import pretty_midi
    import soundfile as sf

    from scripts.transcribe import main

    audio = tmp_path / "clip.wav"
    sf.write(str(audio), _piano_clip(), SR)
    out = tmp_path / "clip.mid"
    monkeypatch.setattr(sys, "argv", [
        "transcribe.py", "--audio", str(audio),
        "--ckpt-root", str(_ckpt_root()), "--out", str(out),
    ])
    assert main() == 0
    assert out.exists()
    pm = pretty_midi.PrettyMIDI(str(out))
    n_notes = sum(len(inst.notes) for inst in pm.instruments)
    print(f"smoke test notes: {n_notes} (reported, not asserted)")
