"""Transcribe a raw piano recording to MIDI with the released Music-JEPA bundle.

This is the entry point requested in `ZZWaang/music-jepa` Issue #1: the
repository previously shipped only a training entry point
(`scripts/train_jepa.py`) and precomputed H5 features, with no way to
transcribe a new raw audio recording with the released main / inverse /
action-DAE / action-decoder checkpoints.

Pipeline (all wiring verified against the code in this checkout):

1. Log-mel featurisation of the audio (16 kHz, n_fft 2048, hop 160,
   229 mel bins, dB floored at -80).
2. Chunked rollout over 400-frame (4 s) windows with a 2 s stride.
   Per window the state encoder sees the full 400-frame mel window
   (``SpVitEncoder``, ``encode_two=True``), the inverse model predicts the
   second half's action latent from the previous action latent and the
   full state (``PrInversePredictor.predict(a_prev, s_full)``), the
   action-latent DAE denoises that prediction
   (``PrDae.predict(a_pred)``), and the action decoder turns the denoised
   latent into notes (``PianoRollVitDecoderTranscription.decode_pr``).
   The next window's ``a_prev`` is the current window's denoised action.
3. Notes are merged across window boundaries (same pitch, gap <= 1 frame)
   and written to MIDI with ``pretty_midi``; sustain pedal is written as
   CC64 on 64-crossings only.

Mel-parameter status (see README for the table):

- VERIFIED from the paper (arXiv:2607.22000 SS3.1) and the dataset card:
  16 kHz, n_fft 2048, hop 160 (10 ms), 229 mel bins, dB floored at -80.
- ASSUMED (librosa defaults; stated nowhere in the paper, the dataset
  card, or this repo): Hann window, center=True, fmin 0.0 Hz,
  fmax 8000.0 Hz (sr/2), dB reference ref=np.max (per-track max).
  All of them are CLI-overridable (``--fmin``, ``--fmax``, ``--db-ref``).
  The maintainer still has to confirm them. Until then, ``--features``
  transcribes directly from released H5 features and carries zero
  parameter risk: it uses the exact feature format the bundle was
  trained on ((229, T) log-mel, or (249, T) with the first 229 rows).

One more flag for the maintainer: training time-pads short segments with
``spec_pad_val`` (0.0 in the released configs, see
``src/dataset/dataset_jepa.py: pad_data``), while this script pads the
silence prepend / tail with -80 dB (true silence, matching the encoder's
``spec_min_val``). If the intended pad is 0.0, say so and the script
will follow it.

Run from the repository root, e.g.::

    python scripts/transcribe.py --audio clip.wav --ckpt-root checkpoints
    python scripts/transcribe.py --features feats.npy --ckpt-root checkpoints
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants (paper SS3.1 / released configs / dataset card — see module docstring)
# ---------------------------------------------------------------------------

WINDOW_FRAMES = 400          # 4 s window: two 2 s states (SpJepaEma encodes two)
HALF_FRAMES = 200            # one state = 2 s = 200 frames at 100 fps
STEP_FRAMES = 200            # 2 s stride: predicted halves tile the audio exactly
PREPEND_FRAMES = 200         # 2 s of silence so the first real audio is predicted
FPS = 100                    # frames per second (10 ms hop at 16 kHz)
SR = 16000
N_FFT = 2048
HOP_LENGTH = 160
N_MELS = 229
SPEC_FLOOR_DB = -80.0        # dataset card + SpVitEncoder.spec_min_val
# ASSUMED (librosa defaults, not stated anywhere — maintainer to confirm):
DEFAULT_FMIN = 0.0
DEFAULT_FMAX = 8000.0        # sr / 2
DEFAULT_DB_REF = "max"       # per-track max; the standard piano-transcription
                             # convention, and it guarantees the [-80, 0] range
                             # the encoder was trained on regardless of gain.


# ---------------------------------------------------------------------------
# Log-mel featurisation
# ---------------------------------------------------------------------------

def extract_log_mel(y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
                    n_mels=N_MELS, fmin=DEFAULT_FMIN, fmax=DEFAULT_FMAX,
                    db_ref=DEFAULT_DB_REF, spec_floor=SPEC_FLOOR_DB,
                    window="hann", center=True):
    """Return a (n_mels, T) float32 log-mel spectrogram in dB, floored.

    ``db_ref`` is "max" (ref = per-track max, the default) or "1.0"
    (ref = 1.0). ``fmin`` / ``fmax`` / ``window`` / ``center`` are the
    librosa defaults and are NOT stated in the paper or the dataset card;
    they are CLI-overridable and flagged for maintainer confirmation.
    """
    import librosa

    if y.ndim != 1:
        raise ValueError(f"expected mono audio (1-D), got shape {y.shape}")
    if db_ref not in ("max", "1.0"):
        raise ValueError(f"db_ref must be 'max' or '1.0', got {db_ref!r}")
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
        fmin=fmin, fmax=fmax, window=window, center=center, power=2.0,
    )
    ref = np.max(mel) if db_ref == "max" else 1.0
    db = librosa.power_to_db(mel, ref=ref, top_db=None)
    db = np.maximum(db, spec_floor)
    return db.astype(np.float32)


def load_audio(path, sr=SR):
    """Load an audio file resampled to mono ``sr`` (librosa / soundfile)."""
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def load_features(path):
    """Load precomputed mel features from a .npy file.

    Accepts (229, T) log-mel, or (249, T) (the released H5 layout: 229 mel
    bins + 20 MFCCs) from which the first 229 rows are taken — the
    zero-parameter-risk path, since it uses the exact released format.
    A transposed (T, 229) / (T, 249) array is accepted only when the
    orientation is unambiguous.
    """
    feats = np.load(str(path))
    if feats.ndim != 2:
        raise ValueError(f"expected a 2-D feature array, got shape {feats.shape}")
    if feats.shape[0] in (N_MELS, N_MELS + 20):
        mel = feats[:N_MELS]
    elif feats.shape[1] in (N_MELS, N_MELS + 20):
        mel = feats[:, :N_MELS].T
    else:
        raise ValueError(
            f"expected (229, T) or (249, T) features, got shape {feats.shape}"
        )
    return np.asarray(mel, dtype=np.float32)


# ---------------------------------------------------------------------------
# Bundle loading (mirrors src/jepa/models/factory.py; JEPA loaded once)
# ---------------------------------------------------------------------------

def load_bundle(ckpt_root, device="cpu"):
    """Load the released JEPA + inverse + action-DAE + action-decoder bundle.

    ``ckpt_root`` is the directory holding ``music_jepa/model.ckpt`` and
    ``music_jepa/bundle/*/model.ckpt`` (the layout produced by
    ``hf download ZzWaang/music-jepa --local-dir checkpoints``). The JEPA
    is loaded once and its student encoders are passed into the three
    bundle modules, exactly as ``factory.build_piano_roll_dae`` and
    ``factory.build_piano_roll_transcription_decoder`` do — the released
    bundle checkpoints contain only the trained heads (the encoder keys
    were pruned at save time), so the encoders must be supplied
    explicitly. The ``pretrain.*`` paths in the bundle configs are not
    consumed here; the modules are wired explicitly instead.
    """
    from src.utils.config import load_config
    from src.jepa.models.music_jepa import SpJepaEmaLit
    from src.jepa.models.inverse_model import PrInversePredictorLit
    from src.jepa.models.action_dae import PrDaeLit
    from src.jepa.models.action_decoder import PianoRollVitDecoderTranscriptionLit

    root = Path(ckpt_root)
    jepa_cfg = load_config(str(root / "music_jepa" / "config.yaml"))
    jepa = SpJepaEmaLit.load_from_checkpoint(
        str(root / "music_jepa" / "model.ckpt"), cfg=jepa_cfg,
        map_location=device,
    )
    jepa.eval()

    inv_cfg = load_config(
        str(root / "music_jepa" / "bundle" / "inverse_model" / "config.yaml"))
    inverse = PrInversePredictorLit.load_from_checkpoint(
        str(root / "music_jepa" / "bundle" / "inverse_model" / "model.ckpt"),
        cfg=inv_cfg,
        state_enc=jepa.model.state_student,
        action_enc=jepa.model.action_student,
        map_location=device,
    )
    inverse.eval()

    dae_cfg = load_config(
        str(root / "music_jepa" / "bundle" / "action_dae" / "config.yaml"))
    dae = PrDaeLit.load_from_checkpoint(
        str(root / "music_jepa" / "bundle" / "action_dae" / "model.ckpt"),
        cfg=dae_cfg,
        state_enc=jepa.model.state_student,
        action_enc=jepa.model.action_student,
        inv_pred=inverse.model,
        map_location=device,
    )
    dae.eval()

    dec_cfg = load_config(
        str(root / "music_jepa" / "bundle" / "action_decoder" / "config.yaml"))
    decoder = PianoRollVitDecoderTranscriptionLit.load_from_checkpoint(
        str(root / "music_jepa" / "bundle" / "action_decoder" / "model.ckpt"),
        cfg=dec_cfg,
        low_level_enc=jepa.model.action_student,
        map_location=device,
    )
    decoder.eval()

    return {
        "jepa": jepa,
        "inverse": inverse,
        "dae": dae,
        "decoder": decoder,
    }


# ---------------------------------------------------------------------------
# Window planning
# ---------------------------------------------------------------------------

def plan_windows(n_frames, window_frames=WINDOW_FRAMES,
                 step_frames=STEP_FRAMES, prepend_frames=PREPEND_FRAMES):
    """Plan the rollout windows for ``n_frames`` of real audio.

    Returns a list of (start, end) pairs in *padded* frame coordinates
    (padded = ``prepend_frames`` silence frames + the real audio), each
    window exactly ``window_frames`` long. The last window may run past
    the end of the padded audio; the caller pads it with silence.

    The predicted half of window ``i`` is padded ``[start + 200,
    start + 400)``, i.e. real ``[start, start + 200)`` — so the predicted
    halves tile the real audio exactly once (see ``test_window_plan``).
    """
    padded_len = n_frames + prepend_frames
    if padded_len <= window_frames:
        return [(0, window_frames)]
    n_windows = 1 + (padded_len - window_frames + step_frames - 1) // step_frames
    return [(i * step_frames, i * step_frames + window_frames)
            for i in range(n_windows)]


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def _encode_silence_action(bundle, device):
    """Encode a silent action (zero pianoroll + zero pedal) for a_prev.

    Mirrors the training-time ``encode_state_action`` split: the action
    encoder runs on a full 400-frame zero pianoroll, the output is layer
    normalised (``require_norm=True`` in the bundle Lit modules), and the
    first half (120 tokens) is the previous-action latent.
    """
    action_enc = bundle["jepa"].model.action_student
    pr = torch.zeros(1, 1, WINDOW_FRAMES, 88, dtype=torch.float32, device=device)
    pedal = torch.zeros(1, 1, WINDOW_FRAMES, dtype=torch.float32, device=device)
    with torch.no_grad():
        a_full = action_enc(pr, pedal=pedal, mask=None,
                            require_normalize_input=False)
        a_full = F.layer_norm(a_full, (a_full.size(-1),))
    return a_full[:, :a_full.size(1) // 2]


def merge_boundary_notes(notes, max_gap_frames=1):
    """Merge same-pitch notes split by a window boundary.

    ``notes`` is a list of (pitch, onset_frame, offset_frame, velocity)
    tuples, sorted by onset. Two notes of the same pitch merge when the
    next onset falls at most ``max_gap_frames`` after the previous offset
    (the decoder's own boundary masking is dormant at T = 200, so this
    merge is the script's boundary handling). The merged note keeps the
    first note's velocity and the later offset.
    """
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n[1], n[0]))
    merged = [list(ordered[0])]
    for pitch, onset, offset, vel in ordered[1:]:
        prev = merged[-1]
        if pitch == prev[0] and onset - prev[2] <= max_gap_frames:
            prev[2] = max(prev[2], offset)
        else:
            merged.append([pitch, onset, offset, vel])
    return [tuple(n) for n in merged]


def rollout(mel, bundle, device="cpu", use_dae=True):
    """Run the chunked rollout on a (229, T) log-mel array.

    Returns ``(notes, pedal)`` where ``notes`` is a list of
    (midi_pitch, onset_frame, offset_frame, velocity_0_127) tuples in
    *real* frame coordinates (100 fps) and ``pedal`` is a (T,) float32
    array of sustain-pedal depth in [0, 127]. Notes with onset beyond
    the real audio are dropped and offsets are clamped to the real
    length.
    """
    if mel.ndim != 2 or mel.shape[0] != N_MELS:
        raise ValueError(f"expected mel shape (229, T), got {mel.shape}")
    mel = np.asarray(mel, dtype=np.float32)
    n_frames = mel.shape[1]
    device = torch.device(device)

    padded = np.concatenate(
        [np.full((N_MELS, PREPEND_FRAMES), SPEC_FLOOR_DB, dtype=np.float32), mel],
        axis=1,
    )
    windows = plan_windows(n_frames)

    state_enc = bundle["jepa"].model.state_student
    inverse = bundle["inverse"].model
    dae = bundle["dae"].model
    decoder = bundle["decoder"].model

    a_prev = _encode_silence_action(bundle, device)
    notes = []
    pedal = np.zeros(n_frames, dtype=np.float32)

    with torch.no_grad():
        for w, (start, end) in enumerate(windows):
            win = padded[:, start:end]
            if win.shape[1] < WINDOW_FRAMES:
                win = np.concatenate(
                    [win, np.full((N_MELS, WINDOW_FRAMES - win.shape[1]),
                                  SPEC_FLOOR_DB, dtype=np.float32)],
                    axis=1,
                )
            # mel is (229, T); the encoder takes (B, 1, T, F) = (1, 1, 400, 229)
            # (time is H, frequency is W — the same layout the training
            # dataloader produces: fetch_segment transposes [F, T] to
            # [frames, feature_dim]).
            spec = torch.from_numpy(
                np.ascontiguousarray(win.T)).unsqueeze(0).unsqueeze(0).to(device)
            s_full = state_enc(spec, mask=None, require_normalize_input=False)
            s_full = F.layer_norm(s_full, (s_full.size(-1),))

            a_pred = inverse.predict(a_prev, s_full)
            a_den = dae.predict(a_pred) if use_dae else a_pred

            _, pedal_depth, note_matrices = decoder.decode_pr(a_den)
            # The decoded half is the window's second half: its real-frame
            # start is the window's padded start (the half begins at padded
            # start + 200, which is real frame start). For window 0 that is
            # frame 0, so the first real audio is covered.
            real_start = start
            for row in note_matrices[0].tolist():
                pitch, onset_f, offset_f, vel = row
                onset = onset_f + real_start
                offset = offset_f + real_start
                if onset >= n_frames:
                    continue
                notes.append((int(pitch), float(onset),
                              float(min(offset, n_frames)), float(vel)))
            ped = pedal_depth[0, 0].detach().cpu().numpy()
            lo, hi = real_start, min(real_start + HALF_FRAMES, n_frames)
            if lo < n_frames:
                pedal[lo:hi] = ped[:hi - lo]

            a_prev = a_den

    notes = merge_boundary_notes(notes)
    notes = [(p, o, f, v) for (p, o, f, v) in notes if f > o]
    return notes, pedal


# ---------------------------------------------------------------------------
# MIDI writing
# ---------------------------------------------------------------------------

def notes_to_midi(notes, pedal, out_path, fps=FPS):
    """Write notes (+ sustain pedal) to a MIDI file with pretty_midi.

    ``notes`` are (midi_pitch, onset_frame, offset_frame, velocity_0_127)
    tuples at ``fps`` frames per second. ``pedal`` is a (T,) array of
    depth in [0, 127] (or None for no pedal); it is written as CC64,
    emitted on 64-crossings only (depth > 64 -> 127, else 0), so a held
    pedal produces one message, not one per frame.
    """
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name="Acoustic Grand Piano")
    for pitch, onset_f, offset_f, vel in notes:
        start = float(onset_f) / fps
        end = float(offset_f) / fps
        if end <= start:
            continue
        inst.notes.append(pretty_midi.Note(
            velocity=int(round(max(0, min(127, vel)))),
            pitch=int(pitch), start=start, end=end,
        ))
    if pedal is not None and len(pedal) > 0:
        binary = (np.asarray(pedal) > 64).astype(int)
        prev = 0
        for i, value in enumerate(binary):
            if int(value) != prev:
                inst.control_changes.append(pretty_midi.ControlChange(
                    number=64, value=int(value) * 127, time=float(i) / fps))
                prev = int(value)
    pm.instruments.append(inst)
    pm.write(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Transcribe raw piano audio to MIDI with the released "
                    "Music-JEPA bundle (Issue #1).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio", type=str,
                     help="audio file (wav/mp3/flac), resampled to 16 kHz mono")
    src.add_argument("--features", type=str,
                     help=".npy file with precomputed (229, T) log-mel "
                          "(or (249, T), first 229 rows taken) — the "
                          "zero-parameter-risk path")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints",
                    help="directory with music_jepa/model.ckpt and "
                         "music_jepa/bundle/*/model.ckpt "
                         "(default: checkpoints)")
    ap.add_argument("--out", type=str, default=None,
                    help="output MIDI path (default: <input-stem>.mid)")
    ap.add_argument("--fmin", type=float, default=DEFAULT_FMIN,
                    help="mel fmin in Hz (ASSUMED librosa default 0.0; "
                         "maintainer to confirm)")
    ap.add_argument("--fmax", type=float, default=DEFAULT_FMAX,
                    help="mel fmax in Hz (ASSUMED librosa default 8000.0; "
                         "maintainer to confirm)")
    ap.add_argument("--db-ref", type=str, default=DEFAULT_DB_REF,
                    choices=["max", "1.0"],
                    help="dB reference: per-track max (default, ASSUMED) "
                         "or 1.0")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--no-dae", action="store_true",
                    help="skip the action-latent DAE (ablation/debug only)")
    ap.add_argument("--save-features", type=str, default=None,
                    help="save the extracted log-mel as .npy for inspection")
    args = ap.parse_args(argv)

    if args.audio:
        y = load_audio(args.audio)
        mel = extract_log_mel(y, fmin=args.fmin, fmax=args.fmax,
                              db_ref=args.db_ref)
        stem = Path(args.audio).stem
        if args.save_features:
            np.save(args.save_features, mel)
    else:
        mel = load_features(args.features)
        stem = Path(args.features).stem

    bundle = load_bundle(args.ckpt_root, device=args.device)
    notes, pedal = rollout(mel, bundle, device=args.device,
                           use_dae=not args.no_dae)

    out_path = args.out or f"{stem}.mid"
    notes_to_midi(notes, pedal, out_path)

    n_frames = mel.shape[1]
    print(f"duration: {n_frames / FPS:.2f} s ({n_frames} frames)")
    print(f"windows: {len(plan_windows(n_frames))}")
    print(f"notes: {len(notes)}")
    print(f"output: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
