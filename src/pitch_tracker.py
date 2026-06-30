"""
pitch_tracker.py — Fundamental Frequency (f0) Extraction via pYIN
=================================================================

This module performs the core DSP task of the pipeline: extracting the
fundamental frequency (pitch) from each frame of the audio signal.

Key DSP Concepts:
-----------------

**Autocorrelation & Pitch Detection**
  Pitch detection works by finding periodic patterns in the audio signal.
  The autocorrelation function R(τ) measures how similar a signal is to a
  time-shifted version of itself:

      R(τ) = Σ x[n] · x[n + τ]

  For a periodic signal with period T, R(τ) peaks at τ = T, 2T, 3T, ...
  The fundamental frequency is f0 = sr / T, where sr is the sample rate.

**The YIN Algorithm (de Cheveigné & Kawahara, 2002)**
  YIN improves on raw autocorrelation by computing a "difference function":

      d(τ) = Σ (x[n] - x[n + τ])²

  This is related to autocorrelation: d(τ) = 2·R(0) - 2·R(τ).
  YIN then applies "cumulative mean normalization" to this function, which
  makes the first dip (corresponding to the fundamental period) easier to
  detect and reduces octave errors. The normalized function d'(τ) has a
  minimum near the true fundamental period.

**pYIN — Probabilistic YIN (Mauch & Dixon, 2014)**
  pYIN extends YIN by maintaining multiple pitch candidates per frame and
  using a Hidden Markov Model (HMM) to find the most likely pitch sequence.
  This provides:
  - Better handling of octave jumps (the HMM penalizes large pitch leaps)
  - A voiced/unvoiced probability for each frame
  - More robust tracking through noisy or ambiguous regions

  librosa.pyin implements this algorithm and returns:
  - f0: fundamental frequency per frame (NaN if unvoiced)
  - voiced_flag: boolean per frame (True if the frame is voiced)
  - voiced_prob: probability of the frame being voiced (0.0 to 1.0)

**Voiced vs. Unvoiced Detection**
  Not every frame of audio contains a clear pitch. Unvoiced frames include:
  - Silence (no signal)
  - Noise (consonants like "s", "sh", breath sounds)
  - Transients (percussive attacks)

  The voiced_flag helps us distinguish actual notes from rests/silence.
  We use voiced_prob as a confidence measure — low probability frames
  may have unreliable pitch estimates even if technically "voiced".
"""

import numpy as np
import librosa
from scipy.ndimage import median_filter

from .audio_loader import DEFAULT_SR, DEFAULT_HOP_LENGTH


# Default pitch range: C2 (~65 Hz) to C7 (~2093 Hz)
# This covers most monophonic instruments and vocal ranges:
#   - Bass voice: ~80 Hz (E2) to ~350 Hz (F4)
#   - Soprano voice: ~260 Hz (C4) to ~1050 Hz (C6)
#   - Flute: ~262 Hz (C4) to ~2093 Hz (C7)
#   - Guitar: ~82 Hz (E2) to ~1175 Hz (D6)
DEFAULT_FMIN = librosa.note_to_hz('C2')   # ~65.41 Hz
DEFAULT_FMAX = librosa.note_to_hz('C7')   # ~2093.00 Hz


def track_pitch(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    hop_length: int = DEFAULT_HOP_LENGTH,
    frame_length: int = 2048
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract fundamental frequency (f0) from a mono audio signal using pYIN.

    The pYIN algorithm performs probabilistic pitch tracking by:
    1. Computing the YIN difference function for each frame
    2. Extracting multiple pitch candidates with their probabilities
    3. Using a Hidden Markov Model to find the optimal pitch sequence

    Parameters
    ----------
    y : np.ndarray
        Mono audio signal (1-D, float32).
    sr : int
        Sample rate in Hz.
    fmin : float
        Minimum expected fundamental frequency in Hz.
    fmax : float
        Maximum expected fundamental frequency in Hz.
    hop_length : int
        Number of samples between successive frames.
    frame_length : int
        Length of each analysis frame in samples. Larger frames give
        better frequency resolution but worse time resolution.
        At 22050 Hz, 2048 samples ≈ 93 ms, giving frequency resolution
        of ~10.8 Hz (sr / frame_length).

    Returns
    -------
    f0 : np.ndarray
        Fundamental frequency in Hz for each frame. NaN for unvoiced frames.
    voiced_flag : np.ndarray
        Boolean array. True if the frame is detected as voiced (pitched).
    voiced_prob : np.ndarray
        Probability of each frame being voiced (0.0 to 1.0).
        Higher values indicate more confident pitch estimates.
    """
    # librosa.pyin returns three arrays aligned frame-by-frame.
    # The algorithm internally:
    #   1. Windows the signal into overlapping frames
    #   2. Computes the cumulative mean normalized difference function (YIN)
    #   3. Extracts pitch candidates at local minima of the difference function
    #   4. Runs a Viterbi decode on an HMM to find the most likely pitch path
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        hop_length=hop_length,
        frame_length=frame_length,
        # fill_na=None means unvoiced frames get NaN in f0
        fill_na=None
    )

    return f0, voiced_flag, voiced_prob


def hz_to_midi_notes(
    f0: np.ndarray,
    round_to_semitone: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a frequency contour (Hz) to MIDI note numbers.

    The MIDI note number formula is:
        midi = 69 + 12 * log2(f / 440)

    This maps A4 (440 Hz) to MIDI note 69. Each semitone is one MIDI unit.

    Parameters
    ----------
    f0 : np.ndarray
        Fundamental frequency in Hz. NaN values are preserved.
    round_to_semitone : bool
        If True, round to nearest integer MIDI note (quantized pitch).
        The raw (unrounded) values are also returned for pitch-bend data.

    Returns
    -------
    midi_notes_raw : np.ndarray
        Continuous MIDI note numbers (fractional, e.g., 60.3 for slightly
        sharp middle C). NaN where f0 was NaN.
    midi_notes_quantized : np.ndarray
        Integer MIDI note numbers (rounded to nearest semitone).
        NaN where f0 was NaN.
    """
    # librosa.hz_to_midi handles NaN gracefully — NaN in → NaN out
    midi_notes_raw = librosa.hz_to_midi(f0)

    if round_to_semitone:
        # np.round on NaN produces NaN, which is what we want.
        midi_notes_quantized = np.round(midi_notes_raw)
    else:
        midi_notes_quantized = midi_notes_raw.copy()

    return midi_notes_raw, midi_notes_quantized


def smooth_pitch_vibrato(
    f0: np.ndarray,
    kernel_size: int = 5
) -> np.ndarray:
    """
    Apply median filtering to smooth out vibrato in the pitch contour.

    Vibrato is a periodic pitch modulation (typically ±0.5–2 semitones at
    4–8 Hz). While musically important, vibrato can cause the note segmenter
    to fragment a single sustained note into many short notes.

    A median filter replaces each value with the median of its neighbors,
    which effectively removes the oscillation while preserving the central
    pitch and note transitions.

    Parameters
    ----------
    f0 : np.ndarray
        Fundamental frequency contour in Hz (may contain NaN).
    kernel_size : int
        Size of the median filter window. Larger values smooth more
        aggressively. 5 frames ≈ 116 ms at default settings, which
        covers roughly one vibrato cycle at 8 Hz.

    Returns
    -------
    f0_smoothed : np.ndarray
        Smoothed pitch contour.
    """
    # We can't apply median_filter directly to NaN values — it would
    # propagate NaN to neighboring frames. Instead, we:
    # 1. Create a mask of valid (non-NaN) values
    # 2. Replace NaN with 0 temporarily
    # 3. Apply median filter
    # 4. Restore NaN positions
    f0_smoothed = f0.copy()
    valid_mask = ~np.isnan(f0)

    if np.sum(valid_mask) < kernel_size:
        # Not enough valid frames to filter — return as-is
        return f0_smoothed

    # Replace NaN with 0 for filtering, then restore
    f0_filled = np.where(valid_mask, f0, 0.0)
    f0_filtered = median_filter(f0_filled, size=kernel_size)

    # Only keep filtered values where original was valid
    f0_smoothed[valid_mask] = f0_filtered[valid_mask]

    return f0_smoothed


def detect_polyphony_warning(
    y: np.ndarray,
    sr: int = DEFAULT_SR
) -> bool:
    """
    Simple heuristic to warn if the audio might be polyphonic.

    This uses spectral flatness — polyphonic audio (chords, multiple
    instruments) tends to have higher spectral flatness than monophonic
    pitched audio, because multiple simultaneous pitches fill in the
    spectrum more uniformly.

    This is a rough heuristic, not a definitive test.

    Parameters
    ----------
    y : np.ndarray
        Audio signal.
    sr : int
        Sample rate.

    Returns
    -------
    bool
        True if the audio might be polyphonic (user should be warned).
    """
    # Spectral flatness: ratio of geometric mean to arithmetic mean of
    # the power spectrum. Values close to 1.0 = noise-like (flat spectrum),
    # values close to 0.0 = tonal (peaked spectrum).
    flatness = librosa.feature.spectral_flatness(y=y)
    mean_flatness = np.mean(flatness)

    # Threshold chosen empirically:
    # - Pure tone: ~0.001
    # - Solo voice/instrument: ~0.01–0.05
    # - Chords/polyphony: ~0.05–0.2
    # - White noise: ~1.0
    POLYPHONY_THRESHOLD = 0.15

    return mean_flatness > POLYPHONY_THRESHOLD
