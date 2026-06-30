"""
audio_loader.py — Audio File Loading & Preprocessing
=====================================================

This module handles the first stage of the audio-to-MIDI pipeline:
loading raw audio files from disk and preparing them for pitch analysis.

Key DSP Concepts:
-----------------
- **Sampling Rate (sr)**: The number of audio samples per second. We resample
  everything to 22050 Hz, which is sufficient for pitch tracking up to ~11 kHz
  (Nyquist theorem: max detectable frequency = sr/2). Most musical instruments
  and vocals fall well below this threshold.

- **Mono Conversion**: Pitch tracking algorithms operate on a single waveform.
  If the input is stereo (2 channels), we average the channels to produce a
  single mono signal. This avoids phase-cancellation issues that could arise
  from analyzing only one channel.

- **RMS Energy**: Root Mean Square energy measures the "loudness" of the signal
  in each analysis frame. It's computed as sqrt(mean(x^2)) over a window.
  We use RMS to:
    1. Map amplitude to MIDI velocity (louder = higher velocity)
    2. Filter out very quiet frames that are likely noise, not pitched content
"""

import os
import numpy as np
import librosa
import soundfile as sf


# Default sample rate for the entire pipeline.
# 22050 Hz is the librosa default and provides good frequency resolution
# up to ~11 kHz while keeping computation manageable.
DEFAULT_SR = 22050

# Default hop length in samples. At 22050 Hz, 512 samples ≈ 23.2 ms per frame.
# This determines the time resolution of our pitch analysis.
DEFAULT_HOP_LENGTH = 512


def load_audio(file_path: str, sr: int = DEFAULT_SR) -> tuple[np.ndarray, int]:
    """
    Load an audio file, convert to mono, and resample to the target sample rate.

    Parameters
    ----------
    file_path : str
        Path to the audio file (.wav, .mp3, .flac, .ogg, etc.).
    sr : int
        Target sample rate in Hz. Default is 22050.

    Returns
    -------
    y : np.ndarray
        1-D numpy array of audio samples (mono, float32, normalized to [-1, 1]).
    sr : int
        The sample rate of the returned audio (always equals the input `sr`).

    Raises
    ------
    FileNotFoundError
        If the audio file does not exist.
    ValueError
        If the loaded audio is empty or contains no valid samples.
    RuntimeError
        If the audio file format is not supported or cannot be decoded.
    """
    # --- Validate file exists ---
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    try:
        # librosa.load handles format detection, resampling, and mono conversion.
        # - sr=sr forces resampling to our target rate
        # - mono=True averages stereo channels into one
        # - The returned array is float32 normalized to [-1.0, 1.0]
        y, loaded_sr = librosa.load(file_path, sr=sr, mono=True)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load audio file '{file_path}'. "
            f"Ensure it is a valid audio format (.wav, .mp3, .flac, .ogg). "
            f"Original error: {e}"
        ) from e

    # --- Validate the loaded audio ---
    if y is None or len(y) == 0:
        raise ValueError(
            f"Audio file '{file_path}' is empty or contains no valid samples."
        )

    # Check for completely silent audio (all zeros or near-zero)
    if np.max(np.abs(y)) < 1e-10:
        # We don't raise an error here — silent audio is valid input,
        # but downstream modules should handle the case of no detected pitches.
        import warnings
        warnings.warn(
            f"Audio file '{file_path}' appears to be completely silent. "
            f"No notes will be detected.",
            UserWarning
        )

    return y, loaded_sr


def compute_rms(
    y: np.ndarray,
    hop_length: int = DEFAULT_HOP_LENGTH,
    frame_length: int = 2048
) -> np.ndarray:
    """
    Compute the Root Mean Square (RMS) energy for each frame of the audio signal.

    RMS is calculated as:
        RMS[n] = sqrt( (1/N) * sum(x[n*hop : n*hop + frame_length]^2) )

    This gives us a per-frame measure of "loudness" that we use for:
    - Mapping audio amplitude → MIDI velocity (0–127)
    - Filtering out low-energy frames that are likely noise

    Parameters
    ----------
    y : np.ndarray
        Mono audio signal.
    hop_length : int
        Number of samples between successive frames.
    frame_length : int
        Length of the analysis window in samples.

    Returns
    -------
    rms : np.ndarray
        1-D array of RMS energy values, one per frame.
    """
    # librosa.feature.rms returns shape (1, n_frames), so we squeeze to 1-D.
    # The frame_length and hop_length should match those used in pitch tracking
    # so that RMS frames align with pitch frames.
    rms = librosa.feature.rms(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]  # Squeeze from (1, T) to (T,)

    return rms


def get_duration(y: np.ndarray, sr: int = DEFAULT_SR) -> float:
    """
    Get the duration of an audio signal in seconds.

    Parameters
    ----------
    y : np.ndarray
        Audio signal.
    sr : int
        Sample rate.

    Returns
    -------
    float
        Duration in seconds.
    """
    return len(y) / sr


def validate_audio_length(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    min_duration: float = 0.1,
    max_duration: float = 600.0
) -> None:
    """
    Validate that the audio clip is within acceptable length bounds.

    Parameters
    ----------
    y : np.ndarray
        Audio signal.
    sr : int
        Sample rate.
    min_duration : float
        Minimum acceptable duration in seconds.
    max_duration : float
        Maximum acceptable duration in seconds (warns but doesn't error).

    Raises
    ------
    ValueError
        If the audio is shorter than min_duration.
    """
    duration = get_duration(y, sr)

    if duration < min_duration:
        raise ValueError(
            f"Audio clip is too short ({duration:.3f}s). "
            f"Minimum duration is {min_duration}s for reliable pitch detection."
        )

    if duration > max_duration:
        import warnings
        warnings.warn(
            f"Audio clip is very long ({duration:.1f}s / {duration/60:.1f} min). "
            f"Processing may take a while and use significant memory. "
            f"Consider splitting the file into shorter segments.",
            UserWarning
        )
