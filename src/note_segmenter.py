"""
note_segmenter.py — Frame-Level Pitch Data → Discrete Note Events
==================================================================

This module converts the raw, frame-by-frame pitch data from the pitch
tracker into discrete musical note events (pitch, start time, end time,
velocity). This is the "musicological reasoning" stage of the pipeline.

The Challenge:
--------------
Pitch tracking gives us a frequency value for every ~23ms frame. But
musical notes are much longer than that — a quarter note at 120 BPM is
500ms, spanning ~21 frames. We need to:

1. **Group consecutive frames** with similar pitch into single notes
2. **Handle pitch drift** — a singer may slide slightly sharp or flat
   within a note, so we allow a ±0.5 semitone tolerance
3. **Detect note boundaries** — a new note starts when:
   - The pitch jumps by more than 0.5 semitones
   - A voiced frame follows an unvoiced gap (rest → note onset)
4. **Filter noise** — very short "notes" (< 60ms) are usually tracking
   artifacts, not real musical events
5. **Map amplitude to velocity** — louder frames → higher MIDI velocity

Data Structure:
---------------
Each detected note is represented as a NoteEvent dataclass with:
- pitch: MIDI note number (0–127, where 60 = Middle C)
- start: onset time in seconds
- end: offset time in seconds
- velocity: MIDI velocity (1–127, derived from RMS energy)
"""

import numpy as np
from dataclasses import dataclass

from .audio_loader import DEFAULT_SR, DEFAULT_HOP_LENGTH


@dataclass
class NoteEvent:
    """
    Represents a single detected musical note.

    Attributes
    ----------
    pitch : int
        MIDI note number (0–127). 60 = C4 (Middle C), 69 = A4 (440 Hz).
    start : float
        Note onset time in seconds.
    end : float
        Note offset time in seconds.
    velocity : int
        MIDI velocity (1–127). Derived from RMS energy of the audio
        during this note. Higher values = louder.
    """
    pitch: int
    start: float
    end: float
    velocity: int


def segment_notes(
    midi_notes_quantized: np.ndarray,
    voiced_flag: np.ndarray,
    voiced_prob: np.ndarray,
    rms: np.ndarray,
    sr: int = DEFAULT_SR,
    hop_length: int = DEFAULT_HOP_LENGTH,
    min_duration_ms: float = 60.0,
    pitch_tolerance: float = 0.5,
    min_voiced_prob: float = 0.3,
    rms_threshold_ratio: float = 0.01
) -> list[NoteEvent]:
    """
    Segment frame-level pitch data into discrete note events.

    Algorithm Overview:
    -------------------
    1. Iterate through frames sequentially
    2. For each voiced frame with sufficient confidence:
       a. If no current note is active → start a new note
       b. If a note is active and the pitch is within tolerance → extend it
       c. If the pitch has changed beyond tolerance → end current note, start new
    3. When an unvoiced frame is encountered → end the current note
    4. After iteration, filter out notes shorter than min_duration_ms

    Parameters
    ----------
    midi_notes_quantized : np.ndarray
        Quantized MIDI note numbers per frame (NaN for unvoiced).
    voiced_flag : np.ndarray
        Boolean array indicating voiced frames.
    voiced_prob : np.ndarray
        Voiced probability per frame (0.0–1.0).
    rms : np.ndarray
        RMS energy per frame for velocity mapping.
    sr : int
        Sample rate (used to convert frames → seconds).
    hop_length : int
        Hop length in samples (used to convert frames → seconds).
    min_duration_ms : float
        Minimum note duration in milliseconds. Notes shorter than this
        are discarded as likely tracking artifacts.
    pitch_tolerance : float
        Maximum deviation in semitones from the current note's pitch
        before a new note is triggered. 0.5 = half a semitone.
    min_voiced_prob : float
        Minimum voiced probability to consider a frame as pitched.
        Frames below this threshold are treated as unvoiced.
    rms_threshold_ratio : float
        Frames with RMS below this fraction of the maximum RMS are
        treated as silence, regardless of voiced detection.

    Returns
    -------
    notes : list[NoteEvent]
        List of detected note events, sorted by start time.
    """
    # --- Ensure arrays are the same length ---
    # pyin and rms may produce slightly different frame counts due to
    # different frame_length defaults. We truncate to the shortest.
    n_frames = min(len(midi_notes_quantized), len(voiced_flag),
                   len(voiced_prob), len(rms))
    midi_notes_quantized = midi_notes_quantized[:n_frames]
    voiced_flag = voiced_flag[:n_frames]
    voiced_prob = voiced_prob[:n_frames]
    rms = rms[:n_frames]

    # --- Precompute time conversion ---
    # Each frame corresponds to a time window:
    #   frame_time[i] = i * hop_length / sr
    frame_duration = hop_length / sr  # Duration of one frame in seconds
    min_duration_s = min_duration_ms / 1000.0

    # --- Compute RMS threshold for silence detection ---
    max_rms = np.max(rms) if len(rms) > 0 else 0.0
    rms_threshold = max_rms * rms_threshold_ratio

    # --- Main segmentation loop ---
    notes: list[NoteEvent] = []

    # State for the currently active note
    current_note_pitch: float | None = None  # Quantized MIDI pitch
    current_note_start_frame: int = 0
    current_note_rms_values: list[float] = []

    def _finalize_note(end_frame: int) -> None:
        """End the current note and append it to the notes list."""
        nonlocal current_note_pitch, current_note_start_frame, current_note_rms_values

        if current_note_pitch is None:
            return

        start_time = current_note_start_frame * frame_duration
        end_time = end_frame * frame_duration
        duration = end_time - start_time

        # Filter out notes shorter than minimum duration
        if duration < min_duration_s:
            current_note_pitch = None
            current_note_rms_values = []
            return

        # Map RMS energy to MIDI velocity (1–127)
        # We use the mean RMS of the note's frames
        mean_rms = np.mean(current_note_rms_values) if current_note_rms_values else 0.0
        if max_rms > 0:
            # Normalize to 0.0–1.0 range, then scale to 1–127
            velocity = int(np.clip(mean_rms / max_rms * 127, 1, 127))
        else:
            velocity = 64  # Default velocity if no RMS data

        notes.append(NoteEvent(
            pitch=int(current_note_pitch),
            start=start_time,
            end=end_time,
            velocity=velocity
        ))

        current_note_pitch = None
        current_note_rms_values = []

    for i in range(n_frames):
        frame_pitch = midi_notes_quantized[i]
        frame_voiced = voiced_flag[i]
        frame_prob = voiced_prob[i]
        frame_rms = rms[i]

        # --- Determine if this frame is a valid pitched frame ---
        is_valid = (
            frame_voiced                          # Detected as voiced
            and frame_prob >= min_voiced_prob      # Sufficient confidence
            and not np.isnan(frame_pitch)          # Has a valid pitch
            and frame_rms >= rms_threshold         # Above silence threshold
        )

        if is_valid:
            if current_note_pitch is None:
                # No active note → start a new one
                current_note_pitch = frame_pitch
                current_note_start_frame = i
                current_note_rms_values = [frame_rms]
            elif abs(frame_pitch - current_note_pitch) <= pitch_tolerance:
                # Same note continues (within tolerance)
                current_note_rms_values.append(frame_rms)
            else:
                # Pitch has changed → end current note, start new one
                _finalize_note(end_frame=i)
                current_note_pitch = frame_pitch
                current_note_start_frame = i
                current_note_rms_values = [frame_rms]
        else:
            # Unvoiced / silence / low confidence → end current note
            if current_note_pitch is not None:
                _finalize_note(end_frame=i)

    # --- Finalize the last note if still active ---
    if current_note_pitch is not None:
        _finalize_note(end_frame=n_frames)

    return notes


def merge_short_gaps(
    notes: list[NoteEvent],
    max_gap_ms: float = 30.0
) -> list[NoteEvent]:
    """
    Merge consecutive notes with the same pitch separated by very short gaps.

    When a singer holds a note, brief dips in confidence can cause the
    tracker to split it into two notes separated by a tiny gap. This
    function heals those splits.

    Parameters
    ----------
    notes : list[NoteEvent]
        List of note events sorted by start time.
    max_gap_ms : float
        Maximum gap duration (in ms) to merge across.

    Returns
    -------
    merged : list[NoteEvent]
        Merged note events.
    """
    if len(notes) <= 1:
        return notes

    max_gap_s = max_gap_ms / 1000.0
    merged: list[NoteEvent] = [notes[0]]

    for note in notes[1:]:
        prev = merged[-1]
        gap = note.start - prev.end

        if note.pitch == prev.pitch and gap <= max_gap_s:
            # Merge: extend the previous note to cover this one
            # Use the maximum velocity of the two
            merged[-1] = NoteEvent(
                pitch=prev.pitch,
                start=prev.start,
                end=note.end,
                velocity=max(prev.velocity, note.velocity)
            )
        else:
            merged.append(note)

    return merged
