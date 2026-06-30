"""
test_pipeline.py — End-to-End Pipeline Tests
==============================================

Tests the full audio-to-MIDI conversion pipeline using synthetically
generated audio. These tests verify that:

1. Audio loading works correctly
2. Pitch tracking detects the correct frequencies
3. Note segmentation produces the expected number of notes
4. MIDI output is a valid file with correct note content
5. Edge cases (silence, very short audio) are handled gracefully
"""

import os
import sys
import tempfile
import numpy as np
import pytest
import soundfile as sf

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.audio_loader import load_audio, compute_rms, get_duration, validate_audio_length
from src.pitch_tracker import track_pitch, hz_to_midi_notes, smooth_pitch_vibrato
from src.note_segmenter import segment_notes, merge_short_gaps, NoteEvent
from src.midi_writer import create_midi, save_midi, resolve_instrument
from tests.generate_test_audio import generate_test_melody, generate_sine_tone, generate_silence


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def test_melody():
    """Generate the standard test melody and save to a temp file."""
    sr = 22050
    audio, expected_notes = generate_test_melody(sr=sr)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        yield f.name, expected_notes, sr

    # Cleanup
    os.unlink(f.name)


@pytest.fixture
def silent_audio():
    """Generate a silent audio file."""
    sr = 22050
    audio = np.zeros(sr * 2)  # 2 seconds of silence

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        yield f.name, sr

    os.unlink(f.name)


@pytest.fixture
def short_audio():
    """Generate a very short audio file (50ms sine tone)."""
    sr = 22050
    audio = generate_sine_tone(440.0, duration=0.05, sr=sr)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        yield f.name, sr

    os.unlink(f.name)


@pytest.fixture
def output_dir():
    """Create a temporary output directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# ============================================================
# Test: Audio Loading
# ============================================================

class TestAudioLoader:
    """Tests for the audio loading module."""

    def test_load_valid_audio(self, test_melody):
        """Loading a valid WAV file should return mono audio at target SR."""
        path, _, sr = test_melody
        y, loaded_sr = load_audio(path, sr=sr)

        assert isinstance(y, np.ndarray)
        assert y.ndim == 1, "Audio should be mono (1-D array)"
        assert loaded_sr == sr
        assert len(y) > 0

    def test_load_nonexistent_file(self):
        """Loading a non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_audio("nonexistent_file.wav")

    def test_silent_audio_warning(self, silent_audio):
        """Loading silent audio should warn but not error."""
        path, sr = silent_audio
        with pytest.warns(UserWarning, match="completely silent"):
            y, _ = load_audio(path, sr=sr)
        assert len(y) > 0

    def test_compute_rms(self, test_melody):
        """RMS computation should return positive values for non-silent audio."""
        path, _, sr = test_melody
        y, _ = load_audio(path, sr=sr)
        rms = compute_rms(y)

        assert len(rms) > 0
        assert np.any(rms > 0), "RMS should have positive values for tonal audio"

    def test_very_short_audio_raises(self, short_audio):
        """Audio shorter than min_duration should raise ValueError."""
        path, sr = short_audio
        y, _ = load_audio(path, sr=sr)
        with pytest.raises(ValueError, match="too short"):
            validate_audio_length(y, sr, min_duration=0.1)


# ============================================================
# Test: Pitch Tracking
# ============================================================

class TestPitchTracker:
    """Tests for the pitch tracking module."""

    def test_pitch_tracking_produces_output(self, test_melody):
        """pYIN should produce f0, voiced_flag, voiced_prob arrays."""
        path, _, sr = test_melody
        y, _ = load_audio(path, sr=sr)
        f0, voiced_flag, voiced_prob = track_pitch(y, sr=sr)

        assert len(f0) > 0
        assert len(voiced_flag) == len(f0)
        assert len(voiced_prob) == len(f0)

    def test_voiced_frames_detected(self, test_melody):
        """There should be voiced frames in the test melody."""
        path, _, sr = test_melody
        y, _ = load_audio(path, sr=sr)
        f0, voiced_flag, _ = track_pitch(y, sr=sr)

        assert np.any(voiced_flag), "Should detect some voiced frames"

    def test_hz_to_midi_conversion(self):
        """440 Hz should map to MIDI note 69 (A4)."""
        f0 = np.array([440.0, 261.63, np.nan])
        raw, quantized = hz_to_midi_notes(f0)

        assert quantized[0] == 69, "440 Hz should be MIDI 69 (A4)"
        assert quantized[1] == 60, "261.63 Hz should be MIDI 60 (C4)"
        assert np.isnan(quantized[2]), "NaN input should produce NaN output"

    def test_vibrato_smoothing(self):
        """Median filter should smooth oscillations without destroying pitch."""
        # Simulate vibrato: A4 ± slight oscillation
        f0 = np.full(100, 440.0)
        # Add vibrato-like oscillation
        vibrato = 10 * np.sin(2 * np.pi * 6 * np.arange(100) / 100)
        f0_vibrato = f0 + vibrato

        f0_smoothed = smooth_pitch_vibrato(f0_vibrato, kernel_size=5)

        # Smoothed pitch should be closer to 440 than the vibrato version
        deviation_before = np.std(f0_vibrato)
        deviation_after = np.std(f0_smoothed)
        assert deviation_after < deviation_before, \
            "Smoothing should reduce pitch variation"


# ============================================================
# Test: Note Segmentation
# ============================================================

class TestNoteSegmenter:
    """Tests for the note segmentation module."""

    def test_full_segmentation(self, test_melody):
        """
        The full pipeline should detect approximately 4 notes
        from the C major arpeggio test melody.
        """
        path, expected_notes, sr = test_melody
        y, _ = load_audio(path, sr=sr)

        f0, voiced_flag, voiced_prob = track_pitch(y, sr=sr)
        rms = compute_rms(y)
        _, midi_quantized = hz_to_midi_notes(f0)

        notes = segment_notes(
            midi_notes_quantized=midi_quantized,
            voiced_flag=voiced_flag,
            voiced_prob=voiced_prob,
            rms=rms,
            sr=sr,
            min_duration_ms=60.0
        )

        notes = merge_short_gaps(notes, max_gap_ms=30.0)

        # We expect 4 notes (C4, E4, G4, C5)
        # Allow some tolerance since pYIN might split/merge notes slightly
        assert len(notes) >= 2, f"Should detect at least 2 notes, got {len(notes)}"
        assert len(notes) <= 8, f"Should detect at most 8 notes, got {len(notes)}"

        # Check that detected pitches are in the expected range
        expected_pitches = {n['midi'] for n in expected_notes}
        detected_pitches = {n.pitch for n in notes}
        # At least some expected pitches should be detected
        overlap = expected_pitches & detected_pitches
        assert len(overlap) >= 2, \
            f"Expected pitches {expected_pitches}, detected {detected_pitches}"

    def test_silent_audio_produces_no_notes(self, silent_audio):
        """Silent audio should produce zero notes."""
        path, sr = silent_audio
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, _ = load_audio(path, sr=sr)

        f0, voiced_flag, voiced_prob = track_pitch(y, sr=sr)
        rms = compute_rms(y)
        _, midi_quantized = hz_to_midi_notes(f0)

        notes = segment_notes(
            midi_notes_quantized=midi_quantized,
            voiced_flag=voiced_flag,
            voiced_prob=voiced_prob,
            rms=rms,
            sr=sr
        )

        assert len(notes) == 0, "Silent audio should produce no notes"

    def test_merge_short_gaps(self):
        """Merging should combine same-pitch notes with tiny gaps."""
        notes = [
            NoteEvent(pitch=60, start=0.0, end=0.5, velocity=80),
            NoteEvent(pitch=60, start=0.52, end=1.0, velocity=85),  # 20ms gap
            NoteEvent(pitch=64, start=1.1, end=1.5, velocity=70),   # different pitch
        ]

        merged = merge_short_gaps(notes, max_gap_ms=30.0)

        assert len(merged) == 2, "Two C4 notes with 20ms gap should merge into one"
        assert merged[0].pitch == 60
        assert merged[0].start == 0.0
        assert merged[0].end == 1.0
        assert merged[1].pitch == 64

    def test_minimum_duration_filtering(self):
        """Notes shorter than min_duration should be filtered out."""
        # Create a very short note (one frame at ~23ms < 60ms threshold)
        midi_quantized = np.array([60.0, np.nan, np.nan, np.nan, np.nan])
        voiced_flag = np.array([True, False, False, False, False])
        voiced_prob = np.array([0.9, 0.0, 0.0, 0.0, 0.0])
        rms = np.array([0.5, 0.0, 0.0, 0.0, 0.0])

        notes = segment_notes(
            midi_quantized, voiced_flag, voiced_prob, rms,
            min_duration_ms=60.0
        )

        assert len(notes) == 0, "Single-frame note should be filtered out"


# ============================================================
# Test: MIDI Writing
# ============================================================

class TestMidiWriter:
    """Tests for the MIDI generation module."""

    def test_create_midi(self):
        """Creating a MIDI object from NoteEvents should work."""
        notes = [
            NoteEvent(pitch=60, start=0.0, end=0.5, velocity=80),
            NoteEvent(pitch=64, start=0.6, end=1.1, velocity=90),
        ]

        midi = create_midi(notes, instrument_program=0)

        assert len(midi.instruments) == 1
        assert len(midi.instruments[0].notes) == 2
        assert midi.instruments[0].notes[0].pitch == 60
        assert midi.instruments[0].notes[1].pitch == 64

    def test_save_midi(self, output_dir):
        """Saving a MIDI file should create a valid .mid file."""
        notes = [
            NoteEvent(pitch=60, start=0.0, end=0.5, velocity=80),
        ]

        midi = create_midi(notes)
        output_path = os.path.join(output_dir, 'test_output.mid')
        saved_path = save_midi(midi, output_path)

        assert os.path.isfile(saved_path)
        assert os.path.getsize(saved_path) > 0

        # Verify the saved MIDI can be loaded back
        import pretty_midi
        loaded = pretty_midi.PrettyMIDI(saved_path)
        assert len(loaded.instruments) == 1
        assert len(loaded.instruments[0].notes) == 1

    def test_empty_notes_midi(self, output_dir):
        """An empty note list should produce a valid (but empty) MIDI file."""
        midi = create_midi([], instrument_program=0)
        output_path = os.path.join(output_dir, 'empty.mid')
        saved_path = save_midi(midi, output_path)

        assert os.path.isfile(saved_path)

    def test_resolve_instrument_by_name(self):
        """Instrument names should resolve to correct program numbers."""
        assert resolve_instrument('piano') == 0
        assert resolve_instrument('flute') == 73
        assert resolve_instrument('violin') == 40

    def test_resolve_instrument_by_number(self):
        """Integer program numbers should pass through."""
        assert resolve_instrument(0) == 0
        assert resolve_instrument(73) == 73

    def test_resolve_instrument_invalid(self):
        """Invalid instrument names should raise ValueError."""
        with pytest.raises(ValueError):
            resolve_instrument('kazoo_of_doom')

    def test_resolve_instrument_out_of_range(self):
        """Out-of-range program numbers should raise ValueError."""
        with pytest.raises(ValueError):
            resolve_instrument(200)


# ============================================================
# Test: Full End-to-End Pipeline
# ============================================================

class TestEndToEnd:
    """End-to-end integration tests."""

    def test_full_pipeline_produces_midi(self, test_melody, output_dir):
        """
        The complete pipeline should:
        1. Load the test melody
        2. Track pitch
        3. Segment notes
        4. Produce a valid MIDI file
        """
        path, expected_notes, sr = test_melody
        output_path = os.path.join(output_dir, 'test_e2e.mid')

        # Run the full pipeline manually (same as main.py does)
        y, _ = load_audio(path, sr=sr)
        f0, voiced_flag, voiced_prob = track_pitch(y, sr=sr)
        rms = compute_rms(y)

        f0_smooth = smooth_pitch_vibrato(f0)
        _, midi_quantized = hz_to_midi_notes(f0_smooth)

        notes = segment_notes(
            midi_notes_quantized=midi_quantized,
            voiced_flag=voiced_flag,
            voiced_prob=voiced_prob,
            rms=rms,
            sr=sr,
            min_duration_ms=60.0
        )
        notes = merge_short_gaps(notes)

        midi = create_midi(notes, instrument_program=0)
        saved = save_midi(midi, output_path)

        # Assertions
        assert os.path.isfile(saved), "MIDI file should exist"
        assert os.path.getsize(saved) > 0, "MIDI file should not be empty"
        assert len(notes) >= 2, \
            f"Should detect at least 2 notes from the arpeggio, got {len(notes)}"

        # Verify MIDI can be loaded and contains notes
        import pretty_midi
        loaded = pretty_midi.PrettyMIDI(saved)
        assert len(loaded.instruments) > 0
        assert len(loaded.instruments[0].notes) >= 2

        print(f"\n✅ End-to-end test passed!")
        print(f"   Generated {len(notes)} notes from test melody")
        print(f"   Detected pitches: {[n.pitch for n in notes]}")
        print(f"   Expected pitches: {[n['midi'] for n in expected_notes]}")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
