"""
generate_test_audio.py — Synthetic Test Audio Generator
========================================================

Generates a synthetic audio file containing a simple melody made of pure
sine tones. This allows testing the full audio-to-MIDI pipeline without
needing a real recording.

The generated melody plays: C4 → E4 → G4 → C5 (a C major arpeggio),
each note held for 0.5 seconds with 0.1 second gaps (silence) between them.

Expected pipeline output:
  4 MIDI notes at pitches 60, 64, 67, 72 (C4, E4, G4, C5)
"""

import os
import sys
import numpy as np
import soundfile as sf

# Add parent directory to path so we can import from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_sine_tone(
    frequency: float,
    duration: float,
    sr: int = 22050,
    amplitude: float = 0.8
) -> np.ndarray:
    """
    Generate a pure sine wave at the given frequency.

    Parameters
    ----------
    frequency : float
        Frequency in Hz.
    duration : float
        Duration in seconds.
    sr : int
        Sample rate.
    amplitude : float
        Peak amplitude (0.0 to 1.0).

    Returns
    -------
    np.ndarray
        Audio samples.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # Generate sine wave: x(t) = A * sin(2π * f * t)
    tone = amplitude * np.sin(2 * np.pi * frequency * t)

    # Apply a short fade-in and fade-out to avoid click artifacts
    # These clicks occur when the waveform doesn't start/end at zero
    fade_samples = int(sr * 0.01)  # 10ms fade
    if fade_samples > 0 and len(tone) > 2 * fade_samples:
        fade_in = np.linspace(0, 1, fade_samples)
        fade_out = np.linspace(1, 0, fade_samples)
        tone[:fade_samples] *= fade_in
        tone[-fade_samples:] *= fade_out

    return tone


def generate_silence(duration: float, sr: int = 22050) -> np.ndarray:
    """Generate a silence segment."""
    return np.zeros(int(sr * duration))


def generate_test_melody(
    sr: int = 22050,
    note_duration: float = 0.5,
    gap_duration: float = 0.1,
    amplitude: float = 0.8
) -> tuple[np.ndarray, list[dict]]:
    """
    Generate a C major arpeggio: C4 → E4 → G4 → C5.

    Parameters
    ----------
    sr : int
        Sample rate.
    note_duration : float
        Duration of each note in seconds.
    gap_duration : float
        Duration of silence between notes in seconds.
    amplitude : float
        Peak amplitude.

    Returns
    -------
    audio : np.ndarray
        The generated audio signal.
    expected_notes : list[dict]
        List of expected note detections with 'midi', 'name', 'start', 'end'.
    """
    # C major arpeggio — frequencies from MIDI note numbers
    # MIDI 60 = C4 = 261.63 Hz
    # MIDI 64 = E4 = 329.63 Hz
    # MIDI 67 = G4 = 392.00 Hz
    # MIDI 72 = C5 = 523.25 Hz
    melody = [
        {'midi': 60, 'name': 'C4', 'freq': 261.63},
        {'midi': 64, 'name': 'E4', 'freq': 329.63},
        {'midi': 67, 'name': 'G4', 'freq': 392.00},
        {'midi': 72, 'name': 'C5', 'freq': 523.25},
    ]

    audio_segments = []
    expected_notes = []
    current_time = 0.0

    # Start with a small silence to avoid edge effects
    leading_silence = generate_silence(0.05, sr)
    audio_segments.append(leading_silence)
    current_time += 0.05

    for note_info in melody:
        # Generate the tone
        tone = generate_sine_tone(
            frequency=note_info['freq'],
            duration=note_duration,
            sr=sr,
            amplitude=amplitude
        )
        audio_segments.append(tone)

        expected_notes.append({
            'midi': note_info['midi'],
            'name': note_info['name'],
            'start': current_time,
            'end': current_time + note_duration,
        })

        current_time += note_duration

        # Add gap (silence) between notes
        gap = generate_silence(gap_duration, sr)
        audio_segments.append(gap)
        current_time += gap_duration

    # Trailing silence
    trailing_silence = generate_silence(0.05, sr)
    audio_segments.append(trailing_silence)

    audio = np.concatenate(audio_segments)
    return audio, expected_notes


def main():
    """Generate and save the test melody."""
    sr = 22050
    audio, expected_notes = generate_test_melody(sr=sr)

    # Save to samples directory
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'samples'
    )
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'test_melody.wav')

    sf.write(output_path, audio, sr)

    print(f"Generated test melody: {output_path}")
    print(f"Duration: {len(audio)/sr:.2f} seconds")
    print(f"Expected notes:")
    for note in expected_notes:
        print(f"  {note['name']} (MIDI {note['midi']}): "
              f"{note['start']:.3f}s – {note['end']:.3f}s")


if __name__ == '__main__':
    main()
