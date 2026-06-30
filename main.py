#!/usr/bin/env python3
"""
main.py — CLI Entry Point for Audio-to-MIDI Converter
======================================================

This script orchestrates the full audio-to-MIDI pipeline:
  1. Load audio file → mono, resampled waveform
  2. Track pitch → frame-by-frame f0 via pYIN
  3. Segment notes → discrete NoteEvent objects
  4. Write MIDI → .mid file via PrettyMIDI

Usage:
    python main.py --input recording.wav
    python main.py --input vocals.mp3 --output my_song.mid --instrument flute --visualize
    python main.py --input song.wav --fmin 100 --fmax 1000 --min-note-duration 80
    python main.py --batch ./my_recordings/

See README.md for full documentation.
"""

import argparse
import os
import sys
import glob
import warnings
import numpy as np

from src.audio_loader import (
    load_audio, compute_rms, get_duration, validate_audio_length,
    DEFAULT_SR, DEFAULT_HOP_LENGTH
)
from src.pitch_tracker import (
    track_pitch, hz_to_midi_notes, smooth_pitch_vibrato,
    detect_polyphony_warning, DEFAULT_FMIN, DEFAULT_FMAX
)
from src.note_segmenter import segment_notes, merge_short_gaps
from src.midi_writer import create_midi, save_midi, resolve_instrument


def convert_audio_to_midi(
    input_path: str,
    output_path: str | None = None,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    min_note_duration_ms: float = 60.0,
    instrument: int | str = 0,
    visualize: bool = False,
    smooth_vibrato: bool = True
) -> str:
    """
    Run the full audio-to-MIDI conversion pipeline on a single file.

    Parameters
    ----------
    input_path : str
        Path to the input audio file (.wav, .mp3, .flac, etc.).
    output_path : str or None
        Path for the output .mid file. If None, auto-generates from input name.
    fmin : float
        Minimum pitch frequency in Hz for pYIN detection.
    fmax : float
        Maximum pitch frequency in Hz for pYIN detection.
    min_note_duration_ms : float
        Minimum note duration in milliseconds (shorter notes are discarded).
    instrument : int or str
        MIDI instrument (program number 0–127, or name like "piano", "flute").
    visualize : bool
        If True, generate a pitch contour + piano-roll visualization.
    smooth_vibrato : bool
        If True, apply median filter to smooth vibrato before segmentation.

    Returns
    -------
    str
        Path to the saved MIDI file.
    """
    # --- Resolve output path ---
    if output_path is None:
        input_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join('output', f'{input_name}.mid')

    # --- Resolve instrument ---
    instrument_program = resolve_instrument(instrument)

    print(f"{'='*60}")
    print(f"  Audio-to-MIDI Converter")
    print(f"{'='*60}")
    print(f"  Input:      {input_path}")
    print(f"  Output:     {output_path}")
    print(f"  Pitch range: {fmin:.1f} Hz - {fmax:.1f} Hz")
    print(f"  Min note:   {min_note_duration_ms:.0f} ms")
    print(f"  Instrument: {instrument_program} "
          f"({_program_name(instrument_program)})")
    print(f"{'='*60}")

    # ================================================================
    # STAGE 1: Load Audio
    # ================================================================
    print("\n[1/5] Loading audio...")
    y, sr = load_audio(input_path, sr=DEFAULT_SR)
    duration = get_duration(y, sr)
    print(f"  [OK] Loaded {duration:.2f}s of audio ({len(y)} samples @ {sr} Hz)")

    # Validate audio length
    validate_audio_length(y, sr)

    # ================================================================
    # STAGE 2: Polyphony Check (Warning Only)
    # ================================================================
    print("\n[2/5] Checking audio characteristics...")
    if detect_polyphony_warning(y, sr):
        warnings.warn(
            "\n  [WARNING] This audio may contain polyphonic content (chords, "
            "multiple instruments).\n"
            "    This tool is designed for MONOPHONIC input only "
            "(single melody line).\n"
            "    Results may be unreliable for polyphonic audio.",
            UserWarning
        )
    else:
        print("  [OK] Audio appears monophonic -- good for pitch tracking")

    # ================================================================
    # STAGE 3: Pitch Tracking
    # ================================================================
    print("\n[3/5] Tracking pitch with pYIN...")
    f0, voiced_flag, voiced_prob = track_pitch(
        y, sr=sr, fmin=fmin, fmax=fmax, hop_length=DEFAULT_HOP_LENGTH
    )

    # Compute RMS energy for velocity mapping
    rms = compute_rms(y, hop_length=DEFAULT_HOP_LENGTH)

    # Count voiced frames for user feedback
    n_voiced = np.sum(voiced_flag)
    n_total = len(voiced_flag)
    voiced_pct = (n_voiced / n_total * 100) if n_total > 0 else 0
    print(f"  [OK] Analyzed {n_total} frames, {n_voiced} voiced ({voiced_pct:.1f}%)")

    # Optional: smooth vibrato before segmentation
    if smooth_vibrato:
        f0 = smooth_pitch_vibrato(f0, kernel_size=5)
        print("  [OK] Applied vibrato smoothing (median filter, k=5)")

    # Convert Hz -> MIDI note numbers
    midi_raw, midi_quantized = hz_to_midi_notes(f0)

    # ================================================================
    # STAGE 4: Note Segmentation
    # ================================================================
    print("\n[4/5] Segmenting notes...")
    notes = segment_notes(
        midi_notes_quantized=midi_quantized,
        voiced_flag=voiced_flag,
        voiced_prob=voiced_prob,
        rms=rms,
        sr=sr,
        hop_length=DEFAULT_HOP_LENGTH,
        min_duration_ms=min_note_duration_ms
    )

    # Merge short gaps between same-pitch notes
    notes = merge_short_gaps(notes, max_gap_ms=30.0)

    if len(notes) == 0:
        print("  [WARNING] No notes detected! The audio may be:")
        print("    - Too quiet or noisy")
        print("    - Outside the configured pitch range")
        print("    - Non-pitched (percussion, speech, etc.)")
        print("  Generating empty MIDI file...")
    else:
        print(f"  [OK] Detected {len(notes)} notes")
        # Print note summary
        pitches = [n.pitch for n in notes]
        min_pitch, max_pitch = min(pitches), max(pitches)
        note_durations = [n.end - n.start for n in notes]
        print(f"    Pitch range: MIDI {min_pitch} ({_midi_to_name(min_pitch)}) "
              f"- {max_pitch} ({_midi_to_name(max_pitch)})")
        print(f"    Duration range: {min(note_durations)*1000:.0f} ms "
              f"- {max(note_durations)*1000:.0f} ms")
        print(f"    Total note time: {sum(note_durations):.2f}s "
              f"of {duration:.2f}s audio")

    # ================================================================
    # STAGE 5: MIDI Generation
    # ================================================================
    print("\n[5/5] Generating MIDI file...")
    midi = create_midi(notes, instrument_program=instrument_program)
    saved_path = save_midi(midi, output_path)
    print(f"  [OK] Saved: {saved_path}")

    # ================================================================
    # Optional: Visualization
    # ================================================================
    if visualize:
        print("\n[viz] Generating pitch contour + piano-roll plot...")
        viz_path = _visualize_results(
            f0, midi_raw, midi_quantized, voiced_flag, notes,
            sr, DEFAULT_HOP_LENGTH, input_path
        )
        print(f"  [OK] Saved visualization: {viz_path}")

    print(f"\n{'='*60}")
    print(f"  [DONE] MIDI file: {saved_path}")
    print(f"{'='*60}\n")

    return saved_path


def _visualize_results(
    f0, midi_raw, midi_quantized, voiced_flag, notes,
    sr, hop_length, input_path
):
    """
    Generate a matplotlib visualization with:
    - Top panel: Raw pitch contour (f0 in Hz, log-scaled)
    - Bottom panel: Piano-roll view of detected notes overlaid on quantized pitch
    """
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for saving to file
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    # Time axis for frame-level data
    n_frames = len(f0)
    times = np.arange(n_frames) * hop_length / sr

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        f'Audio-to-MIDI Analysis: {os.path.basename(input_path)}',
        fontsize=14, fontweight='bold'
    )

    # --- Top Panel: Pitch Contour ---
    ax1.set_title('Pitch Contour (pYIN)', fontsize=12)

    # Plot voiced frames
    voiced_mask = ~np.isnan(f0)
    ax1.scatter(
        times[voiced_mask], f0[voiced_mask],
        c='dodgerblue', s=2, alpha=0.6, label='Detected pitch (f0)'
    )

    ax1.set_ylabel('Frequency (Hz)')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=9)

    # Add note name labels on the y-axis for reference
    ref_notes = [('C2', 65.41), ('C3', 130.81), ('C4', 261.63),
                 ('A4', 440.0), ('C5', 523.25), ('C6', 1046.5), ('C7', 2093.0)]
    for name, freq in ref_notes:
        if ax1.get_ylim()[0] <= freq <= ax1.get_ylim()[1]:
            ax1.axhline(y=freq, color='gray', linestyle=':', alpha=0.2)
            ax1.text(times[-1] * 1.01, freq, name, fontsize=7,
                     va='center', color='gray')

    # --- Bottom Panel: Piano Roll ---
    ax2.set_title('Detected Notes (Piano Roll)', fontsize=12)

    # Plot quantized pitch as background dots
    valid_midi = ~np.isnan(midi_quantized)
    ax2.scatter(
        times[valid_midi], midi_quantized[valid_midi],
        c='lightblue', s=1, alpha=0.3, label='Quantized pitch'
    )

    # Overlay detected notes as colored rectangles
    if notes:
        cmap = plt.cm.viridis
        velocities = [n.velocity for n in notes]
        max_vel = max(velocities) if velocities else 127

        for note in notes:
            color = cmap(note.velocity / max_vel)
            rect = patches.Rectangle(
                (note.start, note.pitch - 0.4),
                note.end - note.start,
                0.8,
                linewidth=0.5,
                edgecolor='black',
                facecolor=color,
                alpha=0.8
            )
            ax2.add_patch(rect)

        # Add a colorbar for velocity
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=plt.Normalize(vmin=0, vmax=127)
        )
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax2, shrink=0.6, pad=0.02)
        cbar.set_label('Velocity', fontsize=9)

    ax2.set_ylabel('MIDI Note Number')
    ax2.set_xlabel('Time (seconds)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=9)

    # Set y-axis range based on detected notes
    if notes:
        pitches = [n.pitch for n in notes]
        margin = 5
        ax2.set_ylim(min(pitches) - margin, max(pitches) + margin)

    plt.tight_layout()

    # Save to output directory
    input_name = os.path.splitext(os.path.basename(input_path))[0]
    viz_path = os.path.join('output', f'{input_name}_pitch.png')
    os.makedirs(os.path.dirname(viz_path), exist_ok=True)
    fig.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return os.path.abspath(viz_path)


def _midi_to_name(midi_num: int) -> str:
    """Convert a MIDI note number to a note name (e.g., 60 → 'C4')."""
    try:
        import librosa
        return librosa.midi_to_note(midi_num)
    except Exception:
        return str(midi_num)


def _program_name(program: int) -> str:
    """Get the General MIDI instrument name for a program number."""
    try:
        import pretty_midi
        return pretty_midi.program_to_instrument_name(program)
    except Exception:
        return f"Program {program}"


def batch_process(
    input_dir: str,
    output_dir: str = 'output',
    **kwargs
) -> list[str]:
    """
    Process all audio files in a directory (stretch goal: batch processing).

    Parameters
    ----------
    input_dir : str
        Path to directory containing audio files.
    output_dir : str
        Directory for output MIDI files.
    **kwargs
        Additional arguments passed to convert_audio_to_midi.

    Returns
    -------
    list[str]
        Paths to all generated MIDI files.
    """
    audio_extensions = ('*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a')
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(glob.glob(os.path.join(input_dir, ext)))

    if not audio_files:
        print(f"No audio files found in: {input_dir}")
        return []

    print(f"\nBatch processing {len(audio_files)} file(s) from: {input_dir}\n")
    results = []

    for i, audio_path in enumerate(sorted(audio_files), 1):
        print(f"\n{'-'*60}")
        print(f"  File {i}/{len(audio_files)}: {os.path.basename(audio_path)}")
        print(f"{'-'*60}")

        input_name = os.path.splitext(os.path.basename(audio_path))[0]
        midi_path = os.path.join(output_dir, f'{input_name}.mid')

        try:
            saved = convert_audio_to_midi(
                input_path=audio_path,
                output_path=midi_path,
                **kwargs
            )
            results.append(saved)
        except Exception as e:
            print(f"  [X] Error processing {audio_path}: {e}")
            continue

    print(f"\n{'='*60}")
    print(f"  Batch complete: {len(results)}/{len(audio_files)} files converted")
    print(f"{'='*60}\n")

    return results


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog='audio_to_midi',
        description=(
            'Convert monophonic audio recordings (voice, humming, flute, etc.) '
            'to MIDI files using pitch tracking (pYIN) and note segmentation.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Examples:\n'
            '  python main.py --input recording.wav\n'
            '  python main.py --input vocals.mp3 --output song.mid --instrument flute\n'
            '  python main.py --input humming.wav --visualize\n'
            '  python main.py --input song.wav --fmin 100 --fmax 1000\n'
            '  python main.py --batch ./my_recordings/\n'
        )
    )

    # Input/output
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--input', '-i',
        type=str,
        help='Path to the input audio file (.wav, .mp3, .flac, etc.)'
    )
    input_group.add_argument(
        '--batch', '-b',
        type=str,
        metavar='DIR',
        help='Path to a directory of audio files for batch processing'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Path for the output MIDI file (default: output/<input_name>.mid)'
    )

    # Pitch tracking parameters
    parser.add_argument(
        '--fmin',
        type=float,
        default=DEFAULT_FMIN,
        help=f'Minimum pitch frequency in Hz (default: {DEFAULT_FMIN:.1f} Hz = C2)'
    )
    parser.add_argument(
        '--fmax',
        type=float,
        default=DEFAULT_FMAX,
        help=f'Maximum pitch frequency in Hz (default: {DEFAULT_FMAX:.1f} Hz = C7)'
    )

    # Note segmentation parameters
    parser.add_argument(
        '--min-note-duration',
        type=float,
        default=60.0,
        metavar='MS',
        help='Minimum note duration in milliseconds (default: 60ms)'
    )

    # Instrument
    parser.add_argument(
        '--instrument',
        type=str,
        default='0',
        help=(
            'MIDI instrument: program number (0–127) or name '
            '(e.g., "piano", "flute", "violin"). Default: 0 (Acoustic Grand Piano)'
        )
    )

    # Visualization
    parser.add_argument(
        '--visualize', '-v',
        action='store_true',
        help='Generate a pitch contour + piano-roll plot (saved as .png)'
    )

    # Vibrato smoothing
    parser.add_argument(
        '--no-vibrato-smoothing',
        action='store_true',
        help='Disable vibrato smoothing (median filter on pitch contour)'
    )

    return parser


def main():
    """Main entry point for the CLI."""
    parser = build_parser()
    args = parser.parse_args()

    # --- Resolve instrument ---
    try:
        instrument = int(args.instrument)
    except ValueError:
        instrument = args.instrument

    # --- Batch mode ---
    if args.batch:
        batch_process(
            input_dir=args.batch,
            output_dir=args.output or 'output',
            fmin=args.fmin,
            fmax=args.fmax,
            min_note_duration_ms=args.min_note_duration,
            instrument=instrument,
            visualize=args.visualize,
            smooth_vibrato=not args.no_vibrato_smoothing
        )
        return

    # --- Single file mode ---
    try:
        convert_audio_to_midi(
            input_path=args.input,
            output_path=args.output,
            fmin=args.fmin,
            fmax=args.fmax,
            min_note_duration_ms=args.min_note_duration,
            instrument=instrument,
            visualize=args.visualize,
            smooth_vibrato=not args.no_vibrato_smoothing
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}", file=sys.stderr)
        raise


if __name__ == '__main__':
    main()


# =============================================================================
# TODO (Stretch Goals):
# -----------------------------------------------------------------------------
# - Tempo/BPM estimation and quantization:
#     Use librosa.beat.beat_track() to estimate BPM, then snap note onsets
#     to the nearest grid position (e.g., 16th note grid).
#     tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
#
# - Streamlit / Gradio web UI:
#     Build a simple drag-and-drop interface:
#       import streamlit as st
#       uploaded = st.file_uploader("Upload audio", type=["wav", "mp3"])
#       if uploaded:
#           # Save to temp, run pipeline, serve MIDI for download
#           st.download_button("Download MIDI", midi_bytes)
# =============================================================================
