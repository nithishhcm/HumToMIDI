"""
midi_writer.py — MIDI File Generation via PrettyMIDI
=====================================================

This module handles the final stage of the pipeline: converting the
list of NoteEvent objects into a standard MIDI file.

MIDI (Musical Instrument Digital Interface) Background:
-------------------------------------------------------
MIDI is not audio — it's a set of instructions for playing music:
- **Note On**: "start playing note X with velocity Y"
- **Note Off**: "stop playing note X"
- **Program Change**: "switch to instrument Z" (e.g., piano, flute)

A MIDI file contains one or more "tracks", each with a sequence of
these events timestamped in ticks (subdivisions of a beat).

PrettyMIDI abstracts away the low-level MIDI encoding and lets us
work with Note objects that have start/end times in seconds.

MIDI Note Numbers:
  0   = C-1 (8.18 Hz, inaudible)
  21  = A0 (27.5 Hz, lowest piano key)
  60  = C4 (261.6 Hz, Middle C)
  69  = A4 (440 Hz, concert pitch)
  108 = C8 (4186 Hz, highest piano key)
  127 = G9 (12544 Hz)

MIDI Program Numbers (General MIDI):
  0   = Acoustic Grand Piano
  73  = Flute
  24  = Acoustic Guitar (nylon)
  40  = Violin
  65  = Alto Sax
  See: https://www.midi.org/specifications/item/gm-level-1-sound-set
"""

import os
import pretty_midi
from .note_segmenter import NoteEvent


# Common instrument name → MIDI program number mapping
INSTRUMENT_MAP = {
    'piano': 0,
    'acoustic grand piano': 0,
    'bright acoustic piano': 1,
    'electric piano': 4,
    'harpsichord': 6,
    'clavinet': 7,
    'celesta': 8,
    'glockenspiel': 9,
    'music box': 10,
    'vibraphone': 11,
    'marimba': 12,
    'xylophone': 13,
    'organ': 19,
    'accordion': 21,
    'harmonica': 22,
    'acoustic guitar': 24,
    'guitar': 24,
    'electric guitar': 27,
    'bass': 32,
    'violin': 40,
    'viola': 41,
    'cello': 42,
    'contrabass': 43,
    'harp': 46,
    'strings': 48,
    'trumpet': 56,
    'trombone': 57,
    'tuba': 58,
    'french horn': 60,
    'brass': 61,
    'soprano sax': 64,
    'alto sax': 65,
    'tenor sax': 66,
    'baritone sax': 67,
    'oboe': 68,
    'english horn': 69,
    'bassoon': 70,
    'clarinet': 71,
    'piccolo': 72,
    'flute': 73,
    'recorder': 74,
    'pan flute': 75,
    'whistle': 78,
    'ocarina': 79,
    'synth lead': 80,
    'voice': 54,       # Synth Voice (closest GM approximation)
    'choir': 52,
    'sitar': 104,
    'banjo': 105,
    'shamisen': 106,
    'kalimba': 108,
}


def resolve_instrument(instrument) -> int:
    """
    Resolve an instrument specifier to a MIDI program number.

    Parameters
    ----------
    instrument : int or str
        Either a MIDI program number (0–127) or an instrument name
        (case-insensitive, matched against INSTRUMENT_MAP).

    Returns
    -------
    int
        MIDI program number (0–127).

    Raises
    ------
    ValueError
        If the instrument name is not recognized or the number is out of range.
    """
    if isinstance(instrument, int):
        if 0 <= instrument <= 127:
            return instrument
        raise ValueError(
            f"MIDI program number must be 0–127, got {instrument}"
        )

    if isinstance(instrument, str):
        name = instrument.lower().strip()
        if name in INSTRUMENT_MAP:
            return INSTRUMENT_MAP[name]

        # Try partial matching
        matches = [k for k in INSTRUMENT_MAP if name in k]
        if len(matches) == 1:
            return INSTRUMENT_MAP[matches[0]]
        elif len(matches) > 1:
            raise ValueError(
                f"Ambiguous instrument name '{instrument}'. "
                f"Matches: {matches}. Please be more specific."
            )
        else:
            raise ValueError(
                f"Unknown instrument name '{instrument}'. "
                f"Available instruments: {sorted(INSTRUMENT_MAP.keys())}"
            )

    raise TypeError(f"instrument must be int or str, got {type(instrument)}")


def create_midi(
    notes: list[NoteEvent],
    instrument_program: int = 0,
    tempo: float = 120.0
) -> pretty_midi.PrettyMIDI:
    """
    Create a PrettyMIDI object from a list of NoteEvent objects.

    Parameters
    ----------
    notes : list[NoteEvent]
        List of detected notes with pitch, start, end, velocity.
    instrument_program : int
        General MIDI program number (0–127) for the instrument.
    tempo : float
        Tempo in BPM. Default is 120 BPM. This affects how MIDI
        players interpret the timing, but since we use absolute
        seconds for note times, it's mainly for display purposes.

    Returns
    -------
    midi : pretty_midi.PrettyMIDI
        A PrettyMIDI object ready to be written to a file.
    """
    # Create a PrettyMIDI object with the specified tempo
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)

    # Create an Instrument instance (not a drum instrument)
    instrument = pretty_midi.Instrument(
        program=instrument_program,
        is_drum=False,
        name=pretty_midi.program_to_instrument_name(instrument_program)
    )

    # Convert each NoteEvent to a PrettyMIDI Note
    for note_event in notes:
        # Clamp pitch to valid MIDI range (0–127)
        pitch = int(max(0, min(127, note_event.pitch)))

        # Clamp velocity to valid MIDI range (1–127)
        # Velocity 0 is treated as note-off in MIDI, so minimum is 1
        velocity = int(max(1, min(127, note_event.velocity)))

        # Ensure end > start (PrettyMIDI requirement)
        if note_event.end <= note_event.start:
            continue

        midi_note = pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=note_event.start,
            end=note_event.end
        )
        instrument.notes.append(midi_note)

    midi.instruments.append(instrument)
    return midi


def save_midi(midi: pretty_midi.PrettyMIDI, output_path: str) -> str:
    """
    Write a PrettyMIDI object to a .mid file.

    Parameters
    ----------
    midi : pretty_midi.PrettyMIDI
        The MIDI data to write.
    output_path : str
        Path for the output .mid file.

    Returns
    -------
    str
        The absolute path of the saved file.
    """
    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    midi.write(output_path)
    return os.path.abspath(output_path)
