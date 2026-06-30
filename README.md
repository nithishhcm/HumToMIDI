![License](https://img.shields.io/badge/license-MIT-informational)
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![Librosa](https://img.shields.io/badge/Librosa-Audio_Analysis-brightgreen)
![PrettyMIDI](https://img.shields.io/badge/PrettyMIDI-MIDI_Support-orange)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-yellow)
# 🎵 Audio-to-MIDI Converter

> **Convert monophonic audio recordings into MIDI files using DSP-based pitch tracking and algorithmic note segmentation.**

A Python CLI tool that takes single-instrument or monophonic vocal recordings (humming, whistling, flute, voice) as input and outputs a standard MIDI file containing the transcribed notes. Built with `librosa`, `pretty_midi`, and `numpy`.

---

## 🏗️ Project Structure

```
audio_to_midi/
├── main.py                     # CLI entry point (argparse)
├── gui.py                      # Desktop GUI (Tkinter)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── src/
│   ├── __init__.py
│   ├── audio_loader.py         # Audio loading & preprocessing
│   ├── pitch_tracker.py        # pYIN pitch extraction & f0 → MIDI
│   ├── note_segmenter.py       # Frame → discrete note grouping
│   └── midi_writer.py          # PrettyMIDI output generation
├── tests/
│   ├── __init__.py
│   ├── generate_test_audio.py  # Synthetic test melody generator
│   └── test_pipeline.py        # Full pipeline test suite
├── samples/                    # Place your audio files here
└── output/                     # Generated MIDI & visualization output
```

---

## 📦 Installation

### Prerequisites
- Python 3.10+
- `pip`

### Setup

```bash
# Clone or download this project
cd audio_to_midi

# Create and activate a virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package       | Purpose                                        |
|--------------|------------------------------------------------|
| `librosa`    | Audio loading, pitch tracking (pYIN), features |
| `pretty_midi`| MIDI file creation and manipulation            |
| `numpy`      | Numerical operations, signal generation        |
| `scipy`      | Median filtering for vibrato smoothing         |
| `soundfile`  | Audio I/O backend (WAV, FLAC, OGG)            |
| `matplotlib` | Pitch contour & piano-roll visualization       |
| `pytest`     | Test runner                                    |

---


## 🚀 Usage

### Basic Conversion

```bash
# Convert an audio file to MIDI
python main.py --input samples/my_recording.wav

# Specify output path
python main.py --input vocals.mp3 --output output/song.mid

# Use a specific instrument (name or MIDI program number)
python main.py --input humming.wav --instrument flute
python main.py --input guitar.wav --instrument 24

# Generate visualization
python main.py --input recording.wav --visualize
```

### Advanced Options

```bash
# Custom pitch range (useful for bass or soprano voices)
python main.py --input bass_voice.wav --fmin 80 --fmax 500

# Adjust minimum note duration (filter out short artifacts)
python main.py --input fast_melody.wav --min-note-duration 40

# Disable vibrato smoothing
python main.py --input vibrato_test.wav --no-vibrato-smoothing

# Batch process a folder of audio files
python main.py --batch ./my_recordings/
```

### CLI Reference

| Flag                      | Description                                      | Default              |
|--------------------------|--------------------------------------------------|----------------------|
| `--input`, `-i`          | Path to input audio file                         | *(required)*         |
| `--batch`, `-b`          | Directory of audio files for batch processing    | —                    |
| `--output`, `-o`         | Output MIDI file path                            | `output/<name>.mid`  |
| `--fmin`                 | Minimum pitch frequency (Hz)                     | 65.41 (C2)           |
| `--fmax`                 | Maximum pitch frequency (Hz)                     | 2093.0 (C7)          |
| `--min-note-duration`    | Minimum note length in ms                        | 60                   |
| `--instrument`           | MIDI instrument (name or program #)              | 0 (Piano)            |
| `--visualize`, `-v`      | Generate pitch contour + piano-roll plot         | off                  |
| `--no-vibrato-smoothing` | Skip median filter on pitch contour              | off                  |

---

## 🧪 Testing

```bash
# Generate synthetic test audio (C major arpeggio)
python tests/generate_test_audio.py

# Run the full test suite
python -m pytest tests/test_pipeline.py -v

# Run the end-to-end test with the synthetic melody
python main.py --input samples/test_melody.wav --visualize
```

---

## 🔬 How It Works — Technical Deep Dive

### Pipeline Overview

```
Audio File (.wav/.mp3)
    │
    ▼
┌──────────────────┐
│  Audio Loading    │  librosa.load → mono, 22050 Hz
│  (audio_loader)   │  + RMS energy computation
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Pitch Tracking   │  librosa.pyin → f0, voiced/unvoiced flags
│  (pitch_tracker)  │  + optional vibrato smoothing (median filter)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  f0 → MIDI       │  librosa.hz_to_midi → note numbers (0–127)
│  (pitch_tracker)  │  Round to nearest semitone
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Note Segmentation│  Group frames → discrete NoteEvents
│  (note_segmenter) │  Filter noise, map velocity from RMS
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  MIDI Generation  │  PrettyMIDI → .mid file
│  (midi_writer)    │  Configurable instrument & program
└──────────────────┘
```

### The pYIN Algorithm

**pYIN** (Probabilistic YIN) is a state-of-the-art monophonic pitch tracker developed by Mauch & Dixon (2014). It extends the original **YIN** algorithm (de Cheveigné & Kawahara, 2002):

1. **YIN Difference Function**: For each analysis frame, YIN computes a "difference function" that measures how similar the signal is to a time-shifted version of itself:
   ```
   d(τ) = Σ (x[n] - x[n + τ])²
   ```
   This is mathematically related to autocorrelation: `d(τ) = 2·R(0) - 2·R(τ)`.

2. **Cumulative Mean Normalization**: YIN normalizes the difference function to make the first dip (fundamental period) easier to detect and reduce octave errors.

3. **Probabilistic Extension (pYIN)**: Instead of picking a single pitch candidate per frame, pYIN maintains multiple candidates with associated probabilities. A **Hidden Markov Model (HMM)** then finds the most likely pitch sequence across all frames, which:
   - Reduces octave jump errors
   - Provides voiced/unvoiced probability per frame
   - Handles ambiguous or noisy regions gracefully

### Note Segmentation Algorithm

The segmentation stage converts frame-level pitch data into discrete musical notes:

1. **Frame Iteration**: Process each frame (~23 ms at 22050 Hz / 512 hop) sequentially
2. **Note Onset**: Start a new note when a voiced frame appears after silence, or when the pitch changes by more than ±0.5 semitones
3. **Note Continuation**: Extend the current note while consecutive frames share the same pitch (within tolerance)
4. **Note Offset**: End the note when an unvoiced frame, silence, or pitch change is detected
5. **Post-processing**:
   - Filter notes shorter than the minimum duration threshold (default 60 ms)
   - Merge same-pitch notes separated by very short gaps (< 30 ms)
   - Map RMS energy to MIDI velocity (0–127)

### Vibrato Smoothing (Stretch Goal ✅)

Vibrato (periodic pitch oscillation at 4–8 Hz) can cause the segmenter to fragment a held note into many short notes. A **median filter** (window size = 5 frames ≈ 116 ms) removes the oscillation while preserving pitch transitions.

---

## 📝 Stretch Goals

| Feature                  | Status      | Notes                                    |
|--------------------------|-------------|------------------------------------------|
| Vibrato smoothing        | ✅ Done      | Median filter on pitch contour           |
| Batch processing         | ✅ Done      | `--batch` flag for folder processing     |
| Tempo/BPM estimation     | 🔲 Stubbed  | `librosa.beat.beat_track` + grid snap    |
| Streamlit/Gradio web UI  | 🔲 Stubbed  | Drag-and-drop browser interface          |

---



---

## 🙏 References

- **pYIN**: Mauch, M., & Dixon, S. (2014). *pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions*. ICASSP.
- **YIN**: de Cheveigné, A., & Kawahara, H. (2002). *YIN, a Fundamental Frequency Estimator for Speech and Music*. JASA.
- **librosa**: McFee, B., et al. (2015). *librosa: Audio and Music Signal Analysis in Python*. SciPy.
- **PrettyMIDI**: Raffel, C., & Ellis, D. P. W. (2014). *Intuitive Analysis, Creation and Manipulation of MIDI Data with pretty_midi*. ISMIR Late-Breaking.
"# HumToMIDI"

## GUI

<img width="1192" height="997" alt="image" src="https://github.com/user-attachments/assets/048c00e4-4f92-4b46-964b-aad5b7994f03" />

## WORKING

<img width="1195" height="982" alt="image" src="https://github.com/user-attachments/assets/fbca3d5d-fdd3-4ed1-8928-ba71db8b6758" />

## VISULAIZATION

<img width="1153" height="658" alt="image" src="https://github.com/user-attachments/assets/04dc40e0-a857-41a7-9f29-ac3b80b6b180" />




