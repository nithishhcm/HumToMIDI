# audio_to_midi.src — Core pipeline modules for Audio-to-MIDI conversion.
#
# Modules:
#   audio_loader   — Audio file loading and preprocessing
#   pitch_tracker   — pYIN-based fundamental frequency extraction
#   note_segmenter — Frame-level pitch data → discrete note events
#   midi_writer    — MIDI file generation via PrettyMIDI
