#!/usr/bin/env python3
"""
gui.py — Desktop GUI for Audio-to-MIDI Converter
==================================================

A modern, dark-themed Tkinter GUI that provides drag-and-drop style
audio upload, configurable conversion settings, real-time progress
logging, inline visualization preview, and one-click output access.

Usage:
    python gui.py
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from io import StringIO
import traceback

# Ensure src package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.audio_loader import (
    load_audio, compute_rms, get_duration, validate_audio_length,
    DEFAULT_SR, DEFAULT_HOP_LENGTH
)
from src.pitch_tracker import (
    track_pitch, hz_to_midi_notes, smooth_pitch_vibrato,
    detect_polyphony_warning, DEFAULT_FMIN, DEFAULT_FMAX
)
from src.note_segmenter import segment_notes, merge_short_gaps
from src.midi_writer import (
    create_midi, save_midi, resolve_instrument, INSTRUMENT_MAP
)


# =============================================================================
# Color Palette & Theme Constants
# =============================================================================
COLORS = {
    'bg_dark':       '#0f1117',
    'bg_card':       '#1a1d27',
    'bg_input':      '#252836',
    'bg_hover':      '#2d3142',
    'accent':        '#6c5ce7',
    'accent_hover':  '#7c6df7',
    'accent_glow':   '#a29bfe',
    'success':       '#00cec9',
    'warning':       '#fdcb6e',
    'error':         '#ff6b6b',
    'text_primary':  '#f0f0f5',
    'text_secondary':'#8b8fa3',
    'text_muted':    '#5a5e72',
    'border':        '#2d3142',
    'border_accent': '#6c5ce7',
    'upload_bg':     '#1e2130',
    'upload_border': '#3d4260',
    'log_bg':        '#12141c',
}

FONT_FAMILY = 'Segoe UI'
FONT_TITLE = (FONT_FAMILY, 22, 'bold')
FONT_SUBTITLE = (FONT_FAMILY, 11)
FONT_HEADING = (FONT_FAMILY, 12, 'bold')
FONT_BODY = (FONT_FAMILY, 10)
FONT_SMALL = (FONT_FAMILY, 9)
FONT_MONO = ('Consolas', 9)
FONT_BUTTON = (FONT_FAMILY, 11, 'bold')
FONT_UPLOAD = (FONT_FAMILY, 13)
FONT_UPLOAD_HINT = (FONT_FAMILY, 9)


# =============================================================================
# Instrument list for dropdown
# =============================================================================
INSTRUMENT_LIST = sorted(set(INSTRUMENT_MAP.keys()))


class AudioToMidiGUI:
    """Main GUI application class."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Audio-to-MIDI Converter")
        self.root.configure(bg=COLORS['bg_dark'])
        self.root.minsize(900, 700)

        # Center window on screen
        self._center_window(960, 750)

        # State
        self.selected_file: str | None = None
        self.is_converting = False
        self.output_midi_path: str | None = None
        self.output_viz_path: str | None = None

        # Build UI
        self._create_styles()
        self._build_layout()

    def _center_window(self, width: int, height: int):
        """Center the window on the primary monitor."""
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        x = (screen_w - width) // 2
        y = (screen_h - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def _create_styles(self):
        """Configure ttk styles for the dark theme."""
        self.style = ttk.Style()
        self.style.theme_use('clam')

        # Frame styles
        self.style.configure('Dark.TFrame', background=COLORS['bg_dark'])
        self.style.configure('Card.TFrame', background=COLORS['bg_card'])

        # Label styles
        self.style.configure('Title.TLabel',
                             background=COLORS['bg_dark'],
                             foreground=COLORS['text_primary'],
                             font=FONT_TITLE)
        self.style.configure('Subtitle.TLabel',
                             background=COLORS['bg_dark'],
                             foreground=COLORS['text_secondary'],
                             font=FONT_SUBTITLE)
        self.style.configure('Heading.TLabel',
                             background=COLORS['bg_card'],
                             foreground=COLORS['text_primary'],
                             font=FONT_HEADING)
        self.style.configure('Body.TLabel',
                             background=COLORS['bg_card'],
                             foreground=COLORS['text_secondary'],
                             font=FONT_BODY)
        self.style.configure('File.TLabel',
                             background=COLORS['upload_bg'],
                             foreground=COLORS['success'],
                             font=FONT_BODY)
        self.style.configure('Status.TLabel',
                             background=COLORS['bg_dark'],
                             foreground=COLORS['text_muted'],
                             font=FONT_SMALL)

        # Combobox
        self.style.configure('Dark.TCombobox',
                             fieldbackground=COLORS['bg_input'],
                             background=COLORS['bg_input'],
                             foreground=COLORS['text_primary'],
                             selectbackground=COLORS['accent'],
                             selectforeground=COLORS['text_primary'],
                             arrowcolor=COLORS['text_secondary'])
        self.style.map('Dark.TCombobox',
                       fieldbackground=[('readonly', COLORS['bg_input'])],
                       foreground=[('readonly', COLORS['text_primary'])])

        # Scale / Slider
        self.style.configure('Accent.Horizontal.TScale',
                             background=COLORS['bg_card'],
                             troughcolor=COLORS['bg_input'],
                             sliderthickness=16)

        # Progressbar
        self.style.configure('Accent.Horizontal.TProgressbar',
                             background=COLORS['accent'],
                             troughcolor=COLORS['bg_input'],
                             thickness=6)

        # Checkbutton
        self.style.configure('Dark.TCheckbutton',
                             background=COLORS['bg_card'],
                             foreground=COLORS['text_primary'],
                             font=FONT_BODY)
        self.style.map('Dark.TCheckbutton',
                       background=[('active', COLORS['bg_card'])])

    # =========================================================================
    # Layout Construction
    # =========================================================================

    def _build_layout(self):
        """Build the complete GUI layout."""
        # Main container with padding
        main = ttk.Frame(self.root, style='Dark.TFrame')
        main.pack(fill='both', expand=True, padx=24, pady=16)

        # --- Header ---
        self._build_header(main)

        # --- Content area: two columns ---
        content = ttk.Frame(main, style='Dark.TFrame')
        content.pack(fill='both', expand=True, pady=(12, 0))
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        # Left column: Upload + Settings
        left_col = ttk.Frame(content, style='Dark.TFrame')
        left_col.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        left_col.rowconfigure(1, weight=1)

        self._build_upload_area(left_col)
        self._build_settings_panel(left_col)
        self._build_convert_button(left_col)

        # Right column: Log output
        right_col = ttk.Frame(content, style='Dark.TFrame')
        right_col.grid(row=0, column=1, sticky='nsew', padx=(8, 0))
        right_col.rowconfigure(0, weight=1)

        self._build_log_panel(right_col)
        self._build_output_buttons(right_col)

    def _build_header(self, parent):
        """Build the title header."""
        ttk.Label(parent, text="Audio-to-MIDI Converter",
                  style='Title.TLabel').pack(anchor='w')
        ttk.Label(parent,
                  text="Convert monophonic audio recordings to MIDI files "
                       "using pYIN pitch tracking",
                  style='Subtitle.TLabel').pack(anchor='w', pady=(2, 0))

    def _build_upload_area(self, parent):
        """Build the file upload / drop zone."""
        # Upload card
        upload_frame = tk.Frame(parent, bg=COLORS['upload_bg'],
                                highlightbackground=COLORS['upload_border'],
                                highlightthickness=2, bd=0)
        upload_frame.pack(fill='x', pady=(12, 8))

        inner = tk.Frame(upload_frame, bg=COLORS['upload_bg'])
        inner.pack(padx=20, pady=24)

        # Upload icon (text-based)
        self.upload_icon = tk.Label(
            inner, text="\u2191", font=(FONT_FAMILY, 28),
            bg=COLORS['upload_bg'], fg=COLORS['accent']
        )
        self.upload_icon.pack()

        self.upload_label = tk.Label(
            inner, text="Click to select an audio file",
            font=FONT_UPLOAD, bg=COLORS['upload_bg'],
            fg=COLORS['text_primary']
        )
        self.upload_label.pack(pady=(6, 2))

        self.upload_hint = tk.Label(
            inner, text="Supports: WAV, MP3, FLAC, OGG",
            font=FONT_UPLOAD_HINT, bg=COLORS['upload_bg'],
            fg=COLORS['text_muted']
        )
        self.upload_hint.pack()

        # File name display (hidden initially)
        self.file_label = tk.Label(
            inner, text="", font=FONT_BODY,
            bg=COLORS['upload_bg'], fg=COLORS['success']
        )
        self.file_label.pack(pady=(4, 0))

        # Make the whole upload area clickable
        for widget in [upload_frame, inner, self.upload_icon,
                       self.upload_label, self.upload_hint, self.file_label]:
            widget.bind('<Button-1>', self._on_upload_click)
            widget.bind('<Enter>', lambda e: upload_frame.configure(
                highlightbackground=COLORS['accent']))
            widget.bind('<Leave>', lambda e: upload_frame.configure(
                highlightbackground=COLORS['upload_border']))

        self.upload_frame = upload_frame

    def _build_settings_panel(self, parent):
        """Build the conversion settings panel."""
        card = tk.Frame(parent, bg=COLORS['bg_card'], bd=0)
        card.pack(fill='both', expand=True, pady=(8, 8))

        # Card inner padding
        inner = tk.Frame(card, bg=COLORS['bg_card'])
        inner.pack(fill='both', expand=True, padx=16, pady=12)

        # Section title
        tk.Label(inner, text="Conversion Settings", font=FONT_HEADING,
                 bg=COLORS['bg_card'], fg=COLORS['text_primary']).pack(anchor='w')

        # --- Instrument ---
        row1 = tk.Frame(inner, bg=COLORS['bg_card'])
        row1.pack(fill='x', pady=(12, 0))

        tk.Label(row1, text="Instrument", font=FONT_BODY,
                 bg=COLORS['bg_card'], fg=COLORS['text_secondary']
                 ).pack(side='left')

        self.instrument_var = tk.StringVar(value='piano')
        instrument_cb = ttk.Combobox(
            row1, textvariable=self.instrument_var,
            values=INSTRUMENT_LIST, state='readonly',
            style='Dark.TCombobox', width=22
        )
        instrument_cb.pack(side='right')

        # --- Pitch Range (fmin) ---
        row2 = tk.Frame(inner, bg=COLORS['bg_card'])
        row2.pack(fill='x', pady=(12, 0))

        tk.Label(row2, text="Min Pitch (Hz)", font=FONT_BODY,
                 bg=COLORS['bg_card'], fg=COLORS['text_secondary']
                 ).pack(side='left')

        self.fmin_var = tk.DoubleVar(value=DEFAULT_FMIN)
        self.fmin_label = tk.Label(
            row2, text=f"{DEFAULT_FMIN:.0f}", font=FONT_BODY,
            bg=COLORS['bg_card'], fg=COLORS['accent_glow'], width=6
        )
        self.fmin_label.pack(side='right')

        fmin_scale = tk.Scale(
            row2, from_=20, to=500, orient='horizontal',
            variable=self.fmin_var, showvalue=False,
            bg=COLORS['bg_card'], fg=COLORS['text_primary'],
            troughcolor=COLORS['bg_input'], highlightthickness=0,
            activebackground=COLORS['accent'],
            sliderrelief='flat', bd=0, length=150,
            command=lambda v: self.fmin_label.configure(text=f"{float(v):.0f}")
        )
        fmin_scale.pack(side='right', padx=(8, 4))

        # --- Pitch Range (fmax) ---
        row3 = tk.Frame(inner, bg=COLORS['bg_card'])
        row3.pack(fill='x', pady=(12, 0))

        tk.Label(row3, text="Max Pitch (Hz)", font=FONT_BODY,
                 bg=COLORS['bg_card'], fg=COLORS['text_secondary']
                 ).pack(side='left')

        self.fmax_var = tk.DoubleVar(value=DEFAULT_FMAX)
        self.fmax_label = tk.Label(
            row3, text=f"{DEFAULT_FMAX:.0f}", font=FONT_BODY,
            bg=COLORS['bg_card'], fg=COLORS['accent_glow'], width=6
        )
        self.fmax_label.pack(side='right')

        fmax_scale = tk.Scale(
            row3, from_=500, to=4000, orient='horizontal',
            variable=self.fmax_var, showvalue=False,
            bg=COLORS['bg_card'], fg=COLORS['text_primary'],
            troughcolor=COLORS['bg_input'], highlightthickness=0,
            activebackground=COLORS['accent'],
            sliderrelief='flat', bd=0, length=150,
            command=lambda v: self.fmax_label.configure(text=f"{float(v):.0f}")
        )
        fmax_scale.pack(side='right', padx=(8, 4))

        # --- Min Note Duration ---
        row4 = tk.Frame(inner, bg=COLORS['bg_card'])
        row4.pack(fill='x', pady=(12, 0))

        tk.Label(row4, text="Min Note Duration (ms)", font=FONT_BODY,
                 bg=COLORS['bg_card'], fg=COLORS['text_secondary']
                 ).pack(side='left')

        self.min_dur_var = tk.DoubleVar(value=60.0)
        self.min_dur_label = tk.Label(
            row4, text="60", font=FONT_BODY,
            bg=COLORS['bg_card'], fg=COLORS['accent_glow'], width=6
        )
        self.min_dur_label.pack(side='right')

        dur_scale = tk.Scale(
            row4, from_=20, to=200, orient='horizontal',
            variable=self.min_dur_var, showvalue=False,
            bg=COLORS['bg_card'], fg=COLORS['text_primary'],
            troughcolor=COLORS['bg_input'], highlightthickness=0,
            activebackground=COLORS['accent'],
            sliderrelief='flat', bd=0, length=150,
            command=lambda v: self.min_dur_label.configure(
                text=f"{float(v):.0f}")
        )
        dur_scale.pack(side='right', padx=(8, 4))

        # --- Checkboxes row ---
        check_row = tk.Frame(inner, bg=COLORS['bg_card'])
        check_row.pack(fill='x', pady=(14, 0))

        self.visualize_var = tk.BooleanVar(value=True)
        viz_cb = tk.Checkbutton(
            check_row, text="Generate Visualization",
            variable=self.visualize_var,
            bg=COLORS['bg_card'], fg=COLORS['text_primary'],
            selectcolor=COLORS['bg_input'],
            activebackground=COLORS['bg_card'],
            activeforeground=COLORS['text_primary'],
            font=FONT_BODY, bd=0, highlightthickness=0
        )
        viz_cb.pack(side='left')

        self.vibrato_var = tk.BooleanVar(value=True)
        vib_cb = tk.Checkbutton(
            check_row, text="Vibrato Smoothing",
            variable=self.vibrato_var,
            bg=COLORS['bg_card'], fg=COLORS['text_primary'],
            selectcolor=COLORS['bg_input'],
            activebackground=COLORS['bg_card'],
            activeforeground=COLORS['text_primary'],
            font=FONT_BODY, bd=0, highlightthickness=0
        )
        vib_cb.pack(side='left', padx=(20, 0))

    def _build_convert_button(self, parent):
        """Build the main convert action button."""
        btn_frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        btn_frame.pack(fill='x', pady=(8, 0))

        self.convert_btn = tk.Button(
            btn_frame, text="CONVERT TO MIDI",
            font=FONT_BUTTON,
            bg=COLORS['accent'], fg='white',
            activebackground=COLORS['accent_hover'],
            activeforeground='white',
            bd=0, padx=24, pady=12,
            cursor='hand2',
            relief='flat',
            command=self._on_convert
        )
        self.convert_btn.pack(fill='x', ipady=4)

        # Hover effects
        self.convert_btn.bind('<Enter>', lambda e: self.convert_btn.configure(
            bg=COLORS['accent_hover']))
        self.convert_btn.bind('<Leave>', lambda e: self.convert_btn.configure(
            bg=COLORS['accent']))

        # Progress bar (hidden initially)
        self.progress = ttk.Progressbar(
            btn_frame, mode='indeterminate',
            style='Accent.Horizontal.TProgressbar'
        )

    def _build_log_panel(self, parent):
        """Build the output log / console panel."""
        log_card = tk.Frame(parent, bg=COLORS['log_bg'], bd=0)
        log_card.pack(fill='both', expand=True, pady=(12, 8))
        log_card.rowconfigure(1, weight=1)
        log_card.columnconfigure(0, weight=1)

        # Header bar
        header = tk.Frame(log_card, bg=COLORS['bg_card'])
        header.grid(row=0, column=0, sticky='ew')

        tk.Label(header, text="  Output Log", font=FONT_HEADING,
                 bg=COLORS['bg_card'], fg=COLORS['text_primary']
                 ).pack(side='left', pady=8)

        clear_btn = tk.Button(
            header, text="Clear", font=FONT_SMALL,
            bg=COLORS['bg_card'], fg=COLORS['text_muted'],
            activebackground=COLORS['bg_hover'],
            activeforeground=COLORS['text_primary'],
            bd=0, padx=12, cursor='hand2',
            command=self._clear_log
        )
        clear_btn.pack(side='right', padx=8, pady=8)

        # Log text widget
        self.log_text = tk.Text(
            log_card, bg=COLORS['log_bg'], fg=COLORS['text_primary'],
            font=FONT_MONO, bd=0, padx=12, pady=8,
            wrap='word', insertbackground=COLORS['text_primary'],
            selectbackground=COLORS['accent'],
            selectforeground='white',
            state='disabled', cursor='arrow'
        )
        self.log_text.grid(row=1, column=0, sticky='nsew')

        # Scrollbar
        scrollbar = tk.Scrollbar(
            log_card, command=self.log_text.yview,
            bg=COLORS['bg_card'], troughcolor=COLORS['log_bg'],
            activebackground=COLORS['accent'], bd=0,
            highlightthickness=0, width=8
        )
        scrollbar.grid(row=1, column=1, sticky='ns')
        self.log_text.configure(yscrollcommand=scrollbar.set)

        # Configure text tags for colored output
        self.log_text.tag_configure('info', foreground=COLORS['text_primary'])
        self.log_text.tag_configure('success', foreground=COLORS['success'])
        self.log_text.tag_configure('warning', foreground=COLORS['warning'])
        self.log_text.tag_configure('error', foreground=COLORS['error'])
        self.log_text.tag_configure('accent', foreground=COLORS['accent_glow'])
        self.log_text.tag_configure('muted', foreground=COLORS['text_muted'])
        self.log_text.tag_configure('header',
                                    foreground=COLORS['text_primary'],
                                    font=(FONT_FAMILY, 10, 'bold'))

    def _build_output_buttons(self, parent):
        """Build buttons to open output files."""
        btn_row = tk.Frame(parent, bg=COLORS['bg_dark'])
        btn_row.pack(fill='x', pady=(8, 0))

        self.open_midi_btn = tk.Button(
            btn_row, text="Open MIDI File",
            font=FONT_BODY, bg=COLORS['bg_card'],
            fg=COLORS['text_secondary'],
            activebackground=COLORS['bg_hover'],
            activeforeground=COLORS['text_primary'],
            bd=0, padx=16, pady=8, cursor='hand2',
            state='disabled',
            command=self._open_midi
        )
        self.open_midi_btn.pack(side='left', fill='x', expand=True, padx=(0, 4))

        self.open_viz_btn = tk.Button(
            btn_row, text="Open Visualization",
            font=FONT_BODY, bg=COLORS['bg_card'],
            fg=COLORS['text_secondary'],
            activebackground=COLORS['bg_hover'],
            activeforeground=COLORS['text_primary'],
            bd=0, padx=16, pady=8, cursor='hand2',
            state='disabled',
            command=self._open_viz
        )
        self.open_viz_btn.pack(side='left', fill='x', expand=True, padx=(4, 4))

        self.open_folder_btn = tk.Button(
            btn_row, text="Open Output Folder",
            font=FONT_BODY, bg=COLORS['bg_card'],
            fg=COLORS['text_secondary'],
            activebackground=COLORS['bg_hover'],
            activeforeground=COLORS['text_primary'],
            bd=0, padx=16, pady=8, cursor='hand2',
            state='disabled',
            command=self._open_output_folder
        )
        self.open_folder_btn.pack(side='left', fill='x', expand=True, padx=(4, 0))

    # =========================================================================
    # Logging Helpers
    # =========================================================================

    def _log(self, message: str, tag: str = 'info'):
        """Append a message to the log panel (thread-safe)."""
        def _insert():
            self.log_text.configure(state='normal')
            self.log_text.insert('end', message + '\n', tag)
            self.log_text.see('end')
            self.log_text.configure(state='disabled')
        self.root.after(0, _insert)

    def _clear_log(self):
        """Clear the log panel."""
        self.log_text.configure(state='normal')
        self.log_text.delete('1.0', 'end')
        self.log_text.configure(state='disabled')

    # =========================================================================
    # Event Handlers
    # =========================================================================

    def _on_upload_click(self, event=None):
        """Handle click on the upload area — open file dialog."""
        filetypes = [
            ("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a"),
            ("WAV files", "*.wav"),
            ("MP3 files", "*.mp3"),
            ("FLAC files", "*.flac"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=filetypes
        )
        if path:
            self.selected_file = path
            filename = os.path.basename(path)
            self.file_label.configure(text=filename)
            self.upload_label.configure(text="File selected:")
            self.upload_icon.configure(text="\u2713", fg=COLORS['success'])
            self.upload_frame.configure(
                highlightbackground=COLORS['success'])
            self._log(f"Selected: {path}", 'accent')

    def _on_convert(self):
        """Handle click on the Convert button."""
        if self.is_converting:
            return

        if not self.selected_file:
            messagebox.showwarning(
                "No File Selected",
                "Please select an audio file first."
            )
            return

        # Disable UI during conversion
        self.is_converting = True
        self.convert_btn.configure(
            text="CONVERTING...",
            bg=COLORS['bg_hover'],
            state='disabled'
        )
        self.progress.pack(fill='x', pady=(6, 0))
        self.progress.start(15)
        self.open_midi_btn.configure(state='disabled')
        self.open_viz_btn.configure(state='disabled')
        self.open_folder_btn.configure(state='disabled')

        # Run conversion in a background thread to keep GUI responsive
        thread = threading.Thread(target=self._run_conversion, daemon=True)
        thread.start()

    def _run_conversion(self):
        """Execute the full conversion pipeline (runs in background thread)."""
        try:
            input_path = self.selected_file
            input_name = os.path.splitext(os.path.basename(input_path))[0]
            output_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'output'
            )
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f'{input_name}.mid')

            fmin = self.fmin_var.get()
            fmax = self.fmax_var.get()
            min_dur = self.min_dur_var.get()
            instrument_name = self.instrument_var.get()
            do_visualize = self.visualize_var.get()
            do_vibrato = self.vibrato_var.get()

            instrument_program = resolve_instrument(instrument_name)

            self._log("=" * 50, 'muted')
            self._log("  AUDIO-TO-MIDI CONVERSION", 'header')
            self._log("=" * 50, 'muted')
            self._log(f"  Input:      {os.path.basename(input_path)}", 'info')
            self._log(f"  Instrument: {instrument_name} "
                      f"(program {instrument_program})", 'info')
            self._log(f"  Pitch:      {fmin:.0f} - {fmax:.0f} Hz", 'info')
            self._log(f"  Min note:   {min_dur:.0f} ms", 'info')
            self._log("=" * 50, 'muted')

            # Stage 1: Load
            self._log("\n[1/5] Loading audio...", 'accent')
            y, sr = load_audio(input_path, sr=DEFAULT_SR)
            duration = get_duration(y, sr)
            self._log(f"  Loaded {duration:.2f}s "
                      f"({len(y)} samples @ {sr} Hz)", 'success')
            validate_audio_length(y, sr)

            # Stage 2: Polyphony check
            self._log("\n[2/5] Checking audio...", 'accent')
            if detect_polyphony_warning(y, sr):
                self._log("  WARNING: Audio may be polyphonic.", 'warning')
                self._log("  This tool works best with monophonic input.",
                          'warning')
            else:
                self._log("  Audio appears monophonic -- good!", 'success')

            # Stage 3: Pitch tracking
            self._log("\n[3/5] Tracking pitch with pYIN...", 'accent')
            f0, voiced_flag, voiced_prob = track_pitch(
                y, sr=sr, fmin=fmin, fmax=fmax, hop_length=DEFAULT_HOP_LENGTH
            )
            rms = compute_rms(y, hop_length=DEFAULT_HOP_LENGTH)

            import numpy as np
            n_voiced = np.sum(voiced_flag)
            n_total = len(voiced_flag)
            pct = (n_voiced / n_total * 100) if n_total > 0 else 0
            self._log(f"  {n_total} frames, {n_voiced} voiced "
                      f"({pct:.1f}%)", 'success')

            if do_vibrato:
                f0 = smooth_pitch_vibrato(f0, kernel_size=5)
                self._log("  Vibrato smoothing applied", 'success')

            midi_raw, midi_quantized = hz_to_midi_notes(f0)

            # Stage 4: Segmentation
            self._log("\n[4/5] Segmenting notes...", 'accent')
            notes = segment_notes(
                midi_notes_quantized=midi_quantized,
                voiced_flag=voiced_flag,
                voiced_prob=voiced_prob,
                rms=rms,
                sr=sr,
                hop_length=DEFAULT_HOP_LENGTH,
                min_duration_ms=min_dur
            )
            notes = merge_short_gaps(notes, max_gap_ms=30.0)

            if len(notes) == 0:
                self._log("  No notes detected!", 'warning')
                self._log("  Audio may be silent, noisy, or out of range.",
                          'warning')
            else:
                self._log(f"  Detected {len(notes)} notes", 'success')
                pitches = [n.pitch for n in notes]
                durs = [n.end - n.start for n in notes]
                self._log(f"    Pitch range: MIDI {min(pitches)} - "
                          f"{max(pitches)}", 'info')
                self._log(f"    Duration range: {min(durs)*1000:.0f} - "
                          f"{max(durs)*1000:.0f} ms", 'info')

            # Stage 5: MIDI generation
            self._log("\n[5/5] Generating MIDI...", 'accent')
            midi = create_midi(notes, instrument_program=instrument_program)
            saved_path = save_midi(midi, output_path)
            self._log(f"  Saved: {saved_path}", 'success')
            self.output_midi_path = saved_path

            # Visualization
            if do_visualize:
                self._log("\n[viz] Generating visualization...", 'accent')
                viz_path = self._generate_visualization(
                    f0, midi_raw, midi_quantized, voiced_flag, notes,
                    sr, DEFAULT_HOP_LENGTH, input_path, output_dir
                )
                self._log(f"  Saved: {viz_path}", 'success')
                self.output_viz_path = viz_path

            self._log("\n" + "=" * 50, 'muted')
            self._log(f"  DONE! MIDI file saved.", 'success')
            self._log("=" * 50, 'muted')

            # Enable output buttons
            self.root.after(0, self._conversion_success)

        except Exception as e:
            self._log(f"\nERROR: {e}", 'error')
            self._log(traceback.format_exc(), 'error')
            self.root.after(0, self._conversion_finished)

    def _generate_visualization(
        self, f0, midi_raw, midi_quantized, voiced_flag, notes,
        sr, hop_length, input_path, output_dir
    ):
        """Generate the pitch contour + piano-roll plot."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import numpy as np

        n_frames = len(f0)
        times = np.arange(n_frames) * hop_length / sr

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(
            f'Audio-to-MIDI Analysis: {os.path.basename(input_path)}',
            fontsize=14, fontweight='bold'
        )

        # Pitch contour
        ax1.set_title('Pitch Contour (pYIN)', fontsize=12)
        voiced_mask = ~np.isnan(f0)
        ax1.scatter(times[voiced_mask], f0[voiced_mask],
                    c='dodgerblue', s=2, alpha=0.6, label='Detected pitch')
        ax1.set_ylabel('Frequency (Hz)')
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=9)

        # Piano roll
        ax2.set_title('Detected Notes (Piano Roll)', fontsize=12)
        valid_midi = ~np.isnan(midi_quantized)
        ax2.scatter(times[valid_midi], midi_quantized[valid_midi],
                    c='lightblue', s=1, alpha=0.3, label='Quantized pitch')

        if notes:
            cmap = plt.cm.viridis
            max_vel = max(n.velocity for n in notes)
            for note in notes:
                color = cmap(note.velocity / max_vel)
                rect = patches.Rectangle(
                    (note.start, note.pitch - 0.4),
                    note.end - note.start, 0.8,
                    linewidth=0.5, edgecolor='black',
                    facecolor=color, alpha=0.8
                )
                ax2.add_patch(rect)

            sm = plt.cm.ScalarMappable(
                cmap=cmap, norm=plt.Normalize(vmin=0, vmax=127))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax2, shrink=0.6, pad=0.02)
            cbar.set_label('Velocity', fontsize=9)

            pitches = [n.pitch for n in notes]
            ax2.set_ylim(min(pitches) - 5, max(pitches) + 5)

        ax2.set_ylabel('MIDI Note Number')
        ax2.set_xlabel('Time (seconds)')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right', fontsize=9)

        plt.tight_layout()

        input_name = os.path.splitext(os.path.basename(input_path))[0]
        viz_path = os.path.join(output_dir, f'{input_name}_pitch.png')
        fig.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        return os.path.abspath(viz_path)

    def _conversion_success(self):
        """Re-enable UI after successful conversion."""
        self._conversion_finished()
        self.open_midi_btn.configure(
            state='normal', fg=COLORS['success'])
        self.open_folder_btn.configure(
            state='normal', fg=COLORS['text_primary'])
        if self.output_viz_path and os.path.isfile(self.output_viz_path):
            self.open_viz_btn.configure(
                state='normal', fg=COLORS['accent_glow'])

    def _conversion_finished(self):
        """Re-enable the convert button after conversion completes."""
        self.is_converting = False
        self.convert_btn.configure(
            text="CONVERT TO MIDI",
            bg=COLORS['accent'],
            state='normal'
        )
        self.progress.stop()
        self.progress.pack_forget()

    # =========================================================================
    # Output File Actions
    # =========================================================================

    def _open_midi(self):
        """Open the generated MIDI file with the system default app."""
        if self.output_midi_path and os.path.isfile(self.output_midi_path):
            os.startfile(self.output_midi_path)

    def _open_viz(self):
        """Open the visualization PNG."""
        if self.output_viz_path and os.path.isfile(self.output_viz_path):
            os.startfile(self.output_viz_path)

    def _open_output_folder(self):
        """Open the output folder in Windows Explorer."""
        output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'output'
        )
        if os.path.isdir(output_dir):
            os.startfile(output_dir)


# =============================================================================
# Entry Point
# =============================================================================

def main():
    root = tk.Tk()
    app = AudioToMidiGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
