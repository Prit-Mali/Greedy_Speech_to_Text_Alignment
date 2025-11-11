import os
import threading
import librosa
import numpy as np
import matplotlib.pyplot as plt
from difflib import SequenceMatcher
import speech_recognition as sr
import customtkinter as ctk
from tkinter import filedialog, scrolledtext

def clear_console(self):
    self.output_text.delete('1.0', 'end')

def get_transcript_from_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read().strip()

def get_audio_from_file(path):
    return path

# Recording from mic
def record_audio_standalone():
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    with mic as src:
        print(" Recording... speak now!")
        recognizer.pause_threshold = 1
        audio_data = recognizer.listen(src)
    out_path = "recorded.wav"
    with open(out_path, "wb") as f:
        f.write(audio_data.get_wav_data())
    return out_path

def speech_to_text(audio_path):
    r = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as src:
            audio = r.record(src)
        return r.recognize_google(audio, language="en-in")
    except Exception as e:
        return f"Error: {str(e)}"

def split_into_frames(text):
    return text.split()

def greedy_align(transcript_words, recog_words):
    i_t, N_t = 0, len(transcript_words)
    alignments = []
    for idx, rw in enumerate(recog_words):
        if i_t >= N_t:
            alignments.append((rw, None, -1, idx))
        elif rw.lower() == transcript_words[i_t].lower():
            alignments.append((rw, transcript_words[i_t], +1, idx))
            i_t += 1
        else:
            matched = False
            for skip in range(1, 4):
                if i_t+skip < N_t and rw.lower() == transcript_words[i_t+skip].lower():
                    for _ in range(skip):
                        alignments.append((None, transcript_words[i_t], -1, idx))
                        i_t += 1
                    alignments.append((rw, transcript_words[i_t], +1, idx))
                    i_t += 1
                    matched = True
                    break
            if not matched:
                alignments.append((rw, transcript_words[i_t], -1, idx))
                i_t += 1
    return alignments

def compute_partial_score(w1, w2):
    if w1 is None or w2 is None:
        return 0
    return int(SequenceMatcher(None, w1.lower(), w2.lower()).ratio() * 100)

def plot_waveform(y, sr):
    times = np.arange(len(y)) / sr
    plt.figure(figsize=(12, 4))
    plt.plot(times, y, alpha=0.6)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Audio Waveform")
    plt.grid(True)
    plt.show()

def plot_waveform_with_alignments(y, sr, aligns):
    times = np.arange(len(y)) / sr
    plt.figure(figsize=(12, 4))
    plt.plot(times, y, alpha=0.6)
    total_frames = len([a for a in aligns if a[0] is not None])
    total_time = len(y) / sr
    for rw, tw, _, idx in aligns:
        if rw is None:
            continue
        t = (idx / total_frames) * total_time
        plt.axvline(x=t, color='red', linestyle='--', alpha=0.7)
        plt.text(t, np.max(y) * 0.8, rw, rotation=90,
                 verticalalignment='bottom', color='red')
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Waveform with All Aligned Words")
    plt.grid(True)
    plt.show()

def plot_perfect_alignments(y, sr, aligns):
    times = np.arange(len(y)) / sr
    total_frames = len([a for a in aligns if a[0] is not None])
    total_time = len(y) / sr
    frame_dur = total_time / max(total_frames, 1)

    plt.figure(figsize=(12, 4))
    plt.plot(times, y, alpha=0.6, zorder=1)

    for rw, tw, _, idx in aligns:
        if rw is None:
            continue
        score = compute_partial_score(rw, tw)
        if score == 100:
            t_center = (idx / total_frames) * total_time
            t0 = max(0, t_center - frame_dur / 2)
            t1 = min(total_time, t_center + frame_dur / 2)
            plt.axvspan(t0, t1, color='green', alpha=0.3, zorder=0)
            plt.text(t_center, np.max(y) * 0.9, rw,
                     rotation=90, va='top', ha='center',
                     color='green', fontsize=9, zorder=2)

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Waveform Highlighting 100%-Score Frames")
    plt.grid(True)
    plt.show()

# === GUI Application ===

class AudioAlignmentApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Audio-Transcript Alignment Tool")
        self.geometry("800x600")
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        # Transcript Frame
        self.transcript_frame = ctk.CTkFrame(self)
        self.transcript_frame.pack(fill="both", expand=False, padx=10, pady=5)
        self.transcript_label = ctk.CTkLabel(self.transcript_frame, text="Transcript:")
        self.transcript_label.grid(row=0, column=0, sticky="w")
        self.transcript_text = scrolledtext.ScrolledText(self.transcript_frame, height=5)
        self.transcript_text.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=5)
        self.load_transcript_btn = ctk.CTkButton(
            self.transcript_frame, text="Load from File", command=self.load_transcript_file)
        self.load_transcript_btn.grid(row=0, column=1, sticky="e")

        # Audio Frame
        self.audio_frame = ctk.CTkFrame(self)
        self.audio_frame.pack(fill="both", expand=False, padx=10, pady=5)
        self.audio_label = ctk.CTkLabel(self.audio_frame, text="Audio File:")
        self.audio_label.grid(row=0, column=0, sticky="w")
        self.load_audio_btn = ctk.CTkButton(
            self.audio_frame, text="Load Audio File", command=self.load_audio_file)
        self.load_audio_btn.grid(row=0, column=1, sticky="e")
        self.record_audio_btn = ctk.CTkButton(
            self.audio_frame, text="Record from Mic", command=self.record_audio)
        self.record_audio_btn.grid(row=0, column=2, sticky="e", padx=(5, 0))

        # Run Button
        self.run_btn = ctk.CTkButton(self, text="Run Alignment", command=self.start_alignment_thread)
        self.run_btn.pack(pady=10)

        # Output Frame
        self.output_frame = ctk.CTkFrame(self)
        self.output_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.output_text = scrolledtext.ScrolledText(self.output_frame)
        self.output_text.pack(fill="both", expand=True)

        # Internal state
        self.transcript_path = None
        self.audio_path = None

    def load_transcript_file(self):
        path = filedialog.askopenfilename(
            filetypes=[('Text Files', '.txt'), ('All Files', '.*')])
        if path:
            self.transcript_path = path
            self.transcript_text.delete('1.0', 'end')
            self.transcript_text.insert('1.0', get_transcript_from_file(path))

    def load_audio_file(self):
        path = filedialog.askopenfilename(
            filetypes=[('Audio Files', '.wav;.mp3'), ('All Files', '.*')])
        if path:
            self.audio_path = path

    def record_audio(self):
        audio_path = record_audio_standalone()
        self.audio_path = audio_path
        self.output_text.insert('end', f"🎤 Recorded audio saved to {self.audio_path}\n")

    def start_alignment_thread(self):
        thread = threading.Thread(target=self.run_alignment)
        thread.start()

    def run_alignment(self):
        transcript = self.transcript_text.get('1.0', 'end').strip()
        if not transcript:
            self.output_text.insert('end', "Please provide a transcript!\n")
            return
        transcript_words = transcript.replace("\n", " ").split()
        self.output_text.delete('1.0', 'end')
        self.output_text.insert('end', f"=== Transcript ===\n{transcript}\n\n")

        if not self.audio_path:
            self.output_text.insert('end', "Please load or record audio!\n")
            return
        audio_path = self.audio_path

        recognized = speech_to_text(audio_path)
        if "Error" in recognized:
            self.output_text.insert('end', f"{recognized}\n")
            return
        recog_words = split_into_frames(recognized)
        self.output_text.insert('end', f"=== Recognized Text ===\n{recognized}\n\n")
        self.output_text.insert('end', f"=== Speech Frames ===\n{recog_words}\n\n")

        aligns = greedy_align(transcript_words, recog_words)
        total_score = sum(compute_partial_score(rw, tw) for rw, tw, *_ in aligns)
        max_score = len(aligns) * 100 
        final_pct = (total_score / max_score * 100) if max_score else 0
        self.output_text.insert('end', f"🎯 Total Alignment Score: {final_pct:.2f}/100\n\n")

        y, sr_rate = librosa.load(audio_path, sr=None)
        plot_waveform(y, sr_rate)
        plot_waveform_with_alignments(y, sr_rate, aligns)
        plot_perfect_alignments(y, sr_rate, aligns)

if __name__ == '__main__':
    app = AudioAlignmentApp()
    app.mainloop()