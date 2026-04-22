import numpy as np
import librosa
from src.config import SAMPLE_RATE


def audio_preprocessing(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    y, _ = librosa.effects.trim(y, top_db=20)

    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    return y, sr


def augment_audio(file_path):
    """Return a list of 3 augmented waveforms from one audio file."""
    y, sr = audio_preprocessing(file_path)
    augmented = []
    augmented.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=2))    # Pitch +2
    augmented.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=-2))   # Pitch -2
    noise = np.random.normal(0, 0.005, len(y))
    augmented.append(np.clip(y + noise, -1.0, 1.0))                       # Noise
    return augmented, sr
