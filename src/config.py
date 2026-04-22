import os

# ── Emotion/Label maps ──────────────────────────────────────────────────────
emotion_map = {
    1: 'neutral',
    2: 'calm',
    3: 'happy',
    4: 'sad',
    5: 'angry',
    6: 'fearful',
    7: 'disgust',
    8: 'surprised'
}

vocal_channel_map = {
    1: 'speech',
    2: 'song'
}

intensity_map = {
    1: 'normal',
    2: 'strong'
}

gender_map = {
    0: 'female',
    1: 'male'
}

# ── Path constants ──────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATA_DIR     = os.path.join(_HERE, 'data')
FEATURES_DIR = os.path.join(_HERE, 'features')
MODELS_DIR   = os.path.join(_HERE, 'models')
FIGURES_DIR  = os.path.join(_HERE, 'figures')

# ── Misc ────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
SAMPLE_RATE  = 22050
