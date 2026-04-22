import os
import pandas as pd
from src.config import DATA_DIR


def parse_filename(file_path):
    file_name = os.path.basename(file_path)
    name = file_name.replace('.wav', '')
    parts = name.split('-')

    modality, vocal_channel, emotion, intensity, statement, repetition, actor = parts

    actor = int(actor)
    gender = 0 if actor % 2 == 0 else 1  # 0: Female, 1: Male

    return {
        'file_path': file_path,
        'modality': int(modality),
        'vocal_channel': int(vocal_channel),
        'emotion': int(emotion),
        'intensity': int(intensity),
        'statement': int(statement),
        'repetition': int(repetition),
        'actor': actor,
        'gender': gender
    }


def load_audio_dataset(root=None):
    if root is None:
        root = DATA_DIR

    data = []
    audio_path = os.path.join(root, 'Audio_Speech_Actors_01-24')

    for actor in os.listdir(audio_path):
        actor_path = os.path.join(audio_path, actor)

        for file in os.listdir(actor_path):
            if file.endswith('.wav'):
                file_path = os.path.join(actor_path, file)
                data.append(parse_filename(file_path))

    return pd.DataFrame(data)
