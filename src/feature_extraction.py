import numpy as np
import librosa
from scipy.stats import skew, kurtosis

from src.config import FEATURES_DIR
from src.preprocessing import audio_preprocessing, augment_audio


def aggregate(x):
    """x: shape (D, T) → (7*D,)"""
    return np.concatenate([
        np.mean(x, axis=1),
        np.std(x, axis=1),
        np.min(x, axis=1),
        np.max(x, axis=1),
        np.median(x, axis=1),
        skew(x, axis=1),
        kurtosis(x, axis=1)
    ])


def aggregate_nan(x):
    """For features containing NaN (e.g. pitch). x: shape (1, T) → (7,)"""
    if np.all(np.isnan(x)):
        return np.zeros(7)

    return np.concatenate([
        np.nanmean(x, axis=1),
        np.nanstd(x, axis=1),
        np.nanmin(x, axis=1),
        np.nanmax(x, axis=1),
        np.nanmedian(x, axis=1),
        skew(x, axis=1, nan_policy='omit'),
        kurtosis(x, axis=1, nan_policy='omit')
    ])


def extract_feature_from_waveform(y, sr):
    """
    Extract features from waveform (y, sr). Feature vector: 1058 dims
        MFCC×7=280 | delta_MFCC×7=280 | delta2_MFCC×7=280
        Chroma×7=84 | Centroid×7=7 | Bandwidth×7=7 | Rolloff×7=7
        Contrast×7=49 | Tonnetz×7=42 | ZCR×7=7
        Pitch×7=7 | RMS×7=7 | Duration=1
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_feat = aggregate(mfcc)

    delta_mfcc = librosa.feature.delta(mfcc)
    delta_mfcc_feat = aggregate(delta_mfcc)

    delta2_mfcc = librosa.feature.delta(mfcc, order=2)
    delta2_mfcc_feat = aggregate(delta2_mfcc)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_feat = aggregate(chroma)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_feat = aggregate(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    bandwidth_feat = aggregate(bandwidth)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rolloff_feat = aggregate(rolloff)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_feat = aggregate(contrast)

    tonnetz = librosa.feature.tonnetz(chroma=chroma, sr=sr)
    tonnetz_feat = aggregate(tonnetz)

    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_feat = aggregate(zcr)

    pitch, _, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
    )
    pitch = pitch.reshape(1, -1)
    pitch_feat = aggregate_nan(pitch)

    rms = librosa.feature.rms(y=y)
    rms_feat = aggregate(rms)

    duration = librosa.get_duration(y=y, sr=sr)
    duration_feat = np.array([duration])

    return np.concatenate([
        mfcc_feat, delta_mfcc_feat, delta2_mfcc_feat,
        chroma_feat, centroid_feat, bandwidth_feat, rolloff_feat,
        contrast_feat, tonnetz_feat, zcr_feat,
        pitch_feat, rms_feat, duration_feat
    ])


def extract_feature(file_path):
    y, sr = audio_preprocessing(file_path)
    return extract_feature_from_waveform(y, sr)


def extract_and_save_features(df, save_dir=None):
    """Extract features from original df and save to .npy files."""
    if save_dir is None:
        save_dir = FEATURES_DIR

    X = np.array([extract_feature(fp) for fp in df['file_path']])
    y = df['emotion'].values

    print(f'X shape: {X.shape}')
    print(f'NaN count: {np.isnan(X).sum()}')
    print(f'Inf count: {np.isinf(X).sum()}')

    import os
    np.save(os.path.join(save_dir, 'X.npy'), X)
    np.save(os.path.join(save_dir, 'y.npy'), y)
    np.save(os.path.join(save_dir, 'groups.npy'), df['actor'].values)
    df.to_csv(os.path.join(save_dir, 'metadata.csv'), index=False)

    print('Saved: X.npy, y.npy, groups.npy, metadata.csv')
    return X, y


def extract_and_save_augmented(df, save_dir=None):
    """Extract augmented features and save to .npy files."""
    if save_dir is None:
        save_dir = FEATURES_DIR

    X_aug_list      = []
    y_aug_list      = []
    groups_aug_list = []

    print(f'Pre-computing augmented features ({len(df) * 3} samples)...')

    for i in range(len(df)):
        file_path = df.iloc[i]['file_path']
        label     = int(df.iloc[i]['emotion'])
        actor     = df.iloc[i]['actor']

        aug_waveforms, sr = augment_audio(file_path)

        for aug_y in aug_waveforms:
            feat = extract_feature_from_waveform(aug_y, sr)
            X_aug_list.append(feat)
            y_aug_list.append(label)
            groups_aug_list.append(actor)

        if (i + 1) % 100 == 0:
            print(f'  {i+1}/{len(df)} done')

    X_aug      = np.array(X_aug_list)
    y_aug      = np.array(y_aug_list, dtype=int)
    groups_aug = np.array(groups_aug_list)

    print(f'X_aug shape: {X_aug.shape}')
    print(f'y_aug unique values: {np.unique(y_aug)}')

    assert y_aug.min() >= 1 and y_aug.max() <= 8, \
        f'y_aug has invalid labels: {np.unique(y_aug)}'

    import os
    np.save(os.path.join(save_dir, 'X_aug.npy'),      X_aug)
    np.save(os.path.join(save_dir, 'y_aug.npy'),      y_aug)
    np.save(os.path.join(save_dir, 'groups_aug.npy'), groups_aug)
    print('Saved: X_aug.npy, y_aug.npy, groups_aug.npy')

    return X_aug, y_aug, groups_aug
