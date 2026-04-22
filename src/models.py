import os
import numpy as np
import warnings
import joblib
from joblib import parallel_backend

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier

from src.config import RANDOM_STATE, MODELS_DIR


class AugmentedLOGO:
    """LOGO CV using augmented data for training, testing on original only.
    Train set per fold: X_orig[train_actors] + X_aug[train_actors]
    Test  set per fold: X_orig[test_actor]  (original only, no augmentation)
    """
    def __init__(self, n_original):
        self.n_original = n_original

    def split(self, X, y, groups):
        n = self.n_original
        logo = LeaveOneGroupOut()
        for train_orig, test_orig in logo.split(X[:n], y[:n], groups[:n]):
            train_actors = np.unique(groups[train_orig])
            aug_mask     = np.isin(groups[n:], train_actors)
            aug_indices  = np.where(aug_mask)[0] + n
            train        = np.concatenate([train_orig, aug_indices])
            yield train, test_orig

    def get_n_splits(self, X=None, y=None, groups=None):
        if groups is not None:
            return len(np.unique(groups[:self.n_original]))
        return 24


def build_svm_pipeline():
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca',    PCA(n_components=0.95, random_state=RANDOM_STATE)),
        ('svc',    SVC(kernel='rbf', class_weight='balanced',
                       probability=True, random_state=RANDOM_STATE)),
    ])
    params = {
        'svc__C':     [0.1, 0.5, 1, 5, 10, 30, 50, 100, 200],
        'svc__gamma': ['scale', 'auto', 1e-4, 1e-3, 0.01, 0.1],
    }
    return pipe, params


def build_xgb_pipeline():
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb',    XGBClassifier(
                       eval_metric='mlogloss',
                       tree_method='hist',
                       device='cuda',
                       random_state=RANDOM_STATE
                   )),
    ])
    params = {
        'xgb__n_estimators':    [100, 200, 300, 500],
        'xgb__max_depth':       [3, 4, 5, 6, 8],
        'xgb__learning_rate':   [0.01, 0.03, 0.05, 0.1, 0.2],
        'xgb__colsample_bytree':[0.6, 0.7, 0.8, 1.0],
        'xgb__subsample':       [0.7, 0.8, 0.9, 1.0],
        'xgb__min_child_weight':[1, 3, 5],
        'xgb__reg_alpha':       [0, 0.01, 0.1, 1.0],
        'xgb__reg_lambda':      [0.5, 1.0, 2.0],
    }
    return pipe, params


def build_lr_pipeline():
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('lr',     LogisticRegression(class_weight='balanced',
                                      max_iter=2000, random_state=RANDOM_STATE)),
    ])
    params = {
        'lr__C':      [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
        'lr__solver': ['lbfgs', 'newton-cg', 'saga'],
    }
    return pipe, params





def train_svm_logo(X, y, groups, X_aug, y_aug, groups_aug, best_svm_C, best_svm_gamma,
                   save_dir=None):
    logo       = LeaveOneGroupOut()
    svm_y_true = []
    svm_y_pred = []
    svm_probas = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups)):
        X_test = X[test_idx]
        y_test = y[test_idx]

        train_actors = groups[train_idx]
        aug_mask     = np.isin(groups_aug, train_actors)
        X_train_aug  = X_aug[aug_mask]
        y_train_aug  = y_aug[aug_mask].astype(int)
        valid_aug    = (y_train_aug >= 1) & (y_train_aug <= 8)
        X_train      = np.vstack([X[train_idx], X_train_aug[valid_aug]])
        y_train      = np.concatenate([y[train_idx], y_train_aug[valid_aug]])

        scaler        = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        pca          = PCA(n_components=0.95, random_state=RANDOM_STATE)
        X_train_pca  = pca.fit_transform(X_train_scaled)
        X_test_pca   = pca.transform(X_test_scaled)

        model = SVC(kernel='rbf', C=best_svm_C, gamma=best_svm_gamma,
                    class_weight='balanced', probability=True, random_state=RANDOM_STATE)
        with parallel_backend('threading', n_jobs=-1):
            model.fit(X_train_pca, y_train)

        y_pred = model.predict(X_test_pca)
        proba  = model.predict_proba(X_test_pca)

        proba_aligned = np.zeros((len(X_test), 8))
        for j, cls in enumerate(model.classes_):
            if 1 <= cls <= 8:
                proba_aligned[:, int(cls) - 1] = proba[:, j]

        svm_y_true.extend(y_test)
        svm_y_pred.extend(y_pred)
        svm_probas.append(proba_aligned)

        print(f'Fold {fold+1}/24 done')

    # Retrain on full data and save
    if save_dir is None:
        save_dir = MODELS_DIR
    valid_aug_full = (y_aug.astype(int) >= 1) & (y_aug.astype(int) <= 8)
    X_full = np.vstack([X, X_aug[valid_aug_full]])
    y_full = np.concatenate([y, y_aug[valid_aug_full]])
    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full)
    pca_full = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X_full_pca = pca_full.fit_transform(X_full_scaled)
    model_full = SVC(kernel='rbf', C=best_svm_C, gamma=best_svm_gamma,
                     class_weight='balanced', probability=True, random_state=RANDOM_STATE)
    with parallel_backend('threading', n_jobs=-1):
        model_full.fit(X_full_pca, y_full)
    joblib.dump({'scaler': scaler_full, 'pca': pca_full, 'model': model_full},
                os.path.join(save_dir, 'svm.pkl'))
    print(f'Saved: {os.path.join(save_dir, "svm.pkl")}')

    return svm_y_true, svm_y_pred, svm_probas


def train_xgb_logo(X, y, groups, X_aug, y_aug, groups_aug, best_xgb_params,
                   save_dir=None):
    logo       = LeaveOneGroupOut()
    xgb_y_true = []
    xgb_y_pred = []
    xgb_probas = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups)):
        X_test = X[test_idx]
        y_test = y[test_idx].astype(int)

        train_actors = groups[train_idx]
        aug_mask     = np.isin(groups_aug, train_actors)
        X_train_aug  = X_aug[aug_mask]
        y_train_aug  = y_aug[aug_mask].astype(int)
        valid_aug    = (y_train_aug >= 1) & (y_train_aug <= 8)

        X_train     = np.vstack([X[train_idx], X_train_aug[valid_aug]])
        y_train     = np.concatenate([y[train_idx], y_train_aug[valid_aug]])
        y_train_xgb = y_train - 1  # 0-indexed

        scaler         = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        sample_weight = compute_sample_weight(class_weight='balanced', y=y_train_xgb)

        model = XGBClassifier(
            **best_xgb_params,
            eval_metric='mlogloss',
            tree_method='hist',
            device='cuda',
            random_state=RANDOM_STATE
        )

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')
            model.fit(X_train_scaled, y_train_xgb, sample_weight=sample_weight)
            y_pred_xgb = model.predict(X_test_scaled) + 1
            proba      = model.predict_proba(X_test_scaled)

        xgb_y_true.extend(y_test.tolist())
        xgb_y_pred.extend(y_pred_xgb.tolist())
        xgb_probas.append(proba)

        print(f'Fold {fold+1}/24 done')

    # Retrain on full data and save
    if save_dir is None:
        save_dir = MODELS_DIR
    valid_aug_full = (y_aug.astype(int) >= 1) & (y_aug.astype(int) <= 8)
    X_full  = np.vstack([X, X_aug[valid_aug_full]])
    y_full  = np.concatenate([y, y_aug[valid_aug_full]]) - 1  # 0-indexed
    scaler_full   = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full)
    sample_weight_full = compute_sample_weight(class_weight='balanced', y=y_full)
    model_full = XGBClassifier(
        **best_xgb_params,
        eval_metric='mlogloss',
        tree_method='hist',
        device='cuda',
        random_state=RANDOM_STATE
    )
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')
        model_full.fit(X_full_scaled, y_full, sample_weight=sample_weight_full)
    joblib.dump({'scaler': scaler_full, 'model': model_full},
                os.path.join(save_dir, 'xgboost.pkl'))
    print(f'Saved: {os.path.join(save_dir, "xgboost.pkl")}')

    return xgb_y_true, xgb_y_pred, xgb_probas


def train_lr_logo(X, y, groups, X_aug, y_aug, groups_aug, best_lr_C, best_lr_solver,
                  save_dir=None):
    logo       = LeaveOneGroupOut()
    log_y_true = []
    log_y_pred = []
    log_probas = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups)):
        X_test = X[test_idx]
        y_test = y[test_idx]

        train_actors = groups[train_idx]
        aug_mask     = np.isin(groups_aug, train_actors)
        X_train_aug  = X_aug[aug_mask]
        y_train_aug  = y_aug[aug_mask].astype(int)
        valid_aug    = (y_train_aug >= 1) & (y_train_aug <= 8)
        X_train      = np.vstack([X[train_idx], X_train_aug[valid_aug]])
        y_train      = np.concatenate([y[train_idx], y_train_aug[valid_aug]])

        scaler         = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        model = LogisticRegression(
            C=best_lr_C,
            solver=best_lr_solver,
            max_iter=2000,
            class_weight='balanced',
            random_state=RANDOM_STATE
        )
        with parallel_backend('threading', n_jobs=-1):
            model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        proba  = model.predict_proba(X_test_scaled)

        proba_aligned = np.zeros((len(X_test), 8))
        for j, cls in enumerate(model.classes_):
            if 1 <= cls <= 8:
                proba_aligned[:, int(cls) - 1] = proba[:, j]

        log_y_true.extend(y_test.tolist())
        log_y_pred.extend(y_pred.tolist())
        log_probas.append(proba_aligned)

        print(f'Fold {fold+1}/24 done')

    # Retrain on full data and save
    if save_dir is None:
        save_dir = MODELS_DIR
    valid_aug_full = (y_aug.astype(int) >= 1) & (y_aug.astype(int) <= 8)
    X_full = np.vstack([X, X_aug[valid_aug_full]])
    y_full = np.concatenate([y, y_aug[valid_aug_full]])
    scaler_full   = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full)
    model_full = LogisticRegression(
        C=best_lr_C, solver=best_lr_solver,
        max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE
    )
    with parallel_backend('threading', n_jobs=-1):
        model_full.fit(X_full_scaled, y_full)
    joblib.dump({'scaler': scaler_full, 'model': model_full},
                os.path.join(save_dir, 'logistic_regression.pkl'))
    print(f'Saved: {os.path.join(save_dir, "logistic_regression.pkl")}')

    return log_y_true, log_y_pred, log_probas
