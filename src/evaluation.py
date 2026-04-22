import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score
)

from src.config import emotion_map, FIGURES_DIR


def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix', save_path=None):
    labels = list(emotion_map.values())

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title(f'{title} (Raw)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].tick_params(axis='x', rotation=45)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title(f'{title} (Normalized)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')

    plt.show()


def ensemble_predict(svm_probas, xgb_probas, log_probas,
                     svm_acc, xgb_acc, log_acc,
                     X, y, groups):
    from sklearn.model_selection import LeaveOneGroupOut
    logo = LeaveOneGroupOut()

    ens_y_true = []
    ens_y_pred = []

    for fold, (_, test_idx) in enumerate(logo.split(X, y, groups=groups)):
        y_test = y[test_idx].astype(int)

        combined = (
            svm_acc * svm_probas[fold] +
            xgb_acc * xgb_probas[fold] +
            log_acc * log_probas[fold]
        )
        y_pred = np.argmax(combined, axis=1) + 1

        ens_y_true.extend(y_test.tolist())
        ens_y_pred.extend(y_pred.tolist())

    return ens_y_true, ens_y_pred


def get_metrics(y_true, y_pred, model_name):
    return {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Macro F1': f1_score(y_true, y_pred, average='macro'),
        'Macro Precision': precision_score(y_true, y_pred, average='macro'),
        'Macro Recall': recall_score(y_true, y_pred, average='macro'),
        'Weighted F1': f1_score(y_true, y_pred, average='weighted'),
    }


def compare_models(metrics_list):
    comparison = pd.DataFrame(metrics_list).set_index('Model')
    comparison_str = comparison.map(lambda x: f'{x:.4f}')

    print('========== Model Comparison (LOGO CV) ============')
    print(comparison_str.to_string())

    metrics = ['Accuracy', 'Macro F1', 'Weighted F1']
    comparison[metrics].astype(float).plot(kind='bar', figsize=(10, 5), ylim=(0, 1), rot=15)
    plt.title('Model Comparison - LOGO CV')
    plt.ylabel('Score')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

    return comparison
