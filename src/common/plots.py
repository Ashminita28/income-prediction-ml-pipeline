import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """Plot and optionally save a styled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
                xticklabels=["<=50K (0)", ">50K (1)"],
                yticklabels=["<=50K (0)", ">50K (1)"])
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("Actual Class", fontsize=11)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()

def plot_roc_curves(model_probs: dict, y_true, title="ROC Curves", save_path=None):
    """Plot overlaid ROC curves for multiple models."""
    plt.figure(figsize=(8, 6))
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {score:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.50)", linewidth=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=11)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()

def plot_precision_recall_curves(model_probs: dict, y_true, title="Precision-Recall Curves", save_path=None):
    """Plot overlaid PR curves for multiple models."""
    plt.figure(figsize=(8, 6))
    baseline = sum(y_true) / len(y_true)
    for name, probs in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_true, probs)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f"{name} (PR-AUC = {pr_auc:.4f})", linewidth=2)
    plt.axhline(y=baseline, color="k", linestyle="--", label=f"Baseline Prevalance ({baseline:.2f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()

