import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

def save_accuracy_loss(train_losses, val_losses, train_acc, val_acc, out_dir):
    # Accuracy
    plt.figure(figsize=(7,5))
    plt.plot(train_acc, label="Train")
    plt.plot(val_acc, label="Val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "accuracy.png"))
    plt.close()

    # Loss
    plt.figure(figsize=(7,5))
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "loss.png"))
    plt.close()

def save_confusion(y_true, y_pred, out_dir):
    cm = confusion_matrix(y_true, (y_pred > 0.5).astype(int))
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

def save_roc_curve(y_true, y_pred, out_dir):
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    score = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr)
    plt.title(f"ROC Curve (AUC = {score:.4f})")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig(os.path.join(out_dir, "roc_curve.png"))
    plt.close()

def save_classification_text(y_true, y_pred, out_dir):
    report = classification_report(y_true, (y_pred > 0.5).astype(int))
    with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
        f.write(report)
