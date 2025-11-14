import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from preprocess import preprocess_pipeline
from dataset import IMDBDataset
from utils import (
    save_accuracy_loss,
    save_confusion,
    save_roc_curve,
    save_classification_text,
)

OUT_DIR = "outputs/lstm"
os.makedirs(OUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUT_DIR, "train_logs.txt")

def log(msg):
    print(msg)
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now()} — {msg}\n")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
log(f"Using device: {device}")

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)                # (B, T, E)
        _, (h, _) = self.lstm(x)            # h: (1, B, H)
        h = h.squeeze(0)                    # (B, H)
        out = self.fc(h)                    # (B, 1)
        return self.sigmoid(out).squeeze(1)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    n = 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            preds = model(X)
            loss = criterion(preds, y)
            total_loss += loss.item() * X.size(0)
            correct += ((preds > 0.5).float() == y).sum().item()
            n += X.size(0)

    return total_loss / n, correct / n

def train_lstm():
    X_train, X_val, y_train, y_val, vocab = preprocess_pipeline()
    vocab_size = len(vocab)

    train_ds = IMDBDataset(X_train, y_train)
    val_ds   = IMDBDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=64)

    model = LSTMClassifier(vocab_size).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    log("=== TRAINING LSTM STARTED ===")

    epochs = 3
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        n = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            preds = model(X)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * X.size(0)
            correct += ((preds > 0.5).float() == y).sum().item()
            n += X.size(0)

        train_loss = epoch_loss / n
        train_acc = correct / n

        val_loss, val_acc = evaluate(model, val_loader, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        log(f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    # Final eval on validation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device)
            preds = model(X).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(y.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    save_accuracy_loss(train_losses, val_losses, train_accs, val_accs, OUT_DIR)
    save_confusion(y_true, y_pred, OUT_DIR)
    save_roc_curve(y_true, y_pred, OUT_DIR)
    save_classification_text(y_true, y_pred, OUT_DIR)

    log("=== TRAINING LSTM COMPLETED ===")

if __name__ == "__main__":
    train_lstm()
