
import copy
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=30,
    batch_size=32,
    learning_rate=0.001,
    patience=7,
    device=None
):
    """
    Train a PyTorch EEG classifier and evaluate it
    on a separate validation dataset.

    X shape: (epochs, channels, samples)
    y shape: (epochs,)
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    X_train = torch.as_tensor(
        X_train, dtype=torch.float32
    )
    y_train = torch.as_tensor(
        y_train, dtype=torch.long
    )

    X_val = torch.as_tensor(
        X_val, dtype=torch.float32
    )
    y_val = torch.as_tensor(
        y_val, dtype=torch.long
    )

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):

        model.train()
        total_train_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        # Validation
        model.eval()

        with torch.no_grad():
            X_val_device = X_val.to(device)
            y_val_device = y_val.to(device)

            val_outputs = model(X_val_device)

            val_loss = criterion(
                val_outputs,
                y_val_device
            ).item()

        avg_train_loss = (
            total_train_loss / max(len(train_loader), 1)
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Early stopping
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_weights)
    model.eval()

    # Final validation predictions
    with torch.no_grad():
        predictions = model(
            X_val.to(device)
        ).argmax(dim=1).cpu().numpy()

    actual = y_val.numpy()

    results = {
        "accuracy": accuracy_score(actual, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "macro_f1": f1_score(
            actual, predictions,
            average="macro",
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            actual, predictions
        ),
        "classification_report": classification_report(
            actual, predictions,
            zero_division=0
        ),
        "predictions": predictions,
        "actual": actual
    }

    print("\n--- Evaluation Results ---")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(
        f"Balanced Accuracy: "
        f"{results['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1: {results['macro_f1']:.4f}")
    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])
    print("\nClassification Report:")
    print(results["classification_report"])

    return model, results


def save_model(model, file_path):
    torch.save(model.state_dict(), file_path)
    print(f"Model saved: {file_path}")


def load_model(model, file_path, device=None):

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model.load_state_dict(
        torch.load(file_path, map_location=device)
    )

    model.to(device)
    model.eval()

    return model
