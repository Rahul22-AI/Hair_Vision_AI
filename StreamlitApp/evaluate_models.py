"""
evaluate_models.py
--------------------
NEW ADDITION: generates and saves confusion matrix images for the trained
models, on a held-out test set. The original repo's notebooks may include
training/validation accuracy plots, but no confusion matrix was found in
the deployed app or evaluation code — this fills that gap and gives you
a concrete artifact to show/explain in an interview.

Why a confusion matrix matters here specifically: plain accuracy can look
good while still hiding a serious mistake, e.g. an actual "Alopecia
Areata" photo being misclassified as "Healthy". The confusion matrix
shows exactly which classes get confused with which, which is more
clinically meaningful than one overall accuracy number.

Run (after you have a labeled test set folder, same layout as train/val):
    python evaluate_models.py --model "StreamlitApp/hair_disease_cnn_model (1).h5" --test_dir data/disease/test --img_size 150 150 --out assets/disease_confusion_matrix.png

Outputs a saved PNG confusion matrix image. Point the Streamlit
Evaluation.py page at this file to display it in the app.
"""

import argparse
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay


def evaluate(model_path, test_dir, img_size, out_path):
    model = tf.keras.models.load_model(model_path)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=tuple(img_size), batch_size=32, shuffle=False, label_mode="int"
    )
    class_names = test_ds.class_names

    normalization = tf.keras.layers.Rescaling(1.0 / 255)
    test_ds_norm = test_ds.map(lambda x, y: (normalization(x), y))

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred_probs = model.predict(test_ds_norm, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix — {os.path.basename(model_path)}")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved confusion matrix image to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to the trained .h5 model")
    parser.add_argument("--test_dir", required=True, help="Path to test data (folder-per-class layout)")
    parser.add_argument("--img_size", nargs=2, type=int, default=[150, 150])
    parser.add_argument("--out", default="assets/confusion_matrix.png")
    args = parser.parse_args()

    evaluate(args.model, args.test_dir, args.img_size, args.out)
