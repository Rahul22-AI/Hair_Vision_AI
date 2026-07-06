"""
train_stage_model.py
----------------------
NEW ADDITION to Hair_Tracker_AI: trains a classifier for Norwood hair-loss
stages (1-7), which the original repo did not include (it only had
disease classification, hair type classification, and survey-based hair
loss prediction — none of which detect *stage/severity* from a photo).

Kept deliberately similar in style to the existing custom CNN used in
hair_disease_cnn_model (3 conv blocks + dense head) rather than
introducing a totally different architecture, so it's consistent with
the rest of this repo and easy to explain alongside the other models.

Dataset: Kaggle "Bald Men — Bald Detection Dataset" (Norwood scale, 7
classes, ~5000 images): kaggle.com/datasets/trainingdatapro/bald-men

Expected folder layout after running data prep (see NOTE at bottom):
    data/stage/train/1/*.jpg ... train/7/*.jpg
    data/stage/val/1/*.jpg   ... val/7/*.jpg

Run:
    python train_stage_model.py

Output:
    hair_stage_cnn_model.h5   <- copy this into StreamlitApp/ next to the
                                  other .h5 models, same as the existing ones
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = (150, 150)  # matches this repo's existing disease model input size
BATCH_SIZE = 32
NUM_CLASSES = 7
EPOCHS = 20
DATA_DIR = "data/stage"
MODEL_OUT = "hair_stage_cnn_model.h5"


def build_model():
    """
    Same architectural family as hair_disease_cnn_model.h5 (3x Conv+Pool
    blocks -> Flatten -> Dense -> Dropout -> Dense softmax), so this new
    model is consistent with the rest of the project and equally easy
    to explain in an interview.
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=IMG_SIZE + (3,)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_datasets():
    train_dir = os.path.join(DATA_DIR, "train")
    val_dir = os.path.join(DATA_DIR, "val")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int"
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int"
    )

    # Small dataset -> augmentation reduces overfitting by showing the
    # model more visual variation without needing more raw images.
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomBrightness(0.1),
    ])
    normalization = layers.Rescaling(1.0 / 255)  # matches this repo's existing /255.0 style

    train_ds = train_ds.map(lambda x, y: (augmentation(normalization(x), training=True), y))
    val_ds = val_ds.map(lambda x, y: (normalization(x), y))
    return train_ds, val_ds


def compute_weights(train_dir):
    """Handles class imbalance — fewer real-world photos exist of advanced (stage 6-7) baldness."""
    classes = sorted(os.listdir(train_dir))
    labels = []
    for i, cls in enumerate(classes):
        n = len(os.listdir(os.path.join(train_dir, cls)))
        labels.extend([i] * n)
    labels = np.array(labels)
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    return dict(enumerate(weights))


def main():
    train_ds, val_ds = get_datasets()
    class_weights = compute_weights(os.path.join(DATA_DIR, "train"))
    print("Class weights (handles imbalance across Norwood stages):", class_weights)

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]

    model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS,
        class_weight=class_weights, callbacks=callbacks,
    )

    model.save(MODEL_OUT)
    print(f"\nSaved model to {MODEL_OUT}")
    print("Copy this file into Hair_Tracker_AI/StreamlitApp/ to use it in the app "
          "(see the new Stage.py page).")


if __name__ == "__main__":
    main()

# NOTE on data prep: the Kaggle "bald-men" dataset ships images + an
# annotations file rather than ready-made per-class folders. You'll need
# to sort images into data/stage/train/<1-7>/ and data/stage/val/<1-7>/
# folders based on the Norwood label before running this script — inspect
# the downloaded annotation format and adjust accordingly.
