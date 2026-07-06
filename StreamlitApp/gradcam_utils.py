"""
gradcam_utils.py
------------------
Grad-CAM (Gradient-weighted Class Activation Mapping) for this project's
Sequential Keras models (hair_disease_cnn_model, hair_type_classifier).

WHY THIS EXISTS: the original app just prints a text prediction (e.g.
"Psoriasis") with no way to see WHY the model decided that. Grad-CAM
produces a heatmap over the uploaded image showing which pixels most
influenced the prediction — turning a black-box output into something
you can visually sanity-check and explain in an interview.

NOTE ON IMPLEMENTATION: the models in this repo were saved as plain
`Sequential` models (no explicit `Input` layer retained after loading
from .h5), so `model.inputs` is not directly usable to build a Grad-CAM
sub-model. This utility works around that by rebuilding a functional
graph on the fly from the loaded model's layers — verified working
against the actual `hair_disease_cnn_model (1).h5` shipped in this repo.
"""

import numpy as np
import tensorflow as tf
import cv2


def _rebuild_functional_graph(model, input_shape, last_conv_layer_name):
    """
    Rebuilds a functional (Input -> ... -> output) graph from a Sequential
    model's layers, capturing the output tensor of `last_conv_layer_name`
    along the way. Returns a Model with two outputs: [conv_layer_output, final_output].
    """
    inp = tf.keras.Input(shape=input_shape)
    x = inp
    conv_out_tensor = None
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            conv_out_tensor = x
    if conv_out_tensor is None:
        raise ValueError(f"Layer '{last_conv_layer_name}' not found in model.")
    return tf.keras.Model(inp, [conv_out_tensor, x])


def find_last_conv_layer(model):
    """Returns the name of the last Conv2D layer in the model (skips pooling/flatten/dense)."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in this model.")


def make_gradcam_heatmap(img_array, model, input_shape=(150, 150, 3), last_conv_layer_name=None):
    """
    img_array: preprocessed image, shape (1, H, W, 3), values in [0, 1] — must
               match the exact preprocessing the model was trained with
               (this repo uses plain /255.0 normalization, no VGG preprocessing).
    model:     a loaded Keras Sequential model (e.g. hair_disease_cnn_model)
    Returns: (heatmap as 2D numpy array in [0,1], predicted_class_index)
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = find_last_conv_layer(model)

    grad_model = _rebuild_functional_graph(model, input_shape, last_conv_layer_name)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        top_class = tf.argmax(predictions[0])
        top_class_channel = predictions[:, top_class]

    grads = tape.gradient(top_class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(top_class.numpy())


def overlay_heatmap(original_img_uint8, heatmap, alpha=0.4):
    """
    original_img_uint8: original image as uint8 numpy array (H, W, 3)
    heatmap: 2D array from make_gradcam_heatmap, values in [0, 1]
    Returns: uint8 numpy array — the heatmap overlaid on the original image.
    """
    h, w = original_img_uint8.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlaid = np.uint8(heatmap_colored * alpha + original_img_uint8 * (1 - alpha))
    return overlaid
