"""
Helper functions for loading a trained image-to-LLM-embedding network.

This file intentionally keeps only the functionality needed for inference and
activity extraction.
"""

import importlib.util
import os
import pickle

import h5py
import tensorflow as tf


# =============================================================================
# Loading training-time code
# =============================================================================

def load_module_from_path(module_name, directory):
    """Load a Python module from a specific directory."""
    file_path = os.path.join(directory, f"{module_name}.py")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find module file: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =============================================================================
# Hyperparameters and model loading
# =============================================================================

def load_hparams(model_path, **overrides):
    """
    Load the hparams.pickle file stored with the trained model.

    Parameters
    ----------
    model_path : str
        Path to the trained model directory.
    **overrides
        Optional hparam values to override after loading.
    """
    hparams_path = os.path.join(model_path, "hparams.pickle")

    if not os.path.exists(hparams_path):
        raise FileNotFoundError(f"Could not find hparams file: {hparams_path}")

    with open(hparams_path, "rb") as f:
        hparams = pickle.load(f)

    hparams["saved_model_path"] = model_path

    for key, value in overrides.items():
        hparams[key] = value

    return hparams


def get_n_classes(hparams, dataset_path=None):
    """
    Infer the number of output classes / embedding dimensions.

    For MPNet targets this should usually be 768. In the example script we pass
    this explicitly, but this helper is kept for completeness.
    """
    if "simclr" in hparams["model_name"].lower():
        return 0

    dataset_path = hparams["dataset"] if dataset_path is None else dataset_path

    with h5py.File(dataset_path, "r") as f:
        if hparams.get("embedding_target", False):
            target_name = hparams["target_dataset_name"]
            try:
                return f["train"][target_name][0].shape[-1]
            except KeyError:
                return f["test"][target_name][0].shape[-1]

        return f["categories"][:].shape[0]


def build_model(model_path, hparams, n_classes):
    """Rebuild the Keras model from the training-time setup_model.py file."""
    model_code_dir = os.path.join(model_path, "_code_used_for_training", "models")
    setup_model = load_module_from_path("setup_model", model_code_dir)

    model_function = setup_model.get_model_function(hparams["model_name"])
    input_shape = [None, hparams["image_size"], hparams["image_size"], 3]

    return model_function(input_shape, n_classes, hparams)


def load_model_from_path(
    model_path,
    epoch=200,
    hparams=None,
    n_classes=768,
    print_summary=False,
):
    """
    Load a trained network from disk.

    Parameters
    ----------
    model_path : str
        Trained model directory.
    epoch : int
        Epoch/checkpoint to load. The original training code stores checkpoints
        as training_checkpoints/ckpt_epXXX.h5.
    hparams : dict or None
        Loaded hyperparameters. If None, they are loaded from model_path.
    n_classes : int
        Output dimensionality. For all-mpnet-base-v2 this is 768.
    print_summary : bool
        Whether to print the Keras model summary.

    Returns
    -------
    model : tf.keras.Model
    hparams : dict
    """
    if hparams is None:
        hparams = load_hparams(model_path)

    print("\nCreating model...")
    model = build_model(model_path, hparams, n_classes=n_classes)

    print("Loading weights...")

    if "simclr" in hparams["model_name"].lower() and "finetune" not in hparams["model_name"].lower():
        weights_path = os.path.join(model_path, "training_checkpoints", f"ckpt_ep{epoch:03d}.h5")
        model = model.encoder
    elif epoch == 0:
        weights_path = os.path.join(model_path, "training_checkpoints", "model_weights_init.h5")
    else:
        weights_path = os.path.join(model_path, "training_checkpoints", f"ckpt_ep{epoch:03d}.h5")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Could not find weights file: {weights_path}")

    model.load_weights(weights_path)

    hparams["test_mode"] = True
    for layer in model.layers:
        layer.trainable = False

    if print_summary:
        model.summary()

    # Compile is not strictly needed for inference, but harmless and consistent
    # with the original code.
    model.compile()

    return model, hparams


# =============================================================================
# Activity extraction model
# =============================================================================

def get_activities_model(model, n_layers, hparams, pre_post_norm="post", include_readout=False):
    """
    Build a Keras model that returns internal layer activities.

    The returned model has the same input as `model`, but outputs a nested list:
        activities[layer_index][time_index]

    By default, activities are taken after normalization layers, matching the
    original code.
    """
    timesteps = max(hparams.get("n_recurrent_steps", 0), 1)

    norm_type_to_name = {
        "IN": "instancenorm",
        "GN": "groupnorm",
        "LN": "layernorm",
        "DN": "divisivenorm",
        "BN": "batchnorm",
        "no_norm": "",
    }

    norm_type = hparams["norm_type"]
    if norm_type not in norm_type_to_name:
        raise ValueError(f"Unknown norm_type: {norm_type}")

    norm_layer_name = norm_type_to_name[norm_type]

    n_outputs = n_layers + 1 if include_readout else n_layers
    readout_layer_names = [[None] * timesteps for _ in range(n_outputs)]
    readout_layer_shapes = [[None] * timesteps for _ in range(n_outputs)]
    readout_layers = [[None] * timesteps for _ in range(n_outputs)]

    for layer_id in range(n_layers):
        for this_layer in model.layers:
            layer_name = this_layer.name.lower()

            for t in range(timesteps):
                n_digits = 2 if t >= 10 else 1

                if pre_post_norm == "pre" or norm_type == "no_norm":
                    target = f'{hparams["activation"]}_layer_{layer_id}_time_{t}'
                elif pre_post_norm == "post":
                    target = f"{norm_layer_name}_layer_{layer_id}_time_{t}"
                else:
                    raise ValueError('pre_post_norm must be "pre" or "post"')

                # The final character check avoids matching time_1 when looking
                # for time_11, preserving the original code's behavior.
                if target in layer_name and layer_name[-(n_digits + 1)] == "_":
                    readout_layers[layer_id][t] = this_layer.output
                    readout_layer_names[layer_id][t] = layer_name
                    readout_layer_shapes[layer_id][t] = this_layer.output.shape

                if include_readout and layer_name == f"output_time_{t}":
                    readout_layers[n_layers][t] = this_layer.output
                    readout_layer_names[n_layers][t] = layer_name
                    readout_layer_shapes[n_layers][t] = this_layer.output.shape

    missing = [
        (layer_id, t)
        for layer_id in range(n_outputs)
        for t in range(timesteps)
        if readout_layers[layer_id][t] is None
    ]
    if missing:
        raise RuntimeError(
            "Could not find all requested activity layers. "
            f"Missing layer/time pairs: {missing[:10]}"
        )

    activities_model = tf.keras.Model(
        inputs=model.input,
        outputs=readout_layers,
        name="activities_model",
    )

    return activities_model, readout_layer_names, readout_layer_shapes
