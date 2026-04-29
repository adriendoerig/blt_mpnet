"""
Activity extraction utilities.

The main function, `extract_activities`, returns a dictionary of activations and
optionally saves them to an HDF5 file.
"""

import os

import h5py
import numpy as np

from helpers import get_activities_model


def _to_numpy(x):
    """Convert TensorFlow tensors or arrays to NumPy arrays."""
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def _maybe_average_spatial(activity, average_spatial=True):
    """
    Average over spatial dimensions for convolutional activities.

    Expected convolutional shape: (n_images, height, width, channels).
    Output shape after averaging: (n_images, channels).
    """
    activity = _to_numpy(activity)

    if average_spatial and activity.ndim == 4:
        return activity.mean(axis=(1, 2))

    return activity


def extract_activities(
    model,
    images,
    hparams,
    n_layers=10,
    average_spatial=True,
    save_path=None,
    pre_post_norm="post",
    include_readout=False,
):
    """
    Extract internal network activities for a batch of images.

    Parameters
    ----------
    model : tf.keras.Model
        Loaded image-to-embedding network.
    images : np.ndarray
        Image batch of shape (N, H, W, 3), normalized to [-1, 1].
    hparams : dict
        Model hyperparameters loaded from hparams.pickle.
    n_layers : int
        Number of recurrent/convolutional layers to read out.
    average_spatial : bool
        If True, average convolutional maps over height and width, returning
        one vector per image and layer/timepoint.
    save_path : str or None
        Optional path to an .h5 file where activities are saved.
    pre_post_norm : {"pre", "post"}
        Whether to read out activities before or after normalization.
    include_readout : bool
        Whether to also include the model readout/output layers.

    Returns
    -------
    activities : dict
        Dictionary mapping layer names to arrays of shape either
        (N, channels) if spatially averaged, or the original activity shape.
    """
    activities_model, layer_names, _ = get_activities_model(
        model,
        n_layers=n_layers,
        hparams=hparams,
        pre_post_norm=pre_post_norm,
        include_readout=include_readout,
    )

    raw_activities = activities_model(images)

    activities = {}
    for layer_index, layer_group in enumerate(raw_activities):
        for time_index, activity in enumerate(layer_group):
            name = layer_names[layer_index][time_index]
            activities[name] = _maybe_average_spatial(
                activity,
                average_spatial=average_spatial,
            ).astype(np.float32)

    if save_path is not None:
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with h5py.File(save_path, "w") as f:
            for name, activity in activities.items():
                f.create_dataset(name, data=activity, dtype=np.float32)

        print(f"Saved activities to: {save_path}")

    return activities
