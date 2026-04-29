"""
Example: validate an image-to-MPNet-embedding network and extract activities.

This script does two things:

1. Loads images from a folder, preprocesses them as expected by the network,
   predicts MPNet embeddings, and compares those predictions to true MPNet
   embeddings computed from manually entered captions.

2. Extracts internal network activities for the same images.

Before running, edit the USER PARAMETERS section below.
"""

import os

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from extract_activities import extract_activities
from helpers import load_hparams, load_model_from_path


# =============================================================================
# USER PARAMETERS
# =============================================================================

MODEL_PATH = "/Users/adriendoerig/CLUSTER_DOWNLOADS/visuo_llm_networks/save_dir/blt_vNet_half_channels_mpnet_Dec23_seed1"
IMAGE_FOLDER = "./sanity_check_images"

# Captions must be in the same order as the sorted image filenames.
# Example: if the folder contains dog.jpg, bike.jpg, restaurant.jpg, sorted
# alphabetically, the captions below must follow that same order.
CAPTIONS = [
    "an airplane flying in the sky",
    "two boats on the sea",
    "a bottle on a white background",
    "a parked car",
    "closeup of a cat's head looking to the right",
    "closeup of a dog's head looking to the left",
]

EPOCH = 200
OUTPUT_DIM = 768 if 'mpnet' in MODEL_PATH.lower() else 91 # dimension of output layer (MPNet embedding dim or number of categories)
N_LAYERS = 10
SAVE_ACTIVITIES_PATH = "./example_activities.h5"


# =============================================================================
# Image loading / preprocessing
# =============================================================================

def load_and_preprocess_images(folder, image_size):
    """
    Load images from a folder and format them as expected by the network.

    Output shape: (N, image_size, image_size, 3)
    Output range: [-1, 1]
    """
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    filenames = sorted(
        fname for fname in os.listdir(folder)
        if fname.lower().endswith(valid_extensions)
    )

    if len(filenames) == 0:
        raise RuntimeError(f"No image files found in: {folder}")

    images = []
    for fname in filenames:
        path = os.path.join(folder, fname)

        img = Image.open(path).convert("RGB")
        img = img.resize((image_size, image_size))
        img = np.asarray(img).astype(np.float32)

        # Training pipeline expects values in [-1, 1].
        img = (img / 127.5) - 1.0
        images.append(img)

    return np.stack(images, axis=0), filenames


def to_numpy(x):
    """Convert TensorFlow tensors or arrays to NumPy arrays."""
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


# =============================================================================
# Main example
# =============================================================================

def main():
    # -------------------------------------------------------------------------
    # Load model hyperparameters first, so we know the required image size.
    # -------------------------------------------------------------------------
    hparams = load_hparams(MODEL_PATH)
    image_size = hparams["image_size"]

    # -------------------------------------------------------------------------
    # Load and preprocess images.
    # -------------------------------------------------------------------------
    images, filenames = load_and_preprocess_images(IMAGE_FOLDER, image_size)
    print(f"Loaded {len(images)} images with shape {images.shape}")

    if len(images) != len(CAPTIONS):
        raise ValueError(
            "The number of captions must match the number of image files.\n"
            f"Found {len(images)} images but {len(CAPTIONS)} captions.\n"
            f"Image order is: {filenames}"
        )

    # Store the actual batch size in hparams. Some training code expects this.
    hparams["batch_size"] = len(images)

    # -------------------------------------------------------------------------
    # Load the trained image-to-MPNet network.
    # -------------------------------------------------------------------------
    model, hparams = load_model_from_path(
        model_path=MODEL_PATH,
        epoch=EPOCH,
        hparams=hparams,
        n_classes=OUTPUT_DIM,
        print_summary=False,
    )

    # -------------------------------------------------------------------------
    # Validate loading: image -> network -> predicted MPNet embedding.
    # -------------------------------------------------------------------------
    print("\nRunning image model...")
    predicted_embeddings = to_numpy(model(images))
    print("Predicted embedding shape:", predicted_embeddings.shape) # [timesteps, batch_size, embedding_dim]

    print("\nRetrieving predicted embeddings at last timestep.")
    predicted_embeddings = predicted_embeddings[-1, :, :]
    print("Predicted embedding shape after timestep selection:", predicted_embeddings.shape)


    if 'mpnet' in MODEL_PATH.lower():
        # check predicted mpnet embeddings

    # -------------------------------------------------------------------------
        # Compute true MPNet embeddings from the manually entered captions.
        # -------------------------------------------------------------------------
        print("\nComputing true MPNet caption embeddings...")
        text_model = SentenceTransformer("all-mpnet-base-v2")
        true_embeddings = text_model.encode(CAPTIONS, convert_to_numpy=True, device="cpu")
        print("True MPNet embedding shape:", true_embeddings.shape)

        # -------------------------------------------------------------------------
        # Compare predicted and true embeddings.
        # -------------------------------------------------------------------------
        sims = cosine_similarity(predicted_embeddings, true_embeddings)

        print("\nCosine similarity between image-network outputs and caption MPNet embeddings:")
        for i, fname in enumerate(filenames):
            best_caption_index = int(np.argmax(sims[i]))
            print(f"\n{fname}")
            print(f"  similarity to matching caption: {sims[i, i]:.3f}")
            print(f"  best matching caption index:   {best_caption_index}")
            print(f"  best matching caption:         {CAPTIONS[best_caption_index]}")
            print(f"  true caption:                 {CAPTIONS[i]}")

        print(f"\nMean matching-caption similarity: {np.mean(np.diag(sims)):.3f}")

    # -------------------------------------------------------------------------
    # Extract internal activities. This is the public function from
    # extract_activities.py, so the example now genuinely tests that code path.
    # -------------------------------------------------------------------------
    print("\nExtracting internal network activities...")
    activities = extract_activities(
        model=model,
        images=images,
        hparams=hparams,
        n_layers=N_LAYERS,
        average_spatial=True,
        save_path=SAVE_ACTIVITIES_PATH,
        pre_post_norm="post",
        include_readout=False,
    )

    print("\nExtracted activity arrays:")
    for name, activity in activities.items():
        print(f"  {name}: {activity.shape}")

    print("\nDone.")


if __name__ == "__main__":
    main()
