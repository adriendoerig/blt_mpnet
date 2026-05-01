# High-level visual representations in the human brain are aligned with large language models
**Authors: Adrien Doerig, Tim C Kietzmann, Emily Allen, Yihan Wu, Thomas Naselaris, Kendrick Kay, & Ian Charest**

*Nature Machine Intelligence*  
🔗 https://www.nature.com/articles/s42256-025-01072-0 🔗

---

## Overview

This repository provides code to **use the neural network models introduced in the paper**. See [here](https://github.com/adriendoerig/visuo_llm) for the full analysis code.

The models map images to either:
- **MPNet embeddings** (semantic representations), or  
- **Multihot category vectors**

---

## Setup

### Download model weights

Download the model weights here:  
👉 https://natural-scenes-dataset.s3.amazonaws.com/index.html#other/blt_mpnet_weights/

---

## Available models

There are **20 trained models**:

- **10 models trained on MPNet embeddings** (different random seeds)  
- **10 models trained on multihot categorization** (different random seeds)  

Each model is stored in its own folder, whose name indicates the training objective and seed.

---

## Using a model

example.py shows you how you can get model responses for a batch of images. 

Specify the path to a model directory:

```python
MODEL_PATH = "path_to_weights_folder/blt_vNet_half_channels_mpnet_Dec23_seed1"
