# Hateful Meme Detection 🧠 🖼️

A multimodal hateful meme classification project using OpenAI's CLIP image-text representations, custom fusion layers, and ensemble inference.

The training notebook was run on Kaggle using 2x T4 GPUs. End-to-end training across all experiments (from baseline to final ensemble) took 15+ hours while iterating over different hyperparameters.

This repository includes:
- A training notebook for the full modeling pipeline.
- A FastAPI backend for prediction.
- OCR-based automatic text extraction from memes.

## Tech Stack 🛠️
- PyTorch
- HuggingFace Transformers (CLIP)
- FastAPI
- EasyOCR
- NumPy / Pandas
- Kaggle (training environment)

Note: Trained model weights are not included in this repo due to their size.

## Project Goal 🎯

Predict whether a meme is hateful or not hateful by jointly using:
- Visual information from the image.
- Text information from the meme.

## Features & Process 🧭

Below are the core features and a step-by-step description of how an input meme flows through the system from raw data to final prediction.

### Features:
- Uses CLIP (image + text encoders) to produce aligned embeddings for both modalities.
- Caches CLIP features to make training of the fusion head fast and repeatable.
- Lightweight Adapter blocks refine per-modality embeddings before fusion.
- Bidirectional cross-modal fusion captures interactions between image and text representations.
- Regularization: feature-space mixup, label smoothing, and auxiliary unimodal penalties.
- Ensemble of seed-trained heads for robust inference.

### Step-by-step process (how the model works)

1) Data ingestion
- Read dataset splits (train / dev / test) from JSONL files containing image paths and meme text.

2) CLIP encoding (representation extraction)
- For each sample, run the CLIP image encoder on the image and the CLIP text encoder on the text.
- L2-normalize both embeddings so similarity and interaction terms behave consistently.

3) Feature caching
- Save per-split arrays (e.g., `train_img.npy`, `train_txt.npy`, `train_lbl.npy`).
- This avoids re-running the heavy CLIP backbone during head training and accelerates experiments.

4) Adapter refinement
- Each modality embedding passes through a small Adapter block (Linear → LayerNorm → GELU → Linear) to allow trainable modality-specific transforms.

5) Cross-modal fusion
- Adapter outputs go into bidirectional attention (image→text and text→image). The resulting contexts are combined with interaction terms (e.g., element-wise product) to form a joint fused vector.

6) Classification head
- The fused vector is fed to an MLP classifier that outputs a single scalar logit.
- Sigmoid produces a probability for the "hateful" class.

7) Loss and regularization
- Main loss: smoothed binary cross-entropy on the fused logit.
- Auxiliary penalties: BCE on image-only and text-only heads to discourage single-modality shortcuts.
- Feature-level mixup interpolates embeddings and labels during training for stronger generalization.

8) Training loop and model selection
- Optimizer: AdamW with selective weight decay.
- LR schedule: OneCycleLR (linear warmup + cosine decay).
- Early stopping and checkpointing are done based on validation AUROC.

9) Ensemble inference
- Train several models with different random seeds. At inference, average probabilities from each seed-model to obtain the final score.

10) Inference pipeline (with OCR)
- For a new image, run OCR (EasyOCR) to extract meme text, unless a manual override is provided.
- Process image + text with the CLIP processor and pass through the ensemble models.
- Average probabilities → apply chosen threshold → return final label and confidences.

11) Evaluation and threshold tuning
- Evaluate ranking metrics (AUROC, AP) and thresholded metrics (accuracy, F1). Tune the operating threshold on dev for the metric you care about.

This design balances backbone stability (frozen CLIP) with a flexible, trainable fusion head, enabling strong multimodal reasoning while keeping training costs practical.

**Model architecture**

![Hateful Meme Model architecture](images/Hateful%20Meme%20Model%20architecture.png)

Figure: Hateful Meme Model architecture — adapter blocks, bidirectional cross-attention fusion, and classification head.

## Training Pipeline ⚙️

The training workflow is implemented in the notebook:
- Notebook: model_training.ipynb

### Dataset

- Source: Hateful Memes Dataset (Facebook AI) — https://github.com/facebookresearch/mmf/tree/main/projects/hateful_memes
- Description: Binary hateful / non-hateful labels on image+text memes (approx. 10k samples across train/dev/test splits).
- License & Usage: Follow the dataset's license and attribution requirements; do not redistribute the dataset files unless the dataset license allows it. Include a citation when using the data in papers or demos.
- Preprocessing: Images are resized to 224×224 for CLIP encoding; OCR-extracted text is lower-cased and lightly normalized (punctuation trimmed).

### Citation

Please cite the Hateful Memes paper when using this dataset or the models trained on it:

Kiela, D., Firooz, H., Mohan A., Goswami, V., Singh, A., Ringshia P. & Testuggine, D. (2020). The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes. arXiv preprint arXiv:2005.04790

BibTeX:

```
@article{kiela2020hateful,
  title={The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes},
  author={Kiela, Douwe and Firooz, Hamed and Mohan, Aravind and Goswami, Vedanuj and Singh, Amanpreet and Ringshia, Pratik and  Testuggine, Davide},
  journal={arXiv preprint arXiv:2005.04790},
  year={2020}
}
```

Links: https://arxiv.org/abs/2005.04790 | https://github.com/facebookresearch/mmf/tree/main/projects/hateful_memes

High-level steps:
- Load dataset splits from JSONL files.
- Load CLIP backbone and tokenizer.
- Cache CLIP image and text embeddings for train/dev/test.
- Train the fusion head with:
  - Mixup in feature space.
  - Label smoothing.
  - Auxiliary unimodal regularization terms.
  - OneCycle learning rate scheduling.
  - Early stopping by validation AUROC.
- Train multiple seeds and save best checkpoints.

## API Features 🚀

### Backend (FastAPI)

File: app.py

Features:
- Health endpoint for service checks.
- Prediction endpoint for image-based inference.
- OCR text extraction using EasyOCR.
- Optional manual text override.
- Ensemble probability averaging.

Endpoints:
- GET /health
- POST /predict

POST /predict response includes:
- Predicted label.
- Hateful and non-hateful probabilities.
- Individual model probabilities.
- OCR-extracted text.
- Final text actually used for inference.

## How Prediction Works

1. User uploads an image.
2. Backend runs OCR to extract text from the meme.
3. If provided, manual text override replaces OCR text.
4. Image + text are passed through each ensemble model.
5. Probabilities are averaged.
6. Final label and confidence are returned by the API.

## Metrics and Interpretation 📊

The notebook evaluates with:
- AUROC: ranking quality across thresholds.
- AP (Average Precision): precision-recall quality.
- Accuracy and F1: thresholded classification quality.
- Confusion matrix: class-wise error behavior.

In general:
- Higher AUROC indicates better separation between hateful and non-hateful samples.
- AP is useful for class-imbalanced settings.
- Threshold tuning can significantly affect accuracy/F1.

### Experimental Results (selected models)

- ResNet + BERT: Accuracy = 0.52, AUROC = 0.56
- CLIP + Concat: Accuracy = 0.614, AUROC = 0.666
- CLIP + Cross-Attention: Accuracy = 0.656, AUROC = 0.725
- Proposed (Cross-Attention + Ensemble): Accuracy = 0.702, AUROC = 0.763
  
Improvements relative to ResNet + BERT (Accuracy / AUROC):

- CLIP + Concat: +18.1% / +18.9%
- CLIP + Cross-Attention: +26.2% / +29.5%
- Proposed (Cross-Attention + Ensemble): +35.0% / +36.3%

![Metrics summary](images/metrics.png)

Figure: Summary of accuracy, AUROC and other metrics for final model.

## Sample Predictions 📸

**Sample 1 (input)**

![Sample 1 input](images/sample%201.png)

**Sample 1 (output)**

![Sample 1 output](images/sample%201%20output.png)

**Sample 2 (input)**

![Sample 2 input](images/sample%202.png)

**Sample 2 (output)**

![Sample 2 output](images/sample%202%20output.png)

## Future Improvements 🔬

Potential next steps:
- Token-level multimodal fusion instead of pooled embedding fusion.
- Cross-validation ensembles for stronger generalization.
- Better OCR normalization for noisy meme text.

## Note 📘

This was built as an educational project for learning experience and experimentation.
