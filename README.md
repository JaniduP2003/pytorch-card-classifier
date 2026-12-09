# Playing Card Classifier in PyTorch

Classifies a photo of a playing card into one of **53 classes** (52 cards + joker) using a pretrained **EfficientNet-B0** fine-tuned with PyTorch and `timm`.

Everything lives in one notebook: [`card-classifier-pytorch.ipynb`](card-classifier-pytorch.ipynb) (written for Kaggle).

![Sample card](images/sample-card.png)

## Dataset

[Cards Image Dataset-Classification](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) (Kaggle, CC0).

- 53 classes, one folder per card
- 7,624 train / 265 validation / 265 test images
- 224 × 224 RGB jpg, one card filling over 50% of the picture

## Why a CNN, not an MLP

A card is 224 × 224 × 3 = 150,528 values, and suit and rank depend on shape and position. An MLP flattens the image and loses that layout. A CNN slides small filters over it to learn edges, then shapes, then whole symbols.

## How the notebook works

**1. Dataset and DataLoader.** `PlayingCardDataset` wraps `ImageFolder`. Images are resized to 128 × 128 and converted to tensors. `DataLoader` batches them (32 per batch, shuffled for training only), so a batch has shape `[32, 3, 128, 128]`.

**2. Model.** `SimpleCardClassifer` takes `efficientnet_b0` from `timm` (pretrained), drops its last layer, and adds `Flatten → Linear(1280, 53)`.

![EfficientNet](images/efficientnet.png)

**3. Training.** `CrossEntropyLoss` + `Adam` (lr = 0.001), 5 epochs on GPU. Each epoch runs a train loop (forward, loss, backward, step) and a validation loop with `torch.no_grad()`.

![Training loop](images/training-loop.png)

**4. Inference.** Load an image, preprocess, `softmax` the output, and plot the probability for every class.

## Results

| Epoch | Train loss | Val loss |
|------:|-----------:|---------:|
| 1 | 1.601 | 0.372 |
| 2 | 0.557 | 0.213 |
| 3 | 0.349 | 0.203 |
| 4 | 0.257 | 0.180 |
| 5 | 0.184 | 0.083 |

Both losses fall every epoch and validation loss stays below training loss, so there is no sign of overfitting. Random guessing would give about `ln(53) ≈ 3.97`.

![Loss curve](images/loss-curve.png)

Example prediction on a test image (five of diamonds): the model puts nearly all the probability on the correct class.

![Prediction](images/prediction.png)

Accuracy is not computed in the notebook; the loss values above are what was measured.

## Run it

Trained on **Kaggle** with the **GPU T4 x2** accelerator (15 GB GPU memory each, 30 GB RAM, 57.6 GB disk). The code uses one GPU (`cuda:0`); it peaked at about 1.2 GB of GPU memory and 3.7 GB of RAM.

1. Create a Kaggle notebook and upload `card-classifier-pytorch.ipynb`.
2. Add the dataset [Cards Image Dataset-Classification](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) through **Add Input**.
3. In the notebook settings, set **Accelerator** to **GPU T4 x2** (or any GPU) and turn **Internet** on, so `timm` can download the pretrained weights.
4. Run all cells.

To run locally, install the packages below and change the `/kaggle/input/...` paths to your copy of the dataset. A GPU is strongly recommended.

```bash
pip install torch torchvision timm pandas numpy matplotlib tqdm
```

## License

See [LICENSE](LICENSE).
