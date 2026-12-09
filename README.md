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
| 1 | 4.005 | 3.983 |
| 2 | 4.005 | 3.989 |
| 3 | 4.007 | 3.986 |
| 4 | 4.006 | 3.994 |
| 5 | 4.002 | 3.986 |

![Loss curve](images/loss-curve.png)

**The model did not learn in this run.** Loss stays at ≈ 4.0, which is about `ln(53) ≈ 3.97`, the loss of guessing at random. The prediction plot agrees: probabilities are spread evenly across all 53 classes.

![Prediction](images/prediction.png)

Likely fixes to try (untested):
- lower the learning rate (1e-3 is high for fine-tuning a pretrained net; try 1e-4)
- normalise inputs with the ImageNet mean/std that the pretrained weights expect
- note `test_loader` is built from `val_dataset`; it should use `test_dataset`

## Run it

```bash
pip install torch torchvision timm pandas numpy matplotlib tqdm
```

Open the notebook on Kaggle with the dataset attached (paths start with `/kaggle/input/...`), or change the folder paths to your local copy. A GPU is strongly recommended.

## License

See [LICENSE](LICENSE).
