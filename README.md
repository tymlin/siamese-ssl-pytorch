# Siamese Self-Supervised Learning in PyTorch: SimCLR, BYOL and SimSiam

## Installation

This project uses [uv](https://docs.astral.sh/uv/) to manage dependencies and run scripts.

Install the dependencies from the repository root:

```bash
uv sync
```

To install without development dependencies:

```bash
uv sync --no-dev
```

## About

A small PyTorch and Lightning project for **[SimCLR](https://arxiv.org/abs/2002.05709)**,
**[BYOL](https://arxiv.org/abs/2006.07733)** and **[SimSiam](https://arxiv.org/abs/2011.10566)** on **CIFAR-10**.
The repository includes implementations of the models, losses, two-view augmentations and representation evaluation,
alongside versions using [Lightly](https://github.com/lightly-ai/lightly) components with the same local ResNet
backbone.

- **SimCLR** learns representations with the NT-Xent contrastive loss.
- **BYOL** matches predictions to an exponential moving average target network.
- **SimSiam** uses a shared encoder, a predictor and stop-gradient targets.

Models, Lightning modules, transforms, losses and evaluation callbacks are separate. Pydantic models define run
configuration. Training includes CSV and TensorBoard logging, model summaries, Rich progress bars, best and last
checkpoints, metric plots and UMAP or t-SNE visualizations.

The models support ResNet18 and ResNet50 encoders adapted to 32 × 32 images. The results below use **ResNet18**:
a 3 × 3, stride-1 stem, no initial max pooling, and a 512-dimensional representation after global average pooling.
Classification uses a new linear layer on that representation.

## Results

SimCLR, BYOL and SimSiam are compared on CIFAR-10. During SSL pretraining, representation quality is monitored
using kNN and online linear evaluation.

After pretraining, the learned encoders are evaluated through linear probing and full fine-tuning on
5,000 or 50,000 labeled training images. Supervised training from scratch provides the baseline
for each dataset size.

Validation, checkpoint selection and final evaluation use the official 10,000-image CIFAR-10 test split.
The reported results therefore do not constitute an independent held-out test.

[Documentation artifacts](docs/README.md) include configs, initialization logs, full metrics CSVs,
PNG plots and representation GIFs.

### SSL pretraining

Each method is pretrained for **500 epochs on 45,000 images without labels in the SSL objective**.
The other 5,000 training images are reserved for the later 5k-label classification experiments.

| Method  | Best kNN accuracy | Last kNN accuracy | Best online linear accuracy | Last online linear accuracy |
|---------|------------------:|------------------:|----------------------------:|----------------------------:|
| SimCLR  |        **87.73%** |            87.62% |                      87.74% |                      87.68% |
| BYOL    |        **90.30%** |            90.26% |                      90.41% |                      90.41% |
| SimSiam |        **88.75%** |            88.65% |                      87.93% |                      87.81% |

Best values are separate maxima over training; kNN and online linear can peak at different epochs.
Last values are measured after 500 pretraining epochs.

- **kNN:** L2-normalized encoder features, a bank of all 45,000 pretraining images, and weighted voting with
  `k=200` and temperature `0.1`. Bank labels are used to predict classes for the 10,000 evaluation images.
- **Online linear:** a linear head is updated throughout SSL on detached features from both augmented views,
  using the labels of the 45,000 pretraining images. Its gradients do not update the encoder. Evaluation uses
  deterministic transforms on the 10,000 evaluation images.
- **SSL validation loss:** computed from two randomly augmented views. Loss values across SimCLR, BYOL and SimSiam
  have different definitions and scales.

kNN and online linear are label-based measures of representation quality. Online linear is different from the
separate linear probe trained after pretraining below.

#### Pretraining settings

| Setting                   | SimCLR                  | BYOL                       | SimSiam                   |
|---------------------------|-------------------------|----------------------------|---------------------------|
| Initial SGD learning rate | 0.06                    | 0.06                       | 0.015                     |
| Momentum                  | 0.9                     | 0.9                        | 0.9                       |
| Weight decay              | 0.0005                  | 0.0005                     | 0.0005                    |
| Projector dimensions      | 512 → 512 → 128         | 512 → 1024 → 256           | 512 → 2048 → 2048         |
| Predictor dimensions      | -                       | 256 → 1024 → 256           | 2048 → 512 → 2048         |
| Method-specific setting   | NT-Xent temperature 0.5 | Initial EMA momentum 0.996 | Two-layer CIFAR projector |

Cosine scheduling decreases the SGD learning rate to zero over 500 epochs, with an update after each epoch and
no warmup. The scripts scale SimCLR and BYOL LR as `0.06 × batch_size / 128`, and SimSiam LR as
`0.03 × batch_size / 256`. BYOL's EMA momentum increases towards 1 with a cosine schedule over optimizer steps.

The online evaluation head uses Adam with LR `0.0001` and weight decay `0`.
Each method uses its own two-view augmentations with CIFAR-10 normalization; the initialization logs contain the
full transform pipelines. kNN, online accuracy evaluation and representation plots use deterministic evaluation
transforms.

#### SimCLR

[Config](docs/ssl/simclr_resnet18_cifar10_e-500/config.json) · [Initialization log](docs/ssl/simclr_resnet18_cifar10_e-500/logs.log) · [Metrics CSV](docs/ssl/simclr_resnet18_cifar10_e-500/metrics.csv) · [SSL loss](docs/ssl/simclr_resnet18_cifar10_e-500/loss.png) · [kNN accuracy](docs/ssl/simclr_resnet18_cifar10_e-500/knn_acc.png) · [Online accuracy](docs/ssl/simclr_resnet18_cifar10_e-500/online_acc.png) · [Encoder representations](docs/ssl/simclr_resnet18_cifar10_e-500/representations.gif)

| kNN accuracy                                                                                                         | Online accuracy                                                                                                                   | Encoder representations                                                                                                                           |
|----------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| ![SimCLR kNN accuracy during 500 epochs of CIFAR-10 pretraining](docs/ssl/simclr_resnet18_cifar10_e-500/knn_acc.png) | ![SimCLR online linear accuracy during 500 epochs of CIFAR-10 pretraining](docs/ssl/simclr_resnet18_cifar10_e-500/online_acc.png) | ![SimCLR UMAP projections of CIFAR-10 encoder representations across training epochs](docs/ssl/simclr_resnet18_cifar10_e-500/representations.gif) |

#### BYOL

[Config](docs/ssl/byol_resnet18_cifar10_e-500/config.json) · [Initialization log](docs/ssl/byol_resnet18_cifar10_e-500/logs.log) · [Metrics CSV](docs/ssl/byol_resnet18_cifar10_e-500/metrics.csv) · [SSL loss](docs/ssl/byol_resnet18_cifar10_e-500/loss.png) · [kNN accuracy](docs/ssl/byol_resnet18_cifar10_e-500/knn_acc.png) · [Online accuracy](docs/ssl/byol_resnet18_cifar10_e-500/online_acc.png) · [Encoder representations](docs/ssl/byol_resnet18_cifar10_e-500/representations.gif)

| kNN accuracy                                                                                                     | Online accuracy                                                                                                               | Encoder representations                                                                                                                       |
|------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| ![BYOL kNN accuracy during 500 epochs of CIFAR-10 pretraining](docs/ssl/byol_resnet18_cifar10_e-500/knn_acc.png) | ![BYOL online linear accuracy during 500 epochs of CIFAR-10 pretraining](docs/ssl/byol_resnet18_cifar10_e-500/online_acc.png) | ![BYOL UMAP projections of CIFAR-10 encoder representations across training epochs](docs/ssl/byol_resnet18_cifar10_e-500/representations.gif) |

#### SimSiam

[Config](docs/ssl/simsiam_resnet18_cifar10_e-500/config.json) · [Initialization log](docs/ssl/simsiam_resnet18_cifar10_e-500/logs.log) · [Metrics CSV](docs/ssl/simsiam_resnet18_cifar10_e-500/metrics.csv) · [SSL loss](docs/ssl/simsiam_resnet18_cifar10_e-500/loss.png) · [kNN accuracy](docs/ssl/simsiam_resnet18_cifar10_e-500/knn_acc.png) · [Online accuracy](docs/ssl/simsiam_resnet18_cifar10_e-500/online_acc.png) · [Encoder representations](docs/ssl/simsiam_resnet18_cifar10_e-500/representations.gif)

| kNN accuracy                                                                                                           | Online accuracy                                                                                                                     | Encoder representations                                                                                                                             |
|------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| ![SimSiam kNN accuracy during 500 epochs of CIFAR-10 pretraining](docs/ssl/simsiam_resnet18_cifar10_e-500/knn_acc.png) | ![SimSiam online linear accuracy during 500 epochs of CIFAR-10 pretraining](docs/ssl/simsiam_resnet18_cifar10_e-500/online_acc.png) | ![SimSiam UMAP projections of CIFAR-10 encoder representations across training epochs](docs/ssl/simsiam_resnet18_cifar10_e-500/representations.gif) |

The animations show the same 10,000 evaluation images, colored by CIFAR-10 class, over completed epochs **1-500**.
They sample epochs more densely at the beginning and pause on the final result.
UMAP is fitted separately at each epoch, so clusters can rotate or change position between frames.
The animations show each projection's organization, rather than trajectories in a shared coordinate system.
Labels are used for coloring, not for fitting UMAP.

### Supervised training and fine-tuning

All classification experiments use a **ResNet18 backbone**. After SSL, each encoder is evaluated with a
**new linear classification head**, using either the reserved **5,000 labeled images** or all
**50,000 labeled training images**.

- **Linear probe:** train only the head; encoder weights and BatchNorm statistics remain frozen.
- **Full fine-tuning:** train the pretrained encoder and the new head together.
- **Supervised from scratch:** train both the encoder and head from random initialization.

All classification experiments last **100 epochs**. Each accuracy below comes from the final evaluation of the
classification checkpoint with the highest validation accuracy.

| Encoder initialization | Classification training |                                                                         5k labels |                                                                         50k labels |
|------------------------|-------------------------|----------------------------------------------------------------------------------:|-----------------------------------------------------------------------------------:|
| Random                 | Supervised from scratch |              [77.12%](docs/supervised/resnet18_cifar10_train5k_e-100/metrics.csv) |              [95.17%](docs/supervised/resnet18_cifar10_train50k_e-100/metrics.csv) |
| SimCLR                 | Linear probe            |  [83.78%](docs/finetuning/simclr_resnet18_linear-probe_train5k_e-100/metrics.csv) |  [87.15%](docs/finetuning/simclr_resnet18_linear-probe_train50k_e-100/metrics.csv) |
| SimCLR                 | Full fine-tuning        |    [89.72%](docs/finetuning/simclr_resnet18_finetuning_train5k_e-100/metrics.csv) |    [95.36%](docs/finetuning/simclr_resnet18_finetuning_train50k_e-100/metrics.csv) |
| BYOL                   | Linear probe            |    [86.58%](docs/finetuning/byol_resnet18_linear-probe_train5k_e-100/metrics.csv) |    [89.20%](docs/finetuning/byol_resnet18_linear-probe_train50k_e-100/metrics.csv) |
| BYOL                   | Full fine-tuning        |      [90.76%](docs/finetuning/byol_resnet18_finetuning_train5k_e-100/metrics.csv) |      [95.96%](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/metrics.csv) |
| SimSiam                | Linear probe            | [84.19%](docs/finetuning/simsiam_resnet18_linear-probe_train5k_e-100/metrics.csv) | [86.30%](docs/finetuning/simsiam_resnet18_linear-probe_train50k_e-100/metrics.csv) |
| SimSiam                | Full fine-tuning        |   [89.32%](docs/finetuning/simsiam_resnet18_finetuning_train5k_e-100/metrics.csv) |   [95.15%](docs/finetuning/simsiam_resnet18_finetuning_train50k_e-100/metrics.csv) |

BYOL has the highest accuracy in all four downstream settings. Its fine-tuning result is **13.64 percentage points**
above supervised on 5k labels and **0.79 points** above supervised on 50k labels. SSL also uses 45,000 unlabeled
images and 500 pretraining epochs.

#### Classification settings

| Setting            | Supervised from scratch | Linear probe | Full fine-tuning |
|--------------------|-------------------------|--------------|------------------|
| Initial encoder LR | 0.1                     | Frozen       | 0.001            |
| Initial head LR    | 0.1                     | 0.1          | 0.1              |
| SGD momentum       | 0.9                     | 0.9          | 0.9              |
| Weight decay       | 0.0005                  | 0            | 0                |
| Epochs             | 100                     | 100          | 100              |

Classification uses cosine scheduling down to zero, updated after each optimizer step, without warmup.
Training transforms are random crop to 32 × 32 with padding 4, horizontal flip, conversion to float [0, 1] and
CIFAR-10 normalization. Validation and testing use conversion to float [0, 1] and normalization, with no crop or resize.

The 5k runs use the holdout split excluded from SSL pretraining. The 50k runs use the entire official training set,
including images previously seen during SSL.

#### BYOL fine-tuning on 50k labels

[Config](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/config.json) · [Initialization log](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/logs.log) · [Metrics CSV](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/metrics.csv) · [Accuracy](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/acc.png) · [Loss](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/loss.png)

| Accuracy                                                                                                                                                     | Loss                                                                                                                                                               |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![BYOL ResNet18 full fine-tuning training and validation accuracy on 50000 CIFAR-10 images](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/acc.png) | ![BYOL ResNet18 full fine-tuning training and validation cross-entropy on 50000 CIFAR-10 images](docs/finetuning/byol_resnet18_finetuning_train50k_e-100/loss.png) |

Configs, logs, CSVs and plots for all 14 selected classification runs are linked in the
[artifact index](docs/README.md#classification).

## Usage

Scripts are executed from the repository root. Experiment settings are configured directly in each script
using the [Pydantic configuration models](src/siamese_ssl/config/models.py).

### Training

```bash
# SSL pretraining
uv run python scripts/training/train_simclr.py
uv run python scripts/training/train_byol.py
uv run python scripts/training/train_simsiam.py

# Lightly variants
uv run python scripts/training/train_simclr_lightly.py
uv run python scripts/training/train_byol_lightly.py
uv run python scripts/training/train_simsiam_lightly.py

# Supervised training
uv run python scripts/training/train_supervised_classifier.py

# Linear probing and full fine-tuning
uv run python scripts/training/train_finetuning.py
```

For linear probing and fine-tuning, `CHECKPOINT_PATH` must point to an existing SSL checkpoint.
`FREEZE_BACKBONE=True` enables linear probing; `False` enables full fine-tuning.
Normalization must match pretraining: CIFAR-10 for the local implementations and ImageNet for the Lightly variants.
Dataset splits and optimizer settings are configured in the script.

### Run outputs and examples

CIFAR-10 is downloaded automatically into `datasets/`. Each training script creates a timestamped directory under
`runs/` containing:

- `config.json` and `logs.log` - configuration, model details and training logs.
- `csv/metrics.csv` - step and epoch metrics.
- `tensorboard/` - TensorBoard event files.
- `metrics_plots/` - metric curves updated after each completed epoch.
- `checkpoints/` - best and last training states.
- `representation_plots/` - epoch PNGs when the representation callback is enabled.

Additional examples are available in:

- [scripts/data/](scripts/data/) - datasets, dataloaders and two-view augmentation visualizations.
- [scripts/models/](scripts/models/) - model creation and summaries.
- [scripts/losses/](scripts/losses/) - loss examples, NT-Xent visualization and comparison with Lightly.
- [scripts/evaluation/](scripts/evaluation/) - comparison of weighted kNN predictions.

## Development

### Dependencies

Install the development dependencies:

```bash
uv sync --group dev
```

Or install a specific dependency group defined in `pyproject.toml`:

```bash
uv sync --group <GROUP_NAME>
```

Add a project dependency:

```bash
uv add <PACKAGE_NAME>
```

Add a development dependency:

```bash
uv add --group dev <PACKAGE_NAME>
```

### Versioning

Set the project version:

```bash
uv version <VERSION>
```

Or increment a version component:

```bash
uv version --bump <SEMVER_PART> # e.g. major, minor, patch
```

### Pre-commit

This project uses pre-commit to ensure that the code is formatted correctly.

Install the Git hooks:

```bash
uv run pre-commit install
```

Run pre-commit on all files:

```bash
uv run pre-commit run --all-files
```
