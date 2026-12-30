# Real vs. AI-generated images

**How much of a detector's accuracy survives a change of dataset?** This project compares two convolutional networks and two ways to adapt DINOv2. Each model is trained separately on CIFAKE and OpenFake, then evaluated on both test sets without changing its weights or decision threshold.

**8 checkpoints · 16 evaluations · 30,000 test records · 240,000 predictions**

## Findings

DINOv2 + LoRA reached **98.965%** on CIFAKE and **90.230%** on OpenFake when training and testing on the same source. Changing the source reduced accuracy to **54.370%** and **50.265%**, respectively. The errors went in opposite directions. The CIFAKE model flagged 4,535 of 5,005 real OpenFake images as synthetic. The OpenFake model detected only 54 of 10,000 synthetic CIFAKE images.

| Training source | Model | CIFAKE accuracy | CIFAKE AUC | OpenFake accuracy | OpenFake AUC |
|---|---|---:|---:|---:|---:|
| CIFAKE | ResNet50 | 97.200% | 0.9962 | 49.920% | 0.6566 |
| CIFAKE | SE-ResNet50 | 97.220% | 0.9965 | 49.940% | 0.6892 |
| CIFAKE | Frozen DINOv2 | 97.305% | 0.9967 | 54.960% | 0.6866 |
| CIFAKE | DINOv2 + LoRA | **98.965%** | **0.9995** | 54.370% | 0.7564 |
| OpenFake | ResNet50 | 47.915% | 0.5223 | 84.230% | 0.9250 |
| OpenFake | SE-ResNet50 | 47.360% | 0.4350 | 80.670% | 0.9020 |
| OpenFake | Frozen DINOv2 | 50.255% | 0.7184 | 83.540% | 0.9386 |
| OpenFake | DINOv2 + LoRA | 50.265% | 0.7028 | **90.230%** | **0.9766** |

Synthetic is the positive class. Accuracy uses a threshold of 0.5. ROC-AUC measures ranking across thresholds. The interface also supports a separately calibrated detector. Its decisions can differ from the benchmark.

[All metrics and confusion counts](reports/karsilastirma/tum_testler.csv) · [Transfer gaps](reports/karsilastirma/aktarim.csv) · [Training times and parameters](reports/karsilastirma/maliyet.csv)

### What did adaptation add?

| Same-source difference in accuracy | [CIFAKE](reports/karsilastirma/cifake/paired.csv) | [OpenFake](reports/karsilastirma/openfake/paired.csv) |
|---|---:|---:|
| LoRA minus frozen backbone | +1.66 pp | +6.69 pp |
| SE-ResNet50 minus ResNet50 | +0.02 pp | −3.56 pp |

The 95% paired bootstrap intervals for the LoRA gains were [1.445, 1.878] and [5.96, 7.42] percentage points. We resampled matching image hashes together over 10,000 replicates. One training seed (42) was used. The intervals describe test sampling uncertainty only. Image content, resolution and generator mix vary together across sources.

## Explore the results

![Streamlit comparison of eight trained classifiers on one real OpenFake photograph](assets/comparison.png)

*OpenFake sample 00009. The Turkish interface shows how training source affects the prediction for the same photograph. The screenshot was captured with local checkpoints loaded.*

Run the dashboard from the repository root in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the local dashboard](http://127.0.0.1:8527) and select **Deney sonuçları** (experiment results). A fresh checkout includes aggregate metrics and plots. Live prediction requires the local model files. Datasets, trained weights, individual predictions and training logs are excluded.

## Datasets

### Where to download them

| Dataset | Download | Real images | Synthetic images |
|---|---|---|---|
| CIFAKE ([paper](https://doi.org/10.1109/ACCESS.2024.3356122)) | [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | CIFAR-10 | Stable Diffusion |
| OpenFake ([paper](https://arxiv.org/abs/2509.09495)) | [Hugging Face](https://huggingface.co/datasets/ComplexDataLab/OpenFake) | LAION and Pexels for training, DOCCI and ImageNet for testing | Multiple generators |

- **CIFAKE** is downloaded manually. Save the archive as `local/cifake/data.zip`.
- **OpenFake** is downloaded by the code. [fetch.py](fetch.py) pins revision `d55c35d7425ae688a161c5026000352e0e91d331`, and [prepare.py](prepare.py) selects the subset. Expect to download roughly 170 GB or more.

The images are not redistributed in this repository.

### Train, validation and test split

| Dataset | Part | Real | Synthetic | Total | Share |
|---|---|---:|---:|---:|---:|
| CIFAKE | Training | 45,700 | 45,700 | 91,400 | 78% |
| | Validation | 3,000 | 3,000 | 6,000 | 5% |
| | Test | 10,000 | 10,000 | 20,000 | 17% |
| OpenFake | Training | 62,500 | 62,500 | 125,000 | 89% |
| | Validation | 3,024 | 2,976 | 6,000 | 4% |
| | Test | 5,005 | 4,995 | 10,000 | 7% |

Weights are updated on the training images, checkpoints are selected on the validation images, and the test images are used for evaluation. The classes are balanced or nearly balanced, so accuracy is the primary metric.

- **CIFAKE** images are 32 × 32 pixels. The original test partition is preserved. Duplicate RGB content is filtered during training set construction.
- **OpenFake** counts describe the selected subset. None of the 20 generators in the test set appears in training, so even the same-source test contains unseen generators.

## Fine-tuning DINOv2 with more data

Before training the other models, DINOv2 + LoRA was fine-tuned on growing OpenFake subsets. Each subset contains the previous one. Every stage starts again from the same pretrained DINOv2 weights and runs for three epochs with seed 42.

![Validation and test accuracy of DINOv2 + LoRA for 10K to 125K training images](assets/training_size.png)

| Training images | Validation accuracy | Test accuracy | Test F1 | False positive rate | False negative rate | Test AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 89.13% | 81.81% | 78.62% | 3.38% | 33.03% | 0.9330 |
| 25,000 | 92.55% | 85.13% | 83.24% | 3.70% | 26.07% | 0.9595 |
| 50,000 | 94.87% | 87.36% | 86.05% | 3.38% | 21.92% | 0.9673 |
| 100,000 | 95.75% | 90.02% | 89.23% | 2.72% | 17.26% | 0.9751 |
| 125,000 | 96.35% | **90.23%** | 89.45% | 2.44% | 17.12% | 0.9766 |

Test accuracy rose by 8.21 points from 10K to 100K images, but by only 0.21 points from 100K to 125K. The size was chosen on the validation set, where 125K gave the best result and the gains were shrinking. The test results for the smaller stages were computed after that choice. The other three OpenFake models were then trained on the same 125,000 images.

[Results](reports/karsilastirma/training_size.csv) · [Evaluation script](training_size.py)

## Models

- **DINOv2 ViT-L/14** uses a 224 × 224 input and 24 transformer blocks. A linear head receives the class token concatenated with mean patch features. The frozen variant trains 4,098 parameters. Rank-8 LoRA on query and value projections in the final eight blocks brings the total to 266,242 trainable parameters including the head.
- **ResNet50** and **SE-ResNet50** fine-tune the backbone. The SE variant adds channel attention in each bottleneck.

## Reproduce the training runs

The original training pipeline uses Windows file locking, an NVIDIA GPU with BF16 support and CUDA-enabled PyTorch. Install matching GPU builds of torch and torchvision before installing the remaining requirements. Dataset preparation downloads large shards. Use a separate checkout for training because evaluation regenerates the tracked result tables.

1. Place the [CIFAKE archive](#where-to-download-them) at `local/cifake/data.zip` with train and test directories containing REAL and FAKE. Save the [ResNet50 weights](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) as `local/resnet50-11ad3fa6.pth`. The OpenFake and DINOv2 revisions are pinned in [fetch.py](fetch.py).
2. Run the data preparation, the 10K to 125K fine-tuning stages and LoRA training from the project root. Use Windows Command Prompt for the log redirections below.

```bat
python run.py
python final_train.py
python -u extend.py > extend_progress.log
python -u cifake.py > cifake_progress.log
python detector.py
python training_size.py --new-checkpoints
```

3. Train the remaining six checkpoints and evaluate both directions.

```bat
python frozen/train.py
python resnet50/train.py
python se_resnet50/train.py
python frozen/train.py --openfake
python resnet50/train.py --openfake
python se_resnet50/train.py --openfake
python evaluate_cifake.py --new-checkpoints
python evaluate_cifake.py --openfake --new-checkpoints
python report_cifake.py
python report_cifake.py --openfake
python analyze_transfer.py
```

Omit `--new-checkpoints` to enforce the original LoRA file hashes. The flag permits newly trained weights while retaining the split and sample alignment checks. The audit reads local logs and per-image predictions. Training times cover the interval from step five of the first epoch to the last recorded training step, including intervening validation.

[ResNet](https://doi.org/10.1109/CVPR.2016.90) · [Squeeze-and-Excitation](https://doi.org/10.1109/CVPR.2018.00745) · [DINOv2](https://arxiv.org/abs/2304.07193) · [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9)
