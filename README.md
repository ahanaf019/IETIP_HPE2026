# From Convolution to State Space: A Comparative Analysis of CNN, Transformer, and Mamba Models for Head Pose Estimation

![Fig](./figs/full_01.jpg)

This repository contains the implementation used in the paper **“From Convolution to State Space: A Comparative Analysis of CNN, Transformer, and Mamba Models for Head Pose Estimation.”** It provides a common training and evaluation pipeline for nine landmark-free head pose estimation (HPE) models from the CNN, Transformer, and Mamba families.



The experiments compare prediction accuracy and computational efficiency under two evaluation protocols using 300W-LP, AFLW2000, and BIWI.

## Overview

The implementation uses a shared HPE regression head and the same rotation representation and loss formulation across the evaluated backbones.

- **CNN:** EfficientNetV2-S, ConvNeXt-S, RegNetX-16GF
- **Transformer:** SwinV2-S, MaxViT-S, CoAtNet-1
- **Mamba:** MambaVision-S, InceptionMamba-S, Spatial-Mamba-S

The regression head predicts a 6D rotation representation. Gram–Schmidt orthogonalization converts this representation into a valid 3 × 3 rotation matrix, from which yaw, pitch, and roll are obtained.

## Repository structure

```text
.
├── main.py                         # Training entry point
├── test.py                         # Evaluation entry point
├── config.py                       # Experiment configuration and snapshots
├── losses.py                       # Geodesic loss and rotation-range penalty
├── Makefile                        # Example commands
├── datasets/
│   ├── __init__.py                 # Dataset loaders and image transforms
│   ├── dataset_300WLP.py
│   ├── dataset_AFLW2000.py
│   └── dataset_Biwi.py
├── models/
│   ├── __init__.py                 # Model selection
│   ├── efficientnet.py
│   ├── convnext_small.py
│   ├── regnet.py
│   ├── swin.py
│   ├── maxvit.py
│   ├── coatnet.py
│   ├── mambavision.py
│   ├── inception_mamba_hpe.py
│   ├── spatial_mamba_hpe.py
│   ├── inception_mamba/
│   └── spatial_mamba/
├── trainers/
│   └── hpe_trainer.py              # HPE training and evaluation
└── utils/
    ├── arg_parser.py
    ├── dataset_utils.py
    ├── training_utils.py
    ├── experiment_tracker.py
    ├── metric.py
    └── utils.py
```

## Requirements

The experiments were implemented with PyTorch and supporting computer-vision and scientific-computing libraries. The paper reports the following experimental environment:

- Ubuntu 26.04 LTS
- Python 3.12
- NVIDIA GPU with CUDA support
- PyTorch
- `torchvision`
- `timm`
- `mamba_ssm`
- `numpy`, `scipy`, `pandas`
- `opencv-python`
- `Pillow`
- `albumentations`
- `scikit-learn`
- `torchmetrics`
- `torch-ema`
- `matplotlib`
- `tqdm`

> **Note:** The `mambavision`, `spatial_mamba`, and `inception_mamba` models require separate virtual environments because they rely on custom Mamba operations and CUDA-accelerated state-space components. Follow the installation instructions in each model's respective root repository:
>
> - [MambaVision](https://github.com/NVlabs/MambaVision)
> - [Spatial-Mamba](https://github.com/EdwardChasel/Spatial-Mamba)
> - [InceptionMamba](https://github.com/Wake1021/InceptionMamba)
>
> Install and test each model's dependencies in its own virtual environment before running it.

A typical starting point for the general Python dependencies is:

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Install a PyTorch build compatible with the CUDA version and GPU on your machine. Then install the Mamba packages and extensions required by the selected Mamba implementation, following the installation instructions of their upstream projects.

## Dataset preparation

Set `--db_dir` to the directory containing the datasets. The loaders expect the following directory and file layout.

### 300W-LP

```text
<db_dir>/
└── 300W_LP/
    ├── AFW/
    ├── HELEN/
    ├── IBUG/
    ├── LFPW/
    ├── AFW_Flip/
    ├── HELEN_Flip/
    ├── IBUG_Flip/
    ├── LFPW_Flip/
    └── landmarks/
```

The image and annotation files are read from the corresponding dataset folders. When face cropping is enabled (`--crop_face True`), the loader also expects landmark annotation files under `300W_LP/landmarks/`.

### AFLW2000

```text
<db_dir>/
└── AFLW2000/
    ├── *.jpg
    └── *.mat
```

Each image must have its corresponding MATLAB annotation file. The loader filters samples according to the configured `rotation_limit`.

### BIWI

The BIWI loader expects preprocessed NumPy archives directly under `<db_dir>`:

```text
<db_dir>/
├── BIWI_train.npz
├── BIWI_test.npz
└── BIWI_noTrack.npz
```

The archives are expected to contain `image`, `pose`, and `img_size` arrays. The pose entries contain yaw, pitch, and roll angles in degrees. `BIWI_train.npz` is used for Protocol 2 training, while `BIWI_test.npz` is used for its test split. `BIWI_noTrack.npz` is available through the `biwi_test` evaluation option.

The repository expects the BIWI archives to be prepared before training or evaluation; the dataset itself is not included.

## Evaluation protocols

The paper uses two protocols:

| Protocol   | Training data                              | Evaluation data                                     |
| ---------- | ------------------------------------------ | --------------------------------------------------- |
| Protocol 1 | 300W-LP                                    | AFLW2000 and BIWI                                   |
| Protocol 2 | 70% of BIWI video sequences (16 sequences) | Remaining 30% of BIWI video sequences (8 sequences) |

## Training

Run `main.py` to train a model. The script loads the selected training and validation datasets, creates the model, and starts supervised training.

### Protocol 1: 300W-LP → AFLW2000

Example using EfficientNetV2-S:

```bash
python main.py \
    --model efficientnetv2_s \
    --working_dir ./experiments/protocol1/efficientnetv2_s \
    --db_dir /path/to/datasets \
    --train_db 300w-lp \
    --test_db aflw2000 \
    --image_size 224 \
    --batch_size 128 \
    --db_worker_count 8 \
    --optimizer adamw \
    --lr 0.0005 \
    --weight_decay 0.0 \
    --grad_clip_norm 1.0 \
    --total_iters 60000 \
    --val_freq 1000 \
    --rotation_limit 99 \
    --alpha 0.1 \
    --use_ema True \
    --ema_decay 0.999 \
    --crop_face True \
    --seed 42
```

### Protocol 2: BIWI train split → BIWI test split

Example using RegNetX-16GF:

```bash
python main.py \
    --model regnetx16gf \
    --working_dir ./experiments/protocol2/regnetx16gf \
    --db_dir /path/to/datasets \
    --train_db biwi70_train \
    --test_db biwi30_test \
    --image_size 224 \
    --batch_size 128 \
    --db_worker_count 8 \
    --optimizer adamw \
    --lr 0.0005 \
    --weight_decay 0.0 \
    --grad_clip_norm 1.0 \
    --total_iters 20000 \
    --val_freq 1000 \
    --rotation_limit 75 \
    --alpha 0.1 \
    --use_ema True \
    --ema_decay 0.999 \
    --seed 42
```

## Evaluation

After training, each experiment is saved in a numbered directory under `--working_dir`. To evaluate the best saved pose checkpoint, pass the experiment directory as `--snapshot`.

Example:

```bash
python test.py \
    --snapshot ./experiments/protocol1/efficientnetv2_s/experiment-0000 \
    --db_dir /path/to/datasets \
    --test_db aflw2000 \
    --device cuda \
    --db_worker_count 8
```

Supported `--test_db` values in `test.py` are:

- `aflw2000`
- `aflw2000_small_box`
- `aflw2000_big_box`
- `biwi30_test`
- `biwi_test`

The occlusion evaluation options expect the corresponding masked AFLW2000 directories:

```text
<db_dir>/
└── AFLW2000_Mask/
    ├── aflw2000_small_box/
    └── aflw2000_big_box/
```

The evaluation script loads `pose_best_pose.pt` from the selected experiment directory and writes the evaluation log and CSV results to that experiment's output directory.

## Experiment outputs

For each new run, the configuration creates a directory such as:

```text
experiments/
└── experiment-0000/
    ├── config.json
    ├── pose_best_pose.pt
    ├── ...
```

The exact additional files depend on the training and evaluation utilities. The saved configuration records the experiment settings and is used by the evaluation script.

## Training configuration

Common command-line options include:

| Argument              | Description                                                          |
| --------------------- | -------------------------------------------------------------------- |
| `--model`           | Model identifier from the table above                                |
| `--working_dir`     | Parent directory for experiment outputs                              |
| `--db_dir`          | Root directory containing the prepared datasets                      |
| `--train_db`        | Training dataset (`300w-lp` or `biwi70_train`)                   |
| `--test_db`         | Validation dataset (`aflw2000`, `biwi30_test`, or `biwi_test`) |
| `--image_size`      | Input image size; paper experiments use 224                          |
| `--batch_size`      | Training/evaluation batch size                                       |
| `--optimizer`       | Optimizer name; experiments use AdamW                                |
| `--lr`              | Initial learning rate                                                |
| `--weight_decay`    | Weight decay                                                         |
| `--total_iters`     | Number of training iterations                                        |
| `--val_freq`        | Validation interval in iterations                                    |
| `--rotation_limit`  | Rotation-range limit in degrees                                      |
| `--alpha`           | Weight of the rotation-range penalty                                 |
| `--grad_clip_norm`  | Gradient clipping threshold; `-1` disables clipping                |
| `--use_ema`         | EMA option exposed by the command-line interface                     |
| `--ema_decay`       | EMA decay                                                            |
| `--crop_face`       | Enable landmark-based face cropping for 300W-LP                      |
| `--seed`            | Random seed; `0` leaves the run unseeded                           |
| `--db_worker_count` | Number of data-loader workers                                        |
| `--resume`          | Resume from a saved experiment configuration                         |
| `--snapshot`        | Experiment directory used when resuming                              |

The trainer maintains an exponential moving average of model parameters and uses it during validation and checkpoint selection.

## Citation

If you use this code in your research, please cite the associated paper:

```text
Md. Ahanaf Arif Khan, Sangeeta Biswas, Mohon Kumer, Md. Iqbal Aziz Khan,
Subrata Pramanik, Sanjoy Kumar Chakravarty, and Bimal Kumar Pramanik.
“From Convolution to State Space: A Comparative Analysis of CNN, Transformer,
and Mamba Models for Head Pose Estimation.”
```

Add the final journal, volume, page/article number, year, and DOI once the publication details are available.

## Funding

This work was supported by the ICT Fellowship (FY 2025–26), Information and Communication Technology Division, Government of the People's Republic of Bangladesh (Grant No. 56.00.0000.000.052.33.001.25-163).

## Contact

For questions about the research or implementation, please open an issue in this repository or contact the corresponding author:

**Sangeeta Biswas**
Department of Computer Science and Engineering
University of Rajshahi, Bangladesh
Email: sangeeta.cse@ru.ac.bd
