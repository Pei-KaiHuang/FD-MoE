# OCC-FAS with MoE

Face Anti-Spoofing (FAS) model using Mixture of Experts (MoE) with occlusion handling.

## Structure

```
├── config.yaml       # Configuration file
├── datasets.py       # Dataset and sampler
├── losses.py         # Loss functions
├── models.py         # ViT backbone + MoE model
├── train.py          # Training script
├── test.py           # Testing script
├── requirements.txt  # Dependencies
├── checkpoints/      # Saved models
└── logs/             # Training logs
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Edit `config.yaml`:
```yaml
dataset:
  root: '/path/to/your/dataset'        # <- Replace with your dataset path
  train_set: 'protocols/train.txt'
  val_set: 'protocols/dev.txt'
  test_set: 'protocols/test.txt'

ckpt_path: 'checkpoints/model.pth'     # <- For testing, replace with your model path
```

## Usage

**Train:**
```bash
python train.py
```

**Test:**
```bash
python test.py
```
