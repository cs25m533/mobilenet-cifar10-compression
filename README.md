# CS6886W Assignment 2: MobileNet-v2 Compression on CIFAR-10

## Overview
This project implements MobileNet-v2 training on CIFAR-10 dataset with custom model compression techniques including quantization for both weights and activations.

## Requirements
- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- wandb
- matplotlib
- tqdm

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Project Structure
```
assign2/
├── README.md
├── requirements.txt
├── config.py                 # Configuration parameters
├── models/
│   ├── __init__.py
│   ├── mobilenetv2.py       # MobileNet-v2 implementation
│   └── quantized_layers.py  # Custom quantization layers
├── compression/
│   ├── __init__.py
│   ├── quantizer.py         # Quantization implementation
│   └── utils.py             # Compression utilities
├── data/
│   ├── __init__.py
│   └── cifar10_loader.py    # CIFAR-10 data loading
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
├── compress.py               # Compression pipeline
└── experiments/
    └── run_experiments.py    # Run multiple compression experiments
```

## Usage

### 1. Train Baseline Model
```bash
python train.py --epochs 200 --batch_size 128 --lr 0.1 --save_path checkpoints/baseline.pth
```

### 2. Evaluate Baseline Model
```bash
python evaluate.py --model_path checkpoints/baseline.pth
```

### 3. Apply Compression
```bash
# 8-bit quantization
python compress.py --model_path checkpoints/baseline.pth --weight_bits 8 --activation_bits 8 --output compressed_8bit.pth

# 4-bit quantization
python compress.py --model_path checkpoints/baseline.pth --weight_bits 4 --activation_bits 4 --output compressed_4bit.pth
```

### 4. Run Compression Experiments
```bash
python experiments/run_experiments.py --model_path checkpoints/baseline.pth --wandb_project mobilenet_compression
```

## Configuration

Key parameters in `config.py`:
- `BATCH_SIZE`: Training batch size (default: 128)
- `LEARNING_RATE`: Initial learning rate (default: 0.1)
- `EPOCHS`: Number of training epochs (default: 200)
- `WIDTH_MULTIPLIER`: MobileNet-v2 width multiplier (default: 1.0)
- `DROPOUT`: Dropout rate (default: 0.2)

## Compression Details

### Quantization Method
- **Symmetric Quantization**: Maps floating-point values to integer range
- **Per-tensor scaling**: Single scale factor per tensor
- **Weights**: Quantized during model compression
- **Activations**: Quantized during forward pass

### Storage Overhead
- Scale factors: 4 bytes per tensor (float32)
- Zero points: 4 bytes per tensor (int32)
- Metadata: Layer names and shapes

## Results

Results will be logged to Weights & Biases (wandb) including:
- Training/validation accuracy curves
- Compression ratios
- Model sizes
- Parallel coordinates plots

## Reproducibility

Set random seeds for reproducibility:
```python
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
```

## References
- MobileNet-v2: https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py
- Quantization Example: https://github.com/DextroLaev/CS6886-Sys_for_dl-Assignment3

## Author
Sankar S
IIT Madras