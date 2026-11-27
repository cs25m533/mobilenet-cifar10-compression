"""
Configuration file for MobileNet-v2 training and compression on CIFAR-10
"""

import torch

# Random seed for reproducibility
SEED = 42

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data configuration
DATA_DIR = './data/cifar10'
NUM_CLASSES = 10
IMAGE_SIZE = 32

# Training configuration
BATCH_SIZE = 128
NUM_WORKERS = 4
EPOCHS = 200
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 4e-5

# Learning rate schedule
LR_SCHEDULE = 'cosine'  # Options: 'cosine', 'step', 'multistep'
LR_WARMUP_EPOCHS = 5
LR_MIN = 1e-5

# MobileNet-v2 configuration
WIDTH_MULTIPLIER = 1.0  # Width multiplier for MobileNet-v2
DROPOUT = 0.2
INVERTED_RESIDUAL_SETTING = None  # Use default if None

# Data augmentation configuration
TRAIN_TRANSFORMS = {
    'random_crop': True,
    'crop_padding': 4,
    'horizontal_flip': True,
    'flip_prob': 0.5,
    'normalize': True,
}

# CIFAR-10 normalization statistics
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# Compression configuration
QUANTIZATION_BITS = [2, 4, 6, 8]  # Different bit-widths to experiment with
ACTIVATION_BITS = [2, 4, 6, 8]

# Model checkpoint configuration
CHECKPOINT_DIR = './checkpoints'
SAVE_BEST_ONLY = True
SAVE_FREQUENCY = 10  # Save every N epochs

# Logging configuration
LOG_INTERVAL = 100  # Log every N batches
USE_WANDB = True
WANDB_PROJECT = 'mobilenet-cifar10-compression'
WANDB_ENTITY = None  # Set to your wandb username if needed

# Evaluation configuration
TEST_BATCH_SIZE = 256

# Compression experiment configurations
EXPERIMENT_CONFIGS = [
    {'weight_bits': 8, 'activation_bits': 8},
    {'weight_bits': 8, 'activation_bits': 4},
    {'weight_bits': 6, 'activation_bits': 6},
    {'weight_bits': 4, 'activation_bits': 8},
    {'weight_bits': 4, 'activation_bits': 4},
    {'weight_bits': 4, 'activation_bits': 2},
    {'weight_bits': 2, 'activation_bits': 4},
    {'weight_bits': 2, 'activation_bits': 2},
]