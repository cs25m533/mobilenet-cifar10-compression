#!/bin/bash

# CS6886W Assignment 2 - Master Execution Script
# This script runs the complete assignment pipeline

set -e  # Exit on error

echo "=========================================="
echo "CS6886W Assignment 2 - Execution Pipeline"
echo "MobileNet-v2 Compression on CIFAR-10"
echo "=========================================="
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Function to print colored messages
print_step() {
    echo -e "${GREEN}[STEP]${NC} $1"
}

print_info() {
    echo -e "${YELLOW}[INFO]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Parse command line arguments
SKIP_TRAINING=false
SKIP_EXPERIMENTS=false
QUICK_MODE=false
USE_WANDB=true

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-training)
            SKIP_TRAINING=true
            shift
            ;;
        --skip-experiments)
            SKIP_EXPERIMENTS=true
            shift
            ;;
        --quick)
            QUICK_MODE=true
            shift
            ;;
        --no-wandb)
            USE_WANDB=false
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--skip-training] [--skip-experiments] [--quick] [--no-wandb]"
            exit 1
            ;;
    esac
done

# Step 1: Check Python and dependencies
print_step "Checking Python environment..."
if ! command -v python3 &> /dev/null; then
    print_error "Python3 not found. Please install Python 3.8+"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
print_info "Python version: $PYTHON_VERSION"

# Step 2: Check/Install dependencies
print_step "Checking dependencies..."
if ! python3 -c "import torch" 2>/dev/null; then
    print_info "Installing dependencies from requirements.txt..."
    pip install -r requirements.txt
else
    print_info "Dependencies already installed"
    python3 -c "import torch; print(f'PyTorch version: {torch.__version__}')"
    python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
fi

# Step 3: Create necessary directories
print_step "Creating directories..."
mkdir -p checkpoints
mkdir -p compressed_models
mkdir -p results
mkdir -p data/cifar10
print_info "Directories created"

# Step 4: Train baseline model (or skip if requested)
if [ "$SKIP_TRAINING" = false ]; then
    print_step "Training baseline MobileNet-v2 model..."
    
    if [ "$QUICK_MODE" = true ]; then
        print_info "Quick mode: Training for 10 epochs only"
        python3 train.py \
            --epochs 10 \
            --batch_size 128 \
            --lr 0.1 \
            --checkpoint_dir checkpoints \
            --save_best
    else
        print_info "Full training: 200 epochs (this will take several hours)"
        python3 train.py \
            --epochs 200 \
            --batch_size 128 \
            --lr 0.1 \
            --checkpoint_dir checkpoints \
            --save_best
    fi
    
    print_info "Training completed! Model saved to checkpoints/"
else
    print_info "Skipping training (using existing model)"
    if [ ! -f "checkpoints/best_model.pth" ]; then
        print_error "No trained model found at checkpoints/best_model.pth"
        print_error "Please train a model first or remove --skip-training flag"
        exit 1
    fi
fi

# Step 5: Evaluate baseline model
print_step "Evaluating baseline model..."
python3 evaluate.py --model_path checkpoints/best_model.pth | tee results/baseline_evaluation.txt
print_info "Baseline evaluation completed"

# Step 6: Run compression experiments
if [ "$SKIP_EXPERIMENTS" = false ]; then
    print_step "Running compression experiments..."
    
    if [ "$USE_WANDB" = true ]; then
        print_info "Running experiments with Weights & Biases logging"
        python3 experiments/run_experiments.py \
            --model_path checkpoints/best_model.pth \
            --use_wandb \
            --wandb_project mobilenet-cifar10-compression \
            --run_name compression_sweep_$(date +%Y%m%d_%H%M%S) \
            | tee results/experiments_log.txt
    else
        print_info "Running experiments without Weights & Biases"
        python3 experiments/run_experiments.py \
            --model_path checkpoints/best_model.pth \
            | tee results/experiments_log.txt
    fi
    
    print_info "Compression experiments completed"
else
    print_info "Skipping compression experiments"
fi

# Step 7: Generate summary
print_step "Generating results summary..."
echo ""
echo "=========================================="
echo "ASSIGNMENT COMPLETION SUMMARY"
echo "=========================================="
echo ""
echo "✓ Baseline model trained and saved"
echo "✓ Baseline evaluation completed"
if [ "$SKIP_EXPERIMENTS" = false ]; then
    echo "✓ Compression experiments completed"
fi
echo ""
echo "Results location:"
echo "  - Trained model: checkpoints/best_model.pth"
echo "  - Training curves: checkpoints/training_curves.png"
echo "  - Baseline evaluation: results/baseline_evaluation.txt"
if [ "$SKIP_EXPERIMENTS" = false ]; then
    echo "  - Experiment results: results/experiments_log.txt"
    echo "  - Experiment summary: results/experiment_summary.csv"
fi
echo ""
echo "Next steps:"
echo "  1. Review the results in the results/ directory"
echo "  2. Check Weights & Biases dashboard for parallel coordinates plot"
echo "  3. Compile results into PDF report"
echo "  4. Include GitHub repository link"
echo ""
echo "=========================================="
echo "Assignment pipeline completed successfully!"
echo "=========================================="