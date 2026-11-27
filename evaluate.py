"""
Evaluation script for MobileNet-v2 on CIFAR-10
"""

import torch
import torch.nn as nn
import argparse
import os
from tqdm import tqdm

import config
from models.mobilenetv2 import mobilenet_v2
from data.cifar10_loader import get_cifar10_loaders
from compression.quantizer import calculate_model_size


def evaluate_model(model, test_loader, device):
    """
    Evaluate model on test set
    
    Args:
        model: PyTorch model
        test_loader: Test data loader
        device: Device to evaluate on
    
    Returns:
        accuracy: Test accuracy
        per_class_acc: Per-class accuracy dictionary
    """
    model.eval()
    correct = 0
    total = 0
    
    # CIFAR-10 class names
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc='Evaluating'):
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Per-class accuracy
            for i in range(len(targets)):
                label = targets[i].item()
                class_correct[label] += (predicted[i] == targets[i]).item()
                class_total[label] += 1
    
    accuracy = 100. * correct / total
    
    per_class_acc = {}
    for i in range(10):
        if class_total[i] > 0:
            per_class_acc[classes[i]] = 100. * class_correct[i] / class_total[i]
        else:
            per_class_acc[classes[i]] = 0.0
    
    return accuracy, per_class_acc


def main(args):
    """Main evaluation function"""
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading CIFAR-10 test set...")
    _, test_loader = get_cifar10_loaders()
    
    # Create model
    print("\nCreating MobileNet-v2 model...")
    model = mobilenet_v2(num_classes=10)
    
    # Load checkpoint
    if not os.path.exists(args.model_path):
        print(f"Error: Model checkpoint not found at {args.model_path}")
        return
    
    print(f"Loading checkpoint from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # Calculate model size
    size_bytes, size_mb = calculate_model_size(model)
    
    print(f"\nModel Information:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Model size: {size_mb:.2f} MB")
    if 'epoch' in checkpoint:
        print(f"  Trained epochs: {checkpoint['epoch']}")
    if 'best_acc' in checkpoint:
        print(f"  Best training accuracy: {checkpoint['best_acc']:.2f}%")
    
    # Evaluate
    print("\nEvaluating model...")
    accuracy, per_class_acc = evaluate_model(model, test_loader, device)
    
    # Print results
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"\nOverall Test Accuracy: {accuracy:.2f}%")
    print(f"\nPer-Class Accuracy:")
    for class_name, acc in per_class_acc.items():
        print(f"  {class_name:12s}: {acc:6.2f}%")
    
    # Identify failure modes
    print(f"\nFailure Mode Analysis:")
    sorted_classes = sorted(per_class_acc.items(), key=lambda x: x[1])
    print(f"  Worst performing classes:")
    for class_name, acc in sorted_classes[:3]:
        print(f"    {class_name:12s}: {acc:6.2f}%")
    
    print(f"{'='*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate MobileNet-v2 on CIFAR-10')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to model checkpoint')
    
    args = parser.parse_args()
    main(args)