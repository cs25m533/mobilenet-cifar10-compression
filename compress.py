"""
Compression pipeline for applying quantization to trained models
"""

import torch
import argparse
import os
from tqdm import tqdm

import config
from models.mobilenetv2 import mobilenet_v2
from data.cifar10_loader import get_cifar10_loaders
from compression.quantizer import (
    quantize_model, 
    calculate_model_size, 
    get_quantized_size,
    print_compression_stats
)
from compression.utils import (
    get_activation_size,
    calculate_weight_compression_ratio,
    print_activation_stats,
    print_weight_compression_stats
)
from evaluate import evaluate_model


def main(args):
    """Main compression function"""
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading CIFAR-10 test set...")
    _, test_loader = get_cifar10_loaders()
    
    # Create and load original model
    print("\nLoading original model...")
    original_model = mobilenet_v2(num_classes=10)
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model checkpoint not found at {args.model_path}")
        return
    
    checkpoint = torch.load(args.model_path, map_location=device)
    original_model.load_state_dict(checkpoint['model_state_dict'])
    original_model = original_model.to(device)
    
    # Evaluate original model
    print("\nEvaluating original model...")
    orig_accuracy, _ = evaluate_model(original_model, test_loader, device)
    orig_size_bytes, orig_size_mb = calculate_model_size(original_model)
    
    print(f"\nOriginal Model:")
    print(f"  Accuracy: {orig_accuracy:.2f}%")
    print(f"  Size: {orig_size_mb:.2f} MB")
    
    # Apply quantization
    print(f"\nApplying quantization...")
    print(f"  Weight bits: {args.weight_bits}")
    print(f"  Activation bits: {args.activation_bits}")
    
    quantized_model = quantize_model(
        original_model,
        weight_bits=args.weight_bits,
        activation_bits=args.activation_bits
    )
    quantized_model = quantized_model.to(device)
    
    # Evaluate quantized model
    print("\nEvaluating quantized model...")
    quant_accuracy, _ = evaluate_model(quantized_model, test_loader, device)
    
    # Calculate compression statistics
    print("\n" + "="*70)
    print("COMPRESSION RESULTS")
    print("="*70)
    
    # Overall model compression
    print_compression_stats(
        original_model, 
        quantized_model, 
        args.weight_bits, 
        args.activation_bits
    )
    
    # Weight compression
    print_weight_compression_stats(original_model, args.weight_bits)
    
    # Activation compression
    print_activation_stats(
        original_model, 
        input_shape=(1, 3, 32, 32),
        activation_bits=args.activation_bits
    )
    
    # Accuracy comparison
    print("\n" + "="*70)
    print("ACCURACY COMPARISON")
    print("="*70)
    print(f"\nOriginal Model Accuracy: {orig_accuracy:.2f}%")
    print(f"Quantized Model Accuracy: {quant_accuracy:.2f}%")
    print(f"Accuracy Drop: {orig_accuracy - quant_accuracy:.2f}%")
    print("="*70 + "\n")
    
    # Save quantized model
    if args.output:
        print(f"Saving quantized model to {args.output}...")
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
        
        save_dict = {
            'model_state_dict': quantized_model.state_dict(),
            'weight_bits': args.weight_bits,
            'activation_bits': args.activation_bits,
            'original_accuracy': orig_accuracy,
            'quantized_accuracy': quant_accuracy,
            'original_size_mb': orig_size_mb,
        }
        
        torch.save(save_dict, args.output)
        print(f"Quantized model saved successfully!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Apply compression to trained MobileNet-v2')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--weight_bits', type=int, default=8,
                        help='Number of bits for weight quantization')
    parser.add_argument('--activation_bits', type=int, default=8,
                        help='Number of bits for activation quantization')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save compressed model')
    
    args = parser.parse_args()
    main(args)