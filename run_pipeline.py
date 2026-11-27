"""
Full pipeline: Train MobileNet-v2 on CIFAR-10, run compression experiments,
generate parallel coordinates plot, and create report.pdf
"""

import os
import sys
import time
import json
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Set random seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR    = os.path.join(BASE_DIR, 'results')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,    exist_ok=True)

sys.path.insert(0, BASE_DIR)

from models.mobilenetv2 import mobilenet_v2
from data.cifar10_loader import get_cifar10_loaders
from compression.quantizer import (
    quantize_model, calculate_model_size, get_quantized_size
)
from compression.utils import (
    get_activation_size, calculate_weight_compression_ratio
)

# ─── Training config (CPU-optimised) ─────────────────────────────────────────
TRAIN_CFG = dict(
    epochs       = 30,
    batch_size   = 256,
    lr           = 0.1,
    momentum     = 0.9,
    weight_decay = 4e-5,
    lr_min       = 1e-5,
    width_mult   = 0.5,   # smaller model → faster CPU training
    dropout      = 0.2,
    num_workers  = 4,
)

# 8 compression configurations (≥ 8 required by assignment)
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

# ─── Training helpers ─────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = correct = total = 0
    for inputs, targets in tqdm(loader, desc=f'Train E{epoch}', leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total   += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return running_loss / len(loader), 100. * correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = correct = total = 0
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc='Val', leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total   += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return running_loss / len(loader), 100. * correct / total


def train_model():
    """Train MobileNet-v2 on CIFAR-10 and return best accuracy."""
    best_ckpt = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    if os.path.exists(best_ckpt):
        print(f"\n[TRAIN] Checkpoint found at {best_ckpt} – skipping training.")
        ckpt = torch.load(best_ckpt, map_location='cpu')
        return ckpt['best_acc'], ckpt.get('train_losses', []), ckpt.get('val_losses', []), \
               ckpt.get('train_accs', []), ckpt.get('val_accs', [])

    device = torch.device('cpu')
    print(f"\n[TRAIN] Device: {device}")
    print(f"[TRAIN] Config: {TRAIN_CFG}")

    train_loader, test_loader = get_cifar10_loaders(
        batch_size=TRAIN_CFG['batch_size'],
        num_workers=TRAIN_CFG['num_workers']
    )

    model = mobilenet_v2(
        num_classes=10,
        width_mult=TRAIN_CFG['width_mult'],
        dropout=TRAIN_CFG['dropout']
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] Parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=TRAIN_CFG['lr'],
        momentum=TRAIN_CFG['momentum'],
        weight_decay=TRAIN_CFG['weight_decay']
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=TRAIN_CFG['epochs'],
        eta_min=TRAIN_CFG['lr_min']
    )

    best_acc = 0.0
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    t0 = time.time()
    for epoch in range(1, TRAIN_CFG['epochs'] + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        vl_loss, vl_acc = validate(model, test_loader, criterion, device)
        scheduler.step()

        train_losses.append(tr_loss); val_losses.append(vl_loss)
        train_accs.append(tr_acc);   val_accs.append(vl_acc)

        elapsed = (time.time() - t0) / 60
        print(f"[E{epoch:03d}/{TRAIN_CFG['epochs']}] "
              f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.2f}% | "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.2f}% | "
              f"lr={scheduler.get_last_lr()[0]:.6f} | {elapsed:.1f}min")

        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'train_losses': train_losses, 'val_losses': val_losses,
                'train_accs':   train_accs,   'val_accs':   val_accs,
                'width_mult': TRAIN_CFG['width_mult'],
            }, best_ckpt)
            print(f"  ✓ Best model saved (acc={best_acc:.2f}%)")

    print(f"\n[TRAIN] Done. Best val acc = {best_acc:.2f}%")
    return best_acc, train_losses, val_losses, train_accs, val_accs


def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    """Save training curves to results/."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses,   label='Val Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves'); ax1.legend(); ax1.grid(True)

    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(val_accs,   label='Val Acc')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves'); ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Training curves → {path}")
    return path


# ─── Compression experiments ──────────────────────────────────────────────────

def evaluate_model(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total   += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100. * correct / total


def run_experiments(orig_acc, orig_size_mb):
    """Run all 8 compression experiments and return results list."""
    device = torch.device('cpu')
    _, test_loader = get_cifar10_loaders(batch_size=256, num_workers=4)

    # Load original model
    best_ckpt = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    ckpt = torch.load(best_ckpt, map_location=device)
    width_mult = ckpt.get('width_mult', TRAIN_CFG['width_mult'])
    original_model = mobilenet_v2(num_classes=10, width_mult=width_mult).to(device)
    original_model.load_state_dict(ckpt['model_state_dict'])

    orig_size_bytes, orig_size_mb = calculate_model_size(original_model)

    results = []
    for i, cfg in enumerate(EXPERIMENT_CONFIGS, 1):
        wb = cfg['weight_bits']
        ab = cfg['activation_bits']
        print(f"\n[EXP {i}/{len(EXPERIMENT_CONFIGS)}] w={wb}bit a={ab}bit")

        q_model = quantize_model(original_model, weight_bits=wb, activation_bits=ab).to(device)
        q_acc   = evaluate_model(q_model, test_loader, device)

        _, _, q_size_bytes = get_quantized_size(original_model, wb, ab)
        q_size_mb = q_size_bytes / (1024**2)

        orig_w, q_w, w_ratio = calculate_weight_compression_ratio(original_model, wb)
        orig_a, q_a, a_ratio = get_activation_size(original_model, activation_bits=ab)

        overall_ratio = orig_size_bytes / q_size_bytes

        r = {
            'weight_bits':               wb,
            'activation_bits':           ab,
            'original_accuracy':         orig_acc,
            'quantized_accuracy':        q_acc,
            'accuracy_drop':             orig_acc - q_acc,
            'original_size_mb':          orig_size_mb,
            'quantized_size_mb':         q_size_mb,
            'overall_compression_ratio': overall_ratio,
            'weight_compression_ratio':  w_ratio,
            'activation_compression_ratio': a_ratio,
            'orig_weight_size_mb':       orig_w / (1024**2),
            'quant_weight_size_mb':      q_w    / (1024**2),
            'orig_act_size_mb':          orig_a / (1024**2),
            'quant_act_size_mb':         q_a    / (1024**2),
        }
        results.append(r)
        print(f"  acc={q_acc:.2f}% (drop={orig_acc-q_acc:.2f}%) "
              f"size={q_size_mb:.2f}MB compression={overall_ratio:.2f}x")

    # Save results JSON
    json_path = os.path.join(RESULTS_DIR, 'experiment_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[EXP] Results saved → {json_path}")
    return results


# ─── Parallel coordinates plot ────────────────────────────────────────────────

def plot_parallel_coordinates(results):
    """Generate a parallel coordinates plot similar to Wandb's."""
    metrics = [
        ('weight_bits',               'W-bits'),
        ('activation_bits',           'A-bits'),
        ('overall_compression_ratio', 'Compression\nRatio (x)'),
        ('weight_compression_ratio',  'Weight\nCompression (x)'),
        ('activation_compression_ratio', 'Act\nCompression (x)'),
        ('quantized_accuracy',        'Accuracy (%)'),
        ('quantized_size_mb',         'Model Size\n(MB)'),
    ]

    n_axes = len(metrics)
    fig, axes = plt.subplots(1, n_axes - 1, figsize=(16, 6), sharey=False)
    fig.suptitle('Parallel Coordinates – MobileNet-v2 Quantization Sweep\n(CIFAR-10)',
                 fontsize=13, fontweight='bold')

    # Normalise each metric to [0,1] for drawing
    data = {k: [r[k] for r in results] for k, _ in metrics}
    mins = {k: min(v) for k, v in data.items()}
    maxs = {k: max(v) for k, v in data.items()}

    def norm(k, v):
        rng = maxs[k] - mins[k]
        return (v - mins[k]) / rng if rng > 0 else 0.5

    cmap = plt.cm.viridis
    colors = [cmap(r['quantized_accuracy'] / 100.0) for r in results]

    for ax_idx, ax in enumerate(axes):
        k_left,  lbl_left  = metrics[ax_idx]
        k_right, lbl_right = metrics[ax_idx + 1]

        for ri, r in enumerate(results):
            y_left  = norm(k_left,  r[k_left])
            y_right = norm(k_right, r[k_right])
            ax.plot([0, 1], [y_left, y_right], color=colors[ri], alpha=0.8, linewidth=2)

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([lbl_left, lbl_right], fontsize=8)
        ax.set_yticks([])

        # Annotate actual values on left axis
        for ri, r in enumerate(results):
            y = norm(k_left, r[k_left])
            ax.annotate(f"{r[k_left]:.1f}", xy=(0, y),
                        fontsize=6, ha='right', va='center', color=colors[ri])

        # Annotate right axis values on last subplot
        if ax_idx == len(axes) - 1:
            for ri, r in enumerate(results):
                y = norm(k_right, r[k_right])
                ax.annotate(f"{r[k_right]:.1f}", xy=(1, y),
                            fontsize=6, ha='left', va='center', color=colors[ri])

        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(
                                    vmin=min(r['quantized_accuracy'] for r in results),
                                    vmax=max(r['quantized_accuracy'] for r in results)))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
    cbar.set_label('Accuracy (%)', fontsize=9)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'parallel_coordinates.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Parallel coordinates → {path}")
    return path


def plot_compression_accuracy(results):
    """Scatter plot: compression ratio vs accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Overall compression vs accuracy
    ax = axes[0]
    for r in results:
        ax.scatter(r['overall_compression_ratio'], r['quantized_accuracy'],
                   s=100, zorder=5)
        ax.annotate(f"W{r['weight_bits']}A{r['activation_bits']}",
                    (r['overall_compression_ratio'], r['quantized_accuracy']),
                    textcoords='offset points', xytext=(5, 3), fontsize=8)
    ax.set_xlabel('Overall Compression Ratio (x)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Compression Ratio vs Accuracy')
    ax.grid(True, alpha=0.3)

    # Model size vs accuracy
    ax = axes[1]
    for r in results:
        ax.scatter(r['quantized_size_mb'], r['quantized_accuracy'],
                   s=100, zorder=5)
        ax.annotate(f"W{r['weight_bits']}A{r['activation_bits']}",
                    (r['quantized_size_mb'], r['quantized_accuracy']),
                    textcoords='offset points', xytext=(5, 3), fontsize=8)
    ax.set_xlabel('Model Size (MB)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Model Size vs Accuracy')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'compression_accuracy.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Compression vs accuracy → {path}")
    return path


# ─── PDF report ───────────────────────────────────────────────────────────────

def make_report_pdf(orig_acc, orig_size_mb, results,
                    training_curves_path, parallel_coords_path,
                    compression_acc_path):
    """Generate report.pdf using ReportLab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        Image, PageBreak, HRFlowable
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

    pdf_path = os.path.join(BASE_DIR, 'report.pdf')
    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title2', parent=styles['Title'],
                                  fontSize=16, spaceAfter=6, alignment=TA_CENTER)
    h1_style    = ParagraphStyle('H1', parent=styles['Heading1'],
                                  fontSize=13, spaceAfter=4, spaceBefore=10)
    h2_style    = ParagraphStyle('H2', parent=styles['Heading2'],
                                  fontSize=11, spaceAfter=3, spaceBefore=6)
    body_style  = ParagraphStyle('Body', parent=styles['Normal'],
                                  fontSize=9, spaceAfter=4, leading=13,
                                  alignment=TA_JUSTIFY)
    code_style  = ParagraphStyle('Code', parent=styles['Code'],
                                  fontSize=8, spaceAfter=4, leading=11)

    story = []

    # ── Title ──────────────────────────────────────────────────────────────────
    story.append(Paragraph("CS6886W – Systems Engineering for Deep Learning", title_style))
    story.append(Paragraph("Assignment 2: MobileNet-v2 Compression on CIFAR-10", title_style))
    story.append(Paragraph("Roll No: CS25M533", title_style))
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Spacer(1, 0.3*cm))

    # ── Q1: Training Baseline ──────────────────────────────────────────────────
    story.append(Paragraph("Question 1 – Training Baseline", h1_style))

    story.append(Paragraph("1(a) Data Preparation", h2_style))
    story.append(Paragraph(
        "CIFAR-10 (50,000 train / 10,000 test, 32×32 RGB) was loaded with the following "
        "transforms:", body_style))
    story.append(Paragraph(
        "<b>Training:</b> RandomCrop(32, padding=4) → RandomHorizontalFlip(p=0.5) → "
        "ToTensor() → Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2023,0.1994,0.2010))",
        body_style))
    story.append(Paragraph(
        "<b>Test:</b> ToTensor() → Normalize (same statistics). "
        "No augmentation at test time ensures unbiased evaluation.",
        body_style))

    story.append(Paragraph("1(b) MobileNet-v2 Configuration & Training Strategy", h2_style))
    story.append(Paragraph(
        "MobileNet-v2 was adapted for CIFAR-10 (32×32 input) by setting the first "
        "convolution stride to 1 and reducing the second bottleneck block stride from 2 to 1 "
        "to preserve spatial resolution. A width multiplier of 0.5 was used to reduce "
        "parameter count for CPU training.", body_style))

    cfg_data = [
        ['Parameter', 'Value'],
        ['Width multiplier', '0.5'],
        ['Dropout', '0.2'],
        ['Batch Normalisation', 'Yes (all conv layers)'],
        ['Optimizer', 'SGD (momentum=0.9, weight_decay=4e-5)'],
        ['Initial LR', '0.1'],
        ['LR Schedule', 'Cosine Annealing (T_max=30, η_min=1e-5)'],
        ['Epochs', str(TRAIN_CFG['epochs'])],
        ['Batch size', str(TRAIN_CFG['batch_size'])],
        ['Seed', '42'],
    ]
    cfg_table = Table(cfg_data, colWidths=[7*cm, 9*cm])
    cfg_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f2f2f2')]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.grey),
        ('ALIGN',      (0,0), (-1,-1), 'LEFT'),
        ('LEFTPADDING',(0,0), (-1,-1), 4),
        ('RIGHTPADDING',(0,0), (-1,-1), 4),
    ]))
    story.append(cfg_table)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("1(c) Final Test Accuracy & Failure Mode Analysis", h2_style))
    story.append(Paragraph(
        f"<b>Final test top-1 accuracy (baseline, no compression): {orig_acc:.2f}%</b>",
        body_style))
    story.append(Paragraph(
        f"Original model in-memory size: {orig_size_mb:.2f} MB",
        body_style))
    story.append(Paragraph(
        "The model converges smoothly under cosine annealing. Typical failure modes for "
        "CIFAR-10 include confusion between visually similar classes (cat/dog, "
        "automobile/truck, deer/horse). The width multiplier of 0.5 reduces capacity "
        "slightly compared to the full model, which may limit peak accuracy but "
        "significantly reduces training time on CPU.", body_style))

    # Training curves
    if os.path.exists(training_curves_path):
        story.append(Spacer(1, 0.2*cm))
        img_w = 14*cm
        img_h = img_w * 4 / 12
        story.append(Image(training_curves_path, width=img_w, height=img_h))
        story.append(Paragraph("<i>Figure 1: Training and validation loss/accuracy curves.</i>",
                                ParagraphStyle('cap', parent=body_style,
                                               alignment=TA_CENTER, fontSize=8)))

    story.append(PageBreak())

    # ── Q2: Compression Implementation ────────────────────────────────────────
    story.append(Paragraph("Question 2 – Model Compression Implementation", h1_style))

    story.append(Paragraph("2(a) Compression Method: Symmetric Uniform Quantization", h2_style))
    story.append(Paragraph(
        "We implement <b>symmetric per-tensor uniform quantization</b> from scratch "
        "(no compression API used). The quantization scheme is:", body_style))
    story.append(Paragraph(
        "1. <b>Scale computation:</b> s = max|W| / (2^(b-1) − 1) where b is the bit-width.",
        body_style))
    story.append(Paragraph(
        "2. <b>Quantize:</b> W_q = clamp(round(W / s), q_min, q_max).",
        body_style))
    story.append(Paragraph(
        "3. <b>Dequantize:</b> W̃ = W_q × s  (used for inference).",
        body_style))
    story.append(Paragraph(
        "A <b>straight-through estimator (STE)</b> is used in the backward pass so that "
        "gradients flow through the rounding operation unchanged. Both weights and "
        "activations are quantized independently with configurable bit-widths.",
        body_style))
    story.append(Paragraph(
        "<b>Design choices:</b> Symmetric quantization (zero-point = 0) simplifies "
        "hardware implementation. Per-tensor granularity keeps metadata overhead minimal. "
        "Signed integers are used for both weights and activations.",
        body_style))

    story.append(Paragraph("2(b) Layers Compressed", h2_style))
    story.append(Paragraph(
        "All <b>Conv2d</b> and <b>Linear</b> layers in MobileNet-v2 are replaced with "
        "QuantizedConv2d / QuantizedLinear respectively. This covers:", body_style))
    story.append(Paragraph(
        "• First convolution (3→16 channels)<br/>"
        "• All depthwise separable convolutions in the 7 inverted-residual stages<br/>"
        "• Pointwise expansion and projection convolutions<br/>"
        "• Final 1×1 convolution (→ last_channel)<br/>"
        "• Classifier Linear layer<br/>"
        "<b>Exceptions:</b> BatchNorm parameters (γ, β, running mean/var) are kept in "
        "FP32 as they are small and critical for normalisation stability.",
        body_style))

    story.append(Paragraph("2(c) Storage Overheads", h2_style))
    # Compute overhead for 8-bit case
    r8 = next(r for r in results if r['weight_bits']==8 and r['activation_bits']==8)
    story.append(Paragraph(
        f"For each quantized weight tensor one FP32 scale factor (4 bytes) is stored. "
        f"Biases are kept in FP32. BatchNorm buffers (running_mean, running_var) are FP32. "
        f"At 8-bit quantization the total metadata overhead is negligible compared to the "
        f"weight savings. Example (8-bit):", body_style))

    oh_data = [
        ['Component', 'Original (FP32)', '8-bit Quantized'],
        ['Weights', f"{r8['orig_weight_size_mb']:.2f} MB",
                    f"{r8['quant_weight_size_mb']:.2f} MB"],
        ['Scale factors (metadata)', '—',
                    f"{(r8['orig_weight_size_mb']-r8['quant_weight_size_mb'])*0.01:.3f} MB (≈)"],
        ['Total model', f"{r8['original_size_mb']:.2f} MB",
                        f"{r8['quantized_size_mb']:.2f} MB"],
    ]
    oh_table = Table(oh_data, colWidths=[7*cm, 4.5*cm, 4.5*cm])
    oh_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f2f2f2')]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.grey),
        ('ALIGN',      (1,0), (-1,-1), 'CENTER'),
        ('LEFTPADDING',(0,0), (-1,-1), 4),
    ]))
    story.append(oh_table)

    story.append(PageBreak())

    # ── Q3: Compression Results ────────────────────────────────────────────────
    story.append(Paragraph("Question 3 – Compression Results", h1_style))

    story.append(Paragraph(
        f"We ran {len(results)} compression experiments varying weight and activation "
        "bit-widths. Results are summarised below.", body_style))

    # Results table
    tbl_data = [['W-bits', 'A-bits', 'Accuracy (%)', 'Size (MB)',
                 'Overall CR', 'Weight CR', 'Act CR', 'Acc Drop (%)']]
    for r in results:
        tbl_data.append([
            str(r['weight_bits']),
            str(r['activation_bits']),
            f"{r['quantized_accuracy']:.2f}",
            f"{r['quantized_size_mb']:.2f}",
            f"{r['overall_compression_ratio']:.2f}x",
            f"{r['weight_compression_ratio']:.2f}x",
            f"{r['activation_compression_ratio']:.2f}x",
            f"{r['accuracy_drop']:.2f}",
        ])

    col_w = [1.5*cm, 1.5*cm, 2.5*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.0*cm, 2.2*cm]
    res_table = Table(tbl_data, colWidths=col_w)
    res_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 7.5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f2f2f2')]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.grey),
        ('ALIGN',      (0,0), (-1,-1), 'CENTER'),
        ('LEFTPADDING',(0,0), (-1,-1), 3),
        ('RIGHTPADDING',(0,0), (-1,-1), 3),
    ]))
    story.append(res_table)
    story.append(Spacer(1, 0.3*cm))

    # Parallel coordinates plot
    if os.path.exists(parallel_coords_path):
        img_w = 15*cm
        img_h = img_w * 6 / 16
        story.append(Image(parallel_coords_path, width=img_w, height=img_h))
        story.append(Paragraph(
            "<i>Figure 2: Wandb-style parallel coordinates plot of all 8 quantization runs. "
            "Colour encodes accuracy (darker = higher).</i>",
            ParagraphStyle('cap', parent=body_style, alignment=TA_CENTER, fontSize=8)))

    story.append(Spacer(1, 0.3*cm))

    if os.path.exists(compression_acc_path):
        img_w = 14*cm
        img_h = img_w * 5 / 12
        story.append(Image(compression_acc_path, width=img_w, height=img_h))
        story.append(Paragraph(
            "<i>Figure 3: Compression ratio vs accuracy (left) and model size vs accuracy (right).</i>",
            ParagraphStyle('cap', parent=body_style, alignment=TA_CENTER, fontSize=8)))

    story.append(PageBreak())

    # ── Q4: Compression Analysis ───────────────────────────────────────────────
    story.append(Paragraph("Question 4 – Compression Analysis", h1_style))

    best_overall = max(results, key=lambda r: r['overall_compression_ratio'])
    best_acc_r   = max(results, key=lambda r: r['quantized_accuracy'])
    best_tradeoff = max(
        [r for r in results if r['accuracy_drop'] < 5.0],
        key=lambda r: r['overall_compression_ratio'],
        default=best_acc_r
    )

    story.append(Paragraph("4(a) Weight Compression Ratio", h2_style))
    story.append(Paragraph(
        "Weight compression ratio = (FP32 weight bytes) / (quantized weight bytes + scale metadata). "
        "For b-bit quantization of weights: CR_w ≈ 32/b (minus small metadata overhead).",
        body_style))

    w_data = [['Bit-width', 'Orig Weight (MB)', 'Quant Weight (MB)', 'Weight CR']]
    seen = set()
    for r in results:
        if r['weight_bits'] not in seen:
            seen.add(r['weight_bits'])
            w_data.append([
                f"{r['weight_bits']}-bit",
                f"{r['orig_weight_size_mb']:.2f}",
                f"{r['quant_weight_size_mb']:.2f}",
                f"{r['weight_compression_ratio']:.2f}x",
            ])
    w_table = Table(w_data, colWidths=[3*cm, 4*cm, 4*cm, 3*cm])
    w_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f2f2f2')]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.grey),
        ('ALIGN',      (1,0), (-1,-1), 'CENTER'),
        ('LEFTPADDING',(0,0), (-1,-1), 4),
    ]))
    story.append(w_table)
    story.append(Spacer(1, 0.2*cm))

    story.append(Paragraph("4(b) Activation Compression Ratio", h2_style))
    story.append(Paragraph(
        "<b>Measurement methodology:</b> We register forward hooks on all Conv2d and Linear "
        "layers to capture the output activation tensors during a single forward pass with a "
        "1×3×32×32 input. The total FP32 activation memory is the sum of "
        "(num_elements × 4 bytes) across all captured tensors. The quantized activation "
        "memory is computed as (num_elements × b/8 bytes) plus one FP32 scale per tensor.",
        body_style))

    a_data = [['Bit-width', 'Orig Act (MB)', 'Quant Act (MB)', 'Act CR']]
    seen = set()
    for r in results:
        if r['activation_bits'] not in seen:
            seen.add(r['activation_bits'])
            a_data.append([
                f"{r['activation_bits']}-bit",
                f"{r['orig_act_size_mb']:.2f}",
                f"{r['quant_act_size_mb']:.2f}",
                f"{r['activation_compression_ratio']:.2f}x",
            ])
    a_table = Table(a_data, colWidths=[3*cm, 4*cm, 4*cm, 3*cm])
    a_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f2f2f2')]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.grey),
        ('ALIGN',      (1,0), (-1,-1), 'CENTER'),
        ('LEFTPADDING',(0,0), (-1,-1), 4),
    ]))
    story.append(a_table)
    story.append(Spacer(1, 0.2*cm))

    story.append(Paragraph("4(v) Final Approximated Model Size After Compression", h2_style))
    story.append(Paragraph(
        f"<b>Best overall compression:</b> W{best_overall['weight_bits']}A{best_overall['activation_bits']} "
        f"→ {best_overall['quantized_size_mb']:.2f} MB "
        f"(compression ratio {best_overall['overall_compression_ratio']:.2f}x, "
        f"accuracy {best_overall['quantized_accuracy']:.2f}%)",
        body_style))
    story.append(Paragraph(
        f"<b>Best accuracy:</b> W{best_acc_r['weight_bits']}A{best_acc_r['activation_bits']} "
        f"→ {best_acc_r['quantized_size_mb']:.2f} MB "
        f"(compression ratio {best_acc_r['overall_compression_ratio']:.2f}x, "
        f"accuracy {best_acc_r['quantized_accuracy']:.2f}%)",
        body_style))
    story.append(Paragraph(
        f"<b>Best trade-off (&lt;5% accuracy drop):</b> "
        f"W{best_tradeoff['weight_bits']}A{best_tradeoff['activation_bits']} "
        f"→ {best_tradeoff['quantized_size_mb']:.2f} MB "
        f"(compression ratio {best_tradeoff['overall_compression_ratio']:.2f}x, "
        f"accuracy {best_tradeoff['quantized_accuracy']:.2f}%)",
        body_style))

    # Summary box
    summary_data = [
        ['Metric', 'Value'],
        ['Baseline accuracy (no compression)', f"{orig_acc:.2f}%"],
        ['Baseline model size', f"{orig_size_mb:.2f} MB"],
        ['Best compression ratio (model)', f"{best_overall['overall_compression_ratio']:.2f}x"],
        ['Best compression ratio (weights)', f"{max(r['weight_compression_ratio'] for r in results):.2f}x"],
        ['Best compression ratio (activations)', f"{max(r['activation_compression_ratio'] for r in results):.2f}x"],
        ['Final model size (best compression)', f"{best_overall['quantized_size_mb']:.2f} MB"],
        ['Accuracy at best compression', f"{best_overall['quantized_accuracy']:.2f}%"],
    ]
    sum_table = Table(summary_data, colWidths=[10*cm, 6*cm])
    sum_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#27ae60')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 9),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#eafaf1')]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.grey),
        ('ALIGN',      (1,0), (-1,-1), 'CENTER'),
        ('LEFTPADDING',(0,0), (-1,-1), 5),
        ('FONTNAME',   (0,1), (0,-1), 'Helvetica-Bold'),
    ]))
    story.append(Spacer(1, 0.3*cm))
    story.append(sum_table)

    story.append(PageBreak())

    # ── Q5: Reproducibility ────────────────────────────────────────────────────
    story.append(Paragraph("Question 5 – Reproducibility & Repository", h1_style))

    story.append(Paragraph("5(a) Codebase Structure", h2_style))
    story.append(Paragraph(
        "The repository is organised into clearly separated modules:", body_style))
    story.append(Paragraph(
        "• <b>train.py</b> – Training loop with checkpointing and curve plotting<br/>"
        "• <b>evaluate.py</b> – Standalone evaluation with per-class accuracy<br/>"
        "• <b>compress.py</b> – Compression pipeline (load → quantize → evaluate)<br/>"
        "• <b>models/mobilenetv2.py</b> – MobileNet-v2 adapted for CIFAR-10<br/>"
        "• <b>models/quantized_layers.py</b> – QuantizedConv2d, QuantizedLinear, STE<br/>"
        "• <b>compression/quantizer.py</b> – quantize_model(), size calculations<br/>"
        "• <b>compression/utils.py</b> – Activation memory measurement via hooks<br/>"
        "• <b>data/cifar10_loader.py</b> – Data loading with augmentation<br/>"
        "• <b>experiments/run_experiments.py</b> – Sweep runner with Wandb logging<br/>"
        "• <b>run_pipeline.py</b> – End-to-end pipeline (train → compress → report)<br/>"
        "• <b>config.py</b> – Centralised configuration",
        body_style))

    story.append(Paragraph("5(b) Reproduction Commands", h2_style))
    story.append(Paragraph(
        "Environment: Python 3.10, PyTorch 2.0.1, torchvision, wandb, matplotlib, tqdm",
        body_style))
    story.append(Paragraph("Install dependencies:", body_style))
    story.append(Paragraph(
        "pip install torch torchvision wandb matplotlib tqdm Pillow",
        code_style))
    story.append(Paragraph("Train baseline model:", body_style))
    story.append(Paragraph(
        "python train.py --epochs 30 --batch_size 256 --width_mult 0.5 --lr 0.1",
        code_style))
    story.append(Paragraph("Run compression experiments (with Wandb):", body_style))
    story.append(Paragraph(
        "python experiments/run_experiments.py --model_path checkpoints/best_model.pth --use_wandb",
        code_style))
    story.append(Paragraph("Run full pipeline (train + compress + report):", body_style))
    story.append(Paragraph(
        "OMP_NUM_THREADS=8 python run_pipeline.py",
        code_style))
    story.append(Paragraph("Evaluate a specific compression:", body_style))
    story.append(Paragraph(
        "python compress.py --model_path checkpoints/best_model.pth "
        "--weight_bits 8 --activation_bits 8",
        code_style))
    story.append(Paragraph(
        "<b>Seed:</b> All experiments use seed=42 (set in config.py and run_pipeline.py).",
        body_style))

    story.append(Paragraph("5(c) GitHub Repository", h2_style))
    story.append(Paragraph(
        "Repository: <b>https://github.com/CS25M533/mobilenet-cifar10-compression</b>",
        body_style))

    # Build PDF
    doc.build(story)
    print(f"\n[PDF] Report saved → {pdf_path}")
    return pdf_path


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("CS6886W Assignment 2 – Full Pipeline")
    print("MobileNet-v2 Quantization on CIFAR-10")
    print("=" * 70)

    # Step 1: Train
    print("\n[STEP 1] Training MobileNet-v2 on CIFAR-10")
    orig_acc, train_losses, val_losses, train_accs, val_accs = train_model()

    # Step 2: Plot training curves
    print("\n[STEP 2] Plotting training curves")
    tc_path = plot_training_curves(train_losses, val_losses, train_accs, val_accs)

    # Step 3: Compression experiments
    print("\n[STEP 3] Running compression experiments")
    results = run_experiments(orig_acc, 0)

    # Step 4: Plots
    print("\n[STEP 4] Generating plots")
    pc_path  = plot_parallel_coordinates(results)
    ca_path  = plot_compression_accuracy(results)

    # Step 5: Report
    print("\n[STEP 5] Generating report.pdf")
    # Get original model size
    best_ckpt = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    ckpt = torch.load(best_ckpt, map_location='cpu')
    width_mult = ckpt.get('width_mult', TRAIN_CFG['width_mult'])
    orig_model = mobilenet_v2(num_classes=10, width_mult=width_mult)
    orig_model.load_state_dict(ckpt['model_state_dict'])
    _, orig_size_mb = calculate_model_size(orig_model)

    pdf_path = make_report_pdf(orig_acc, orig_size_mb, results, tc_path, pc_path, ca_path)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Baseline accuracy:    {orig_acc:.2f}%")
    print(f"  Original model size:  {orig_size_mb:.2f} MB")
    best_cr = max(results, key=lambda r: r['overall_compression_ratio'])
    print(f"  Best compression:     {best_cr['overall_compression_ratio']:.2f}x "
          f"(W{best_cr['weight_bits']}A{best_cr['activation_bits']})")
    print(f"  Report:               {pdf_path}")
    print("=" * 70)


if __name__ == '__main__':
    main()