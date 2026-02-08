"""
COMPREHENSIVE MODEL COMPARISON: ResNet50 vs EfficientNetV2-S vs ConvNeXt-Tiny
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import timm
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ========== PATHS ==========
PROJECT_ROOT = "D:\\Crop_Disease_Detection_Minor_Project"
DATA_TEST = os.path.join(PROJECT_ROOT, "test")
MODEL_PATHS = {
    'resnet50': os.path.join(PROJECT_ROOT, "models", "resnet50"),
    'efficientnetv2_s': os.path.join(PROJECT_ROOT, "models", "efficientnetv2_s"),
    'convnext_tiny': os.path.join(PROJECT_ROOT, "models", "convnext_tiny")
}

# ========== EVALUATION FUNCTIONS ==========
def load_model(model_name, num_classes, device):
    """Load trained model"""
    model_path = os.path.join(MODEL_PATHS[model_name], 'checkpoints', 'best_model.pth')
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return None
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Create model
    if model_name == 'resnet50':
        model = timm.create_model('resnet50', pretrained=False, num_classes=num_classes)
    elif model_name == 'efficientnetv2_s':
        model = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=num_classes)
    elif model_name == 'convnext_tiny':
        model = timm.create_model('convnext_tiny', pretrained=False, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint

def evaluate_model(model, test_loader, device, model_name):
    """Evaluate model on test set"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc=f'Testing {model_name}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'acc': f'{100.*correct/total:.1f}%'})
    
    accuracy = 100. * correct / total
    
    return {
        'accuracy': accuracy,
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'total_samples': total,
        'correct_samples': correct
    }

def calculate_per_class_metrics(labels, predictions, class_names):
    """Calculate per-class metrics"""
    from sklearn.metrics import precision_recall_fscore_support
    
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    
    per_class = {}
    for i, class_name in enumerate(class_names):
        per_class[class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i]),
            'accuracy': float(100.0 * np.sum((labels == i) & (predictions == i)) / support[i] if support[i] > 0 else 0)
        }
    
    return per_class

def calculate_per_crop_metrics(labels, predictions, class_names):
    """Calculate per-crop metrics"""
    crop_mapping = {
        'Apple': [],
        'Corn': [],
        'Grape': [],
        'Pepper': [],
        'Potato': [],
        'Tomato': []
    }
    
    # Map classes to crops
    for idx, class_name in enumerate(class_names):
        crop = class_name.split('___')[0]  # Get crop name before '___'
        if crop in crop_mapping:
            crop_mapping[crop].append(idx)
    
    per_crop = {}
    for crop, class_indices in crop_mapping.items():
        if not class_indices:
            continue
        
        # Get mask for this crop
        crop_mask = np.isin(labels, class_indices)
        if np.sum(crop_mask) == 0:
            continue
        
        crop_labels = labels[crop_mask]
        crop_preds = predictions[crop_mask]
        
        # Calculate accuracy for this crop
        correct = np.sum(crop_labels == crop_preds)
        total = len(crop_labels)
        accuracy = 100.0 * correct / total if total > 0 else 0
        
        per_crop[crop] = {
            'accuracy': float(accuracy),
            'samples': int(total),
            'classes': [class_names[i] for i in class_indices]
        }
    
    return per_crop

def plot_confusion_matrices(results, class_names, output_dir):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    
    for idx, (model_name, result) in enumerate(results.items()):
        ax = axes[idx]
        cm = confusion_matrix(result['labels'], result['predictions'])
        
        # Normalize by row (true labels)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, ax=ax, cmap='Blues', 
                   cbar_kws={'label': 'Normalized Accuracy'},
                   vmin=0, vmax=1)
        
        ax.set_title(f'{model_name}\nAccuracy: {result["accuracy"]:.2f}%', fontsize=14)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        # Show class names for first few classes
        if idx == 0:
            tick_labels = [name.split('___')[1][:15] + '...' if len(name) > 15 else name.split('___')[1] 
                          for name in class_names]
            ax.set_yticklabels(tick_labels, rotation=0, fontsize=8)
        ax.set_xticklabels([])
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'confusion_matrices_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrices saved: {output_path}")

def plot_performance_comparison(results, output_dir):
    """Create comprehensive comparison plots"""
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Overall Accuracy Comparison
    ax1 = plt.subplot(2, 2, 1)
    models = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in models]
    
    bars = ax1.bar(models, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'])
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Overall Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # 2. Per-Crop Performance
    ax2 = plt.subplot(2, 2, 2)
    crops = ['Apple', 'Corn', 'Grape', 'Pepper', 'Potato', 'Tomato']
    crop_colors = plt.cm.Set3(np.linspace(0, 1, len(crops)))
    
    x = np.arange(len(crops))
    width = 0.25
    
    for idx, model_name in enumerate(models):
        crop_accs = []
        for crop in crops:
            if crop in results[model_name]['per_crop']:
                crop_accs.append(results[model_name]['per_crop'][crop]['accuracy'])
            else:
                crop_accs.append(0)
        
        ax2.bar(x + idx*width - width, crop_accs, width, 
                label=model_name, alpha=0.8)
    
    ax2.set_xlabel('Crop Type', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Per-Crop Accuracy Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(crops, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Hardest Classes Comparison
    ax3 = plt.subplot(2, 2, 3)
    
    hardest_classes_all = {}
    for model_name in models:
        per_class = results[model_name]['per_class']
        # Get 5 hardest classes (lowest F1 scores)
        f1_scores = {cls: metrics['f1_score'] for cls, metrics in per_class.items()}
        hardest = sorted(f1_scores.items(), key=lambda x: x[1])[:5]
        hardest_classes_all[model_name] = [cls.split('___')[1] for cls, _ in hardest]
    
    # Create table
    max_len = max(len(hardest_classes_all[m]) for m in models)
    table_data = []
    for i in range(max_len):
        row = []
        for model_name in models:
            if i < len(hardest_classes_all[model_name]):
                row.append(hardest_classes_all[model_name][i])
            else:
                row.append('')
        table_data.append(row)
    
    ax3.axis('tight')
    ax3.axis('off')
    ax3.table(cellText=table_data,
             colLabels=models,
             cellLoc='center',
             loc='center',
             colColours=['#3498db', '#2ecc71', '#e74c3c'])
    ax3.set_title('Top 5 Hardest Classes by Model', fontsize=14, fontweight='bold')
    
    # 4. Model Size vs Accuracy
    ax4 = plt.subplot(2, 2, 4)
    
    # Approximate model sizes in MB (FP32)
    model_sizes = {
        'resnet50': 98,  # ~98MB
        'efficientnetv2_s': 88,  # ~88MB
        'convnext_tiny': 106  # ~106MB
    }
    
    sizes = [model_sizes[m] for m in models]
    
    scatter = ax4.scatter(sizes, accuracies, s=300, 
                         c=range(len(models)), cmap='viridis', alpha=0.8)
    
    # Add labels
    for i, (model, size, acc) in enumerate(zip(models, sizes, accuracies)):
        ax4.annotate(model, (size, acc), 
                    xytext=(10, 10), textcoords='offset points',
                    fontweight='bold')
    
    ax4.set_xlabel('Model Size (MB)', fontsize=12)
    ax4.set_ylabel('Accuracy (%)', fontsize=12)
    ax4.set_title('Accuracy vs Model Size Trade-off', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'performance_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Performance comparison saved: {output_path}")

def save_comparison_table(results, class_names, output_dir):
    """Save detailed comparison table as CSV"""
    comparison_data = []
    
    for model_name, result in results.items():
        row = {
            'Model': model_name,
            'Test Accuracy (%)': result['accuracy'],
            'Correct Predictions': result['correct_samples'],
            'Total Samples': result['total_samples']
        }
        
        # Add per-crop accuracies
        for crop, metrics in result['per_crop'].items():
            row[f'{crop} Accuracy (%)'] = metrics['accuracy']
            row[f'{crop} Samples'] = metrics['samples']
        
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    
    # Calculate improvements
    baseline_acc = results['resnet50']['accuracy']
    for idx, model_name in enumerate(results.keys()):
        if model_name != 'resnet50':
            improvement = results[model_name]['accuracy'] - baseline_acc
            df.loc[idx, 'Improvement over ResNet50 (%)'] = improvement
    
    # Save to CSV
    csv_path = os.path.join(output_dir, 'model_comparison.csv')
    df.to_csv(csv_path, index=False)
    
    # Save to LaTeX table for paper
    latex_path = os.path.join(output_dir, 'model_comparison.tex')
    df.to_latex(latex_path, index=False, float_format="%.2f")
    
    print(f"✅ Comparison table saved: {csv_path}")
    print(f"✅ LaTeX table saved: {latex_path}")
    
    return df

# ========== MAIN COMPARISON ==========
def main():
    """Main comparison function"""
    print(f"\n{'='*70}")
    print("📊 COMPREHENSIVE MODEL COMPARISON")
    print(f"{'='*70}")
    print("Models: ResNet50 vs EfficientNetV2-S vs ConvNeXt-Tiny")
    print(f"{'='*70}")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create output directory
    output_dir = os.path.join(PROJECT_ROOT, "results", "model_comparison")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load test dataset
    print("\n📂 Loading test dataset...")
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder(DATA_TEST, transform=test_transform)
    class_names = test_dataset.classes
    num_classes = len(class_names)
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=64, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    print(f"✅ Test dataset loaded: {len(test_dataset):,} images, {num_classes} classes")
    
    # Evaluate all models
    results = {}
    
    for model_name in MODEL_PATHS.keys():
        print(f"\n{'='*40}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*40}")
        
        # Load model
        model, checkpoint = load_model(model_name, num_classes, device)
        if model is None:
            print(f"❌ Skipping {model_name} - model not found")
            continue
        
        print(f"✅ Model loaded from epoch {checkpoint.get('epoch', 'N/A')}")
        print(f"   Validation accuracy: {checkpoint.get('val_accuracy', 'N/A'):.2f}%")
        
        # Evaluate
        eval_result = evaluate_model(model, test_loader, device, model_name)
        
        # Calculate additional metrics
        eval_result['per_class'] = calculate_per_class_metrics(
            eval_result['labels'], 
            eval_result['predictions'], 
            class_names
        )
        
        eval_result['per_crop'] = calculate_per_crop_metrics(
            eval_result['labels'],
            eval_result['predictions'],
            class_names
        )
        
        results[model_name] = eval_result
        
        print(f"📊 Test Accuracy: {eval_result['accuracy']:.2f}%")
        print(f"   Correct: {eval_result['correct_samples']:,} / {eval_result['total_samples']:,}")
    
    # Create visualizations
    print(f"\n{'='*70}")
    print("📈 CREATING COMPARISON VISUALIZATIONS")
    print(f"{'='*70}")
    
    plot_confusion_matrices(results, class_names, output_dir)
    plot_performance_comparison(results, output_dir)
    
    # Save comparison table
    print(f"\n{'='*70}")
    print("📋 SAVING COMPARISON TABLES")
    print(f"{'='*70}")
    
    df = save_comparison_table(results, class_names, output_dir)
    
    # Print summary
    print(f"\n{'='*70}")
    print("🎯 COMPARISON SUMMARY")
    print(f"{'='*70}")
    
    print("\n📊 ACCURACY RANKING:")
    sorted_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    for rank, (model_name, result) in enumerate(sorted_models, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
        print(f"   {medal} {model_name:20s} {result['accuracy']:.2f}%")
    
    # Calculate improvements
    baseline = results['resnet50']['accuracy']
    efficientnet = results.get('efficientnetv2_s', {}).get('accuracy', 0)
    convnext = results.get('convnext_tiny', {}).get('accuracy', 0)
    
    print(f"\n📈 IMPROVEMENT OVER RESNET50 ({baseline:.2f}%):")
    if efficientnet:
        print(f"   EfficientNetV2-S: +{efficientnet - baseline:.2f}%")
    if convnext:
        print(f"   ConvNeXt-Tiny:   +{convnext - baseline:.2f}%")
    
    print(f"\n🏆 WINNER: {sorted_models[0][0]} with {sorted_models[0][1]['accuracy']:.2f}%")
    
    # Save final summary
    summary = {
        'comparison_date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'models_tested': list(results.keys()),
        'test_set_size': len(test_dataset),
        'num_classes': num_classes,
        'results': {model: {'accuracy': result['accuracy']} 
                   for model, result in results.items()},
        'best_model': sorted_models[0][0],
        'best_accuracy': float(sorted_models[0][1]['accuracy'])
    }
    
    summary_path = os.path.join(output_dir, 'comparison_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    
    print(f"\n✅ All results saved to: {output_dir}")
    print(f"{'='*70}")
    
    return results, df

# ========== EXECUTION ==========
if __name__ == '__main__':
    import datetime
    
    try:
        results, comparison_df = main()
        
        print("\n📝 RECOMMENDATIONS FOR PAPER:")
        print("   1. Use ConvNeXt-Tiny for maximum accuracy")
        print("   2. Use EfficientNetV2-S for good balance")
        print("   3. Include trade-off analysis (accuracy vs model size)")
        print("   4. Highlight per-crop performance differences")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()