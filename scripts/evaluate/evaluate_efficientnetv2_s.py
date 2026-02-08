"""
COMPREHENSIVE EFFICIENTNETV2-S EVALUATION
Evaluates on test set and generates detailed visualizations
"""

import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import timm
import os
import json
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (confusion_matrix, classification_report, 
                           accuracy_score, precision_recall_fscore_support)
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIGURATION ==========
PROJECT_ROOT = r"D:\Crop_Disease_Detection_Minor_Project"
TEST_PATH = os.path.join(PROJECT_ROOT, "test")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "efficientnetv2_s")
CHECKPOINT_PATH = os.path.join(MODEL_PATH, "checkpoints", "best_model.pth")

# ========== HELPER FUNCTIONS ==========
def load_checkpoint_and_model():
    """Load checkpoint and create model"""
    print(f"\n📦 Loading checkpoint...")
    checkpoint = torch.load(CHECKPOINT_PATH)
    print(f"✅ Checkpoint loaded:")
    print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"   Validation Accuracy: {checkpoint.get('val_accuracy', 'N/A'):.2f}%")
    print(f"   Training Accuracy: {checkpoint.get('train_accuracy', 'N/A'):.2f}%")
    
    class_names = checkpoint.get('class_names', [])
    num_classes = checkpoint.get('num_classes', len(class_names))
    print(f"   Classes: {num_classes}")
    print(f"   Sample classes: {class_names[:3]}...")
    
    print(f"\n🏗️  Creating EfficientNetV2-S model...")
    model = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"✅ Model loaded on: {device}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total_params:,}")
    
    return model, checkpoint, class_names, num_classes, device

def evaluate_model(model, device, class_names):
    """Evaluate model on test set"""
    print(f"\n📂 Loading test dataset...")
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder(TEST_PATH, transform=test_transform)
    print(f"✅ Test dataset loaded: {len(test_dataset):,} images")
    
    # Use num_workers=0 for Windows compatibility
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    print(f"\n🧪 Evaluating on test set...")
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            
            # Update progress
            if len(all_predictions) > 0:
                current_acc = accuracy_score(all_labels, all_predictions) * 100
                pbar.set_postfix({'acc': f'{current_acc:.2f}%'})
    
    return (np.array(all_predictions), np.array(all_labels), 
            np.array(all_probabilities), test_dataset.classes)

def calculate_metrics(all_predictions, all_labels, class_names):
    """Calculate comprehensive metrics"""
    print(f"\n📊 Calculating comprehensive metrics...")
    test_accuracy = accuracy_score(all_labels, all_predictions) * 100
    
    # Classification report
    report = classification_report(all_labels, all_predictions, 
                                  target_names=class_names, 
                                  output_dict=True,
                                  digits=4)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Per-crop analysis
    crop_groups = {
        'Apple': [i for i, name in enumerate(class_names) if 'Apple' in name],
        'Corn': [i for i, name in enumerate(class_names) if 'Corn' in name],
        'Grape': [i for i, name in enumerate(class_names) if 'Grape' in name],
        'Pepper': [i for i, name in enumerate(class_names) if 'Pepper' in name],
        'Potato': [i for i, name in enumerate(class_names) if 'Potato' in name],
        'Tomato': [i for i, name in enumerate(class_names) if 'Tomato' in name],
    }
    
    crop_results = {}
    for crop_name, indices in crop_groups.items():
        if indices:  # If crop exists in dataset
            mask = np.isin(all_labels, indices)
            if np.sum(mask) > 0:
                crop_acc = accuracy_score(all_labels[mask], all_predictions[mask]) * 100
                crop_results[crop_name] = {
                    'accuracy': float(crop_acc),
                    'samples': int(np.sum(mask)),
                    'classes': len(indices)
                }
    
    # Hardest classes (lowest F1)
    f1_scores = []
    for i, class_name in enumerate(class_names):
        if class_name in report and isinstance(report[class_name], dict):
            f1_scores.append((class_name, report[class_name]['f1-score']))
    f1_scores.sort(key=lambda x: x[1])
    hardest_classes = f1_scores[:10]
    easiest_classes = f1_scores[-10:][::-1]
    
    print(f"✅ Metrics calculated!")
    print(f"   Test Accuracy: {test_accuracy:.2f}%")
    
    return (test_accuracy, report, cm, crop_results, 
            hardest_classes, easiest_classes, class_names)

def save_results(test_accuracy, report, cm, crop_results, hardest_classes, 
                 easiest_classes, all_predictions, all_labels, all_probabilities,
                 class_names, checkpoint, total_params):
    """Save all results to files"""
    print(f"\n💾 Saving all results...")
    
    # Ensure directories exist
    results_dir = os.path.join(MODEL_PATH, "results")
    visualizations_dir = os.path.join(MODEL_PATH, "visualizations")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(visualizations_dir, exist_ok=True)
    
    # 1. COMPREHENSIVE SUMMARY
    summary = {
        'model': 'efficientnetv2_s',
        'test_accuracy': float(test_accuracy),
        'validation_accuracy': float(checkpoint.get('val_accuracy', 0)),
        'training_accuracy': float(checkpoint.get('train_accuracy', 0)),
        'best_epoch': checkpoint.get('epoch', 0) + 1,
        'num_classes': len(class_names),
        'test_samples': len(all_labels),
        'parameters': total_params,
        'class_names': class_names,
        'per_crop_performance': crop_results,
        'hardest_classes': [{'class': c, 'f1_score': float(s)} for c, s in hardest_classes],
        'easiest_classes': [{'class': c, 'f1_score': float(s)} for c, s in easiest_classes],
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    summary_path = os.path.join(results_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"✅ Summary saved: {summary_path}")
    
    # 2. DETAILED CLASSIFICATION REPORT
    report_path = os.path.join(results_dir, 'classification_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)
    print(f"✅ Classification report saved: {report_path}")
    
    # 3. CONFUSION MATRIX DATA
    cm_path = os.path.join(results_dir, 'confusion_matrix.npy')
    np.save(cm_path, cm)
    print(f"✅ Confusion matrix data saved: {cm_path}")
    
    # 4. RAW PREDICTIONS
    predictions_path = os.path.join(results_dir, 'predictions.npz')
    np.savez(predictions_path,
             predictions=all_predictions,
             labels=all_labels,
             probabilities=all_probabilities,
             class_names=class_names)
    print(f"✅ Raw predictions saved: {predictions_path}")
    
    # 5. PER-CLASS METRICS CSV
    per_class_data = []
    for i, class_name in enumerate(class_names):
        if class_name in report and isinstance(report[class_name], dict):
            per_class_data.append({
                'class': class_name,
                'precision': report[class_name]['precision'],
                'recall': report[class_name]['recall'],
                'f1_score': report[class_name]['f1-score'],
                'support': report[class_name]['support'],
                'accuracy': np.sum((all_labels == i) & (all_predictions == i)) / 
                           np.sum(all_labels == i) if np.sum(all_labels == i) > 0 else 0
            })
    
    df = pd.DataFrame(per_class_data)
    csv_path = os.path.join(results_dir, 'per_class_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"✅ Per-class metrics CSV saved: {csv_path}")
    
    return results_dir, visualizations_dir, per_class_data, cm

def create_visualizations(test_accuracy, per_class_data, crop_results, 
                         hardest_classes, easiest_classes, cm, class_names,
                         all_predictions, all_labels, all_probabilities,
                         visualizations_dir):
    """Create and save visualizations"""
    print(f"\n🎨 Creating visualizations...")
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # 1. CONFUSION MATRIX HEATMAP
    print(f"   1. Creating confusion matrix...")
    plt.figure(figsize=(16, 14))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=False, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Percentage'})
    
    plt.title(f'EfficientNetV2-S: Confusion Matrix\nTest Accuracy: {test_accuracy:.2f}%', 
              fontsize=18, pad=20, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    
    cm_viz_path = os.path.join(visualizations_dir, 'confusion_matrix.png')
    plt.savefig(cm_viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Confusion matrix saved: {cm_viz_path}")
    
    # 2. PER-CLASS ACCURACY BAR CHART
    print(f"   2. Creating per-class accuracy chart...")
    plt.figure(figsize=(16, 8))
    class_accuracies = [data['accuracy'] * 100 for data in per_class_data]
    colors = plt.cm.plasma(np.linspace(0, 1, len(class_names)))
    
    bars = plt.bar(range(len(class_names)), class_accuracies, color=colors)
    plt.axhline(y=test_accuracy, color='red', linestyle='--', 
               linewidth=2, label=f'Overall: {test_accuracy:.1f}%')
    
    plt.title('EfficientNetV2-S: Per-Class Accuracy', fontsize=18, pad=20, fontweight='bold')
    plt.xlabel('Class', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right', fontsize=9)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    class_acc_path = os.path.join(visualizations_dir, 'per_class_accuracy.png')
    plt.savefig(class_acc_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Per-class accuracy chart saved: {class_acc_path}")
    
    # 3. PER-CROP PERFORMANCE
    print(f"   3. Creating per-crop performance chart...")
    if crop_results:
        plt.figure(figsize=(12, 6))
        crops = list(crop_results.keys())
        crop_accuracies = [crop_results[crop]['accuracy'] for crop in crops]
        crop_samples = [crop_results[crop]['samples'] for crop in crops]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Accuracy bars
        bars1 = ax1.bar(crops, crop_accuracies, color='lightblue')
        ax1.set_title('Per-Crop Accuracy', fontsize=16, pad=15, fontweight='bold')
        ax1.set_xlabel('Crop Type', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_ylim([min(crop_accuracies) - 2, 100])
        for i, (bar, acc) in enumerate(zip(bars1, crop_accuracies)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # Sample distribution
        bars2 = ax2.bar(crops, crop_samples, color='salmon')
        ax2.set_title('Test Samples per Crop', fontsize=16, pad=15, fontweight='bold')
        ax2.set_xlabel('Crop Type', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
        for i, (bar, samples) in enumerate(zip(bars2, crop_samples)):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{samples:,}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        crop_viz_path = os.path.join(visualizations_dir, 'per_crop_performance.png')
        plt.savefig(crop_viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Per-crop performance chart saved: {crop_viz_path}")
    
    # 4. TOP/BOTTOM 10 CLASSES
    print(f"   4. Creating easiest/hardest classes chart...")
    plt.figure(figsize=(14, 8))
    
    hardest_names = [c for c, _ in hardest_classes[:10]]
    hardest_scores = [s for _, s in hardest_classes[:10]]
    easiest_names = [c for c, _ in easiest_classes[:10]]
    easiest_scores = [s for _, s in easiest_classes[:10]]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Hardest classes
    bars1 = ax1.barh(hardest_names, hardest_scores, color='lightcoral')
    ax1.set_title('10 Hardest Classes (Lowest F1-Scores)', fontsize=16, pad=15, fontweight='bold')
    ax1.set_xlabel('F1-Score', fontsize=12, fontweight='bold')
    ax1.set_xlim([min(hardest_scores) - 0.05, 1.0])
    for i, (bar, score) in enumerate(zip(bars1, hardest_scores)):
        ax1.text(score + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontweight='bold')
    
    # Easiest classes
    bars2 = ax2.barh(easiest_names, easiest_scores, color='lightgreen')
    ax2.set_title('10 Easiest Classes (Highest F1-Scores)', fontsize=16, pad=15, fontweight='bold')
    ax2.set_xlabel('F1-Score', fontsize=12, fontweight='bold')
    ax2.set_xlim([0, 1.05])
    for i, (bar, score) in enumerate(zip(bars2, easiest_scores)):
        ax2.text(score + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    f1_viz_path = os.path.join(visualizations_dir, 'hardest_easiest_classes.png')
    plt.savefig(f1_viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Hardest/easiest classes chart saved: {f1_viz_path}")
    
    # 5. CONFIDENCE DISTRIBUTION
    print(f"   5. Creating confidence distribution...")
    correct_mask = (all_predictions == all_labels)
    if len(correct_mask) > 0:
        correct_confidences = all_probabilities[correct_mask, all_predictions[correct_mask]]
        incorrect_confidences = all_probabilities[~correct_mask, all_predictions[~correct_mask]]
        
        plt.figure(figsize=(12, 6))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax1.hist(correct_confidences, bins=30, alpha=0.7, 
                label=f'Correct ({len(correct_confidences):,})', 
                color='green', density=True)
        ax1.hist(incorrect_confidences, bins=30, alpha=0.7, 
                label=f'Incorrect ({len(incorrect_confidences):,})', 
                color='red', density=True)
        ax1.set_title('Confidence Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Prediction Confidence', fontsize=12)
        ax1.set_ylabel('Density', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        if len(correct_confidences) > 0 and len(incorrect_confidences) > 0:
            data_to_plot = [correct_confidences, incorrect_confidences]
            ax2.boxplot(data_to_plot, labels=['Correct', 'Incorrect'])
            ax2.set_title('Confidence Comparison', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Confidence', fontsize=12)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        confidence_path = os.path.join(visualizations_dir, 'confidence_distribution.png')
        plt.savefig(confidence_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Confidence distribution saved: {confidence_path}")

def print_final_summary(test_accuracy, checkpoint, crop_results, 
                       hardest_classes, easiest_classes, results_dir, visualizations_dir):
    """Print final summary"""
    print(f"\n{'='*70}")
    print("🎉 EFFICIENTNETV2-S EVALUATION COMPLETE!")
    print(f"{'='*70}")
    
    print(f"\n📊 FINAL RESULTS:")
    print(f"   Test Accuracy:           {test_accuracy:.2f}%")
    print(f"   Validation Accuracy:     {checkpoint.get('val_accuracy', 0):.2f}%")
    print(f"   Training Accuracy:       {checkpoint.get('train_accuracy', 0):.2f}%")
    print(f"   Improvement over ResNet50: +{test_accuracy - 94.67:.2f}%")
    
    print(f"\n📁 RESULTS SAVED TO:")
    print(f"   📊 Metrics:  {results_dir}/")
    print(f"   🎨 Visualizations:  {visualizations_dir}/")
    
    print(f"\n🌱 PER-CROP PERFORMANCE:")
    for crop, data in crop_results.items():
        print(f"   {crop:10} {data['accuracy']:6.2f}% ({data['samples']:4} samples)")
    
    print(f"\n⚠️  HARDEST CLASSES:")
    for i, (class_name, f1) in enumerate(hardest_classes[:5], 1):
        print(f"   {i:2}. {class_name:40} F1: {f1:.3f}")
    
    print(f"\n✅ EASIEST CLASSES:")
    for i, (class_name, f1) in enumerate(easiest_classes[:5], 1):
        print(f"   {i:2}. {class_name:40} F1: {f1:.3f}")
    
    print(f"\n{'='*70}")

# ========== MAIN FUNCTION ==========
def main():
    """Main evaluation function"""
    print(f"{'='*70}")
    print("🎯 EFFICIENTNETV2-S COMPREHENSIVE EVALUATION")
    print(f"{'='*70}")
    print(f"📁 Test data: {TEST_PATH}")
    print(f"📁 Model: {MODEL_PATH}")
    print(f"📁 Checkpoint: {CHECKPOINT_PATH}")
    
    # Load model and checkpoint
    model, checkpoint, class_names, num_classes, device = load_checkpoint_and_model()
    
    # Evaluate
    all_predictions, all_labels, all_probabilities, dataset_classes = evaluate_model(
        model, device, class_names
    )
    
    # Use dataset classes if checkpoint classes are empty
    if not class_names:
        class_names = dataset_classes
    
    # Calculate metrics
    (test_accuracy, report, cm, crop_results, 
     hardest_classes, easiest_classes, class_names) = calculate_metrics(
        all_predictions, all_labels, class_names
    )
    
    # Save results
    results_dir, visualizations_dir, per_class_data, cm = save_results(
        test_accuracy, report, cm, crop_results, hardest_classes, easiest_classes,
        all_predictions, all_labels, all_probabilities, class_names, 
        checkpoint, sum(p.numel() for p in model.parameters())
    )
    
    # Create visualizations
    create_visualizations(
        test_accuracy, per_class_data, crop_results, hardest_classes, easiest_classes,
        cm, class_names, all_predictions, all_labels, all_probabilities, visualizations_dir
    )
    
    # Print final summary
    print_final_summary(
        test_accuracy, checkpoint, crop_results, hardest_classes, 
        easiest_classes, results_dir, visualizations_dir
    )

# ========== EXECUTION ==========
if __name__ == '__main__':
    # Windows multiprocessing fix
    import multiprocessing
    multiprocessing.freeze_support()
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Evaluation interrupted by user!")
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()