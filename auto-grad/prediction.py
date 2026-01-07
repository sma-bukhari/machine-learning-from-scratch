"""
Prediction Script
Loads a trained model from latest folder and makes predictions on random samples
from the prediction_data folder (data never seen by the model during training)
"""

import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
from autograd import Array, relu, tanh, sigmoid
from training import MLP
from config_loader import load_config


def load_model_from_checkpoint(checkpoint_path):
    """
    Load model from checkpoint file.
    
    Args:
        checkpoint_path: Path to checkpoint .pth file
        
    Returns:
        model: Loaded MLP model
        checkpoint_data: Dictionary with checkpoint information
    """
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    
    hyperparams = checkpoint['hyperparameters']
    model_state = checkpoint['model_state']
    
    # Create model with same architecture
    model = MLP(
        input_size=hyperparams['input_size'],
        hidden_sizes=hyperparams['hidden_sizes'],
        num_classes=hyperparams['num_classes'],
        activation=hyperparams['activation']
    )
    
    # Load weights
    for layer, layer_state in zip(model.layers, model_state['layers']):
        layer.weights.data = layer_state['weights'].copy()
        layer.bias.data = layer_state['bias'].copy()
    
    return model, checkpoint


def predict(model, X, batch_size=1000):
    """
    Make predictions on input data.
    
    Args:
        model: trained MLP model
        X: input data (numpy array)
        batch_size: batch size for prediction
    
    Returns:
        predictions: numpy array of predicted class indices
        probabilities: numpy array of class probabilities
    """
    all_predictions = []
    all_probs = []
    
    for i in range(0, len(X), batch_size):
        X_batch = X[i:i+batch_size]
        
        # Forward pass
        logits = model(X_batch)
        
        # Get probabilities using softmax
        exp_logits = np.exp(logits.data - logits.data.max(axis=1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        
        # Get predictions
        predictions = np.argmax(logits.data, axis=1)
        
        all_predictions.append(predictions)
        all_probs.append(probs)
    
    return np.concatenate(all_predictions), np.concatenate(all_probs)


def evaluate_model(model, X_test, y_test, batch_size=1000):
    """
    Evaluate model and print detailed metrics.
    
    Args:
        model: trained MLP model
        X_test: test input data
        y_test: test labels
        batch_size: batch size for evaluation
    """
    print("Evaluating model on test set...")
    
    # Get predictions
    predictions, probabilities = predict(model, X_test, batch_size)
    
    # Calculate accuracy
    accuracy = np.mean(predictions == y_test)
    
    # Calculate per-class accuracy
    num_classes = len(np.unique(y_test))
    class_accuracies = {}
    for c in range(num_classes):
        mask = y_test == c
        if np.sum(mask) > 0:
            class_acc = np.mean(predictions[mask] == y_test[mask])
            class_accuracies[c] = class_acc
    
    # Calculate confusion matrix
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(len(y_test)):
        confusion_matrix[y_test[i], predictions[i]] += 1
    
    # Print results
    print(f"\nOverall Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nPer-class Accuracy:")
    for c, acc in sorted(class_accuracies.items()):
        print(f"  Class {c}: {acc:.4f} ({acc*100:.2f}%)")
    
    print(f"\nConfusion Matrix:")
    print(confusion_matrix)
    
    return {
        'accuracy': accuracy,
        'predictions': predictions,
        'probabilities': probabilities,
        'confusion_matrix': confusion_matrix,
        'class_accuracies': class_accuracies
    }


def predict_single(model, x):
    """
    Make prediction on a single sample.
    
    Args:
        model: trained MLP model
        x: single input sample (1D array)
    
    Returns:
        predicted_class: predicted class index
        probabilities: class probabilities
    """
    # Reshape to batch of 1
    if len(x.shape) == 1:
        x = x.reshape(1, -1)
    
    predictions, probabilities = predict(model, x, batch_size=1)
    return predictions[0], probabilities[0]


def visualize_correct_and_wrong_samples(X_test, y_test, predictions, num_samples=64, use_all_samples=False):
    """
    Display a grid of correct and wrong predictions.
    
    Args:
        X_test: test input data
        y_test: true labels
        predictions: predicted labels
        num_samples: number of samples to display (will be split between correct/wrong if use_all_samples=False)
        use_all_samples: if True, display all samples in X_test (up to num_samples), otherwise split 50/50
    """
    # Determine image dimensions from input size
    input_size = X_test.shape[1]
    if input_size == 784:
        img_size = 28  # MNIST
        is_color = False
    elif input_size == 1024:
        img_size = 32  # CIFAR-10
        is_color = False  # Assuming grayscale CIFAR-10
    elif input_size == 3072:
        img_size = 32  # CIFAR-10 color (3 channels)
        is_color = True
    else:
        # Try to infer from input size (assume square images)
        img_size = int(np.sqrt(input_size))
        is_color = False
    
    if use_all_samples:
        # Display all samples provided (up to num_samples)
        total_samples = min(len(X_test), num_samples)
        selected_indices = list(range(total_samples))
        correct_count = np.sum(predictions[:total_samples] == y_test[:total_samples])
        wrong_count = total_samples - correct_count
    else:
        # Separate correct and wrong predictions and split 50/50
        correct_indices = np.where(predictions == y_test)[0]
        wrong_indices = np.where(predictions != y_test)[0]
        
        num_correct = min(num_samples // 2, len(correct_indices))
        num_wrong = min(num_samples // 2, len(wrong_indices))
        
        if num_correct > 0:
            selected_correct = np.random.choice(correct_indices, num_correct, replace=False)
        else:
            selected_correct = []
        
        if num_wrong > 0:
            selected_wrong = np.random.choice(wrong_indices, num_wrong, replace=False)
        else:
            selected_wrong = []
        
        selected_indices = list(selected_correct) + list(selected_wrong)
        total_samples = len(selected_indices)
        correct_count = len(selected_correct)
        wrong_count = len(selected_wrong)
    
    if total_samples == 0:
        print("No samples to display!")
        return
    
    # Calculate grid dimensions
    cols = 8
    rows = int(np.ceil(total_samples / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 2))
    if total_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Display all selected samples
    for sample_idx, idx in enumerate(selected_indices):
        if sample_idx >= len(axes):
            break
        ax = axes[sample_idx]
        
        if is_color:
            img = X_test[idx].reshape(3, img_size, img_size).transpose(1, 2, 0)
            # Normalize to [0, 1] for display (handle both normalized and unnormalized data)
            if img.max() > 1.0 or img.min() < 0.0:
                img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            ax.imshow(np.clip(img, 0, 1))
        else:
            img = X_test[idx].reshape(img_size, img_size)
            # Normalize to [0, 1] for display (handle both normalized and unnormalized data)
            if img.max() > 1.0 or img.min() < 0.0:
                img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            ax.imshow(np.clip(img, 0, 1), cmap='gray')
        
        # Determine if prediction is correct
        is_correct = predictions[idx] == y_test[idx]
        if is_correct:
            ax.set_title(f'✓ True: {y_test[idx]}, Pred: {predictions[idx]}', 
                        fontsize=9, color='green', fontweight='bold')
        else:
            ax.set_title(f'✗ True: {y_test[idx]}, Pred: {predictions[idx]}', 
                        fontsize=9, color='red', fontweight='bold')
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(len(selected_indices), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'Correct (Green) and Wrong (Red) Predictions\n'
                f'Showing {correct_count} correct and {wrong_count} wrong samples (Total: {total_samples})', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Load configuration from config.yaml
    print("="*70)
    config = load_config('config.yaml')
    
    # Extract configuration values
    dataset_config = config.get_dataset_config()
    prediction_config = config.get_prediction_config()
    
    DATASET_NAME = dataset_config['name']
    NUM_DISPLAY_SAMPLES = prediction_config['num_display_samples']
    PRED_BATCH_SIZE = prediction_config['pred_batch_size']
    
    print(f"\nConfiguration loaded:")
    print(f"  - Dataset: {DATASET_NAME}")
    print(f"  - Display samples: {NUM_DISPLAY_SAMPLES}")
    print(f"  - Prediction batch size: {PRED_BATCH_SIZE}")
    print("="*70 + "\n")
    
    # Get script directory and locate latest checkpoint
    script_dir = os.path.dirname(os.path.abspath(__file__))
    latest_dir = os.path.join(script_dir, 'outputs', 'latest')
    checkpoint_path = os.path.join(latest_dir, 'checkpoint_best_val_acc.pth')
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}\n"
            "Please train a model first using training.py"
        )
    
    print(f"Loading model from: {checkpoint_path}")
    model, checkpoint = load_model_from_checkpoint(checkpoint_path)
    
    # Get trained dataset from checkpoint
    trained_dataset = checkpoint['hyperparameters'].get('dataset_name', 'unknown')
    
    print(f"Model loaded successfully!")
    print(f"  - Trained on dataset: {trained_dataset}")
    print(f"  - Best Validation Accuracy: {checkpoint['best_val_acc']:.4f}")
    print(f"  - Best Epoch: {checkpoint['best_epoch']}")
    print(f"  - Architecture: {checkpoint['hyperparameters']['hidden_sizes']}")
    print(f"  - Activation: {checkpoint['hyperparameters']['activation']}")
    
    # Verify dataset consistency
    if trained_dataset != DATASET_NAME:
        print(f"\n⚠ WARNING: Model was trained on '{trained_dataset}' but config specifies '{DATASET_NAME}'")
        print(f"  Predictions may be incorrect if datasets don't match!")
    else:
        print(f"\n✓ Dataset consistency verified: {DATASET_NAME}")
    print()
    
    # Load prediction data from separate folder (data never seen by model during training)
    prediction_data_dir = os.path.join(script_dir, 'prediction_data')
    pred_data_path = os.path.join(prediction_data_dir, 'X_pred.npy')
    pred_labels_path = os.path.join(prediction_data_dir, 'y_pred.npy')
    norm_stats_path = os.path.join(prediction_data_dir, 'normalization_stats.pkl')
    metadata_path = os.path.join(prediction_data_dir, 'metadata.pkl')
    
    # Check if prediction data exists
    if not os.path.exists(pred_data_path) or not os.path.exists(pred_labels_path):
        raise FileNotFoundError(
            f"Prediction data not found in {prediction_data_dir}\n"
            "Please train a model first using training.py to generate prediction data."
        )
    
    print("Loading prediction data (never seen by model during training)...")
    X_pred_orig = np.load(pred_data_path)
    y_pred = np.load(pred_labels_path)
    print(f"Prediction data loaded: {X_pred_orig.shape}, Labels: {y_pred.shape}")
    
    # Load normalization stats (prefer from prediction_data folder, fallback to checkpoint)
    norm_stats = None
    use_mean_std = checkpoint['hyperparameters'].get('use_mean_std_normalization', True)
    
    if os.path.exists(norm_stats_path):
        print(f"Loading normalization statistics from prediction_data folder...")
        with open(norm_stats_path, 'rb') as f:
            norm_stats = pickle.load(f)
    else:
        # Fallback to checkpoint normalization stats
        norm_stats = checkpoint.get('normalization_stats', None)
        print(f"Using normalization statistics from checkpoint...")
    
    # Normalize prediction data using EXACT same statistics from training
    if norm_stats is not None and use_mean_std and 'mean' in norm_stats and 'std' in norm_stats:
        # Use the exact same mean and std from training
        print(f"Normalizing prediction data using saved statistics from training...")
        mean = norm_stats['mean']
        std = norm_stats['std']
        print(f"  Mean: {mean.mean():.4f}, Std: {std.mean():.4f}")
        
        # Normalize using saved statistics
        X_pred = (X_pred_orig - mean) / std
    elif not use_mean_std:
        # Simple [0, 1] normalization
        print(f"Normalizing prediction data to [0, 1] range...")
        X_pred = X_pred_orig / 255.0
    else:
        # Fallback: recompute normalization (shouldn't happen if training was done correctly)
        print(f"\nWarning: No saved normalization stats found. Recomputing...")
        print(f"Normalizing data (use_mean_std={use_mean_std})...")
        # For prediction data, we need to use training stats, so we'll use checkpoint stats
        if checkpoint.get('normalization_stats') is not None:
            mean = checkpoint['normalization_stats']['mean']
            std = checkpoint['normalization_stats']['std']
            X_pred = (X_pred_orig - mean) / std
        else:
            X_pred = X_pred_orig / 255.0
    
    print(f"Prediction data size: {len(X_pred)}")
    print(f"Note: This data was NEVER seen by the model during training!\n")
    
    # Select random images from prediction data for prediction and display
    np.random.seed(None)  # Use current time for true randomness
    num_samples_to_predict = min(NUM_DISPLAY_SAMPLES, len(X_pred))
    random_indices = np.random.choice(len(X_pred), num_samples_to_predict, replace=False)
    
    # Get predictions for random samples
    X_pred_random = X_pred[random_indices]
    y_pred_random = y_pred[random_indices]
    X_pred_orig_random = X_pred_orig[random_indices]
    
    print("="*50)
    print(f"Predicting on {len(random_indices)} random samples from prediction data...")
    predictions_random, probabilities_random = predict(model, X_pred_random, batch_size=PRED_BATCH_SIZE)
    
    # Print predictions for each sample
    for i in range(len(random_indices)):
        true_label = y_pred_random[i]
        pred_label = predictions_random[i]
        confidence = probabilities_random[i][pred_label]
        status = "✓" if true_label == pred_label else "✗"
        print(f"Sample {i+1}: {status} True={true_label}, Predicted={pred_label}, Confidence={confidence:.4f} ({confidence*100:.2f}%)")
    
    # Calculate accuracy on these random samples
    accuracy = np.mean(predictions_random == y_pred_random)
    print(f"\nAccuracy on {len(random_indices)} random prediction samples: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Display the random samples with their predictions
    print("\n" + "="*50)
    print(f"Displaying {len(random_indices)} random prediction samples...")
    visualize_correct_and_wrong_samples(X_pred_orig_random, y_pred_random, predictions_random, 
                                       num_samples=len(random_indices), use_all_samples=True)

