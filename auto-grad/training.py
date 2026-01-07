"""
Training Script
Trains a neural network using the custom autograd engine
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
import time
import pickle
import csv
import json
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
from autograd import Array, relu, tanh, sigmoid, cross_entropy_loss
from data_downloader import load_dataset
from gradient_monitor import GradientMonitor
from config_loader import load_config

# Try to import yaml, fallback to json
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


class LinearLayer:
    """Fully connected (linear) layer."""
    
    def __init__(self, in_features, out_features, activation='relu'):
        """
        Initialize linear layer with appropriate weight initialization.
        
        Args:
            in_features: input feature size
            out_features: output feature size
            activation: activation function name ('relu', 'tanh', 'sigmoid')
                       Used to determine initialization scheme
        """
        # Use He initialization for ReLU, Xavier for tanh/sigmoid
        if activation.lower() == 'relu':
            # He initialization: scale = sqrt(2.0 / in_features)
            scale = np.sqrt(2.0 / in_features)
        else:
            # Xavier/Glorot initialization: scale = sqrt(2.0 / (in_features + out_features))
            scale = np.sqrt(2.0 / (in_features + out_features))
        
        self.weights = Array(
            np.random.randn(in_features, out_features).astype(np.float32) * scale,
            requires_grad=True
        )
        self.bias = Array(
            np.zeros((1, out_features), dtype=np.float32),
            requires_grad=True
        )
    
    def __call__(self, x):
        return x @ self.weights + self.bias


class MLP:
    """Multi-layer perceptron with configurable activation."""
    
    def __init__(self, input_size, hidden_sizes, num_classes, activation='relu'):
        """
        Initialize MLP.
        
        Args:
            input_size: size of input features
            hidden_sizes: list of hidden layer sizes (at least 3, each >= 128)
            num_classes: number of output classes
            activation: 'relu', 'tanh', or 'sigmoid'
        """
        self.activation_fn = {'relu': relu, 'tanh': tanh, 'sigmoid': sigmoid}[activation]
        self.activation_name = activation
        
        # Build layers
        sizes = [input_size] + hidden_sizes + [num_classes]
        self.layers = []
        for i in range(len(sizes) - 1):
            # Pass activation for proper weight initialization
            # Use specified activation for hidden layers, 'tanh' (Xavier) for output layer
            # Output layer doesn't use activation, but Xavier init is more conservative
            layer_activation = activation if i < len(sizes) - 2 else 'tanh'
            self.layers.append(LinearLayer(sizes[i], sizes[i + 1], activation=layer_activation))
    
    def __call__(self, x):
        """Forward pass."""
        x = Array(x, requires_grad=False)
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = self.activation_fn(x)
        # Last layer (no activation)
        x = self.layers[-1](x)
        return x
    
    def parameters(self):
        """Get all trainable parameters."""
        params = []
        for layer in self.layers:
            params.append(layer.weights)
            params.append(layer.bias)
        return params
    
    def zero_grad(self):
        """Reset all gradients."""
        for param in self.parameters():
            param.zero_grad()


def sgd_momentum_update(params, learning_rate, momentum=0.9, momentum_buffers=None):
    """
    Update parameters using SGD with momentum.
    
    Args:
        params: list of Arrays to update
        learning_rate: learning rate
        momentum: momentum coefficient
        momentum_buffers: dictionary storing velocity for each parameter
    """
    if momentum_buffers is None:
        momentum_buffers = {}
    
    for param in params:
        if param.grad is None:
            continue
        
        # Initialize velocity if needed
        param_id = id(param)
        if param_id not in momentum_buffers:
            momentum_buffers[param_id] = np.zeros_like(param.data)
        
        # Update velocity
        momentum_buffers[param_id] = momentum * momentum_buffers[param_id] - learning_rate * param.grad
        
        # Update parameter
        param.data += momentum_buffers[param_id]
    
    return momentum_buffers


def train_epoch(model, X_batch, y_batch, learning_rate, momentum_buffers, momentum=0.9, gradient_monitor=None, epoch=0, batch_idx=0, capture_histogram=False):
    """Train for one batch."""
    model.zero_grad()
    
    # Forward pass
    logits = model(X_batch)
    loss = cross_entropy_loss(logits, y_batch)
    
    # Backward pass
    loss.backward()
    
    # Capture gradients after backward pass (before optimizer step)
    if gradient_monitor is not None:
        gradient_monitor.capture_gradients(epoch=epoch, capture_histogram=capture_histogram)
    
    # Update parameters
    momentum_buffers = sgd_momentum_update(
        model.parameters(), learning_rate, momentum, momentum_buffers
    )
    
    return loss.item(), momentum_buffers


def evaluate(model, X, y, batch_size=1000):
    """Evaluate model on dataset."""
    model.zero_grad()
    correct = 0
    total = 0
    total_loss = 0.0
    num_batches = 0
    
    for i in range(0, len(X), batch_size):
        X_batch = X[i:i+batch_size]
        y_batch = y[i:i+batch_size]
        
        logits = model(X_batch)
        predictions = np.argmax(logits.data, axis=1)
        correct += np.sum(predictions == y_batch)
        total += len(y_batch)
        
        loss = cross_entropy_loss(logits, y_batch)
        total_loss += loss.item()
        num_batches += 1
    
    accuracy = correct / total
    avg_loss = total_loss / num_batches
    return accuracy, avg_loss


def get_predictions_and_logits(model, X, batch_size=1000):
    """Get predictions and logits from model."""
    all_predictions = []
    all_logits = []
    
    for i in range(0, len(X), batch_size):
        X_batch = X[i:i+batch_size]
        logits = model(X_batch)
        predictions = np.argmax(logits.data, axis=1)
        all_predictions.append(predictions)
        all_logits.append(logits.data)
    
    return np.concatenate(all_predictions), np.concatenate(all_logits)


def create_output_structure():
    """Create outputs folder structure with latest and history folders."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outputs_dir = os.path.join(script_dir, 'outputs')
    history_dir = os.path.join(outputs_dir, 'history')
    latest_dir = os.path.join(outputs_dir, 'latest')
    
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(history_dir, exist_ok=True)
    os.makedirs(latest_dir, exist_ok=True)
    
    # Get run number based on existing history folders
    existing_runs = [d for d in os.listdir(history_dir) if os.path.isdir(os.path.join(history_dir, d))] if os.path.exists(history_dir) else []
    run_number = len(existing_runs) + 1
    
    # Create timestamped folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_folder = f"run_{run_number:04d}_{timestamp}"
    run_dir = os.path.join(history_dir, run_folder)
    os.makedirs(run_dir, exist_ok=True)
    
    return run_dir, latest_dir, run_number




def train(model, X_train, y_train, X_val, y_val, X_test, y_test,
          num_epochs=30, batch_size=128, learning_rate=0.01, momentum=0.9,
          capture_graph=False, graph_capture_sample=None, gradient_monitor=None, 
          histogram_capture_epochs='auto'):
    """
    Train the model using pure SGD with momentum.
    
    Returns:
        Dictionary with training history
    """
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    learning_rates = []
    
    momentum_buffers = {}
    graph_captured = False
    sample_logits = None
    
    # Determine which epochs to capture gradient histograms
    if histogram_capture_epochs == 'auto' or histogram_capture_epochs is None:
        # Default: beginning, middle, end
        histogram_epochs = set([0, num_epochs // 2, num_epochs - 1])
    elif isinstance(histogram_capture_epochs, (list, tuple)):
        histogram_epochs = set(histogram_capture_epochs)
    else:
        histogram_epochs = set([0, num_epochs // 2, num_epochs - 1])
    
    print(f"Starting training for {num_epochs} epochs...")
    print(f"Model: MLP with {model.activation_name} activation")
    print(f"Batch size: {batch_size}, Initial Learning Rate: {learning_rate}, Momentum: {momentum}")
    print(f"Optimizer: SGD with Momentum + Step Decay LR Schedule (decay by 0.5 every 10 epochs)")
    if gradient_monitor is not None:
        print(f"Gradient monitoring enabled. Capturing histograms at epochs: {sorted(histogram_epochs)}")
    
    for epoch in range(num_epochs):
        # Step Decay Learning Rate Schedule
        # Reduces learning rate by factor of 0.5 every 10 epochs
        # This is a simple and reliable schedule used widely in practice
        if epoch < 10:
            current_lr = learning_rate
        elif epoch < 20:
            current_lr = learning_rate * 0.5
        else:
            current_lr = learning_rate * 0.25
        
        learning_rates.append(current_lr)
        
        # Shuffle training data
        indices = np.random.permutation(len(X_train))
        X_train_shuffled = X_train[indices]
        y_train_shuffled = y_train[indices]
        
        epoch_losses = []
        
        # Train on batches
        batch_idx = 0
        for i in range(0, len(X_train), batch_size):
            X_batch = X_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]
            
            # Capture graph on first forward pass of first batch
            if capture_graph and epoch == 0 and i == 0 and not graph_captured:
                if graph_capture_sample is not None:
                    # Use provided sample, ensure it's 2D
                    sample_batch = graph_capture_sample
                    if len(sample_batch.shape) == 1:
                        sample_batch = sample_batch.reshape(1, -1)
                else:
                    # Use first batch
                    sample_batch = X_batch[:1]  # Just one sample
                
                # Forward pass to build graph
                try:
                    sample_logits = model(sample_batch)
                    # Don't do backward pass for graph capture, just forward
                    graph_captured = True
                except Exception as e:
                    print(f"Warning: Could not capture graph during forward pass: {e}")
                    sample_logits = None
                    graph_captured = False
            
            # Determine if we should capture histogram (only first batch of selected epochs)
            capture_histogram = (epoch in histogram_epochs and batch_idx == 0)
            
            loss, momentum_buffers = train_epoch(
                model, X_batch, y_batch, current_lr, momentum_buffers, momentum,
                gradient_monitor=gradient_monitor, epoch=epoch, batch_idx=batch_idx,
                capture_histogram=capture_histogram
            )
            epoch_losses.append(loss)
            batch_idx += 1
        
        # Evaluate
        train_acc, train_loss = evaluate(model, X_train, y_train, batch_size=1000)
        val_acc, val_loss = evaluate(model, X_val, y_val, batch_size=1000)
        
        train_losses.append(np.mean(epoch_losses))
        train_accuracies.append(train_acc)
        test_losses.append(val_loss)  # Using validation loss/acc during training
        test_accuracies.append(val_acc)
        
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, LR: {current_lr:.6f}")
    
    return {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_losses': test_losses,  # Actually validation losses
        'test_accuracies': test_accuracies,  # Actually validation accuracies
        'learning_rates': learning_rates,
        'graph_sample_logits': sample_logits if graph_captured else None
    }


def plot_training_curves(history, save_path='training_curves.png'):
    """Plot training and test loss/accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_losses'], label='Train Loss', marker='o')
    ax1.plot(epochs, history['test_losses'], label='Test Loss', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_accuracies'], label='Train Accuracy', marker='o')
    ax2.plot(epochs, history['test_accuracies'], label='Test Accuracy', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training curves saved to {save_path}")


def visualize_learned_features(model, X_test, y_test, save_dir, input_size=784, num_samples=10):
    """
    Visualize what features each layer has learned.
    
    This generates:
    1. Weight visualizations for each layer
    2. Activation patterns for sample inputs through each layer
    
    Args:
        model: trained model
        X_test: test data samples
        y_test: test labels
        save_dir: directory to save visualizations
        input_size: input dimension (784 for MNIST)
        num_samples: number of sample inputs to show activations for
    """
    print("\nGenerating learned feature visualizations...")
    
    # Determine image dimensions from input size
    if input_size == 784:
        img_h, img_w = 28, 28  # MNIST
    elif input_size == 1024:
        img_h, img_w = 32, 32  # CIFAR-10
    else:
        img_h = img_w = int(np.sqrt(input_size))
    
    num_layers = len(model.layers)
    
    # ========================================================================
    # PART 1: Weight Visualizations (What patterns each neuron looks for)
    # ========================================================================
    print("  - Generating weight visualizations for each layer...")
    
    fig = plt.figure(figsize=(20, 4 * num_layers))
    gs = fig.add_gridspec(num_layers, 1, hspace=0.4)
    
    for layer_idx, layer in enumerate(model.layers):
        weights = layer.weights.data  # Shape: (in_features, out_features)
        
        ax = fig.add_subplot(gs[layer_idx, 0])
        
        # For the first layer, we can visualize weights as images
        if layer_idx == 0:
            # Each column is a neuron's weights, reshape to image
            num_neurons_to_show = min(64, weights.shape[1])
            grid_size = int(np.ceil(np.sqrt(num_neurons_to_show)))
            
            # Create a grid of weight visualizations
            weight_grid = np.zeros((grid_size * img_h, grid_size * img_w))
            
            for i in range(num_neurons_to_show):
                row = i // grid_size
                col = i % grid_size
                
                # Get weights for this neuron and reshape to image
                neuron_weights = weights[:, i].reshape(img_h, img_w)
                
                # Normalize for visualization
                w_min, w_max = neuron_weights.min(), neuron_weights.max()
                if w_max - w_min > 1e-8:
                    neuron_weights = (neuron_weights - w_min) / (w_max - w_min)
                
                weight_grid[row*img_h:(row+1)*img_h, col*img_w:(col+1)*img_w] = neuron_weights
            
            ax.imshow(weight_grid, cmap='RdBu_r', aspect='auto')
            ax.set_title(f'Layer {layer_idx + 1} Learned Features (First {num_neurons_to_show} neurons)\n'
                        f'Shape: {weights.shape[0]} inputs → {weights.shape[1]} outputs\n'
                        f'Each cell shows what pattern that neuron detects', 
                        fontsize=12, fontweight='bold')
        else:
            # For later layers, show weight statistics as heatmap
            num_neurons_to_show = min(128, weights.shape[1])
            num_inputs_to_show = min(256, weights.shape[0])
            
            # Sample subset of weights
            weight_subset = weights[:num_inputs_to_show, :num_neurons_to_show]
            
            # Normalize each column (neuron) independently for better visualization
            weight_normalized = np.zeros_like(weight_subset)
            for i in range(weight_subset.shape[1]):
                col = weight_subset[:, i]
                w_min, w_max = col.min(), col.max()
                if w_max - w_min > 1e-8:
                    weight_normalized[:, i] = (col - w_min) / (w_max - w_min)
            
            im = ax.imshow(weight_normalized.T, cmap='RdBu_r', aspect='auto', interpolation='nearest')
            ax.set_title(f'Layer {layer_idx + 1} Weight Patterns (Subset: {num_neurons_to_show} neurons)\n'
                        f'Shape: {weights.shape[0]} inputs → {weights.shape[1]} outputs\n'
                        f'Each row = one neuron\'s connection weights', 
                        fontsize=12, fontweight='bold')
            ax.set_xlabel('Input Features (from previous layer)', fontsize=10)
            ax.set_ylabel('Output Neurons', fontsize=10)
            plt.colorbar(im, ax=ax, label='Normalized Weight Value')
        
        ax.axis('off') if layer_idx == 0 else None
    
    plt.suptitle('Learned Weight Features in Each Layer', fontsize=16, fontweight='bold', y=0.995)
    weight_path = os.path.join(save_dir, 'learned_features_weights.png')
    plt.savefig(weight_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Weight visualizations saved to {weight_path}")
    
    # ========================================================================
    # PART 2: Activation Visualizations (How neurons respond to real inputs)
    # ========================================================================
    print("  - Generating activation visualizations for sample inputs...")
    
    # Select diverse samples (one from each class if possible)
    sample_indices = []
    classes_seen = set()
    for i in range(len(y_test)):
        if y_test[i] not in classes_seen:
            sample_indices.append(i)
            classes_seen.add(y_test[i])
        if len(sample_indices) >= num_samples:
            break
    
    # If we don't have enough unique classes, add random samples
    while len(sample_indices) < num_samples:
        idx = np.random.randint(len(y_test))
        if idx not in sample_indices:
            sample_indices.append(idx)
    
    X_samples = X_test[sample_indices[:num_samples]]
    y_samples = y_test[sample_indices[:num_samples]]
    
    # Forward pass through network, capturing activations at each layer
    activations = []
    x = Array(X_samples, requires_grad=False)
    
    for layer_idx, layer in enumerate(model.layers):
        x = layer(x)
        if layer_idx < len(model.layers) - 1:  # Apply activation to all but last layer
            x = model.activation_fn(x)
        activations.append(x.data.copy())
    
    # Create activation visualization
    fig = plt.figure(figsize=(20, 4 * (num_layers + 1)))
    gs = fig.add_gridspec(num_layers + 1, 1, hspace=0.4)
    
    # Show input images
    ax_input = fig.add_subplot(gs[0, 0])
    input_grid = np.zeros((img_h, img_w * num_samples))
    for i in range(num_samples):
        input_img = X_samples[i].reshape(img_h, img_w)
        input_grid[:, i*img_w:(i+1)*img_w] = input_img
    
    ax_input.imshow(input_grid, cmap='gray', aspect='auto')
    ax_input.set_title(f'Input Images (Labels: {y_samples})', fontsize=12, fontweight='bold')
    ax_input.axis('off')
    
    # Show activations for each layer
    for layer_idx, layer_activations in enumerate(activations):
        ax = fig.add_subplot(gs[layer_idx + 1, 0])
        
        # layer_activations shape: (num_samples, num_neurons)
        num_neurons = layer_activations.shape[1]
        num_neurons_to_show = min(256, num_neurons)
        
        # Transpose so samples are columns and neurons are rows
        activation_subset = layer_activations[:, :num_neurons_to_show].T
        
        # Normalize each row (neuron) for better visualization
        activation_normalized = np.zeros_like(activation_subset)
        for i in range(activation_subset.shape[0]):
            row = activation_subset[i, :]
            r_min, r_max = row.min(), row.max()
            if r_max - r_min > 1e-8:
                activation_normalized[i, :] = (row - r_min) / (r_max - r_min)
            else:
                activation_normalized[i, :] = row
        
        im = ax.imshow(activation_normalized, cmap='viridis', aspect='auto', interpolation='nearest')
        
        is_output_layer = (layer_idx == len(activations) - 1)
        layer_type = "Output" if is_output_layer else "Hidden"
        
        ax.set_title(f'Layer {layer_idx + 1} Activations ({layer_type}, {num_neurons} neurons)\n'
                    f'Showing first {num_neurons_to_show} neurons for {num_samples} input samples\n'
                    f'Bright = high activation (neuron responds strongly)',
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Input Samples', fontsize=10)
        ax.set_ylabel('Neurons', fontsize=10)
        ax.set_xticks(range(num_samples))
        ax.set_xticklabels([f'{i}\n({y_samples[i]})' for i in range(num_samples)], fontsize=8)
        
        plt.colorbar(im, ax=ax, label='Normalized Activation')
        
        # Add activation statistics
        mean_act = layer_activations.mean()
        std_act = layer_activations.std()
        max_act = layer_activations.max()
        sparsity = (layer_activations == 0).mean() * 100
        
        stats_text = f'Mean: {mean_act:.3f} | Std: {std_act:.3f} | Max: {max_act:.3f} | Sparsity: {sparsity:.1f}%'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('Layer Activations for Sample Inputs\n(How each layer responds to different digit images)', 
                fontsize=16, fontweight='bold', y=0.998)
    activation_path = os.path.join(save_dir, 'learned_features_activations.png')
    plt.savefig(activation_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Activation visualizations saved to {activation_path}")
    
    # ========================================================================
    # PART 3: Feature Statistics Summary
    # ========================================================================
    print("  - Generating feature statistics summary...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Weight magnitudes per layer
    ax1 = axes[0, 0]
    weight_means = []
    weight_stds = []
    layer_names = []
    
    for layer_idx, layer in enumerate(model.layers):
        weights = layer.weights.data
        weight_means.append(np.abs(weights).mean())
        weight_stds.append(weights.std())
        layer_names.append(f'L{layer_idx+1}')
    
    x_pos = np.arange(len(layer_names))
    ax1.bar(x_pos, weight_means, yerr=weight_stds, alpha=0.7, capsize=5, color='steelblue')
    ax1.set_xlabel('Layer', fontsize=11)
    ax1.set_ylabel('Mean Absolute Weight', fontsize=11)
    ax1.set_title('Weight Magnitudes per Layer', fontsize=12, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(layer_names)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Activation magnitudes per layer (using full test set sample)
    ax2 = axes[0, 1]
    activation_means = []
    activation_stds = []
    
    # Use a batch from test set
    test_batch = X_test[:1000]
    x_batch = Array(test_batch, requires_grad=False)
    
    for layer_idx, layer in enumerate(model.layers):
        x_batch = layer(x_batch)
        if layer_idx < len(model.layers) - 1:
            x_batch = model.activation_fn(x_batch)
        activation_means.append(x_batch.data.mean())
        activation_stds.append(x_batch.data.std())
    
    ax2.bar(x_pos, activation_means, yerr=activation_stds, alpha=0.7, capsize=5, color='coral')
    ax2.set_xlabel('Layer', fontsize=11)
    ax2.set_ylabel('Mean Activation', fontsize=11)
    ax2.set_title('Activation Magnitudes per Layer', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(layer_names)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Sparsity per layer (percentage of zero activations with ReLU)
    ax3 = axes[1, 0]
    sparsity_percentages = []
    
    x_batch = Array(test_batch, requires_grad=False)
    for layer_idx, layer in enumerate(model.layers):
        x_batch = layer(x_batch)
        if layer_idx < len(model.layers) - 1:
            x_batch = model.activation_fn(x_batch)
        sparsity = (x_batch.data == 0).mean() * 100
        sparsity_percentages.append(sparsity)
    
    ax3.bar(x_pos, sparsity_percentages, alpha=0.7, color='mediumseagreen')
    ax3.set_xlabel('Layer', fontsize=11)
    ax3.set_ylabel('Sparsity (%)', fontsize=11)
    ax3.set_title(f'Activation Sparsity per Layer ({model.activation_name.upper()})', 
                 fontsize=12, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(layer_names)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Number of neurons per layer
    ax4 = axes[1, 1]
    neuron_counts = [layer.weights.data.shape[1] for layer in model.layers]
    
    ax4.bar(x_pos, neuron_counts, alpha=0.7, color='mediumpurple')
    ax4.set_xlabel('Layer', fontsize=11)
    ax4.set_ylabel('Number of Neurons', fontsize=11)
    ax4.set_title('Network Architecture', fontsize=12, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(layer_names)
    ax4.grid(True, alpha=0.3)
    
    # Add neuron count labels on bars
    for i, count in enumerate(neuron_counts):
        ax4.text(i, count, str(count), ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.suptitle('Feature Learning Statistics Summary', fontsize=16, fontweight='bold')
    plt.tight_layout()
    stats_path = os.path.join(save_dir, 'learned_features_statistics.png')
    plt.savefig(stats_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Feature statistics saved to {stats_path}")
    
    print("  ✓ Feature visualization complete!\n")


def generate_all_outputs(model, history, X_train, y_train, X_test, y_test, 
                         run_dir, latest_dir, hyperparameters, random_seed, total_time, norm_stats=None, gradient_monitor=None, tsne_max_samples=5000):
    """Generate all required output files and visualizations."""
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # 1. Train/Val Loss vs Epoch
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_losses'], label='Train Loss', marker='o', linewidth=2)
    plt.plot(epochs, history['test_losses'], label='Validation Loss', marker='s', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Train and Validation Loss vs Epoch', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(run_dir, 'train_val_loss_vs_epoch.png')
    plt.savefig(loss_path, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copy(loss_path, os.path.join(latest_dir, 'train_val_loss_vs_epoch.png'))
    
    # 2. Train/Val Accuracy vs Epoch
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_accuracies'], label='Train Accuracy', marker='o', linewidth=2)
    plt.plot(epochs, history['test_accuracies'], label='Validation Accuracy', marker='s', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Train and Validation Accuracy vs Epoch', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    acc_path = os.path.join(run_dir, 'train_val_accuracy_vs_epoch.png')
    plt.savefig(acc_path, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copy(acc_path, os.path.join(latest_dir, 'train_val_accuracy_vs_epoch.png'))
    
    # 3. Loss/Accuracy History CSV
    csv_path = os.path.join(run_dir, 'loss_accuracy_history.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Train_Accuracy', 'Val_Loss', 'Val_Accuracy'])
        for i, epoch in enumerate(epochs):
            writer.writerow([
                epoch,
                history['train_losses'][i],
                history['train_accuracies'][i],
                history['test_losses'][i],
                history['test_accuracies'][i]
            ])
    shutil.copy(csv_path, os.path.join(latest_dir, 'loss_accuracy_history.csv'))
    
    # 4. Learning Rate vs Epoch
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['learning_rates'], marker='o', linewidth=2, color='green')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.title('Learning Rate vs Epoch', fontsize=14, fontweight='bold')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    lr_path = os.path.join(run_dir, 'learning_rate_vs_epoch.png')
    plt.savefig(lr_path, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copy(lr_path, os.path.join(latest_dir, 'learning_rate_vs_epoch.png'))
    
    # 5. Get predictions for confusion matrix and other metrics
    test_predictions, test_logits = get_predictions_and_logits(model, X_test, batch_size=1000)
    
    # 6. Confusion Matrix (Normalized)
    cm = confusion_matrix(y_test, test_predictions)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    num_classes = len(np.unique(y_test))
    plt.figure(figsize=(12, 10))
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    
    # Add text annotations
    thresh = cm_normalized.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, f'{cm_normalized[i, j]:.3f}',
                    horizontalalignment="center",
                    color="white" if cm_normalized[i, j] > thresh else "black")
    
    plt.tight_layout()
    cm_path = os.path.join(run_dir, 'confusion_matrix_normalized.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copy(cm_path, os.path.join(latest_dir, 'confusion_matrix_normalized.png'))
    
    # 7. Classification Report
    class_names = [str(i) for i in range(num_classes)]
    report = classification_report(y_test, test_predictions, target_names=class_names)
    report_path = os.path.join(run_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    shutil.copy(report_path, os.path.join(latest_dir, 'classification_report.txt'))
    
    # 8. Per-class Metrics CSV
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_test, test_predictions, average=None)
    per_class_path = os.path.join(run_dir, 'per_class_metrics.csv')
    with open(per_class_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Class', 'Precision', 'Recall', 'F1-Score', 'Support'])
        for i in range(num_classes):
            writer.writerow([i, precision[i], recall[i], f1[i], support[i]])
    shutil.copy(per_class_path, os.path.join(latest_dir, 'per_class_metrics.csv'))
    
    # 9. t-SNE Visualization (using a subset for speed)
    print("Computing t-SNE embeddings...")
    subset_size = min(tsne_max_samples, len(X_test))
    np.random.seed(42)  # Fixed seed for reproducible sample selection
    indices = np.random.choice(len(X_test), subset_size, replace=False)
    X_test_subset = X_test[indices]
    y_test_subset = y_test[indices]
    
    # Get embeddings (output of second-to-last layer)
    embeddings = []
    for i in range(0, len(X_test_subset), 1000):
        X_batch = X_test_subset[i:i+1000]
        x = Array(X_batch, requires_grad=False)
        # Forward through all layers except the last one
        for j, layer in enumerate(model.layers[:-1]):
            x = layer(x)
            # Apply activation to all hidden layers
            x = model.activation_fn(x)
        embeddings.append(x.data)
    embeddings = np.vstack(embeddings)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=y_test_subset, 
                         cmap=plt.cm.tab10, alpha=0.6, s=20)
    plt.colorbar(scatter, label='Class')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.title('t-SNE Visualization of Test Embeddings', fontsize=14, fontweight='bold')
    plt.tight_layout()
    tsne_path = os.path.join(run_dir, 'tsne_test_embeddings.png')
    plt.savefig(tsne_path, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copy(tsne_path, os.path.join(latest_dir, 'tsne_test_embeddings.png'))
    
    # 10. Generalization Gap vs Epoch
    generalization_gaps = [train_acc - test_acc for train_acc, test_acc in 
                          zip(history['train_accuracies'], history['test_accuracies'])]
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, generalization_gaps, marker='o', linewidth=2, color='red')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Generalization Gap (Train Acc - Val Acc)', fontsize=12)
    plt.title('Generalization Gap vs Epoch', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    gap_path = os.path.join(run_dir, 'generalization_gap_vs_epoch.png')
    plt.savefig(gap_path, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copy(gap_path, os.path.join(latest_dir, 'generalization_gap_vs_epoch.png'))
    
    # 11. Misclassified Samples Grid
    misclassified_indices = np.where(test_predictions != y_test)[0]
    if len(misclassified_indices) > 0:
        num_samples = min(64, len(misclassified_indices))
        selected_indices = np.random.choice(misclassified_indices, num_samples, replace=False)
        
        # Determine image dimensions from input size (784 = 28x28 for MNIST, 1024 = 32x32 for CIFAR-10)
        input_size = hyperparameters.get('input_size', X_test.shape[1])
        if input_size == 784:
            img_size = 28  # MNIST
        elif input_size == 1024:
            img_size = 32  # CIFAR-10
        else:
            # Try to infer from input size (assume square images)
            img_size = int(np.sqrt(input_size))
        
        # Reshape images back to original dimensions for visualization
        misclassified_images = X_test[selected_indices].reshape(-1, img_size, img_size)
        misclassified_true = y_test[selected_indices]
        misclassified_pred = test_predictions[selected_indices]
        
        rows = int(np.sqrt(num_samples))
        cols = int(np.ceil(num_samples / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
        axes = axes.flatten() if num_samples > 1 else [axes]
        
        # Only iterate over the actual number of samples we have
        for i in range(num_samples):
            if i < len(misclassified_images):
                axes[i].imshow(misclassified_images[i], cmap='gray')
                axes[i].set_title(f'True: {misclassified_true[i]}, Pred: {misclassified_pred[i]}', 
                                fontsize=8, color='red' if misclassified_true[i] != misclassified_pred[i] else 'green')
                axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Misclassified Samples', fontsize=16, fontweight='bold')
        plt.tight_layout()
        misclass_path = os.path.join(run_dir, 'misclassified_samples_grid.png')
        plt.savefig(misclass_path, dpi=300, bbox_inches='tight')
        plt.close()
        shutil.copy(misclass_path, os.path.join(latest_dir, 'misclassified_samples_grid.png'))
    
    # 12. Total Training Time
    time_path = os.path.join(run_dir, 'total_training_time.txt')
    with open(time_path, 'w') as f:
        f.write(f"Total Training Time: {total_time:.2f} seconds\n")
        f.write(f"Total Training Time: {total_time/60:.2f} minutes\n")
        f.write(f"Total Training Time: {total_time/3600:.2f} hours\n")
    shutil.copy(time_path, os.path.join(latest_dir, 'total_training_time.txt'))
    
    # 13. Model Size
    total_params = 0
    for param in model.parameters():
        total_params += param.data.size
    
    model_size_mb = (total_params * 4) / (1024 * 1024)  # 4 bytes per float32
    size_path = os.path.join(run_dir, 'model_size_mb.txt')
    with open(size_path, 'w') as f:
        f.write(f"Model Size: {model_size_mb:.4f} MB\n")
        f.write(f"Total Parameters: {total_params:,}\n")
    shutil.copy(size_path, os.path.join(latest_dir, 'model_size_mb.txt'))
    
    # 14. Hyperparameters YAML (or JSON if yaml not available)
    hyperparams = {
        'num_epochs': hyperparameters.get('num_epochs'),
        'batch_size': hyperparameters.get('batch_size'),
        'initial_lr': hyperparameters.get('initial_lr'),
        'momentum': hyperparameters.get('momentum'),
        'activation': hyperparameters.get('activation'),
        'hidden_sizes': hyperparameters.get('hidden_sizes'),
        'input_size': hyperparameters.get('input_size'),
        'num_classes': hyperparameters.get('num_classes')
    }
    
    if HAS_YAML:
        yaml_path = os.path.join(run_dir, 'hyperparameters.yaml')
        with open(yaml_path, 'w') as f:
            yaml.dump(hyperparams, f, default_flow_style=False, sort_keys=False)
        shutil.copy(yaml_path, os.path.join(latest_dir, 'hyperparameters.yaml'))
    else:
        # Fallback to JSON
        json_path = os.path.join(run_dir, 'hyperparameters.json')
        with open(json_path, 'w') as f:
            json.dump(hyperparams, f, indent=2)
        shutil.copy(json_path, os.path.join(latest_dir, 'hyperparameters.json'))
    
    # 15. Random Seeds
    seed_path = os.path.join(run_dir, 'random_seeds.txt')
    with open(seed_path, 'w') as f:
        f.write(f"Random Seed: {random_seed}\n")
        f.write(f"NumPy Random State: {np.random.get_state()[1][0] if len(np.random.get_state()) > 1 else 'N/A'}\n")
    shutil.copy(seed_path, os.path.join(latest_dir, 'random_seeds.txt'))
    
    # 16. Model Checkpoint (best validation accuracy)
    best_val_acc_idx = np.argmax(history['test_accuracies'])
    best_val_acc = history['test_accuracies'][best_val_acc_idx]
    
    checkpoint_path = os.path.join(run_dir, 'checkpoint_best_val_acc.pth')
    
    # Create a clean history copy without Array objects (for pickling)
    clean_history = {
        'train_losses': history['train_losses'],
        'train_accuracies': history['train_accuracies'],
        'test_losses': history['test_losses'],
        'test_accuracies': history['test_accuracies'],
        'learning_rates': history['learning_rates']
        # Exclude 'graph_sample_logits' as it contains unpicklable Array objects
    }
    
    checkpoint = {
        'model_state': {
            'layers': []
        },
        'best_val_acc': best_val_acc,
        'best_epoch': best_val_acc_idx + 1,
        'history': clean_history,
        'hyperparameters': hyperparameters,
        'normalization_stats': norm_stats  # Save normalization statistics
    }
    
    # Save model parameters
    for layer in model.layers:
        layer_state = {
            'weights': layer.weights.data.copy(),
            'bias': layer.bias.data.copy()
        }
        checkpoint['model_state']['layers'].append(layer_state)
    checkpoint['model_state']['activation'] = model.activation_name
    
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    shutil.copy(checkpoint_path, os.path.join(latest_dir, 'checkpoint_best_val_acc.pth'))
    
    # 17. Gradient Monitoring Plots (if gradient monitor was used)
    if gradient_monitor is not None:
        print("\nGenerating gradient monitoring plots...")
        gradient_monitor.save_all_plots(run_dir, prefix='')
        # Copy to latest directory
        for filename in ['gradient_norms_per_layer.png', 'gradient_histograms_per_layer.png', 
                        'gradient_histograms_overlay.png', 'gradient_flow_summary.png']:
            src = os.path.join(run_dir, filename)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(latest_dir, filename))
    
    # 18. Learned Features Visualization
    print("\nGenerating learned features visualization...")
    visualize_learned_features(
        model, X_test, y_test, run_dir, 
        input_size=hyperparameters.get('input_size', 784),
        num_samples=10
    )
    # Copy to latest directory
    for filename in ['learned_features_weights.png', 'learned_features_activations.png', 
                    'learned_features_statistics.png']:
        src = os.path.join(run_dir, filename)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(latest_dir, filename))
    
    print(f"All outputs generated in {run_dir}")
    print(f"Latest outputs updated in {latest_dir}")


def normalize_data(X_train, X_val, X_test, use_mean_std=True):
    """
    Normalize data using mean/std normalization or simple [0,1] scaling.
    
    Args:
        X_train: training data
        X_val: validation data
        X_test: test data
        use_mean_std: if True, use (x - mean) / std, else use x / 255.0
    
    Returns:
        Normalized X_train, X_val, X_test, and normalization stats
    """
    if use_mean_std:
        # Compute mean and std from training data only
        mean = X_train.mean(axis=0, keepdims=True)
        std = X_train.std(axis=0, keepdims=True)
        # Avoid division by zero
        std = np.where(std < 1e-8, 1.0, std)
        
        # Normalize all sets using training statistics
        X_train_norm = (X_train - mean) / std
        X_val_norm = (X_val - mean) / std
        X_test_norm = (X_test - mean) / std
        
        print(f"Data normalized using mean/std: mean={mean.mean():.4f}, std={std.mean():.4f}")
        return X_train_norm, X_val_norm, X_test_norm, {'mean': mean, 'std': std}
    else:
        # Simple [0, 1] normalization (assumes data is already in [0, 255])
        X_train_norm = X_train / 255.0
        X_val_norm = X_val / 255.0
        X_test_norm = X_test / 255.0
        print("Data normalized to [0, 1] range")
        return X_train_norm, X_val_norm, X_test_norm, None


if __name__ == "__main__":
    # Load configuration from config.yaml
    print("="*70)
    config = load_config('config.yaml')
    config.print_config()
    
    # Extract configuration values
    dataset_config = config.get_dataset_config()
    model_config = config.get_model_config()
    training_config = config.get_training_config()
    preprocessing_config = config.get_preprocessing_config()
    data_split_config = config.get_data_split_config()
    reproducibility_config = config.get_reproducibility_config()
    gradient_config = config.get_gradient_monitoring_config()
    output_config = config.get_output_config()
    evaluation_config = config.get_evaluation_config()
    
    # Extract individual values for convenience
    DATASET_NAME = dataset_config['name']
    HIDDEN_SIZES = model_config['hidden_sizes']
    ACTIVATION = model_config['activation']
    NUM_EPOCHS = training_config['num_epochs']
    BATCH_SIZE = training_config['batch_size']
    LEARNING_RATE = training_config['learning_rate']
    MOMENTUM = training_config['momentum']
    USE_MEAN_STD_NORMALIZATION = preprocessing_config['use_mean_std_normalization']
    RANDOM_SEED = reproducibility_config['random_seed']
    GRADIENT_MONITORING_ENABLED = gradient_config['enabled']
    HISTOGRAM_CAPTURE_EPOCHS = gradient_config['histogram_capture_epochs']
    SAVE_COMPUTATIONAL_GRAPH = output_config['save_computational_graph']
    GRAPH_MAX_DEPTH = output_config['graph_max_depth']
    GRAPH_SIMPLIFIED_DEPTH = output_config['graph_simplified_depth']
    EVAL_BATCH_SIZE = evaluation_config['eval_batch_size']
    TSNE_MAX_SAMPLES = evaluation_config['tsne_max_samples']
    
    # Set random seed for reproducibility
    if RANDOM_SEED is not None:
        np.random.seed(RANDOM_SEED)
        print(f"\n✓ Random seed set to: {RANDOM_SEED}")
    else:
        print(f"\n⚠ Random seed not set - results will vary between runs")
    
    # Create output structure
    run_dir, latest_dir, run_number = create_output_structure()
    print(f"Run #{run_number}: Output directory: {run_dir}")
    print(f"Latest outputs will be saved to: {latest_dir}\n")
    
    # Load dataset
    print(f"Loading dataset: {DATASET_NAME}...")
    X_all, y_all, X_test_orig, y_test_orig = load_dataset(DATASET_NAME)
    
    # Split training data based on config percentages
    # Using original training data
    num_samples = len(X_all)
    indices = np.random.permutation(num_samples)
    
    train_pct = data_split_config['train_percent'] / 100.0
    test_pct = data_split_config['test_percent'] / 100.0
    val_pct = data_split_config['val_percent'] / 100.0
    pred_pct = data_split_config['prediction_percent'] / 100.0
    
    train_end = int(train_pct * num_samples)
    test_end = int((train_pct + test_pct) * num_samples)
    val_end = int((train_pct + test_pct + val_pct) * num_samples)
    
    train_indices = indices[:train_end]
    test_indices = indices[train_end:test_end]
    val_indices = indices[test_end:val_end]
    pred_indices = indices[val_end:]
    
    X_train = X_all[train_indices]
    y_train = y_all[train_indices]
    X_test = X_all[test_indices]
    y_test = y_all[test_indices]
    X_val = X_all[val_indices]
    y_val = y_all[val_indices]
    X_pred = X_all[pred_indices]
    y_pred = y_all[pred_indices]
    
    print(f"Data split: Train={len(X_train)}, Test={len(X_test)}, Validation={len(X_val)}, Prediction={len(X_pred)}")
    
    # Save prediction data to separate folder (BEFORE normalization, so we can normalize later with same stats)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prediction_data_dir = os.path.join(script_dir, 'prediction_data')
    os.makedirs(prediction_data_dir, exist_ok=True)
    
    # Save prediction data (original, unnormalized)
    pred_data_path = os.path.join(prediction_data_dir, 'X_pred.npy')
    pred_labels_path = os.path.join(prediction_data_dir, 'y_pred.npy')
    np.save(pred_data_path, X_pred)
    np.save(pred_labels_path, y_pred)
    print(f"\nPrediction data saved to: {prediction_data_dir}")
    print(f"  - X_pred.npy: {X_pred.shape}")
    print(f"  - y_pred.npy: {y_pred.shape}")
    
    # Normalize data (only train, val, test - NOT prediction data)
    print("\nNormalizing data...")
    X_train, X_val, X_test, norm_stats = normalize_data(
        X_train, X_val, X_test, use_mean_std=USE_MEAN_STD_NORMALIZATION
    )
    
    # Save normalization stats and metadata to prediction_data folder for later use
    if norm_stats is not None:
        norm_stats_path = os.path.join(prediction_data_dir, 'normalization_stats.pkl')
        with open(norm_stats_path, 'wb') as f:
            pickle.dump(norm_stats, f)
        print(f"Normalization statistics saved to: {norm_stats_path}")
    
    # Save metadata (dataset name, normalization type, etc.)
    metadata = {
        'dataset': DATASET_NAME,
        'use_mean_std_normalization': USE_MEAN_STD_NORMALIZATION,
        'random_seed': RANDOM_SEED
    }
    metadata_path = os.path.join(prediction_data_dir, 'metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"Metadata saved to: {metadata_path}")
    
    # Determine input size and number of classes
    input_size = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    # Use hyperparameters from config file
    hyperparameters = {
        'dataset_name': DATASET_NAME,
        'num_epochs': NUM_EPOCHS,
        'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE,
        'momentum': MOMENTUM,
        'activation': ACTIVATION,
        'hidden_sizes': HIDDEN_SIZES,
        'input_size': input_size,
        'num_classes': num_classes,
        'use_mean_std_normalization': USE_MEAN_STD_NORMALIZATION,
        'random_seed': RANDOM_SEED,
        'initial_lr': LEARNING_RATE  # For backwards compatibility
    }
    
    # Create model
    print("\nCreating model...")
    print(f"Architecture: Input({input_size}) -> {HIDDEN_SIZES} -> Output({num_classes})")
    print(f"Activation: {ACTIVATION}")
    model = MLP(input_size, HIDDEN_SIZES, num_classes, activation=ACTIVATION.lower())
    
    # Initialize gradient monitor if enabled
    gradient_monitor = None
    if GRADIENT_MONITORING_ENABLED:
        layer_names = [f"Layer_{i+1} ({HIDDEN_SIZES[i] if i < len(HIDDEN_SIZES) else num_classes} units)" 
                       for i in range(len(model.layers))]
        gradient_monitor = GradientMonitor(model, layer_names=layer_names)
        print(f"✓ Gradient monitoring enabled for {len(model.layers)} layers")
    else:
        print(f"⚠ Gradient monitoring disabled")
    
    # Capture a sample for graph visualization
    graph_sample = X_train[:1]  # Single sample for graph visualization
    
    # Train
    print("\nStarting training...")
    start_time = time.time()
    history = train(
        model, X_train, y_train, X_val, y_val, X_test, y_test,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        momentum=MOMENTUM,
        capture_graph=SAVE_COMPUTATIONAL_GRAPH,
        graph_capture_sample=graph_sample,
        gradient_monitor=gradient_monitor,
        histogram_capture_epochs=HISTOGRAM_CAPTURE_EPOCHS
    )
    total_time = time.time() - start_time
    
    # Generate graph visualizations if captured
    graph_logits = history.get('graph_sample_logits')
    if graph_logits is not None and SAVE_COMPUTATIONAL_GRAPH:
        print("\nGenerating computational graph visualizations...")
        try:
            from visualize_graph import visualize_computational_graph
            
            # Full detailed graph
            full_graph_path = os.path.join(run_dir, 'forward_backward_graph_full.png')
            visualize_computational_graph(
                graph_logits, 
                filename=full_graph_path.replace('.png', ''),
                format='png',
                max_depth=GRAPH_MAX_DEPTH,
                figsize=(20, 14)
            )
            if os.path.exists(full_graph_path):
                shutil.copy(full_graph_path, os.path.join(latest_dir, 'forward_backward_graph_full.png'))
            
            # Simplified graph (shallower depth)
            simple_graph_path = os.path.join(run_dir, 'forward_backward_graph_simplified.png')
            visualize_computational_graph(
                graph_logits,
                filename=simple_graph_path.replace('.png', ''),
                format='png',
                max_depth=GRAPH_SIMPLIFIED_DEPTH,
                figsize=(16, 10)
            )
            if os.path.exists(simple_graph_path):
                shutil.copy(simple_graph_path, os.path.join(latest_dir, 'forward_backward_graph_simplified.png'))
            print("Graph visualizations saved.")
        except Exception as e:
            print(f"Warning: Could not generate graph visualizations: {e}")
            import traceback
            traceback.print_exc()
    elif not SAVE_COMPUTATIONAL_GRAPH:
        print("\n⚠ Computational graph visualization disabled (config: save_computational_graph=false)")
    
    # Evaluate on test set for final outputs
    test_acc, test_loss = evaluate(model, X_test, y_test, batch_size=EVAL_BATCH_SIZE)
    print(f"\nFinal Test Set Performance: Loss={test_loss:.4f}, Accuracy={test_acc:.4f}")
    
    # Generate all outputs (using validation for training curves, test for final evaluation)
    print("\nGenerating outputs...")
    generate_all_outputs(
        model, history, X_train, y_train, X_test, y_test,
        run_dir, latest_dir, hyperparameters, RANDOM_SEED, total_time, 
        norm_stats=norm_stats, gradient_monitor=gradient_monitor, tsne_max_samples=TSNE_MAX_SAMPLES
    )
    
    # Print final results
    print("\n" + "="*50)
    print("Training Complete!")
    print(f"Best Validation Accuracy: {max(history['test_accuracies']):.4f}")
    print(f"Final Validation Accuracy: {history['test_accuracies'][-1]:.4f}")
    print(f"Final Test Set Accuracy: {test_acc:.4f}")
    print(f"Total Training Time: {total_time:.2f} seconds")
    print(f"Results saved to: {run_dir}")
    print("="*50)

