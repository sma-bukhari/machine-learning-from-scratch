"""
Gradient Monitoring and Visualization
Tracks gradients during training to monitor learning per layer
"""

import numpy as np
import matplotlib.pyplot as plt
import os


class GradientMonitor:
    """
    Monitor and visualize gradients during training.
    Tracks:
    - Gradient histograms per layer
    - Gradient norms (L2) per layer over epochs
    """
    
    def __init__(self, model, layer_names=None):
        """
        Initialize gradient monitor.
        
        Args:
            model: The neural network model
            layer_names: Optional list of layer names (e.g., ['Layer1', 'Layer2', ...])
        """
        self.model = model
        self.num_layers = len(model.layers)
        
        # Generate layer names if not provided
        if layer_names is None:
            self.layer_names = [f"Layer_{i+1}" for i in range(self.num_layers)]
        else:
            self.layer_names = layer_names
        
        # Storage for gradient norms over training
        self.gradient_norms_history = {
            'weights': [[] for _ in range(self.num_layers)],
            'biases': [[] for _ in range(self.num_layers)]
        }
        
        # Storage for gradient histograms (store only at specific epochs)
        self.gradient_histograms = {
            'epochs': [],  # Which epochs we captured histograms
            'weights': [[] for _ in range(self.num_layers)],
            'biases': [[] for _ in range(self.num_layers)]
        }
    
    def capture_gradients(self, epoch=None, capture_histogram=False):
        """
        Capture gradient norms and optionally histogram data.
        Call this after backward pass but before optimizer step.
        
        Args:
            epoch: Current epoch number (for histogram storage)
            capture_histogram: Whether to capture full gradient values for histogram
        """
        for i, layer in enumerate(self.model.layers):
            # Compute and store gradient norms (L2 norm)
            if layer.weights.grad is not None:
                weight_norm = np.linalg.norm(layer.weights.grad)
                self.gradient_norms_history['weights'][i].append(weight_norm)
            else:
                self.gradient_norms_history['weights'][i].append(0.0)
            
            if layer.bias.grad is not None:
                bias_norm = np.linalg.norm(layer.bias.grad)
                self.gradient_norms_history['biases'][i].append(bias_norm)
            else:
                self.gradient_norms_history['biases'][i].append(0.0)
            
            # Optionally capture full gradient distributions for histograms
            if capture_histogram and epoch is not None:
                if layer.weights.grad is not None:
                    # Flatten gradients for histogram
                    self.gradient_histograms['weights'][i].append(
                        layer.weights.grad.flatten().copy()
                    )
                else:
                    self.gradient_histograms['weights'][i].append(np.array([0.0]))
                
                if layer.bias.grad is not None:
                    self.gradient_histograms['biases'][i].append(
                        layer.bias.grad.flatten().copy()
                    )
                else:
                    self.gradient_histograms['biases'][i].append(np.array([0.0]))
        
        # Record which epoch this histogram belongs to
        if capture_histogram and epoch is not None:
            if epoch not in self.gradient_histograms['epochs']:
                self.gradient_histograms['epochs'].append(epoch)
    
    def plot_gradient_norms(self, save_path='gradient_norms.png', window_size=None):
        """
        Plot gradient norms (L2) per layer over training iterations.
        
        Args:
            save_path: Path to save the plot
            window_size: If provided, apply moving average with this window size
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot weight gradients
        for i in range(self.num_layers):
            norms = np.array(self.gradient_norms_history['weights'][i])
            if window_size and len(norms) > window_size:
                # Apply moving average for smoother visualization
                norms = np.convolve(norms, np.ones(window_size)/window_size, mode='valid')
            iterations = range(len(norms))
            ax1.plot(iterations, norms, label=self.layer_names[i], linewidth=1.5, alpha=0.8)
        
        ax1.set_xlabel('Training Iteration', fontsize=12)
        ax1.set_ylabel('Gradient L2 Norm', fontsize=12)
        ax1.set_title('Weight Gradient Norms per Layer', fontsize=14, fontweight='bold')
        ax1.set_yscale('log')  # Log scale to see all layers clearly
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # Plot bias gradients
        for i in range(self.num_layers):
            norms = np.array(self.gradient_norms_history['biases'][i])
            if window_size and len(norms) > window_size:
                norms = np.convolve(norms, np.ones(window_size)/window_size, mode='valid')
            iterations = range(len(norms))
            ax2.plot(iterations, norms, label=self.layer_names[i], linewidth=1.5, alpha=0.8)
        
        ax2.set_xlabel('Training Iteration', fontsize=12)
        ax2.set_ylabel('Gradient L2 Norm', fontsize=12)
        ax2.set_title('Bias Gradient Norms per Layer', fontsize=14, fontweight='bold')
        ax2.set_yscale('log')
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gradient norms plot saved to {save_path}")
    
    def plot_gradient_histograms(self, save_path='gradient_histograms.png', bins=50):
        """
        Plot gradient histograms per layer for captured epochs.
        
        Args:
            save_path: Path to save the plot
            bins: Number of bins for histogram
        """
        if not self.gradient_histograms['epochs']:
            print("No histogram data captured. Enable capture_histogram in training.")
            return
        
        num_epochs_captured = len(self.gradient_histograms['epochs'])
        
        # Create subplots: one row per layer, one column per captured epoch
        fig, axes = plt.subplots(
            self.num_layers, num_epochs_captured, 
            figsize=(5 * num_epochs_captured, 3 * self.num_layers)
        )
        
        # Handle case of single row or single column
        if self.num_layers == 1:
            axes = axes.reshape(1, -1)
        if num_epochs_captured == 1:
            axes = axes.reshape(-1, 1)
        
        for layer_idx in range(self.num_layers):
            for epoch_idx, epoch in enumerate(self.gradient_histograms['epochs']):
                ax = axes[layer_idx, epoch_idx]
                
                # Get gradient data for this layer and epoch
                grads = self.gradient_histograms['weights'][layer_idx][epoch_idx]
                
                # Plot histogram
                ax.hist(grads, bins=bins, alpha=0.7, color='blue', edgecolor='black')
                ax.set_xlabel('Gradient Value', fontsize=10)
                ax.set_ylabel('Frequency', fontsize=10)
                ax.set_title(f'{self.layer_names[layer_idx]} - Epoch {epoch}', 
                           fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3)
                
                # Add statistics as text
                mean_grad = np.mean(grads)
                std_grad = np.std(grads)
                ax.text(0.98, 0.98, f'μ={mean_grad:.2e}\nσ={std_grad:.2e}',
                       transform=ax.transAxes,
                       verticalalignment='top',
                       horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                       fontsize=9)
        
        plt.suptitle('Weight Gradient Histograms per Layer', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gradient histograms plot saved to {save_path}")
    
    def plot_gradient_histograms_overlayed(self, save_path='gradient_histograms_overlay.png', 
                                          bins=50, alpha=0.5):
        """
        Plot gradient histograms with all epochs overlayed per layer.
        Useful to see evolution of gradient distribution over training.
        
        Args:
            save_path: Path to save the plot
            bins: Number of bins for histogram
            alpha: Transparency for overlapping histograms
        """
        if not self.gradient_histograms['epochs']:
            print("No histogram data captured. Enable capture_histogram in training.")
            return
        
        # Determine grid layout for layers
        n_cols = min(3, self.num_layers)
        n_rows = int(np.ceil(self.num_layers / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = np.atleast_1d(axes).flatten()  # Ensure axes is always 1D array
        
        # Color map for different epochs
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.gradient_histograms['epochs'])))
        
        for layer_idx in range(self.num_layers):
            ax = axes[layer_idx]
            
            # Plot histogram for each captured epoch
            for epoch_idx, epoch in enumerate(self.gradient_histograms['epochs']):
                grads = self.gradient_histograms['weights'][layer_idx][epoch_idx]
                ax.hist(grads, bins=bins, alpha=alpha, color=colors[epoch_idx], 
                       label=f'Epoch {epoch}', edgecolor='none')
            
            ax.set_xlabel('Gradient Value', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{self.layer_names[layer_idx]} - Weight Gradients', 
                       fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(self.num_layers, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Evolution of Gradient Distributions Over Training', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Overlayed gradient histograms plot saved to {save_path}")
    
    def plot_gradient_flow_summary(self, save_path='gradient_flow_summary.png'):
        """
        Create a comprehensive summary plot showing:
        - Average gradient norm per layer (bar chart)
        - Gradient norm evolution (line plot)
        - Gradient ratio between first and last layer
        
        Args:
            save_path: Path to save the plot
        """
        fig = plt.figure(figsize=(18, 6))
        gs = fig.add_gridspec(1, 3, hspace=0.3, wspace=0.3)
        
        # 1. Average gradient norm per layer (bar chart)
        ax1 = fig.add_subplot(gs[0, 0])
        avg_weight_norms = [np.mean(self.gradient_norms_history['weights'][i]) 
                           for i in range(self.num_layers)]
        avg_bias_norms = [np.mean(self.gradient_norms_history['biases'][i]) 
                         for i in range(self.num_layers)]
        
        x = np.arange(self.num_layers)
        width = 0.35
        ax1.bar(x - width/2, avg_weight_norms, width, label='Weights', alpha=0.8)
        ax1.bar(x + width/2, avg_bias_norms, width, label='Biases', alpha=0.8)
        ax1.set_xlabel('Layer', fontsize=12)
        ax1.set_ylabel('Average Gradient L2 Norm', fontsize=12)
        ax1.set_title('Average Gradient Magnitude per Layer', fontsize=13, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'L{i+1}' for i in range(self.num_layers)])
        ax1.legend()
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Gradient norm evolution (smoothed line plot)
        ax2 = fig.add_subplot(gs[0, 1])
        window_size = max(10, len(self.gradient_norms_history['weights'][0]) // 50)
        for i in range(self.num_layers):
            norms = np.array(self.gradient_norms_history['weights'][i])
            if len(norms) > window_size:
                norms_smooth = np.convolve(norms, np.ones(window_size)/window_size, mode='valid')
                ax2.plot(norms_smooth, label=f'L{i+1}', linewidth=1.5, alpha=0.8)
            else:
                ax2.plot(norms, label=f'L{i+1}', linewidth=1.5, alpha=0.8)
        
        ax2.set_xlabel('Training Iteration', fontsize=12)
        ax2.set_ylabel('Gradient L2 Norm (Smoothed)', fontsize=12)
        ax2.set_title('Gradient Flow Over Training', fontsize=13, fontweight='bold')
        ax2.set_yscale('log')
        ax2.legend(loc='best', fontsize=9, ncol=2)
        ax2.grid(True, alpha=0.3)
        
        # 3. Gradient ratio: first layer vs last layer (indicator of vanishing/exploding)
        ax3 = fig.add_subplot(gs[0, 2])
        first_layer_norms = np.array(self.gradient_norms_history['weights'][0])
        last_layer_norms = np.array(self.gradient_norms_history['weights'][-1])
        
        # Avoid division by zero
        ratio = first_layer_norms / (last_layer_norms + 1e-8)
        
        if len(ratio) > window_size:
            ratio_smooth = np.convolve(ratio, np.ones(window_size)/window_size, mode='valid')
            ax3.plot(ratio_smooth, linewidth=2, color='red', alpha=0.8)
        else:
            ax3.plot(ratio, linewidth=2, color='red', alpha=0.8)
        
        ax3.axhline(y=1.0, color='black', linestyle='--', linewidth=1, label='Ratio = 1')
        ax3.set_xlabel('Training Iteration', fontsize=12)
        ax3.set_ylabel('Gradient Ratio (First/Last Layer)', fontsize=12)
        ax3.set_title('Gradient Vanishing/Exploding Indicator', fontsize=13, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_yscale('log')
        
        # Add annotation
        avg_ratio = np.mean(ratio)
        status = "Balanced" if 0.1 < avg_ratio < 10 else "Vanishing" if avg_ratio < 0.1 else "Exploding"
        ax3.text(0.5, 0.95, f'Avg Ratio: {avg_ratio:.2f} ({status})',
                transform=ax3.transAxes,
                verticalalignment='top',
                horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                fontsize=10, fontweight='bold')
        
        plt.suptitle('Gradient Flow Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gradient flow summary plot saved to {save_path}")
    
    def save_all_plots(self, output_dir, prefix=''):
        """
        Generate and save all gradient monitoring plots.
        
        Args:
            output_dir: Directory to save plots
            prefix: Optional prefix for filenames
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Gradient norms plot
        norms_path = os.path.join(output_dir, f'{prefix}gradient_norms_per_layer.png')
        self.plot_gradient_norms(save_path=norms_path, window_size=10)
        
        # Gradient histograms
        if self.gradient_histograms['epochs']:
            hist_path = os.path.join(output_dir, f'{prefix}gradient_histograms_per_layer.png')
            self.plot_gradient_histograms(save_path=hist_path, bins=50)
            
            overlay_path = os.path.join(output_dir, f'{prefix}gradient_histograms_overlay.png')
            self.plot_gradient_histograms_overlayed(save_path=overlay_path, bins=50)
        
        # Gradient flow summary
        summary_path = os.path.join(output_dir, f'{prefix}gradient_flow_summary.png')
        self.plot_gradient_flow_summary(save_path=summary_path)
        
        print(f"\nAll gradient monitoring plots saved to {output_dir}")

