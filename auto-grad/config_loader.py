"""
Configuration Loader
Reads configuration from config.yaml and provides easy access to settings
"""

import os
import yaml
import json


class Config:
    """Configuration class that loads and provides access to config settings."""
    
    def __init__(self, config_path='config.yaml'):
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file (YAML or JSON)
        """
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self):
        """Load configuration from YAML or JSON file."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}\n"
                f"Please create a config.yaml file or specify a valid path."
            )
        
        # Try YAML first, fallback to JSON
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"Configuration loaded from: {self.config_path}")
            return config
        except Exception as e:
            try:
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                print(f"Configuration loaded from: {self.config_path} (JSON)")
                return config
            except Exception as e2:
                raise ValueError(
                    f"Failed to load configuration from {self.config_path}\n"
                    f"YAML error: {e}\n"
                    f"JSON error: {e2}"
                )
    
    def get(self, *keys, default=None):
        """
        Get configuration value using dot notation or multiple keys.
        
        Examples:
            config.get('dataset', 'name')
            config.get('model', 'hidden_sizes')
        
        Args:
            *keys: Keys to traverse the config dictionary
            default: Default value if key not found
        
        Returns:
            Configuration value or default
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
    
    def __getitem__(self, key):
        """Allow dictionary-style access."""
        return self.config[key]
    
    def __contains__(self, key):
        """Check if key exists in config."""
        return key in self.config
    
    def print_config(self):
        """Print the entire configuration."""
        print("\n" + "="*70)
        print("CONFIGURATION SETTINGS")
        print("="*70)
        self._print_dict(self.config, indent=0)
        print("="*70 + "\n")
    
    def _print_dict(self, d, indent=0):
        """Recursively print dictionary with indentation."""
        for key, value in d.items():
            if isinstance(value, dict):
                print("  " * indent + f"{key}:")
                self._print_dict(value, indent + 1)
            else:
                print("  " * indent + f"{key}: {value}")
    
    # Convenience methods for common configuration groups
    
    def get_dataset_config(self):
        """Get dataset configuration."""
        return {
            'name': self.get('dataset', 'name', default='mnist')
        }
    
    def get_model_config(self):
        """Get model architecture configuration."""
        return {
            'hidden_sizes': self.get('model', 'hidden_sizes', default=[256, 256, 256]),
            'activation': self.get('model', 'activation', default='relu')
        }
    
    def get_training_config(self):
        """Get training hyperparameters."""
        return {
            'num_epochs': self.get('training', 'num_epochs', default=30),
            'batch_size': self.get('training', 'batch_size', default=64),
            'learning_rate': self.get('training', 'learning_rate', default=0.001),
            'momentum': self.get('training', 'momentum', default=0.9)
        }
    
    def get_preprocessing_config(self):
        """Get data preprocessing configuration."""
        return {
            'use_mean_std_normalization': self.get('preprocessing', 'use_mean_std_normalization', default=True)
        }
    
    def get_data_split_config(self):
        """Get data split configuration."""
        return {
            'train_percent': self.get('data_split', 'train_percent', default=70),
            'test_percent': self.get('data_split', 'test_percent', default=20),
            'val_percent': self.get('data_split', 'val_percent', default=5),
            'prediction_percent': self.get('data_split', 'prediction_percent', default=5)
        }
    
    def get_reproducibility_config(self):
        """Get reproducibility configuration."""
        seed = self.get('reproducibility', 'random_seed', default=42)
        # Handle 'None' string or null value
        if seed is None or (isinstance(seed, str) and seed.lower() == 'none'):
            seed = None
        return {
            'random_seed': seed
        }
    
    def get_gradient_monitoring_config(self):
        """Get gradient monitoring configuration."""
        return {
            'enabled': self.get('gradient_monitoring', 'enabled', default=True),
            'histogram_capture_epochs': self.get('gradient_monitoring', 'histogram_capture_epochs', default='auto')
        }
    
    def get_output_config(self):
        """Get output configuration."""
        return {
            'save_computational_graph': self.get('output', 'save_computational_graph', default=True),
            'graph_max_depth': self.get('output', 'graph_max_depth', default=12),
            'graph_simplified_depth': self.get('output', 'graph_simplified_depth', default=6)
        }
    
    def get_evaluation_config(self):
        """Get evaluation configuration."""
        return {
            'eval_batch_size': self.get('evaluation', 'eval_batch_size', default=1000),
            'tsne_max_samples': self.get('evaluation', 'tsne_max_samples', default=5000)
        }
    
    def get_prediction_config(self):
        """Get prediction configuration."""
        return {
            'num_display_samples': self.get('prediction', 'num_display_samples', default=20),
            'pred_batch_size': self.get('prediction', 'pred_batch_size', default=1000)
        }
    
    def validate_config(self):
        """
        Validate configuration values.
        Raises ValueError if configuration is invalid.
        """
        errors = []
        
        # Validate dataset
        dataset_name = self.get('dataset', 'name')
        if not dataset_name:
            errors.append("Dataset name is required")
        
        # Validate model architecture
        hidden_sizes = self.get('model', 'hidden_sizes')
        if not hidden_sizes or not isinstance(hidden_sizes, list):
            errors.append("Model hidden_sizes must be a list")
        elif len(hidden_sizes) < 3:
            errors.append("Model must have at least 3 hidden layers")
        elif any(size < 128 for size in hidden_sizes):
            errors.append("All hidden layers must have at least 128 units")
        
        activation = self.get('model', 'activation')
        if activation not in ['relu', 'tanh', 'sigmoid']:
            errors.append(f"Invalid activation: {activation}. Must be 'relu', 'tanh', or 'sigmoid'")
        
        # Validate training hyperparameters
        num_epochs = self.get('training', 'num_epochs')
        if not isinstance(num_epochs, int) or num_epochs < 1:
            errors.append("num_epochs must be a positive integer")
        
        batch_size = self.get('training', 'batch_size')
        if not isinstance(batch_size, int) or batch_size < 1:
            errors.append("batch_size must be a positive integer")
        
        learning_rate = self.get('training', 'learning_rate')
        if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            errors.append("learning_rate must be a positive number")
        
        momentum = self.get('training', 'momentum')
        if not isinstance(momentum, (int, float)) or not (0 <= momentum <= 1):
            errors.append("momentum must be between 0 and 1")
        
        # Validate data split percentages
        data_split = self.get_data_split_config()
        total_percent = sum([
            data_split['train_percent'],
            data_split['test_percent'],
            data_split['val_percent'],
            data_split['prediction_percent']
        ])
        if abs(total_percent - 100) > 0.01:
            errors.append(f"Data split percentages must sum to 100 (got {total_percent})")
        
        if errors:
            raise ValueError(
                "Configuration validation failed:\n" +
                "\n".join(f"  - {error}" for error in errors)
            )
        
        print("✓ Configuration validation passed")
        return True


def load_config(config_path='config.yaml'):
    """
    Convenience function to load and validate configuration.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Config object
    """
    config = Config(config_path)
    config.validate_config()
    return config


if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    config.print_config()
    
    print("\nDataset configuration:")
    print(config.get_dataset_config())
    
    print("\nModel configuration:")
    print(config.get_model_config())
    
    print("\nTraining configuration:")
    print(config.get_training_config())

