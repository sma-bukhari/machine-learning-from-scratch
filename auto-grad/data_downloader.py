"""
Data Downloader and Preprocessor
Downloads and prepares CIFAR-10 and MNIST datasets
"""

import numpy as np
import os
import pickle
import urllib.request
import tarfile
from sklearn.datasets import fetch_openml


def download_cifar10():
    """
    Download and prepare CIFAR-10 dataset (converted to grayscale).
    Downloads directly from the official CIFAR-10 website.
    Returns: (X_train, y_train, X_test, y_test) as numpy arrays
    """
    # Create data directory in the same folder as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'cifar10_data')
    os.makedirs(data_dir, exist_ok=True)
    
    # Official CIFAR-10 download URL
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    tar_path = os.path.join(data_dir, 'cifar-10-python.tar.gz')
    extract_path = os.path.join(data_dir, 'cifar-10-batches-py')
    
    # Check if already downloaded and extracted
    if os.path.exists(extract_path):
        print("Loading CIFAR-10 dataset from cache...")
    else:
        print("CIFAR-10 dataset not found in cache, downloading...")
        
        # Download if not already downloaded
        if not os.path.exists(tar_path):
            print("Downloading CIFAR-10 from official website...")
            try:
                urllib.request.urlretrieve(url, tar_path)
                print("Download complete.")
            except Exception as e:
                raise RuntimeError(f"Failed to download CIFAR-10 dataset: {e}. Please check your internet connection.")
        
        # Extract if not already extracted
        if not os.path.exists(extract_path):
            print("Extracting CIFAR-10 dataset...")
            try:
                with tarfile.open(tar_path, 'r:gz') as tar:
                    tar.extractall(data_dir)
                print("Extraction complete.")
            except Exception as e:
                raise RuntimeError(f"Failed to extract CIFAR-10 dataset: {e}")
    
    # Load training batches
    print("Loading CIFAR-10 data...")
    X_train_list = []
    y_train_list = []
    
    for i in range(1, 6):
        batch_path = os.path.join(extract_path, f'data_batch_{i}')
        with open(batch_path, 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
            # CIFAR-10 format: keys are bytes, need to decode
            X_train_list.append(batch[b'data'])
            y_train_list.append(batch[b'labels'])
    
    # Combine training batches
    X_train = np.vstack(X_train_list).astype(np.float32)
    y_train = np.hstack(y_train_list).astype(np.int32)
    
    # Load test batch
    test_batch_path = os.path.join(extract_path, 'test_batch')
    with open(test_batch_path, 'rb') as f:
        test_batch = pickle.load(f, encoding='bytes')
        X_test = test_batch[b'data'].astype(np.float32)
        y_test = np.array(test_batch[b'labels'], dtype=np.int32)
    
    # Reshape from (N, 3072) to (N, 32, 32, 3)
    # CIFAR-10 format: (R, G, B) channels are interleaved as 1024 R + 1024 G + 1024 B
    X_train = X_train.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    X_test = X_test.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    
    # Convert to grayscale: average across color channels
    X_train = X_train.mean(axis=3, keepdims=False)
    X_test = X_test.mean(axis=3, keepdims=False)
    
    # Note: Normalization is handled in training.py
    # Data is returned in [0, 255] range for flexible normalization
    
    # Flatten
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)
    
    print(f"CIFAR-10 loaded: Train {X_train.shape}, Test {X_test.shape}")
    print(f"Data range: [{X_train.min():.1f}, {X_train.max():.1f}] (will be normalized in training)")
    return X_train, y_train, X_test, y_test


def download_mnist():
    """
    Download and prepare MNIST dataset.
    Uses scikit-learn's fetch_openml which downloads from official OpenML source.
    Returns: (X_train, y_train, X_test, y_test) as numpy arrays
    """
    # Create data directory in the same folder as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'mnist_data')
    os.makedirs(data_dir, exist_ok=True)
    
    # Check if MNIST is already cached
    mnist_cache_dir = os.path.join(data_dir, 'openml', 'openml.org', 'data', 'v1', 'download')
    already_cached = os.path.exists(mnist_cache_dir) and len(os.listdir(mnist_cache_dir)) > 0
    
    if already_cached:
        print("Loading MNIST dataset from cache...")
    else:
        print("Downloading MNIST dataset from OpenML (official source)...")
    
    try:
        # Fetch MNIST from OpenML (official source, uses scikit-learn which is allowed)
        # version=1 ensures we get the standard MNIST dataset
        # fetch_openml automatically caches the data
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, data_home=data_dir)
        
        # Extract data and labels
        X_all = mnist.data.astype(np.float32)
        y_all = mnist.target.astype(np.int32)
        
        # MNIST from OpenML comes as single dataset, need to split into train/test
        # Standard split: first 60,000 for training, last 10,000 for testing
        X_train = X_all[:60000]
        y_train = y_all[:60000]
        X_test = X_all[60000:]
        y_test = y_all[60000:]
        
        # Note: Normalization is handled in training.py
        # Data from OpenML is already in [0, 255] range
        
        print(f"MNIST loaded: Train {X_train.shape}, Test {X_test.shape}")
        print(f"Data range: [{X_train.min():.1f}, {X_train.max():.1f}] (will be normalized in training)")
        return X_train, y_train, X_test, y_test
        
    except Exception as e:
        raise RuntimeError(f"Failed to download MNIST from OpenML: {e}. Please check your internet connection.")


def load_dataset(dataset_name='mnist'):
    """
    Load the specified dataset.
    
    Args:
        dataset_name: 'mnist' or 'cifar10'
    
    Returns:
        (X_train, y_train, X_test, y_test) as numpy arrays
    """
    dataset_name = dataset_name.lower()
    if dataset_name == 'mnist':
        return download_mnist()
    elif dataset_name == 'cifar10':
        return download_cifar10()
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Supported: 'mnist', 'cifar10'")


if __name__ == "__main__":
    # Test data loading
    print("Testing MNIST loading...")
    X_train, y_train, X_test, y_test = load_dataset('mnist')
    print(f"Train shape: {X_train.shape}, Labels: {y_train.shape}")
    print(f"Test shape: {X_test.shape}, Labels: {y_test.shape}")
