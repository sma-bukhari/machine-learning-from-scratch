"""
Automatic Differentiation Engine from Scratch
Implements reverse-mode automatic differentiation using only NumPy
"""

import numpy as np


class Array:
    """
    Array class that supports automatic differentiation.
    Implements reverse-mode AD (backpropagation).
    """
    
    def __init__(self, data, requires_grad=False, grad_fn=None, parents=None):
        """
        Initialize an Array.
        
        Args:
            data: numpy array or scalar value
            requires_grad: whether to track gradients
            grad_fn: function to compute gradient during backward pass
            parents: list of parent Arrays in the computational graph
        """
        if isinstance(data, Array):
            self.data = data.data
            self.requires_grad = data.requires_grad
        else:
            self.data = np.asarray(data, dtype=np.float32)
            self.requires_grad = requires_grad
        
        self.grad = None
        self.grad_fn = grad_fn
        self.parents = parents if parents is not None else []
        self._backward = lambda grad: None
        
    def backward(self, grad=None):
        """
        Perform reverse-mode automatic differentiation.
        Computes gradients by traversing the computational graph backwards.
        """
        if not self.requires_grad:
            return
        
        if grad is None:
            grad = np.ones_like(self.data)
        
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        
        self.grad += grad
        
        # Call backward on parent nodes
        if self._backward:
            self._backward(grad)
    
    def zero_grad(self):
        """Reset gradients to zero."""
        self.grad = None
        for parent in self.parents:
            if isinstance(parent, Array):
                parent.zero_grad()
    
    def detach(self):
        """Return a new Array without gradient tracking."""
        return Array(self.data.copy(), requires_grad=False)
    
    def item(self):
        """Return scalar value if array has single element."""
        return self.data.item()
    
    def shape(self):
        """Return shape of the array."""
        return self.data.shape
    
    def visualize(self, filename='computational_graph', format='png', max_depth=10):
        """
        Visualize the computational graph starting from this Array.
        
        Args:
            filename: Output filename (without extension)
            format: Output format ('png', 'pdf', 'svg', etc.)
            max_depth: Maximum depth to traverse
        
        Returns:
            Graphviz Digraph object
        """
        try:
            from visualize_graph import visualize_computational_graph
            return visualize_computational_graph(self, filename, format, max_depth)
        except ImportError:
            raise ImportError("visualize_graph module not found. Make sure visualize_graph.py exists.")
    
    def __repr__(self):
        return f"Array({self.data}, requires_grad={self.requires_grad})"
    
    # Arithmetic operations
    def __add__(self, other):
        other = _ensure_array(other)
        out = Array(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        def _backward(grad):
            self_grad = grad
            other_grad = grad
            
            # Handle broadcasting
            while len(self_grad.shape) < len(self.data.shape):
                self_grad = np.sum(self_grad, axis=0)
            while len(other_grad.shape) < len(other.data.shape):
                other_grad = np.sum(other_grad, axis=0)
            
            # Sum over dimensions where original data had size 1 (broadcast dimensions)
            for i in range(len(self.data.shape)):
                if self.data.shape[i] == 1 and i < len(self_grad.shape):
                    self_grad = np.sum(self_grad, axis=i, keepdims=True)
            for i in range(len(other.data.shape)):
                if other.data.shape[i] == 1 and i < len(other_grad.shape):
                    other_grad = np.sum(other_grad, axis=i, keepdims=True)
            
            if self.requires_grad:
                self.backward(self_grad)
            if other.requires_grad:
                other.backward(other_grad)
        
        out._backward = _backward
        out.parents = [self, other]
        return out
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __mul__(self, other):
        other = _ensure_array(other)
        out = Array(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        def _backward(grad):
            self_grad = grad * other.data
            other_grad = grad * self.data
            
            # Handle broadcasting
            while len(self_grad.shape) < len(self.data.shape):
                self_grad = np.sum(self_grad, axis=0)
            while len(other_grad.shape) < len(other.data.shape):
                other_grad = np.sum(other_grad, axis=0)
            
            # Sum over dimensions where original data had size 1 (broadcast dimensions)
            for i in range(len(self.data.shape)):
                if self.data.shape[i] == 1 and i < len(self_grad.shape):
                    self_grad = np.sum(self_grad, axis=i, keepdims=True)
            for i in range(len(other.data.shape)):
                if other.data.shape[i] == 1 and i < len(other_grad.shape):
                    other_grad = np.sum(other_grad, axis=i, keepdims=True)
            
            if self.requires_grad:
                self.backward(self_grad)
            if other.requires_grad:
                other.backward(other_grad)
        
        out._backward = _backward
        out.parents = [self, other]
        return out
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __sub__(self, other):
        return self + (-other)
    
    def __rsub__(self, other):
        return (-self) + other
    
    def __truediv__(self, other):
        return self * (other ** -1)
    
    def __rtruediv__(self, other):
        return other * (self ** -1)
    
    def __neg__(self):
        return self * (-1)
    
    def __pow__(self, power):
        power = _ensure_array(power)
        out = Array(self.data ** power.data, requires_grad=self.requires_grad)
        
        def _backward(grad):
            if self.requires_grad:
                self_grad = grad * power.data * (self.data ** (power.data - 1))
                # Handle broadcasting
                while len(self_grad.shape) < len(self.data.shape):
                    self_grad = np.sum(self_grad, axis=0)
                for i in range(len(self.data.shape)):
                    if self.data.shape[i] == 1 and i < len(self_grad.shape):
                        self_grad = np.sum(self_grad, axis=i, keepdims=True)
                self.backward(self_grad)
        
        out._backward = _backward
        out.parents = [self]
        return out
    
    def __matmul__(self, other):
        other = _ensure_array(other)
        out = Array(self.data @ other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        def _backward(grad):
            if self.requires_grad:
                self.backward(grad @ other.data.T)
            if other.requires_grad:
                other.backward(self.data.T @ grad)
        
        out._backward = _backward
        out.parents = [self, other]
        return out
    
    def __rmatmul__(self, other):
        other = _ensure_array(other)
        return other.__matmul__(self)
    
    def transpose(self, axes=None):
        """Transpose the array."""
        out = Array(self.data.transpose(axes), requires_grad=self.requires_grad)
        
        def _backward(grad):
            if self.requires_grad:
                self.backward(grad.transpose(axes))
        
        out._backward = _backward
        out.parents = [self]
        return out
    
    @property
    def T(self):
        """Transpose property."""
        return self.transpose()
    
    def reshape(self, *shape):
        """Reshape the array."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        original_shape = self.data.shape
        out = Array(self.data.reshape(shape), requires_grad=self.requires_grad)
        
        def _backward(grad):
            if self.requires_grad:
                self.backward(grad.reshape(original_shape))
        
        out._backward = _backward
        out.parents = [self]
        return out
    
    def sum(self, axis=None, keepdims=False):
        """Sum array elements."""
        out = Array(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        
        def _backward(grad):
            if self.requires_grad:
                if axis is None:
                    self_grad = np.ones_like(self.data) * grad
                else:
                    self_grad = np.expand_dims(grad, axis=axis) if not keepdims else grad
                    # Broadcast to original shape
                    self_grad = np.broadcast_to(self_grad, self.data.shape)
                self.backward(self_grad)
        
        out._backward = _backward
        out.parents = [self]
        return out
    
    def mean(self, axis=None, keepdims=False):
        """Mean of array elements."""
        if axis is None:
            count = self.data.size
        elif isinstance(axis, int):
            count = self.data.shape[axis]
        else:
            count = np.prod([self.data.shape[i] for i in axis])
        
        return self.sum(axis=axis, keepdims=keepdims) / count
    
    def max(self, axis=None, keepdims=False):
        """Maximum of array elements."""
        out = Array(self.data.max(axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        
        def _backward(grad):
            if self.requires_grad:
                max_vals = self.data.max(axis=axis, keepdims=True)
                mask = (self.data == max_vals)
                if axis is not None:
                    mask = mask.sum(axis=axis, keepdims=True)
                self_grad = mask * grad
                if not keepdims and axis is not None:
                    self_grad = np.expand_dims(self_grad, axis=axis)
                self_grad = np.broadcast_to(self_grad, self.data.shape)
                self.backward(self_grad)
        
        out._backward = _backward
        out.parents = [self]
        return out


def _ensure_array(x):
    """Convert scalar or numpy array to Array if needed."""
    if not isinstance(x, Array):
        return Array(x, requires_grad=False)
    return x


# Activation functions
def relu(x):
    """ReLU activation function."""
    x = _ensure_array(x)
    out = Array(np.maximum(0, x.data), requires_grad=x.requires_grad)
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(grad * (x.data > 0))
    
    out._backward = _backward
    out.parents = [x]
    return out


def sigmoid(x):
    """Sigmoid activation function."""
    x = _ensure_array(x)
    out = Array(1 / (1 + np.exp(-x.data)), requires_grad=x.requires_grad)
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(grad * out.data * (1 - out.data))
    
    out._backward = _backward
    out.parents = [x]
    return out


def tanh(x):
    """Tanh activation function."""
    x = _ensure_array(x)
    out = Array(np.tanh(x.data), requires_grad=x.requires_grad)
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(grad * (1 - out.data ** 2))
    
    out._backward = _backward
    out.parents = [x]
    return out


# Mathematical functions
def exp(x):
    """Exponential function."""
    x = _ensure_array(x)
    out = Array(np.exp(x.data), requires_grad=x.requires_grad)
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(grad * out.data)
    
    out._backward = _backward
    out.parents = [x]
    return out


def log(x):
    """Natural logarithm."""
    x = _ensure_array(x)
    out = Array(np.log(x.data + 1e-8), requires_grad=x.requires_grad)  # Add small epsilon for numerical stability
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(grad / (x.data + 1e-8))
    
    out._backward = _backward
    out.parents = [x]
    return out


def sin(x):
    """Sine function."""
    x = _ensure_array(x)
    out = Array(np.sin(x.data), requires_grad=x.requires_grad)
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(grad * np.cos(x.data))
    
    out._backward = _backward
    out.parents = [x]
    return out


def cos(x):
    """Cosine function."""
    x = _ensure_array(x)
    out = Array(np.cos(x.data), requires_grad=x.requires_grad)
    
    def _backward(grad):
        if x.requires_grad:
            x.backward(-grad * np.sin(x.data))
    
    out._backward = _backward
    out.parents = [x]
    return out


# Loss functions
def cross_entropy_loss(logits, targets):
    """
    Cross-entropy loss for classification.
    
    Args:
        logits: Array of shape (batch_size, num_classes)
        targets: Array of shape (batch_size,) with class indices
    """
    logits = _ensure_array(logits)
    targets = _ensure_array(targets)
    
    # Numerical stability: subtract max
    max_logits = logits.max(axis=1, keepdims=True)
    shifted_logits = logits - max_logits
    exp_logits = exp(shifted_logits)
    sum_exp = exp_logits.sum(axis=1, keepdims=True)
    log_sum_exp = log(sum_exp)
    
    # Get log probability of correct class
    batch_size = logits.data.shape[0]
    indices = np.arange(batch_size)
    target_indices = targets.data.astype(int)
    
    # Extract correct log probabilities
    # We'll compute this using indexing on the shifted_logits
    correct_shifted = Array(np.zeros(batch_size, dtype=np.float32), requires_grad=logits.requires_grad)
    correct_log_sum = Array(np.zeros(batch_size, dtype=np.float32), requires_grad=logits.requires_grad)
    
    for i in range(batch_size):
        correct_shifted.data[i] = shifted_logits.data[i, target_indices[i]]
        correct_log_sum.data[i] = log_sum_exp.data[i, 0]
    
    # Set up backward pass for indexing
    def _backward_shifted(grad):
        if shifted_logits.requires_grad:
            grad_shifted = np.zeros_like(shifted_logits.data)
            for i in range(batch_size):
                grad_shifted[i, target_indices[i]] = grad[i]
            shifted_logits.backward(grad_shifted)
    
    def _backward_log_sum(grad):
        if log_sum_exp.requires_grad:
            grad_log_sum = np.zeros_like(log_sum_exp.data)
            for i in range(batch_size):
                grad_log_sum[i, 0] = grad[i]
            log_sum_exp.backward(grad_log_sum)
    
    correct_shifted._backward = _backward_shifted
    correct_shifted.parents = [shifted_logits]
    correct_log_sum._backward = _backward_log_sum
    correct_log_sum.parents = [log_sum_exp]
    
    # Compute loss
    log_probs = correct_shifted - correct_log_sum
    loss = -log_probs.mean()
    
    return loss
