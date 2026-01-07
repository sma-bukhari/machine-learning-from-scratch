"""
Matplotlib Visualization for Computational Graph
Visualizes the computational graph structure using matplotlib
Shows forward pass (left to right) and backward pass (gradient flow)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
from matplotlib.lines import Line2D
from collections import deque


def visualize_computational_graph(array, filename='computational_graph', format='png', max_depth=10, figsize=(16, 10)):
    """
    Visualize the computational graph starting from a given Array using matplotlib.
    Layout: Left to right (like neural networks), showing forward and backward passes.
    
    Args:
        array: Array object to visualize (usually the final output)
        filename: Output filename (without extension)
        format: Output format ('png', 'pdf', 'svg', etc.)
        max_depth: Maximum depth to traverse (prevents infinite loops)
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib figure object
    """
    # Build graph structure
    nodes = {}
    edges = []
    visited = set()
    node_counter = 0
    
    def get_node_id(arr):
        """Generate unique node ID for each Array."""
        nonlocal node_counter
        arr_id = id(arr)
        if arr_id not in nodes:
            nodes[arr_id] = {
                'id': node_counter,
                'array': arr,
                'op_name': '',
                'value': '',
                'grad': '',
                'requires_grad': arr.requires_grad,
                'is_leaf': False
            }
            node_counter += 1
        return arr_id
    
    def format_value(value):
        """Format array value for display."""
        if hasattr(value, 'shape') and value.size > 1:
            if value.size <= 4:
                return str(value.flatten())
            else:
                return f"shape={value.shape}"
        else:
            if hasattr(value, 'item'):
                val = value.item()
            else:
                val = float(value)
            return f"{val:.3f}"
    
    def infer_operation_name(arr):
        """Infer operation name by analyzing the computation."""
        # Check if it's a leaf node (no parents)
        if not hasattr(arr, 'parents') or not arr.parents:
            return "Input"
        
        # Check if it has backward function
        if not hasattr(arr, '_backward') or arr._backward is None:
            return "Input"
        
        num_parents = len(arr.parents)
        
        # Try to infer from data relationships
        if num_parents == 1:
            parent = arr.parents[0]
            # Check for common unary operations
            if np.allclose(arr.data, np.maximum(0, parent.data)):
                return "ReLU"
            elif np.allclose(arr.data, 1 / (1 + np.exp(-parent.data)), atol=1e-5):
                return "Sigmoid"
            elif np.allclose(arr.data, np.tanh(parent.data), atol=1e-5):
                return "Tanh"
            elif np.allclose(arr.data, np.exp(parent.data), atol=1e-5):
                return "Exp"
            elif np.allclose(arr.data, np.log(parent.data + 1e-8), atol=1e-5):
                return "Log"
            elif np.allclose(arr.data, np.sin(parent.data), atol=1e-5):
                return "Sin"
            elif np.allclose(arr.data, np.cos(parent.data), atol=1e-5):
                return "Cos"
            elif arr.data.shape != parent.data.shape and arr.data.size == parent.data.size:
                return "Reshape"
            else:
                return "Unary"
        
        elif num_parents == 2:
            a, b = arr.parents[0], arr.parents[1]
            # Check for matrix multiplication first (before element-wise)
            # Matmul: (n, m) @ (m, p) -> (n, p)
            if len(a.data.shape) >= 2 and len(b.data.shape) >= 2:
                try:
                    expected_matmul = a.data @ b.data
                    if np.allclose(arr.data, expected_matmul, atol=1e-5):
                        return "@"
                except:
                    pass
            
            # Check for addition (handle broadcasting gracefully)
            try:
                result = a.data + b.data
                if np.allclose(arr.data, result, atol=1e-5):
                    return "+"
            except (ValueError, RuntimeError):
                # Shapes incompatible for direct addition - might be broadcast addition
                # Check if result shape matches after potential broadcasting
                try:
                    # Try to broadcast both to result shape and check
                    a_broadcast = np.broadcast_to(a.data, arr.data.shape)
                    b_broadcast = np.broadcast_to(b.data, arr.data.shape)
                    if np.allclose(arr.data, a_broadcast + b_broadcast, atol=1e-5):
                        return "+"
                except (ValueError, RuntimeError):
                    pass
            
            # Check for element-wise multiplication
            try:
                result = a.data * b.data
                if np.allclose(arr.data, result, atol=1e-5):
                    return "×"
            except (ValueError, RuntimeError):
                try:
                    a_broadcast = np.broadcast_to(a.data, arr.data.shape)
                    b_broadcast = np.broadcast_to(b.data, arr.data.shape)
                    if np.allclose(arr.data, a_broadcast * b_broadcast, atol=1e-5):
                        return "×"
                except (ValueError, RuntimeError):
                    pass
            
            # Check for subtraction
            try:
                result = a.data - b.data
                if np.allclose(arr.data, result, atol=1e-5):
                    return "-"
            except (ValueError, RuntimeError):
                try:
                    a_broadcast = np.broadcast_to(a.data, arr.data.shape)
                    b_broadcast = np.broadcast_to(b.data, arr.data.shape)
                    if np.allclose(arr.data, a_broadcast - b_broadcast, atol=1e-5):
                        return "-"
                except (ValueError, RuntimeError):
                    pass
            
            # Check for division
            try:
                result = a.data / (b.data + 1e-8)
                if np.allclose(arr.data, result, atol=1e-5):
                    return "÷"
            except (ValueError, RuntimeError):
                try:
                    a_broadcast = np.broadcast_to(a.data, arr.data.shape)
                    b_broadcast = np.broadcast_to(b.data, arr.data.shape)
                    if np.allclose(arr.data, a_broadcast / (b_broadcast + 1e-8), atol=1e-5):
                        return "÷"
                except (ValueError, RuntimeError):
                    pass
            
            # If all checks failed, return generic binary op
            return "Binary"
        else:
            return "Op"
    
    def build_graph(arr, depth=0):
        """Recursively build graph structure."""
        if depth > max_depth:
            return
        
        arr_id = get_node_id(arr)
        
        # Skip if already visited
        if arr_id in visited:
            return
        
        visited.add(arr_id)
        
        # Update node info
        node = nodes[arr_id]
        node['op_name'] = infer_operation_name(arr)
        node['value'] = format_value(arr.data)
        if arr.grad is not None:
            node['grad'] = format_value(arr.grad)
        
        # Check if leaf node
        if not hasattr(arr, 'parents') or not arr.parents:
            node['is_leaf'] = True
        
        # Add edges from parents (forward pass: parent -> child)
        if hasattr(arr, 'parents') and arr.parents:
            for parent in arr.parents:
                if isinstance(parent, type(arr)):
                    parent_id = get_node_id(parent)
                    edges.append((parent_id, arr_id))
                    if parent_id not in visited:
                        build_graph(parent, depth + 1)
    
    # Build the graph
    build_graph(array)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.set_title('Computational Graph: Forward Pass (→) & Backward Pass (←)', 
                 fontsize=18, fontweight='bold', pad=20)
    
    # Compute topological levels (distance from inputs)
    # Inputs are at level 0, output is at max level
    levels = {}
    root_id = id(array)
    
    def compute_levels(node_id, visited_levels):
        """Compute level of each node (distance from inputs)."""
        # Check if node exists in nodes dictionary
        if node_id not in nodes:
            return 0
        
        if node_id in visited_levels:
            return levels.get(node_id, 0)
        
        visited_levels.add(node_id)
        node = nodes[node_id]
        arr = node['array']
        
        # If leaf node, it's at level 0
        if node['is_leaf'] or not hasattr(arr, 'parents') or not arr.parents:
            levels[node_id] = 0
            return 0
        
        # Level is max of parent levels + 1
        max_parent_level = -1
        for parent in arr.parents:
            if isinstance(parent, type(arr)):
                parent_id = id(parent)
                # Only process parent if it exists in nodes dictionary
                if parent_id in nodes:
                    parent_level = compute_levels(parent_id, visited_levels)
                    max_parent_level = max(max_parent_level, parent_level)
        
        level = max_parent_level + 1
        levels[node_id] = level
        return level
    
    compute_levels(root_id, set())
    
    # Group nodes by level
    max_level = max(levels.values()) if levels else 0
    nodes_by_level = {}
    for node_id, level in levels.items():
        if level not in nodes_by_level:
            nodes_by_level[level] = []
        nodes_by_level[level].append(node_id)
    
    # Position nodes left to right (like neural networks)
    node_positions = {}
    margin_x = 1.0
    margin_y = 1.0
    level_width = (12.0 - 2 * margin_x) / max(1, max_level + 1)
    node_height = 0.8
    
    for level in sorted(nodes_by_level.keys()):
        node_ids = nodes_by_level[level]
        num_nodes = len(node_ids)
        y_spacing = (8.0 - 2 * margin_y) / max(1, num_nodes)
        
        x = margin_x + level * level_width
        
        for i, node_id in enumerate(node_ids):
            y = margin_y + i * y_spacing + (y_spacing - node_height) / 2
            node_positions[node_id] = (x, y)
    
    # Draw forward pass edges (left to right, blue)
    for parent_id, child_id in edges:
        if parent_id in node_positions and child_id in node_positions:
            x1, y1 = node_positions[parent_id]
            x2, y2 = node_positions[child_id]
            
            # Forward pass arrow (blue, solid)
            arrow = FancyArrowPatch(
                (x1 + 0.3, y1), (x2 - 0.3, y2),
                arrowstyle='->',
                mutation_scale=25,
                color='#2E86AB',  # Blue for forward
                alpha=0.7,
                linewidth=2,
                zorder=1,
                label='Forward Pass' if parent_id == list(edges)[0][0] else ''
            )
            ax.add_patch(arrow)
    
    # Draw backward pass edges (right to left, red, dashed) - gradient flow
    for parent_id, child_id in edges:
        if parent_id in node_positions and child_id in node_positions:
            x1, y1 = node_positions[parent_id]
            x2, y2 = node_positions[child_id]
            
            # Check if gradients exist
            child_node = nodes[child_id]
            if child_node['grad']:
                # Backward pass arrow (red, dashed) - slightly offset
                arrow = FancyArrowPatch(
                    (x2 - 0.25, y2 + 0.15), (x1 + 0.25, y1 + 0.15),
                    arrowstyle='->',
                    mutation_scale=20,
                    color='#A23B72',  # Red/purple for backward
                    alpha=0.6,
                    linewidth=1.5,
                    linestyle='--',
                    zorder=1,
                    label='Backward Pass (Grad)' if parent_id == list(edges)[0][0] else ''
                )
                ax.add_patch(arrow)
    
    # Draw nodes
    for node_id, (x, y) in node_positions.items():
        node = nodes[node_id]
        arr = node['array']
        
        # Choose color based on requires_grad
        if node['requires_grad']:
            if node['is_leaf']:
                color = '#FFE66D'  # Yellow for input parameters
                edge_color = '#FF6B6B'
            else:
                color = '#95E1D3'  # Light green for intermediate with grad
                edge_color = '#4ECDC4'
        else:
            color = '#F0F0F0'  # Light gray for constants
            edge_color = '#999999'
        
        # Create text label
        label_lines = [node['op_name']]
        label_lines.append(f"val: {node['value']}")
        if node['grad']:
            label_lines.append(f"∇: {node['grad']}")
        
        label_text = '\n'.join(label_lines)
        
        # Draw node box (larger for better visibility)
        box = FancyBboxPatch(
            (x - 0.35, y - 0.35), 0.7, 0.7,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor=edge_color,
            linewidth=2.5,
            zorder=2
        )
        ax.add_patch(box)
        
        # Add text
        ax.text(x, y, label_text,
                ha='center', va='center',
                fontsize=9,
                family='monospace',
                weight='bold' if node['is_leaf'] else 'normal',
                zorder=3)
    
    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor='#FFE66D', edgecolor='#FF6B6B', label='Input (with grad)'),
        mpatches.Patch(facecolor='#95E1D3', edgecolor='#4ECDC4', label='Operation (with grad)'),
        mpatches.Patch(facecolor='#F0F0F0', edgecolor='#999999', label='Constant'),
        Line2D([0], [0], color='#2E86AB', linewidth=2, label='Forward Pass →'),
        Line2D([0], [0], color='#A23B72', linewidth=1.5, linestyle='--', label='Backward Pass (Grad) ←')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9)
    
    # Set axis limits
    ax.set_xlim(0, margin_x + (max_level + 1) * level_width + margin_x)
    ax.set_ylim(-1, 9)
    
    # Add axis labels
    ax.text(margin_x, -0.5, 'Inputs', fontsize=12, weight='bold', ha='left')
    ax.text(margin_x + max_level * level_width, -0.5, 'Output', fontsize=12, weight='bold', ha='right')
    
    try:
        plt.tight_layout()
    except:
        pass  # Ignore layout warnings
    
    # Save figure
    plt.savefig(f"{filename}.{format}", format=format, dpi=300, bbox_inches='tight')
    print(f"Computational graph saved to {filename}.{format}")
    
    return fig


def visualize_simple_example():
    """
    Create a simple example visualization.
    Example: z = x * y + 2
    """
    from autograd import Array
    
    # Create simple computation
    x = Array(3.0, requires_grad=True)
    y = Array(4.0, requires_grad=True)
    z = x * y
    w = z + Array(2.0)
    
    # Compute gradients
    w.backward()
    
    # Visualize
    visualize_computational_graph(w, filename='simple_example', format='png')
    print("\nSimple example: w = x * y + 2")
    print(f"x = {x.data}, y = {y.data}")
    print(f"w = {w.data}")
    print(f"x.grad = {x.grad}, y.grad = {y.grad}")


def visualize_neural_network_layer():
    """
    Visualize a simple neural network layer computation.
    """
    from autograd import Array, relu
    
    # Simulate a simple layer: output = relu(input @ weights + bias)
    input_data = Array([[1.0, 2.0]], requires_grad=False)
    weights = Array([[0.5, 0.3], [0.2, 0.8]], requires_grad=True)
    bias = Array([[0.1, 0.2]], requires_grad=True)
    
    linear = input_data @ weights + bias
    output = relu(linear)
    
    # Compute gradients
    output.backward()
    
    # Visualize
    visualize_computational_graph(output, filename='neural_layer', format='png', max_depth=5)
    print("\nNeural network layer example: output = relu(input @ weights + bias)")


if __name__ == "__main__":
    print("Creating example visualizations using matplotlib...")
    visualize_simple_example()
    visualize_neural_network_layer()
