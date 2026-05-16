# xor-problem-solved-by-neural-network
Built a small Neural Network to solve the XOR problem using Python 🧠 A simple project, but a great way to understand how neural networks learn non-linear patterns through hidden layers and backpropagation.This project helped me understand forward propagation, backpropagation, and why hidden layers matter in Deep Learning.
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DATASET SETUP
# ==========================================
x = np.array([
    [0,0], [0,1], [1,0], [1,1]
])
y = np.array([
    [0],
    [1],
    [1],
    [0]
])

print("xor data base")
print("_"*30)
for i in range(0,4):
    print(f"input:{x[i]} -> output:{y[i][0]} ")

# Plot the XOR points
plt.figure(figsize=(8,6))
for i in range(len(x)):
    color = 'red' if y[i][0] == 0 else 'blue'
    marker = 'o' if y[i][0] == 0 else 's'
    plt.scatter(x[i][0], x[i][1], c=color, s=200, marker=marker, edgecolors='black', linewidths=2)

plt.xlabel('Input A', fontsize=12)
plt.ylabel('Input B', fontsize=12)
plt.title('XOR Problem: Can a single straight line separate red from blue?', fontsize=12)
plt.xlim(-0.5, 1.5)
plt.ylim(-0.5, 1.5)
plt.grid(True, alpha=0.3)
plt.legend(['Class 0 (same)', 'Class 1 (different)'], loc='upper right')
plt.show()

print("\n❌ A single straight line CANNOT separate these classes.")
print("✅ This is why we need hidden layers — they create non-linear boundaries.")

# ==========================================
# 2. NETWORK ARCHITECTURE & INITIALIZATION
# ==========================================
INPUT_SIZE = 2     # Two inputs (A and B)
HIDDEN_SIZE = 4    # Four neurons in hidden layer
OUTPUT_SIZE = 1    # One output (0 or 1)

np.random.seed(42) # Seed for reproducibility

# Weights from input to hidden layer
weights_input_hidden = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * 0.5
bias_hidden = np.zeros((1, HIDDEN_SIZE))

# Weights from hidden to output layer
weights_hidden_output = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.5
bias_output = np.zeros((1, OUTPUT_SIZE))

print("\nNetwork initialized with random weights:\n")
print(f"Input → Hidden weights shape: {weights_input_hidden.shape}")
print(f"Hidden → Output weights shape: {weights_hidden_output.shape}")

total_parameters = (weights_input_hidden.size + bias_hidden.size + 
                    weights_hidden_output.size + bias_output.size)
print(f"\nTotal parameters: {total_parameters}")

# ==========================================
# 3. ACTIVATION FUNCTIONS
# ==========================================
def sigmoid(x):
    """Squash values to range (0, 1)"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative of sigmoid: σ(x) * (1 - σ(x))"""
    s = sigmoid(x)
    return s * (1 - s)

# Visualize sigmoid
x_range = np.linspace(-6, 6, 100)
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(x_range, sigmoid(x_range), 'b-', linewidth=2)
plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
plt.xlabel('Input')
plt.ylabel('Output')
plt.title('Sigmoid Function: σ(x) = 1/(1+e⁻ˣ)')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(x_range, sigmoid_derivative(x_range), 'r-', linewidth=2)
plt.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5, label='max = 0.25')
plt.xlabel('Input')
plt.ylabel('Derivative')
plt.title('Sigmoid Derivative (max value = 0.25)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================
# 4. FORWARD PASS, LOSS, AND BACKPROPAGATION
# ==========================================
def forward(X):
    """Forward pass through the network."""
    z_hidden = np.dot(X, weights_input_hidden) + bias_hidden
    a_hidden = sigmoid(z_hidden)
    
    z_output = np.dot(a_hidden, weights_hidden_output) + bias_output
    a_output = sigmoid(z_output)
    
    return z_hidden, a_hidden, z_output, a_output

def compute_loss(y_true, y_pred):
    """Mean Squared Error"""
    return np.mean((y_true - y_pred) ** 2)

def backward(X, y, z_hidden, a_hidden, z_output, a_output, learning_rate):
    """Backpropagation: compute gradients and update weights."""
    global weights_input_hidden, bias_hidden, weights_hidden_output, bias_output

    m = X.shape[0]

    # Output Layer
    output_error = a_output - y
    output_delta = output_error * sigmoid_derivative(z_output)

    grad_weights_hidden_output = np.dot(a_hidden.T, output_delta) / m
    grad_bias_output = np.mean(output_delta, axis=0, keepdims=True)

    # Hidden Layer
    hidden_error = np.dot(output_delta, weights_hidden_output.T)
    hidden_delta = hidden_error * sigmoid_derivative(z_hidden)

    grad_weights_input_hidden = np.dot(X.T, hidden_delta) / m
    grad_bias_hidden = np.mean(hidden_delta, axis=0, keepdims=True)

    # Update Weights
    weights_hidden_output -= learning_rate * grad_weights_hidden_output
    bias_output -= learning_rate * grad_bias_output
    weights_input_hidden -= learning_rate * grad_weights_input_hidden
    bias_hidden -= learning_rate * grad_bias_hidden

# Test forward pass with untrained network
z_h, a_h, z_o, predictions = forward(x)
print("\nForward pass with UNTRAINED network:")
print("-" * 50)
for i in range(len(x)):
    print(f"Input: {x[i]} -> Prediction: {predictions[i][0]:.4f} (Target: {y[i][0]})")

initial_loss = compute_loss(y, predictions)
print(f"\nInitial Loss (untrained): {initial_loss:.4f}")

# ==========================================
# 5. TRAINING LOOP
# ==========================================
learning_rate = 2.0
iterations = 10000
loss_history = []

print("\nTraining started...")
print("-" * 50)

for i in range(iterations):
    # Forward pass
    z_h, a_h, z_o, predictions = forward(x)

    # Calculate loss
    loss = compute_loss(y, predictions)
    loss_history.append(loss)

    # Backward pass
    backward(x, y, z_h, a_h, z_o, predictions, learning_rate)

    # Print progress
    if i % 2000 == 0:
        print(f"Iteration {i:5d} | Loss: {loss:.6f}")

# ==========================================
# 6. EVALUATION AND PLOTTING
# ==========================================
_, _, _, final_predictions = forward(x)

print("\nFinal Results After Training:")
print("-" * 50)
print(f"{'Input':<12} {'Target':<10} {'Prediction':<12} {'Rounded':<10}")
print("-" * 50)

for i in range(len(x)):
    pred = final_predictions[i][0]
    rounded = round(pred)
    status = "✅" if rounded == y[i][0] else "❌"
    print(f"{str(x[i]):<12} {y[i][0]:<10} {pred:<12.4f} {rounded:<10} {status}")

print("-" * 50)
print(f"\n🎉 The network learned XOR from random weights!")

# Plot the loss curve
plt.figure(figsize=(10, 5))
plt.plot(loss_history, 'b-', linewidth=0.5)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12)
plt.title('Training Loss Over Time', fontsize=14)
plt.grid(True, alpha=0.3)

# Add annotations
plt.annotate(f'Start: {loss_history[0]:.4f}',
             xy=(0, loss_history[0]), fontsize=10,
             xytext=(500, loss_history[0]),
             arrowprops=dict(arrowstyle='->', color='red'))
plt.annotate(f'End: {loss_history[-1]:.6f}',
             xy=(len(loss_history)-1, loss_history[-1]), fontsize=10,
             xytext=(len(loss_history)-2000, 0.1),
             arrowprops=dict(arrowstyle='->', color='green'))

plt.show()
