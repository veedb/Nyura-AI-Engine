import numpy as np
import pickle
import gzip
import os

# 1. Load the "Brain" (The weights you saved earlier)
model_path = 'nyura_trained_model.pkl'
if not os.path.exists(model_path):
    print(f"Error: {model_path} not found. Run train.py first!")
    exit()

with open(model_path, 'rb') as f:
    model = pickle.load(f)

# 2. Visualizer: Converts pixels into ASCII art for the terminal
def draw_digit(image):
    # Mapping pixel brightness to characters
    chars = " .:-=+*#%@"
    img = image.reshape(28, 28)
    print("\n" + "="*30)
    for row in img:
        # Scale 0.0-1.0 to 0-9 index
        line = "".join(chars[int(p * 9.9)] for p in row)
        print(f"  {line}")
    print("="*30)

# 3. Load the Test Data
print("Loading Test Dataset...")
with gzip.open('data/t10k-images-idx3-ubyte.gz', 'rb') as f:
    X_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784) / 255.0
with gzip.open('data/t10k-labels-idx1-ubyte.gz', 'rb') as f:
    y_test = np.frombuffer(f.read(), np.uint8, offset=8)

# 4. Pick a random image from the 10,000 available
idx = np.random.randint(0, 10000)
sample = X_test[idx]

# 5. INFERENCE (The "Thinking" Process)
# Layer 1
z1 = np.dot(sample, model['w1']) + model['b1']
a1 = np.maximum(0, z1) # ReLU activation
# Layer 2
z2 = np.dot(a1, model['w2']) + model['b2']
# Softmax (to get probabilities)
exp_values = np.exp(z2 - np.max(z2))
probabilities = exp_values / np.sum(exp_values)

prediction = np.argmax(probabilities)
confidence = np.max(probabilities) * 100

# 6. PRINT RESULTS
draw_digit(sample)
print(f"  TARGET:     {y_test[idx]}")
print(f"  PREDICTION: {prediction}")
print(f"  CONFIDENCE: {confidence:.2f}%")

# Bonus: Show the "Top 3" guesses
top_3 = np.argsort(probabilities[0])[-3:][::-1]
print("\n  Top 3 Probability Rankings:")
for i in top_3:
    print(f"  Digit {i}: {probabilities[0][i]*100:.2f}%")

from core.utils import NyuraMonitor

# Create the monitor
monitor = NyuraMonitor()

# Run the benchmark on the whole test set
monitor.benchmark_inference(model, X_test)