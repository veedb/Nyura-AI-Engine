import os
import sys
import numpy as np
import gzip
from core.layers import Layer_Dense
from core.activations import ReLU, Softmax
from core.loss import Loss_CategoricalCrossentropy

# Ensure Python can see the 'core' folder
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

def load_mnist_data(images_path, labels_path):
    with gzip.open(images_path, 'rb') as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784) / 255.0
    with gzip.open(labels_path, 'rb') as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return X, y

# 1. SETUP DATA
X_train, y_train = load_mnist_data('data/train-images-idx3-ubyte.gz', 'data/train-labels-idx1-ubyte.gz')
X_test, y_test = load_mnist_data('data/t10k-images-idx3-ubyte.gz', 'data/t10k-labels-idx1-ubyte.gz')

# 2. SETUP BRAIN
dense1 = Layer_Dense(784, 128)
activation1 = ReLU()
dense2 = Layer_Dense(128, 10)
activation2 = Softmax()
loss_function = Loss_CategoricalCrossentropy()

# 3. TRAINING PARAMS
epochs = 10
batch_size = 64  # Small batches make the AI learn faster and better
learning_rate = 0.1

print(f"--- TRAINING STARTING (Full Dataset / Mini-Batches) ---")

for epoch in range(epochs):
    # --- SHUFFLE THE DATA EACH EPOCH ---
    keys = np.array(range(len(X_train)))
    np.random.shuffle(keys)
    X_train = X_train[keys]
    y_train = y_train[keys]

    epoch_loss = 0
    epoch_accuracy = 0
    batches = len(X_train) // batch_size

    for i in range(batches):
        # Get mini-batch
        start = i * batch_size
        end = start + batch_size
        batch_X = X_train[start:end]
        batch_y = y_train[start:end]

        # FORWARD PASS
        dense1.forward(batch_X)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)
        predictions = activation2.forward(dense2.output)

        # LOSS & ACCURACY
        loss = loss_function.forward(predictions, batch_y)
        accuracy = np.mean(np.argmax(predictions, axis=1) == batch_y)
        
        epoch_loss += loss
        epoch_accuracy += accuracy

        # BACKWARD PASS
        dvalues = predictions.copy()
        dvalues[range(len(predictions)), batch_y] -= 1
        dvalues = dvalues / len(predictions)

        dense2.backward(dvalues)
        activation1.backward(dense2.dinputs)
        dense1.backward(activation1.dinputs)

        # UPDATE WEIGHTS
        dense1.weights -= learning_rate * dense1.dweights
        dense1.biases -= learning_rate * dense1.dbiases
        dense2.weights -= learning_rate * dense2.dweights
        dense2.biases -= learning_rate * dense2.dbiases

    print(f"Epoch: {epoch+1} | Avg Loss: {epoch_loss/batches:.4f} | Avg Accuracy: {(epoch_accuracy/batches)*100:.2f}%")

# 4. THE FINAL EXAM (Generalization)
dense1.forward(X_test) 
activation1.forward(dense1.output)
dense2.forward(activation1.output)
test_predictions = activation2.forward(dense2.output)

test_accuracy = np.mean(np.argmax(test_predictions, axis=1) == y_test)

print("\n--- FINAL RESULTS ---")
print(f"Accuracy on 10,000 NEW images: {test_accuracy*100:.2f}%")

import pickle

# Save the trained weights and biases
model_data = {
    'w1': dense1.weights, 'b1': dense1.biases,
    'w2': dense2.weights, 'b2': dense2.biases
}

with open('nyura_trained_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\n--- BRAIN SAVED TO: nyura_trained_model.pkl ---")