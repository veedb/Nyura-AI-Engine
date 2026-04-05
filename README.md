# Nyura-AI-Engine

Built this to figure out how neural networks actually work under the hood. No TensorFlow or PyTorch here—just Python and NumPy. 

It currently reads handwritten digits with **97.33% accuracy**.

### How it works:
- **Architecture:** Simple 3-layer setup (784 -> 128 -> 10).
- **Activations:** Used ReLU for the hidden layer and Softmax for the output.
- **Optimization:** I'm using SGD with mini-batches. Shuffling the data every epoch was the key to fixing a huge overfitting problem I had early on.

### Performance:
Since it's all vectorized NumPy math, it's pretty fast. It can process about 50,000 images a second on my machine.

### Files:
- `core/`: My custom classes for layers and loss functions.
- `train.py`: Run this to train the model (saves to a .pkl file).
- `predict.py`: Run this to see the AI guess random numbers from the test set.

### To run:
1. `python train.py`
2. `python predict.py`

I'm planning to add Dropout or a different optimizer next to see if I can push it closer to 99%.
