import numpy as np

class Loss_CategoricalCrossentropy:
    def forward(self, y_pred, y_true):
        # Clip data to prevent division by 0
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
        
        # Get probabilities for the correct classes
        samples = len(y_pred)
        correct_confidences = y_pred_clipped[range(samples), y_true]
        
        # Calculate negative log likelihood
        negative_log_likelihoods = -np.log(correct_confidences)
        return np.mean(negative_log_likelihoods)