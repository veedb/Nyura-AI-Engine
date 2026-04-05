import time
import numpy as np

class NyuraMonitor:
    def __init__(self):
        self.start_time = time.time()
        self.history = []

    def log_epoch(self, epoch, loss, acc):
        elapsed = time.time() - self.start_time
        self.history.append({'epoch': epoch, 'loss': loss, 'acc': acc, 'time': elapsed})
        print(f"[MONITOR] Epoch {epoch} | Accuracy: {acc*100:.2f}% | Time: {elapsed:.2f}s")

    def benchmark_inference(self, model, data):
        """Measures how many images the AI can process per second."""
        start = time.time()
        # Mock a forward pass for 10,000 images
        z1 = np.dot(data, model['w1']) + model['b1']
        a1 = np.maximum(0, z1)
        z2 = np.dot(a1, model['w2']) + model['b2']
        end = time.time()
        
        total_time = end - start
        images_per_sec = len(data) / total_time
        print(f"\n[BENCHMARK] Throughput: {images_per_sec:.2f} images/second")
        print(f"[BENCHMARK] Latency: {(total_time/len(data))*1000:.4f} ms per image")