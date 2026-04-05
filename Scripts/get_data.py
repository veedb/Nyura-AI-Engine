import os
import urllib.request

def download_mnist(data_dir="data"):
    # Force absolute path so we know EXACTLY where it goes
    current_dir = os.getcwd()
    target_dir = os.path.join(current_dir, data_dir)
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"--- Created folder at: {target_dir}")
    
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"
    ]

    print(f"--- Starting download of {len(files)} files...")

    for file in files:
        path = os.path.join(target_dir, file)
        if not os.path.exists(path):
            print(f"--- Downloading: {file}...")
            urllib.request.urlretrieve(base_url + file, path)
            print(f"--- Done: {file}")
        else:
            print(f"--- {file} already exists in {target_dir}")

# THIS PART IS CRUCIAL - IT RUNS THE FUNCTION
if __name__ == "__main__":
    download_mnist()
    print("--- ALL DOWNLOADS FINISHED ---")