import os
import shutil
import tarfile
import requests
from tqdm import tqdm
import random

DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
# Imagenette (160px version) - subset of ImageNet, 10 classes, fast download from S3
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"

def download_file(url, dest):
    print(f"Downloading {url} to {dest}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024 * 1024 # 1 MB
        
        with open(dest, 'wb') as file, tqdm(
            desc=dest,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                size = file.write(data)
                bar.update(size)
    except Exception as e:
        print(f"Error downloading: {e}")
        raise

def extract_file(file_path, dest_dir):
    print(f"Extracting {file_path} to {dest_dir}...")
    try:
        shutil.unpack_archive(file_path, dest_dir)
    except Exception as e:
        print(f"Extraction failed with shutil, trying tarfile directly: {e}")
        with tarfile.open(file_path, 'r:gz') as tar:
            tar.extractall(path=dest_dir)

def preprocess():
    # Clean up
    if os.path.exists(TRAIN_DIR):
        shutil.rmtree(TRAIN_DIR)
    if os.path.exists(VAL_DIR):
        shutil.rmtree(VAL_DIR)
    
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    
    temp_dir = "temp_download_v3"
    os.makedirs(temp_dir, exist_ok=True)
    
    # Filename
    filename = URL.split("/")[-1]
    file_path = os.path.join(temp_dir, filename)
    
    if not os.path.exists(file_path):
        download_file(URL, file_path)
    else:
        print("File already exists, skipping download.")
        
    extract_dir = os.path.join(temp_dir, "extracted")
    if os.path.exists(extract_dir):
        try:
            shutil.rmtree(extract_dir)
        except OSError:
            print("Warning: Could not fully clean up old extract dir, proceeding anyway.")
    os.makedirs(extract_dir, exist_ok=True)
    
    extract_file(file_path, extract_dir)
    
    source_root = os.path.join(extract_dir, "imagenette2-160")
    
    print("Re-organizing and splitting data...")
    
    classes = [d for d in os.listdir(os.path.join(source_root, "train")) 
               if os.path.isdir(os.path.join(source_root, "train", d))]
    
    # Subsample for speed
    MAX_TRAIN = 500
    MAX_VAL = 100
    
    for cls in classes:
        train_src = os.path.join(source_root, "train", cls)
        val_src = os.path.join(source_root, "val", cls)
        
        all_images = []
        if os.path.exists(train_src):
            all_images.extend([os.path.join(train_src, f) for f in os.listdir(train_src)])
        if os.path.exists(val_src):
            all_images.extend([os.path.join(val_src, f) for f in os.listdir(val_src)])
            
        random.shuffle(all_images)
        
        # Split and Subsample
        # Take first MAX_TRAIN for train
        train_imgs = all_images[:MAX_TRAIN]
        # Take next MAX_VAL for val
        val_imgs = all_images[MAX_TRAIN:MAX_TRAIN+MAX_VAL]
        
        os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
        os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)
        
        for p in train_imgs:
            shutil.copy(p, os.path.join(TRAIN_DIR, cls, os.path.basename(p)))
        for p in val_imgs:
            shutil.copy(p, os.path.join(VAL_DIR, cls, os.path.basename(p)))
            
    print("Cleanup...")
    # shutil.rmtree(temp_dir) # Keep temp for now in case we need to debug
    print("Data preprocessing complete.")

if __name__ == "__main__":
    preprocess()
