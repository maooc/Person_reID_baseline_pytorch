"""
Data generation utilities for testing
Provides functions to create synthetic test data without external dependencies
"""
import os
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

def create_synthetic_image(h=256, w=128, mode='RGB'):
    """Create a synthetic PIL Image for testing"""
    # Generate random noise image
    img_array = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(img_array)

def create_synthetic_batch(batch_size=4, h=256, w=128, normalize=True):
    """Create a batch of synthetic images as tensor"""
    images = []
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]) if normalize else transforms.ToTensor()
    
    for _ in range(batch_size):
        img = create_synthetic_image(h, w)
        images.append(transform(img))
    
    return torch.stack(images)

def create_dummy_reid_data(num_query=10, num_gallery=50, feature_dim=512):
    """Create dummy ReID data for evaluation testing"""
    query_features = torch.randn(num_query, feature_dim)
    gallery_features = torch.randn(num_gallery, feature_dim)
    
    # Normalize features
    query_features = torch.nn.functional.normalize(query_features, p=2, dim=1)
    gallery_features = torch.nn.functional.normalize(gallery_features, p=2, dim=1)
    
    # Create labels (some overlapping identities)
    num_classes = min(5, num_query)
    query_labels = np.random.randint(0, num_classes, num_query)
    gallery_labels = np.random.randint(0, num_classes, num_gallery)
    
    # Create camera IDs (0 or 1)
    query_cams = np.random.randint(0, 2, num_query)
    gallery_cams = np.random.randint(0, 2, num_gallery)
    
    return {
        'query_features': query_features,
        'gallery_features': gallery_features,
        'query_labels': query_labels,
        'gallery_labels': gallery_labels,
        'query_cams': query_cams,
        'gallery_cams': gallery_cams
    }

def create_temp_test_directory(base_path='./test_temp'):
    """Create temporary directory structure for testing"""
    os.makedirs(base_path, exist_ok=True)
    os.makedirs(os.path.join(base_path, 'train'), exist_ok=True)
    os.makedirs(os.path.join(base_path, 'val'), exist_ok=True)
    os.makedirs(os.path.join(base_path, 'query'), exist_ok=True)
    os.makedirs(os.path.join(base_path, 'gallery'), exist_ok=True)
    
    # Create some dummy class directories
    for i in range(5):
        os.makedirs(os.path.join(base_path, 'train', f'class_{i}'), exist_ok=True)
        os.makedirs(os.path.join(base_path, 'val', f'class_{i}'), exist_ok=True)
    
    return base_path

def cleanup_temp_directory(path):
    """Clean up temporary test directory"""
    import shutil
    if os.path.exists(path):
        shutil.rmtree(path)

def create_image_folder_dataset(base_path, num_classes=5, images_per_class=20, h=256, w=128):
    """
    Create a complete ImageFolder-compatible dataset with actual images
    
    Args:
        base_path: Root directory for the dataset
        num_classes: Number of identity classes
        images_per_class: Number of images per class
        h, w: Image dimensions
    
    Directory structure:
        base_path/
            train/
                class_0/
                    img_0.jpg
                    ...
                class_1/
                ...
            val/
                class_0/
                ...
    """
    # Create train and val splits
    for split in ['train', 'val']:
        split_path = os.path.join(base_path, split)
        os.makedirs(split_path, exist_ok=True)
        
        for cls in range(num_classes):
            cls_path = os.path.join(split_path, f'{cls}')  # Use numeric class names to match real datasets
            os.makedirs(cls_path, exist_ok=True)
            
            # Create images
            for img_idx in range(images_per_class):
                img = create_synthetic_image(h, w)
                img_path = os.path.join(cls_path, f'img_{split}_{cls}_{img_idx}.jpg')
                img.save(img_path)
    
    return base_path

def create_minimal_test_dataset(base_path='./test_dummy_data', num_classes=3, images_per_class=10):
    """Create a minimal dataset for fast testing"""
    return create_image_folder_dataset(
        base_path=base_path,
        num_classes=num_classes,
        images_per_class=images_per_class,
        h=128,  # Smaller size for faster testing
        w=64
    )

class SyntheticImageFolder:
    """Mimics ImageFolder behavior with synthetic data"""
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.classes = [f'class_{i}' for i in range(10)]
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.samples = []
        
        # Generate dummy samples
        for i in range(100):
            label = i % 10
            path = os.path.join(root, self.classes[label], f'img_{i}.jpg')
            self.samples.append((path, label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = create_synthetic_image()
        
        if self.transform:
            img = self.transform(img)
        
        return img, label
