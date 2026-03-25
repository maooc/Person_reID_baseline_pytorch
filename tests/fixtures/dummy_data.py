"""
Dummy data generators for testing.
Provides synthetic data without requiring real datasets.
"""

import os
import torch
import numpy as np
from PIL import Image
import tempfile
import shutil
from torchvision import transforms


class DummyDataGenerator:
    """Generate dummy data for ReID testing."""

    def __init__(self, num_persons=5, imgs_per_person=3, img_size=(256, 128)):
        """
        Args:
            num_persons: Number of unique person IDs
            imgs_per_person: Images per person
            img_size: (H, W) of generated images
        """
        self.num_persons = num_persons
        self.imgs_per_person = imgs_per_person
        self.img_size = img_size
        self.temp_dir = None

    def create_dummy_image(self, person_id, img_idx, seed=None):
        """Create a synthetic person image with deterministic patterns.

        Args:
            person_id: ID of the person (affects color pattern)
            img_idx: Image index (affects noise pattern)
            seed: Random seed for reproducibility

        Returns:
            PIL Image
        """
        if seed is not None:
            np.random.seed(seed + person_id * 100 + img_idx)

        # Create a base color based on person_id
        base_color = [
            (person_id * 50) % 255,
            (person_id * 80) % 255,
            (person_id * 110) % 255
        ]

        # Create image array
        img_array = np.zeros((*self.img_size, 3), dtype=np.uint8)

        # Fill with base color
        for c in range(3):
            img_array[:, :, c] = base_color[c]

        # Add some pattern variation based on img_idx
        pattern_type = img_idx % 3
        if pattern_type == 0:
            # Vertical stripes
            for i in range(0, self.img_size[1], 20):
                img_array[:, i:i+10, :] = (img_array[:, i:i+10, :] * 0.7).astype(np.uint8)
        elif pattern_type == 1:
            # Horizontal stripes
            for i in range(0, self.img_size[0], 30):
                img_array[i:i+15, :, :] = (img_array[i:i+15, :, :] * 0.7).astype(np.uint8)
        else:
            # Random noise pattern
            noise = np.random.randint(0, 30, (*self.img_size, 3), dtype=np.uint8)
            img_array = np.clip(img_array.astype(np.int16) + noise - 15, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def create_dataset_structure(self, base_dir):
        """Create a mock Market-1501 style dataset structure.

        Args:
            base_dir: Base directory for the dataset

        Returns:
            Dictionary with paths to created directories
        """
        paths = {
            'train': os.path.join(base_dir, 'train'),
            'val': os.path.join(base_dir, 'val'),
            'gallery': os.path.join(base_dir, 'gallery'),
            'query': os.path.join(base_dir, 'query')
        }

        for path in paths.values():
            os.makedirs(path, exist_ok=True)

        # Create train data
        for person_id in range(self.num_persons):
            person_dir = os.path.join(paths['train'], f'{person_id:04d}')
            os.makedirs(person_dir, exist_ok=True)

            for img_idx in range(self.imgs_per_person):
                img = self.create_dummy_image(person_id, img_idx)
                img_name = f'{person_id:04d}_c1s1_{img_idx:06d}_00.jpg'
                img.save(os.path.join(person_dir, img_name))

        # Create val data (1 image per person)
        for person_id in range(self.num_persons):
            person_dir = os.path.join(paths['val'], f'{person_id:04d}')
            os.makedirs(person_dir, exist_ok=True)
            img = self.create_dummy_image(person_id, 999)
            img_name = f'{person_id:04d}_c1s1_999999_00.jpg'
            img.save(os.path.join(person_dir, img_name))

        # Create gallery data (all persons) - ImageFolder expects subdirectories
        for person_id in range(self.num_persons):
            person_dir = os.path.join(paths['gallery'], f'{person_id:04d}')
            os.makedirs(person_dir, exist_ok=True)
            img = self.create_dummy_image(person_id, 500)
            img_name = f'{person_id:04d}_c1s1_500000_00.jpg'
            img.save(os.path.join(person_dir, img_name))

        # Create query data (subset of persons) - ImageFolder expects subdirectories
        query_persons = list(range(min(3, self.num_persons)))
        for person_id in query_persons:
            person_dir = os.path.join(paths['query'], f'{person_id:04d}')
            os.makedirs(person_dir, exist_ok=True)
            img = self.create_dummy_image(person_id, 600)
            img_name = f'{person_id:04d}_c2s2_600000_01.jpg'
            img.save(os.path.join(person_dir, img_name))

        return paths

    def setup_temp_dataset(self):
        """Create a temporary dataset and return its path.

        Returns:
            Path to temporary dataset directory
        """
        self.temp_dir = tempfile.mkdtemp(prefix='reid_test_')
        self.create_dataset_structure(self.temp_dir)
        return self.temp_dir

    def cleanup(self):
        """Remove temporary dataset if created."""
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None

    def get_transforms(self, mode='train', use_swin=False):
        """Get standard transforms for testing.

        Args:
            mode: 'train' or 'val'
            use_swin: Whether to use Swin Transformer size (224x224)

        Returns:
            torchvision.transforms.Compose
        """
        if use_swin:
            h, w = 224, 224
        else:
            h, w = self.img_size

        if mode == 'train':
            return transforms.Compose([
                transforms.Resize((h, w), interpolation=3),
                transforms.Pad(10),
                transforms.RandomCrop((h, w)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((h, w), interpolation=3),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])


class DummyTensorGenerator:
    """Generate dummy tensors for direct testing."""

    @staticmethod
    def create_batch(batch_size=4, channels=3, height=256, width=128, seed=42):
        """Create a batch of random image tensors.

        Args:
            batch_size: Number of images in batch
            channels: Number of channels (usually 3 for RGB)
            height: Image height
            width: Image width
            seed: Random seed

        Returns:
            torch.Tensor of shape (B, C, H, W)
        """
        torch.manual_seed(seed)
        return torch.randn(batch_size, channels, height, width)

    @staticmethod
    def create_labels(batch_size=4, num_classes=10, seed=42):
        """Create random labels.

        Args:
            batch_size: Number of labels
            num_classes: Number of classes
            seed: Random seed

        Returns:
            torch.Tensor of shape (B,)
        """
        torch.manual_seed(seed)
        return torch.randint(0, num_classes, (batch_size,))

    @staticmethod
    def create_features(num_samples=10, feature_dim=512, seed=42):
        """Create random feature vectors.

        Args:
            num_samples: Number of feature vectors
            feature_dim: Dimension of each feature
            seed: Random seed

        Returns:
            torch.Tensor of shape (N, D)
        """
        torch.manual_seed(seed)
        features = torch.randn(num_samples, feature_dim)
        # Normalize to unit length (common in ReID)
        features = features / features.norm(dim=1, keepdim=True)
        return features


def create_minimal_dataset():
    """Create a minimal temporary dataset for quick testing.

    Returns:
        Tuple of (dataset_path, cleanup_function)
    """
    generator = DummyDataGenerator(num_persons=3, imgs_per_person=2)
    path = generator.setup_temp_dataset()

    def cleanup():
        generator.cleanup()

    return path, cleanup
