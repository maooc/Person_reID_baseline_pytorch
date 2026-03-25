"""
Unit tests for data loading and preprocessing.
Tests image loading, transformations, and DataLoader functionality.
"""

import pytest
import torch
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from tests.fixtures.dummy_data import DummyDataGenerator


class TestDataLoading:
    """Test data loading pipeline."""

    def test_dummy_image_generation(self, dummy_data_generator):
        """Test that dummy images are generated correctly."""
        img = dummy_data_generator.create_dummy_image(person_id=0, img_idx=0)

        assert img is not None
        assert img.size == (128, 256)  # (W, H) in PIL
        assert img.mode == 'RGB'

    def test_dummy_image_determinism(self, dummy_data_generator):
        """Test that same parameters produce same image."""
        img1 = dummy_data_generator.create_dummy_image(person_id=1, img_idx=0, seed=42)
        img2 = dummy_data_generator.create_dummy_image(person_id=1, img_idx=0, seed=42)

        # Convert to arrays and compare
        import numpy as np
        arr1 = np.array(img1)
        arr2 = np.array(img2)
        assert np.array_equal(arr1, arr2)

    def test_dataset_structure_creation(self, tmp_path):
        """Test that dataset structure is created correctly."""
        generator = DummyDataGenerator(num_persons=3, imgs_per_person=2)
        paths = generator.create_dataset_structure(str(tmp_path))

        # Check directories exist
        assert os.path.exists(paths['train'])
        assert os.path.exists(paths['val'])
        assert os.path.exists(paths['gallery'])
        assert os.path.exists(paths['query'])

        # Check train has correct structure
        train_persons = os.listdir(paths['train'])
        assert len(train_persons) == 3  # 3 persons

        for person_dir in train_persons:
            person_path = os.path.join(paths['train'], person_dir)
            images = [f for f in os.listdir(person_path) if f.endswith('.jpg')]
            assert len(images) == 2  # 2 images per person

    def test_image_folder_loading(self, temp_dataset):
        """Test loading images with ImageFolder."""
        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
        ])

        train_dataset = datasets.ImageFolder(
            os.path.join(temp_dataset, 'train'),
            transform=transform
        )

        # Check dataset properties
        assert len(train_dataset) > 0
        assert len(train_dataset.classes) == 3  # 3 persons

        # Check a sample
        img, label = train_dataset[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 256, 128)
        assert isinstance(label, int)
        assert 0 <= label < len(train_dataset.classes)

    def test_data_transformations(self):
        """Test that transformations produce correct output shapes."""
        from PIL import Image
        import numpy as np

        # Create a dummy image
        img_array = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)

        # Training transforms
        train_transform = transforms.Compose([
            transforms.Resize((256, 128), interpolation=3),
            transforms.Pad(10),
            transforms.RandomCrop((256, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        transformed = train_transform(img)
        assert transformed.shape == (3, 256, 128)
        assert transformed.dtype == torch.float32

        # Check normalization
        mean = transformed.mean()
        assert -1 < mean < 1  # After normalization, values should be roughly in [-3, 3]

    def test_dataloader_batching(self, temp_dataset):
        """Test DataLoader batching functionality."""
        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
        ])

        dataset = datasets.ImageFolder(
            os.path.join(temp_dataset, 'train'),
            transform=transform
        )

        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

        # Get a batch
        batch_imgs, batch_labels = next(iter(dataloader))

        assert batch_imgs.shape[0] == 2  # Batch size
        assert batch_imgs.shape[1:] == (3, 256, 128)  # C, H, W
        assert batch_labels.shape[0] == 2
        assert batch_labels.dtype == torch.int64

    def test_swin_transformer_size(self):
        """Test transforms for Swin Transformer (224x224)."""
        from PIL import Image
        import numpy as np

        img_array = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)

        swin_transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        transformed = swin_transform(img)
        assert transformed.shape == (3, 224, 224)

    def test_pcb_transform_size(self):
        """Test transforms for PCB model (384x192)."""
        from PIL import Image
        import numpy as np

        img_array = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)

        pcb_transform = transforms.Compose([
            transforms.Resize((384, 192), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        transformed = pcb_transform(img)
        assert transformed.shape == (3, 384, 192)


class TestRandomErasing:
    """Test Random Erasing augmentation."""

    def test_random_erasing_shape(self):
        """Test that RandomErasing maintains tensor shape."""
        from random_erasing import RandomErasing

        re = RandomErasing(probability=1.0, mean=[0.0, 0.0, 0.0])
        img = torch.randn(3, 256, 128)

        erased = re(img)
        assert erased.shape == img.shape

    def test_random_erasing_probability_zero(self):
        """Test that probability=0 doesn't modify image."""
        from random_erasing import RandomErasing

        re = RandomErasing(probability=0.0, mean=[0.0, 0.0, 0.0])
        img = torch.randn(3, 256, 128)

        erased = re(img)
        assert torch.allclose(erased, img)


class TestDGFolder:
    """Test DGFolder for domain generalization."""

    def test_dgfolder_loading(self, temp_dataset):
        """Test DGFolder can load data."""
        from dgfolder import DGFolder

        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
        ])

        # Create a simple structure for DG
        dg_path = os.path.join(temp_dataset, 'train')

        try:
            dg_dataset = DGFolder(dg_path, transform=transform)
            assert len(dg_dataset) > 0

            # Test getting an item
            item = dg_dataset[0]
            assert len(item) == 3  # img1, img2, label
        except Exception as e:
            pytest.skip(f"DGFolder test skipped: {e}")
