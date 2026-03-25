import pytest
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from random_erasing import RandomErasing, RandomGrayscaleErasing


class TestDataTransforms:
    
    def test_resize_transform(self, dummy_image, standard_transform):
        img = Image.fromarray(dummy_image)
        transformed = standard_transform(img)
        
        assert transformed.shape == (3, 256, 128), f"Expected shape (3, 256, 128), got {transformed.shape}"
    
    def test_to_tensor_conversion(self, dummy_image):
        img = Image.fromarray(dummy_image)
        to_tensor = transforms.ToTensor()
        tensor = to_tensor(img)
        
        assert isinstance(tensor, torch.Tensor), "Output should be a torch.Tensor"
        assert tensor.dtype == torch.float32, f"Expected torch.float32, got {tensor.dtype}"
        assert tensor.max() <= 1.0 and tensor.min() >= 0.0, "Values should be in [0, 1]"
    
    def test_normalization(self, dummy_image_tensor):
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        normalized = normalize(dummy_image_tensor)
        
        assert normalized.shape == dummy_image_tensor.shape, "Shape should not change after normalization"
        assert not torch.allclose(normalized, dummy_image_tensor), "Normalization should change values"
    
    def test_random_horizontal_flip(self, dummy_image_tensor):
        hflip = transforms.RandomHorizontalFlip(p=1.0)
        flipped = hflip(dummy_image_tensor)
        
        assert flipped.shape == dummy_image_tensor.shape, "Shape should not change after flip"
        expected = torch.flip(dummy_image_tensor, dims=[3])
        assert torch.allclose(flipped, expected), "Horizontal flip should reverse width dimension"
    
    def test_random_crop(self, dummy_image):
        img = Image.fromarray(dummy_image)
        transform = transforms.Compose([
            transforms.Pad(10),
            transforms.RandomCrop((256, 128))
        ])
        cropped = transform(img)
        
        assert cropped.size == (128, 256), f"Expected size (128, 256), got {cropped.size}"
    
    def test_color_jitter(self, dummy_image):
        img = Image.fromarray(dummy_image)
        jitter = transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0)
        jittered = jitter(img)
        
        assert jittered.size == img.size, "Size should not change after color jitter"


class TestRandomErasing:
    
    def test_random_erasing_output_shape(self, dummy_image_tensor):
        erasing = RandomErasing(probability=1.0)
        erased = erasing(dummy_image_tensor.clone())
        
        assert erased.shape == dummy_image_tensor.shape, "Shape should not change after erasing"
    
    def test_random_erasing_probability_zero(self, dummy_image_tensor):
        erasing = RandomErasing(probability=0.0)
        erased = erasing(dummy_image_tensor.clone())
        
        assert torch.allclose(erased, dummy_image_tensor), "With p=0, image should not change"
    
    def test_random_erasing_probability_one(self, dummy_image_tensor):
        erasing = RandomErasing(probability=1.0)
        original = dummy_image_tensor.clone()
        erased = erasing(dummy_image_tensor.clone())
        
        assert erased.shape == original.shape, "Shape should not change after erasing"
    
    def test_random_erasing_grayscale_output_shape(self, dummy_image_tensor):
        erasing = RandomGrayscaleErasing(probability=1.0)
        erased = erasing(dummy_image_tensor.clone())
        
        assert erased.shape == dummy_image_tensor.shape, "Shape should not change after grayscale erasing"


class TestBatchProcessing:
    
    def test_batch_shape(self, dummy_image_tensor):
        batch_size, channels, height, width = dummy_image_tensor.shape
        
        assert batch_size == 4, f"Expected batch size 4, got {batch_size}"
        assert channels == 3, f"Expected 3 channels, got {channels}"
        assert height == 256, f"Expected height 256, got {height}"
        assert width == 128, f"Expected width 128, got {width}"
    
    def test_batch_normalization(self, dummy_image_tensor):
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        normalized = normalize(dummy_image_tensor)
        
        assert normalized.shape[0] == dummy_image_tensor.shape[0], "Batch size should be preserved"
        assert not torch.isnan(normalized).any(), "No NaN values after normalization"
        assert not torch.isinf(normalized).any(), "No Inf values after normalization"


class TestDatasetLoading:
    
    def test_dataset_creation(self, dummy_dataset_dir):
        from torchvision import datasets
        
        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = datasets.ImageFolder(
            os.path.join(dummy_dataset_dir, 'train'),
            transform=transform
        )
        
        assert len(dataset) > 0, "Dataset should not be empty"
        assert len(dataset.classes) == 5, f"Expected 5 classes, got {len(dataset.classes)}"
    
    def test_dataloader_batch_loading(self, dummy_dataset_dir):
        from torchvision import datasets
        from torch.utils.data import DataLoader
        
        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = datasets.ImageFolder(
            os.path.join(dummy_dataset_dir, 'train'),
            transform=transform
        )
        
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
        images, labels = next(iter(dataloader))
        
        assert images.shape[0] <= 4, "Batch size should be <= 4"
        assert images.shape[1] == 3, "Should have 3 channels"
        assert labels.shape[0] == images.shape[0], "Labels count should match images count"
    
    def test_dataset_class_mapping(self, dummy_dataset_dir):
        from torchvision import datasets
        
        dataset = datasets.ImageFolder(
            os.path.join(dummy_dataset_dir, 'train')
        )
        
        class_to_idx = dataset.class_to_idx
        assert len(class_to_idx) == 5, "Should have 5 identity classes"
        assert all(isinstance(v, int) for v in class_to_idx.values()), "All class indices should be integers"
