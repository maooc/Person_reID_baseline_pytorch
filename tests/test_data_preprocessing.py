"""Unit tests for data preprocessing pipeline"""
import pytest
import torch
from torchvision import transforms
from PIL import Image
import sys
sys.path.insert(0, '.')

from tests.fixtures import create_synthetic_image, create_synthetic_batch
from random_erasing import RandomErasing, RandomGrayscaleErasing

class TestDataPreprocessing:
    """Test data preprocessing operations"""
    
    def test_resize_transform(self, default_image_size):
        """Test image resizing"""
        h, w = default_image_size
        img = create_synthetic_image(h=100, w=50)
        
        transform = transforms.Resize((h, w), interpolation=3)
        img_resized = transform(img)
        
        assert img_resized.size == (w, h)  # PIL returns (width, height)
        assert isinstance(img_resized, Image.Image)
    
    def test_to_tensor_transform(self):
        """Test image to tensor conversion"""
        img = create_synthetic_image()
        transform = transforms.ToTensor()
        tensor = transform(img)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 128)  # (C, H, W)
        assert tensor.min() >= 0.0 and tensor.max() <= 1.0
    
    def test_normalization_transform(self):
        """Test image normalization"""
        img = create_synthetic_image()
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        tensor = transform(img)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 128)
        # Normalized values should have mean ~0 and std ~1
        assert tensor.mean() < 1.0 and tensor.mean() > -1.0
    
    def test_full_train_pipeline(self, default_image_size):
        """Test complete training data pipeline"""
        h, w = default_image_size
        img = create_synthetic_image()
        
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.Pad(10),
            transforms.RandomCrop((h, w)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        tensor = transform(img)
        assert tensor.shape == (3, h, w)
        assert isinstance(tensor, torch.Tensor)
    
    def test_full_val_pipeline(self, default_image_size):
        """Test complete validation data pipeline"""
        h, w = default_image_size
        img = create_synthetic_image()
        
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        tensor = transform(img)
        assert tensor.shape == (3, h, w)
        assert isinstance(tensor, torch.Tensor)
    
    def test_pcb_transform(self):
        """Test PCB model specific transforms"""
        h, w = 384, 192
        img = create_synthetic_image()
        
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        tensor = transform(img)
        assert tensor.shape == (3, h, w)
    
    def test_swin_transform(self):
        """Test Swin transformer specific transforms"""
        h, w = 224, 224
        img = create_synthetic_image()
        
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        tensor = transform(img)
        assert tensor.shape == (3, h, w)

class TestRandomErasing:
    """Test Random Erasing augmentation"""
    
    def test_random_erasing_initialization(self):
        """Test RandomErasing initialization"""
        eraser = RandomErasing(probability=0.5, mean=[0.0, 0.0, 0.0])
        assert eraser.probability == 0.5
        assert eraser.mean == [0.0, 0.0, 0.0]
    
    def test_random_erasing_apply(self):
        """Test RandomErasing application"""
        eraser = RandomErasing(probability=1.0, mean=[0.0, 0.0, 0.0])  # Always apply
        img_tensor = torch.rand(3, 256, 128)  # Random image tensor
        
        result = eraser(img_tensor)
        assert isinstance(result, torch.Tensor)
        assert result.shape == img_tensor.shape
    
    def test_random_erasing_no_op(self):
        """Test RandomErasing with probability 0"""
        eraser = RandomErasing(probability=0.0)
        img_tensor = torch.rand(3, 256, 128)
        img_copy = img_tensor.clone()
        
        result = eraser(img_tensor)
        assert torch.allclose(result, img_copy)  # Should be unchanged

class TestRandomGrayscaleErasing:
    """Test Random Grayscale Erasing augmentation"""
    
    def test_random_grayscale_erasing_initialization(self):
        """Test RandomGrayscaleErasing initialization"""
        eraser = RandomGrayscaleErasing(probability=0.5)
        assert eraser.probability == 0.5
    
    def test_random_grayscale_erasing_apply(self):
        """Test RandomGrayscaleErasing application"""
        eraser = RandomGrayscaleErasing(probability=1.0)  # Always apply
        img_tensor = torch.rand(3, 256, 128)  # Random image tensor
        
        result = eraser(img_tensor)
        assert isinstance(result, torch.Tensor)
        assert result.shape == img_tensor.shape
    
    def test_random_grayscale_erasing_no_op(self):
        """Test RandomGrayscaleErasing with probability 0"""
        eraser = RandomGrayscaleErasing(probability=0.0)
        img_tensor = torch.rand(3, 256, 128)
        img_copy = img_tensor.clone()
        
        result = eraser(img_tensor)
        assert torch.allclose(result, img_copy)  # Should be unchanged

class TestBatchProcessing:
    """Test batch data processing"""
    
    def test_synthetic_batch_creation(self):
        """Test synthetic batch creation"""
        batch_size = 8
        batch = create_synthetic_batch(batch_size=batch_size)
        
        assert isinstance(batch, torch.Tensor)
        assert batch.shape == (batch_size, 3, 256, 128)
    
    def test_synthetic_batch_custom_size(self):
        """Test synthetic batch with custom size"""
        batch_size = 4
        h, w = 224, 224
        batch = create_synthetic_batch(batch_size=batch_size, h=h, w=w)
        
        assert batch.shape == (batch_size, 3, h, w)
    
    def test_batch_normalization_range(self):
        """Test that batch values are in reasonable range after normalization"""
        batch = create_synthetic_batch(batch_size=4)
        
        # After ImageNet normalization, values should be in this range
        assert batch.min() > -5.0 and batch.max() < 5.0
    
    def test_batch_device_movement(self, device):
        """Test moving batch to different devices"""
        batch = create_synthetic_batch(batch_size=2)
        batch = batch.to(device)
        
        assert batch.device == device
