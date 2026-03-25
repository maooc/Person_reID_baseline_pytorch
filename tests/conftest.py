import os
import sys
import pytest
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

# Patch CUDA before any imports
def _patch_cuda_for_tests():
    """Patch torch.cuda to work in non-CUDA environments"""
    # Store original methods
    torch._original_cuda_is_available = torch.cuda.is_available
    torch._original_tensor_cuda = torch.Tensor.cuda
    
    # Disable CUDA availability
    torch.cuda.is_available = lambda: False
    
    # Patch .cuda() method to return the tensor itself (no-op)
    def _no_op_cuda(self, *args, **kwargs):
        return self
    
    torch.Tensor.cuda = _no_op_cuda

# Apply patch immediately
_patch_cuda_for_tests()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Default image size for ResNet50
DEFAULT_H, DEFAULT_W = 256, 128
SWIN_H, SWIN_W = 224, 224
PCB_H, PCB_W = 384, 192

class DummyDataset(Dataset):
    """Dummy dataset for testing with synthetic images"""
    def __init__(self, num_samples=100, num_classes=10, h=DEFAULT_H, w=DEFAULT_W, transform=None):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.h = h
        self.w = w
        self.transform = transform
        self.data = torch.randn(num_samples, 3, h, w)
        self.labels = torch.randint(0, num_classes, (num_samples,))
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        img = self.data[idx]
        label = self.labels[idx]
        
        # Convert to PIL Image-like format if transform expects it
        if self.transform:
            # Convert tensor to [0, 1] range and apply transform
            img = transforms.ToPILImage()(torch.clamp(img, 0, 1))
            img = self.transform(img)
        
        return img, label

class DummyImageFolderDataset(Dataset):
    """Dummy dataset that mimics ImageFolder structure"""
    def __init__(self, num_samples=50, num_classes=5, h=DEFAULT_H, w=DEFAULT_W, transform=None):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.h = h
        self.w = w
        self.transform = transform
        
        # Generate dummy imgs list similar to ImageFolder (path, label)
        self.imgs = []
        for i in range(num_samples):
            label = i % num_classes
            path = f"dummy/class_{label}/img_{i}.jpg"
            self.imgs.append((path, label))
            
        self.data = torch.randn(num_samples, 3, h, w)
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        img = self.data[idx]
        path, label = self.imgs[idx]
        
        if self.transform:
            img = transforms.ToPILImage()(torch.clamp(img, 0, 1))
            img = self.transform(img)
        
        return img, label

@pytest.fixture(scope="session")
def device():
    """Return torch device (cuda if available, else cpu)"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture(scope="session")
def default_image_size():
    """Return default image size (h, w)"""
    return (DEFAULT_H, DEFAULT_W)

@pytest.fixture(scope="session")
def swin_image_size():
    """Return image size for Swin transformer"""
    return (SWIN_H, SWIN_W)

@pytest.fixture(scope="session")
def pcb_image_size():
    """Return image size for PCB model"""
    return (PCB_H, PCB_W)

@pytest.fixture
def dummy_batch():
    """Return a dummy batch of images (batch_size, 3, h, w)"""
    batch_size = 4
    return torch.randn(batch_size, 3, DEFAULT_H, DEFAULT_W)

@pytest.fixture
def dummy_labels():
    """Return dummy labels for a batch"""
    batch_size = 4
    return torch.randint(0, 10, (batch_size,))

@pytest.fixture
def dummy_features():
    """Return dummy feature vectors (batch_size, feature_dim)"""
    batch_size = 8
    feature_dim = 512
    return torch.randn(batch_size, feature_dim)

@pytest.fixture
def dummy_pcb_features():
    """Return dummy PCB features (batch_size, feature_dim, num_parts)"""
    batch_size = 8
    feature_dim = 2048
    num_parts = 6
    return torch.randn(batch_size, feature_dim, num_parts)

@pytest.fixture
def dummy_dataset():
    """Return a small dummy dataset"""
    return DummyDataset(num_samples=100, num_classes=10)

@pytest.fixture
def dummy_dataloader():
    """Return a DataLoader with dummy data"""
    dataset = DummyDataset(num_samples=100, num_classes=10)
    return DataLoader(dataset, batch_size=8, shuffle=True)

@pytest.fixture
def small_dummy_dataloader():
    """Return a very small DataLoader for fast testing"""
    dataset = DummyDataset(num_samples=16, num_classes=5)
    return DataLoader(dataset, batch_size=4, shuffle=True)

@pytest.fixture
def data_transforms_train():
    """Return training data transforms"""
    return transforms.Compose([
        transforms.Resize((DEFAULT_H, DEFAULT_W), interpolation=3),
        transforms.Pad(10),
        transforms.RandomCrop((DEFAULT_H, DEFAULT_W)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

@pytest.fixture
def data_transforms_val():
    """Return validation data transforms"""
    return transforms.Compose([
        transforms.Resize((DEFAULT_H, DEFAULT_W), interpolation=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

@pytest.fixture
def dummy_query_features():
    """Dummy query features for evaluation test"""
    return torch.randn(10, 512)

@pytest.fixture
def dummy_gallery_features():
    """Dummy gallery features for evaluation test"""
    return torch.randn(50, 512)

@pytest.fixture
def dummy_query_labels():
    """Dummy query labels"""
    return np.random.randint(0, 5, 10)

@pytest.fixture
def dummy_gallery_labels():
    """Dummy gallery labels"""
    return np.random.randint(0, 5, 50)

@pytest.fixture
def dummy_query_cams():
    """Dummy query camera IDs"""
    return np.random.randint(0, 2, 10)

@pytest.fixture
def dummy_gallery_cams():
    """Dummy gallery camera IDs"""
    return np.random.randint(0, 2, 50)
