"""
Pytest configuration and shared fixtures.
"""

import pytest
import torch
import tempfile
import shutil
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.fixtures.dummy_data import DummyDataGenerator, create_minimal_dataset
from tests.fixtures.model_configs import ModelConfig, get_test_batch


@pytest.fixture(scope='session')
def device():
    """Get the device to use for testing."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def dummy_data_generator():
    """Provide a dummy data generator."""
    return DummyDataGenerator(num_persons=5, imgs_per_person=3)


@pytest.fixture
def temp_dataset():
    """Create a temporary dataset for testing.

    Yields:
        Path to temporary dataset directory
    """
    path, cleanup = create_minimal_dataset()
    yield path
    cleanup()


@pytest.fixture
def temp_model_dir():
    """Create a temporary directory for model saving/loading.

    Yields:
        Path to temporary directory
    """
    temp_dir = tempfile.mkdtemp(prefix='reid_model_test_')
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture(params=[
    ('ft_net', {'class_num': 3, 'linear_num': 128}),
    ('ft_net_dense', {'class_num': 3, 'linear_num': 128}),
])
def model_config(request):
    """Parameterized model configurations for testing."""
    name, kwargs = request.param
    return ModelConfig(name, **kwargs)


@pytest.fixture
def small_batch():
    """Create a small batch of test data."""
    return torch.randn(2, 3, 256, 128)


@pytest.fixture
def normalized_batch():
    """Create a normalized batch (after preprocessing)."""
    # Simulates output after normalization
    batch = torch.randn(2, 3, 256, 128)
    # Apply ImageNet normalization stats roughly
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (batch - mean) / std


@pytest.fixture
def sample_features():
    """Create sample feature vectors for distance testing."""
    torch.manual_seed(42)
    # Query features
    query = torch.randn(3, 512)
    query = query / query.norm(dim=1, keepdim=True)

    # Gallery features
    gallery = torch.randn(10, 512)
    gallery = gallery / gallery.norm(dim=1, keepdim=True)

    return query, gallery


@pytest.fixture
def sample_labels():
    """Create sample labels for evaluation testing."""
    # Query labels and camera IDs
    query_labels = torch.tensor([0, 1, 2])
    query_cams = torch.tensor([1, 2, 1])

    # Gallery labels and camera IDs
    gallery_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    gallery_cams = torch.tensor([1, 2, 1, 2, 1, 2, 1, 2, 1, 2])

    return query_labels, query_cams, gallery_labels, gallery_cams
