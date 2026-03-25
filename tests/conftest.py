import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image
import tempfile
import shutil
from torchvision import transforms


@pytest.fixture
def dummy_image():
    return np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)


@pytest.fixture
def dummy_image_tensor():
    return torch.rand(4, 3, 256, 128)


@pytest.fixture
def dummy_labels():
    return torch.randint(0, 10, (4,))


@pytest.fixture
def dummy_feature_vectors():
    return torch.randn(10, 512)


@pytest.fixture
def dummy_query_features():
    return torch.randn(5, 512)


@pytest.fixture
def dummy_gallery_features():
    return torch.randn(20, 512)


@pytest.fixture
def dummy_query_labels():
    return torch.randint(0, 5, (5,))


@pytest.fixture
def dummy_gallery_labels():
    return torch.randint(0, 5, (20,))


@pytest.fixture
def dummy_query_cameras():
    return torch.randint(0, 3, (5,))


@pytest.fixture
def dummy_gallery_cameras():
    return torch.randint(0, 3, (20,))


@pytest.fixture
def standard_transform():
    return transforms.Compose([
        transforms.Resize((256, 128), interpolation=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


@pytest.fixture
def dummy_dataset_dir():
    temp_dir = tempfile.mkdtemp()
    
    train_dir = os.path.join(temp_dir, 'train')
    val_dir = os.path.join(temp_dir, 'val')
    gallery_dir = os.path.join(temp_dir, 'gallery')
    query_dir = os.path.join(temp_dir, 'query')
    
    for dir_path in [train_dir, val_dir, gallery_dir, query_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    num_identities = 5
    images_per_identity = 3
    
    for identity in range(num_identities):
        identity_dir = os.path.join(train_dir, f'{identity:04d}')
        os.makedirs(identity_dir, exist_ok=True)
        
        for img_idx in range(images_per_identity):
            img = Image.fromarray(
                np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
            )
            img.save(os.path.join(identity_dir, f'{identity:04d}_c1s1_{img_idx:02d}.jpg'))
    
    for identity in range(num_identities):
        identity_dir = os.path.join(val_dir, f'{identity:04d}')
        os.makedirs(identity_dir, exist_ok=True)
        
        for img_idx in range(2):
            img = Image.fromarray(
                np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
            )
            img.save(os.path.join(identity_dir, f'{identity:04d}_c1s1_{img_idx:02d}.jpg'))
    
    for identity in range(num_identities):
        for img_idx in range(3):
            img = Image.fromarray(
                np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
            )
            img.save(os.path.join(gallery_dir, f'{identity:04d}_c1s1_{img_idx:02d}.jpg'))
    
    for identity in range(num_identities):
        for img_idx in range(1):
            img = Image.fromarray(
                np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
            )
            img.save(os.path.join(query_dir, f'{identity:04d}_c1s1_{img_idx:02d}.jpg'))
    
    yield temp_dir
    
    shutil.rmtree(temp_dir)


@pytest.fixture
def dummy_model_path():
    temp_dir = tempfile.mkdtemp()
    model_dir = os.path.join(temp_dir, 'test_model')
    os.makedirs(model_dir, exist_ok=True)
    
    yield model_dir
    
    shutil.rmtree(temp_dir)


@pytest.fixture
def small_batch_size():
    return 4


@pytest.fixture
def num_classes():
    return 10


@pytest.fixture
def feature_dim():
    return 512


@pytest.fixture
def model():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model import ft_net
    return ft_net(class_num=751, droprate=0.5, stride=2, linear_num=512)
