"""Direct integration tests that call training functions directly"""
import os
import sys
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import shutil
import yaml

# Patch CUDA before any imports
torch.cuda.is_available = lambda: False
def _no_op_cuda(self, *args, **kwargs):
    return self
torch.Tensor.cuda = _no_op_cuda
torch.backends.cudnn.enabled = False

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import ft_net
from random_erasing import RandomErasing
from utils import save_network
from tests.fixtures.data_generator import create_image_folder_dataset

class TestDirectTraining:
    """Direct training tests using internal API calls"""
    
    @pytest.fixture(scope="class")
    def test_data_dir(self):
        """Create a temporary dataset directory"""
        data_path = './test_direct_train_data'
        if os.path.exists(data_path):
            shutil.rmtree(data_path)
        create_image_folder_dataset(
            base_path=data_path,
            num_classes=4,
            images_per_class=16,
            h=128,
            w=64
        )
        yield data_path
        if os.path.exists(data_path):
            shutil.rmtree(data_path)
    
    @pytest.fixture(scope="class")
    def model_save_dir(self):
        """Temporary model directory"""
        model_dir = './model/test_direct_train'
        if os.path.exists(model_dir):
            shutil.rmtree(model_dir)
        os.makedirs(model_dir, exist_ok=True)
        yield model_dir
        if os.path.exists(model_dir):
            shutil.rmtree(model_dir)
    
    @pytest.fixture(scope="class")
    def data_loaders(self, test_data_dir):
        """Create data loaders for training/validation"""
        transform_train_list = [
            transforms.Resize((256, 128), interpolation=3),
            transforms.Pad(10),
            transforms.RandomCrop((256, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
        
        transform_val_list = [
            transforms.Resize((256, 128), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
        
        data_transforms = {
            'train': transforms.Compose(transform_train_list),
            'val': transforms.Compose(transform_val_list),
        }
        
        image_datasets = {
            x: datasets.ImageFolder(os.path.join(test_data_dir, x), data_transforms[x])
            for x in ['train', 'val']
        }
        
        dataloaders = {
            x: DataLoader(image_datasets[x], batch_size=8, shuffle=True, num_workers=0)
            for x in ['train', 'val']
        }
        
        dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
        class_names = image_datasets['train'].classes
        
        return dataloaders, dataset_sizes, class_names
    
    def test_complete_training_cycle(self, data_loaders, model_save_dir):
        """
        Complete training cycle:
        1. Initialize model
        2. Train for minimal epochs
        3. Save model
        4. Load model
        5. Run inference
        6. Extract features
        7. Verify outputs
        """
        dataloaders, dataset_sizes, class_names = data_loaders
        num_classes = len(class_names)
        
        # Step 1: Initialize model
        model = ft_net(
            class_num=num_classes,
            droprate=0.5,
            stride=2,
            linear_num=128  # Small dimension for speed
        )
        
        # Step 2: Setup training components
        criterion = nn.CrossEntropyLoss()
        
        # Optimizer setup (following train.py pattern)
        ignored_params = list(map(id, model.classifier.parameters()))
        base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
        classifier_params = model.classifier.parameters()
        
        optimizer = optim.SGD([
             {'params': base_params, 'lr': 0.001},
             {'params': classifier_params, 'lr': 0.01}
        ], weight_decay=5e-4, momentum=0.9, nesterov=True)
        
        # Step 3: Run minimal training (1 epoch)
        device = torch.device('cpu')
        model = model.to(device)
        model.train()
        
        running_loss = 0.0
        running_corrects = 0
        
        # Train for one epoch (limited batches for speed)
        max_batches = 5  # Only train on 5 batches for testing
        for batch_idx, (inputs, labels) in enumerate(dataloaders['train']):
            if batch_idx >= max_batches:
                break
                
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            _, preds = torch.max(outputs.data, 1)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
        
        epoch_loss = running_loss / (max_batches * inputs.size(0))
        epoch_acc = running_corrects.double() / (max_batches * inputs.size(0))
        
        print(f'Training complete - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}')
        
        # Verify training actually ran
        assert epoch_loss > 0, "Loss should be positive"
        assert 0 <= epoch_acc <= 1, "Accuracy should be between 0 and 1"
        
        # Step 4: Save model
        save_network(model, 'test_direct_train', 'test_epoch')
        
        # Verify model was saved
        model_path = os.path.join('./model', 'test_direct_train', 'net_test_epoch.pth')
        assert os.path.exists(model_path), f"Model file not found at {model_path}"
        
        # Step 5: Load model for inference
        model.eval()
        loaded_model = ft_net(class_num=num_classes, droprate=0, linear_num=128)
        loaded_model.load_state_dict(torch.load(model_path, map_location=device))
        loaded_model = loaded_model.to(device)
        loaded_model.eval()
        
        # Step 6: Run inference and check output dimensions
        test_inputs, test_labels = next(iter(dataloaders['val']))
        test_inputs = test_inputs.to(device)
        
        with torch.no_grad():
            outputs = loaded_model(test_inputs)
        
        # Verify output shape
        assert outputs.shape == (8, num_classes), f"Expected output shape (8, {num_classes}), got {outputs.shape}"
        
        # Verify outputs are valid probabilities/logits
        assert not torch.isnan(outputs).any(), "Outputs should not contain NaN"
        assert not torch.isinf(outputs).any(), "Outputs should not contain Inf"
        
        # Step 7: Extract features (modify model to return features)
        class FeatureModel(nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.base_model = base_model
                # Remove final classifier layer
                self.features = nn.Sequential(*list(base_model.model.children())[:-1])
                
            def forward(self, x):
                x = self.features(x)
                x = x.view(x.size(0), -1)
                return x
        
        feature_model = FeatureModel(loaded_model)
        feature_model.eval()
        
        with torch.no_grad():
            features = feature_model(test_inputs)
        
        # Verify feature dimensions (should match linear_num or final conv output)
        assert len(features.shape) == 2, "Features should be 2D tensor"
        assert features.shape[0] == 8, f"Expected 8 features, got {features.shape[0]}"
        assert features.shape[1] > 0, "Feature dimension should be positive"
        
        # Verify features are valid
        feature_norms = torch.norm(features, p=2, dim=1)
        assert torch.all(feature_norms > 0), "Features should have positive L2 norm"
        
        print(f"Feature extraction complete - Feature shape: {features.shape}")
        
        # Step 8: Save opts.yaml (like train.py does)
        opts = {
            'name': 'test_direct_train',
            'data_dir': './test_direct_train_data',
            'batchsize': 8,
            'total_epoch': 1,
            'lr': 0.01,
            'linear_num': 128,
            'stride': 2,
            'droprate': 0.5,
            'nclasses': num_classes,
        }
        
        with open(os.path.join('./model', 'test_direct_train', 'opts.yaml'), 'w') as f:
            yaml.dump(opts, f)
        
        assert os.path.exists(os.path.join('./model', 'test_direct_train', 'opts.yaml'))
    
    def test_model_save_load_cycle(self, data_loaders, model_save_dir):
        """Test that models can be saved and loaded correctly"""
        dataloaders, dataset_sizes, class_names = data_loaders
        num_classes = len(class_names)
        
        # Create and save model
        model = ft_net(class_num=num_classes, linear_num=256)
        save_network(model, 'test_direct_train', 'save_test')
        
        # Load model
        loaded_model = ft_net(class_num=num_classes, droprate=0, linear_num=256)
        model_path = os.path.join('./model', 'test_direct_train', 'net_save_test.pth')
        loaded_model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        loaded_model.eval()
        
        # Verify same output
        test_input = torch.randn(2, 3, 256, 128)
        
        model.eval()
        with torch.no_grad():
            out1 = model(test_input)
            out2 = loaded_model(test_input)
        
        # Outputs should be identical
        torch.testing.assert_close(out1, out2, rtol=1e-5, atol=1e-5)
    
    def test_feature_extraction_on_real_images(self, data_loaders):
        """Test feature extraction pipeline on real (dummy) images"""
        dataloaders, dataset_sizes, class_names = data_loaders
        num_classes = len(class_names)
        
        # Load a trained model (or use random init for testing pipeline)
        model = ft_net(class_num=num_classes, linear_num=128)
        model.eval()
        
        # Extract features from a batch
        inputs, labels = next(iter(dataloaders['val']))
        
        with torch.no_grad():
            # Get logits
            logits = model(inputs)
            
            # For feature extraction, we can modify model to get features
            # or use the model's intermediate outputs if supported
            class FeatureExtractor(nn.Module):
                def __init__(self, base_model):
                    super().__init__()
                    self.base_model = base_model
                    # Access the avgpool layer
                    layers = list(base_model.model.children())
                    self.features = nn.Sequential(*layers[:-1])  # Up to avgpool
                    
                def forward(self, x):
                    x = self.features(x)
                    return x.view(x.size(0), -1)  # Flatten
            
            feature_extractor = FeatureExtractor(model)
            features = feature_extractor(inputs)
        
        # Verify outputs
        assert logits.shape == (inputs.shape[0], num_classes)
        assert features.shape == (inputs.shape[0], 2048) or features.shape == (inputs.shape[0], 128)
        
        # Verify feature normalization
        normalized_features = torch.nn.functional.normalize(features, p=2, dim=1)
        norms = torch.norm(normalized_features, p=2, dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), rtol=1e-5, atol=1e-5)
