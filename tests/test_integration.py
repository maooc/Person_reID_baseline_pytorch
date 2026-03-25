"""Integration tests for end-to-end pipeline"""
import os
import sys
import shutil
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
import yaml

sys.path.insert(0, '.')

from model import ft_net, PCB, PCB_test
from utils import save_network, load_state_dict_mute, fuse_all_conv_bn
from tests.conftest import DummyDataset, DummyImageFolderDataset
from tests.fixtures import create_temp_test_directory, cleanup_temp_directory

class TestModelSaveLoad:
    """Test model saving and loading functionality"""
    
    def test_save_network(self, device, tmp_path):
        """Test saving model to disk"""
        class_num = 10
        model = ft_net(class_num=class_num, linear_num=512)
        model = model.to(device)
        
        # Create temp model directory
        model_dir = tmp_path / "model_test"
        model_dir.mkdir()
        os.makedirs(os.path.join("model", "test_save"), exist_ok=True)
        
        # Save model
        save_network(model, "test_save", "last")
        
        # Check if file exists
        save_path = os.path.join("model", "test_save", "net_last.pth")
        assert os.path.exists(save_path)
        
        # Clean up
        shutil.rmtree(os.path.join("model", "test_save"))
    
    def test_load_network(self, device):
        """Test loading saved model"""
        class_num = 10
        os.makedirs(os.path.join("model", "test_load"), exist_ok=True)
        
        # Create and save a model
        model1 = ft_net(class_num=class_num, linear_num=512)
        model1 = model1.to(device)
        save_network(model1, "test_load", "epoch_0")
        
        # Create new model and load weights
        model2 = ft_net(class_num=class_num, linear_num=512)
        save_path = os.path.join("model", "test_load", "net_epoch_0.pth")
        model2.load_state_dict(torch.load(save_path))
        model2 = model2.to(device)
        
        # Verify models produce same output
        batch_size = 2
        h, w = 256, 128
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        model1.eval()
        model2.eval()
        with torch.no_grad():
            output1 = model1(x)
            output2 = model2(x)
        
        assert torch.allclose(output1, output2, atol=1e-5)
        
        # Clean up
        shutil.rmtree(os.path.join("model", "test_load"))

class TestEndToEndTraining:
    """Test end-to-end training with dummy data"""
    
    def test_training_one_epoch(self, device):
        """Test training for one epoch with dummy data"""
        # Training parameters
        batch_size = 4
        num_classes = 5
        num_samples = 16  # Small dataset for fast testing
        h, w = 256, 128
        
        # Create dummy dataset with transforms
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = DummyDataset(num_samples=num_samples, num_classes=num_classes, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Create model, criterion, optimizer
        model = ft_net(class_num=num_classes, linear_num=512)
        model = model.to(device)
        model.train()
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        # Train for one epoch
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / num_samples
        epoch_acc = correct / total
        
        # Basic sanity checks
        assert epoch_loss > 0
        assert 0 <= epoch_acc <= 1.0
    
    def test_training_validation_loop(self, device):
        """Test training and validation loop"""
        batch_size = 4
        num_classes = 5
        h, w = 256, 128
        
        # Create datasets
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset = DummyDataset(num_samples=32, num_classes=num_classes, transform=transform)
        val_dataset = DummyDataset(num_samples=16, num_classes=num_classes, transform=transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Create model
        model = ft_net(class_num=num_classes, linear_num=512)
        model = model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        # Training phase
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)
        val_acc = correct / total
        
        # Just ensure the loop completes without errors
        assert train_loss > 0
        assert val_loss > 0
        assert 0 <= val_acc <= 1.0

class TestFeatureExtractionPipeline:
    """Test complete feature extraction pipeline"""
    
    def test_extract_features_from_dataloader(self, device):
        """Test feature extraction from a dataloader"""
        batch_size = 4
        num_classes = 5
        num_samples = 16
        h, w = 256, 128
        feature_dim = 512
        
        # Create dataset and dataloader
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = DummyDataset(num_samples=num_samples, num_classes=num_classes, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # Create model for feature extraction (remove classifier layer)
        model = ft_net(class_num=num_classes, linear_num=feature_dim)
        model.classifier.classifier = nn.Sequential()
        model = model.to(device)
        model.eval()
        
        # Extract features (similar to test.py extract_feature function)
        features = []
        
        with torch.no_grad():
            for inputs, _ in dataloader:
                inputs = inputs.to(device)
                
                # Original image
                ff = model(inputs)
                
                # Flipped image (as done in test.py)
                inv_idx = torch.arange(inputs.size(3)-1, -1, -1).long().to(device)
                inputs_flip = inputs.index_select(3, inv_idx)
                ff += model(inputs_flip)
                
                # Normalize
                fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
                ff = ff.div(fnorm.expand_as(ff))
                
                features.append(ff.cpu())
        
        features = torch.cat(features, dim=0)
        
        # Verify feature dimensions
        assert features.shape == (num_samples, feature_dim)
        # Verify normalization
        norms = torch.norm(features, p=2, dim=1)
        for norm in norms:
            assert torch.isclose(norm, torch.tensor(1.0), atol=1e-5)
    
    def test_pcb_feature_extraction(self, device):
        """Test PCB model feature extraction"""
        batch_size = 4
        num_classes = 5
        num_samples = 8
        h, w = 384, 192
        
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = DummyDataset(num_samples=num_samples, num_classes=num_classes, h=h, w=w, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # Create PCB model for feature extraction
        base_model = PCB(num_classes)
        model = PCB_test(base_model)
        model = model.to(device)
        model.eval()
        
        features = []
        
        with torch.no_grad():
            for inputs, _ in dataloader:
                inputs = inputs.to(device)
                
                ff = model(inputs)  # Shape: (batch, 2048, 6)
                
                # Flipped image
                inv_idx = torch.arange(inputs.size(3)-1, -1, -1).long().to(device)
                inputs_flip = inputs.index_select(3, inv_idx)
                ff += model(inputs_flip)
                
                # Normalize (as done in test.py)
                fnorm = torch.norm(ff, p=2, dim=1, keepdim=True) * torch.sqrt(torch.tensor(6.0)).to(device)
                ff = ff.div(fnorm.expand_as(ff))
                ff = ff.view(ff.size(0), -1)  # Flatten to (batch, 2048 * 6)
                
                features.append(ff.cpu())
        
        features = torch.cat(features, dim=0)
        
        # Should be (num_samples, 2048 * 6)
        assert features.shape == (num_samples, 2048 * 6)

class TestFullEvaluationPipeline:
    """Test full ReID evaluation pipeline"""
    
    def test_full_evaluation(self, device):
        """Test complete evaluation pipeline: feature extraction -> matching -> metrics"""
        from evaluate_gpu import evaluate
        
        num_query = 10
        num_gallery = 50
        feature_dim = 512
        
        # Create dummy features
        query_features = torch.randn(num_query, feature_dim).to(device)
        gallery_features = torch.randn(num_gallery, feature_dim).to(device)
        
        # Normalize
        query_features = torch.nn.functional.normalize(query_features, p=2, dim=1)
        gallery_features = torch.nn.functional.normalize(gallery_features, p=2, dim=1)
        
        # Create labels and camera IDs (synthetic but valid)
        num_classes = 5
        query_labels = np.random.randint(0, num_classes, num_query)
        gallery_labels = np.random.randint(0, num_classes, num_gallery)
        query_cams = np.random.randint(0, 2, num_query)
        gallery_cams = np.random.randint(0, 2, num_gallery)
        
        # Run evaluation
        CMC = torch.IntTensor(num_gallery).zero_()
        ap = 0.0
        valid_queries = 0
        
        for i in range(num_query):
            ap_tmp, CMC_tmp = evaluate(
                query_features[i], query_labels[i], query_cams[i],
                gallery_features, gallery_labels, gallery_cams
            )
            
            if CMC_tmp[0] == -1:
                continue
            
            valid_queries += 1
            CMC = CMC + CMC_tmp
            ap += ap_tmp
        
        if valid_queries > 0:
            CMC = CMC.float() / valid_queries
            mAP = ap / valid_queries
            
            # Check metrics are in valid ranges
            rank1 = CMC[0].item()
            rank5 = CMC[4].item() if len(CMC) > 4 else CMC[-1].item()
            
            assert 0 <= rank1 <= 1.0
            assert 0 <= rank5 <= 1.0
            assert 0 <= mAP <= 1.0

class TestOptLoading:
    """Test option loading and config parsing"""
    
    def test_yaml_config_save_load(self, tmp_path):
        """Test saving and loading YAML config"""
        config = {
            'name': 'test_model',
            'batchsize': 32,
            'lr': 0.05,
            'total_epoch': 60,
            'stride': 2,
            'nclasses': 751,
            'linear_num': 512
        }
        
        # Save config
        config_path = tmp_path / "opts.yaml"
        with open(config_path, 'w') as fp:
            yaml.dump(config, fp, default_flow_style=False)
        
        # Load config
        with open(config_path, 'r') as stream:
            loaded_config = yaml.load(stream, Loader=yaml.FullLoader)
        
        assert loaded_config == config
        assert loaded_config['name'] == 'test_model'
        assert loaded_config['batchsize'] == 32
        assert loaded_config['nclasses'] == 751

class TestModelFuse:
    """Test model optimization (conv-bn fusion)"""
    
    def test_fuse_conv_bn(self, device):
        """Test fuse_all_conv_bn function"""
        class_num = 10
        batch_size = 2
        h, w = 256, 128
        
        # Create model
        model = ft_net(class_num=class_num, linear_num=512)
        model = model.to(device)
        model.eval()
        
        # Fuse conv and bn layers
        fused_model = fuse_all_conv_bn(model)
        
        # Test both models produce similar output
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        with torch.no_grad():
            output_orig = model(x)
            output_fused = fused_model(x)
        
        # Output should be similar (not necessarily identical due to floating point)
        assert output_orig.shape == output_fused.shape
        assert torch.allclose(output_orig, output_fused, atol=1e-3)

class TestTrainingSaveLoadCycle:
    """Test full training -> save -> load -> inference cycle"""
    
    def test_full_cycle(self, device):
        """Test complete training and deployment cycle"""
        import os
        import shutil
        
        # Configuration
        model_name = "test_cycle"
        batch_size = 4
        num_classes = 5
        h, w = 256, 128
        feature_dim = 512
        
        # 1. Create dummy training data
        transform = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset = DummyDataset(num_samples=32, num_classes=num_classes, transform=transform)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 2. Train model (minimal)
        model = ft_net(class_num=num_classes, linear_num=feature_dim)
        model = model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        # Train for a few iterations
        model.train()
        for i, (inputs, labels) in enumerate(train_loader):
            if i >= 2:  # Just 2 batches for speed
                break
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # 3. Save model
        os.makedirs(os.path.join("model", model_name), exist_ok=True)
        save_network(model, model_name, "test")
        
        # 4. Load model for inference
        loaded_model = ft_net(class_num=num_classes, linear_num=feature_dim)
        save_path = os.path.join("model", model_name, "net_test.pth")
        loaded_model.load_state_dict(torch.load(save_path))
        loaded_model.classifier.classifier = nn.Sequential()  # Remove classifier
        loaded_model = loaded_model.to(device)
        loaded_model.eval()
        
        # 5. Test inference with loaded model
        test_dataset = DummyDataset(num_samples=8, num_classes=num_classes, transform=transform)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
        
        all_features = []
        with torch.no_grad():
            for inputs, _ in test_loader:
                inputs = inputs.to(device)
                features = loaded_model(inputs)
                
                # Normalize
                fnorm = torch.norm(features, p=2, dim=1, keepdim=True)
                features = features.div(fnorm.expand_as(features))
                
                all_features.append(features.cpu())
        
        all_features = torch.cat(all_features, dim=0)
        
        # Verify
        assert all_features.shape == (8, feature_dim)
        
        # Clean up
        shutil.rmtree(os.path.join("model", model_name))
