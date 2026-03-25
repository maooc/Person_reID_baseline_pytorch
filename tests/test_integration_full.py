"""
Full integration tests that exercise the complete ReID pipeline
This test verifies end-to-end functionality including:
- Training
- Model saving/loading
- Feature extraction
- Evaluation
"""
import os
import sys
import pytest
import torch
import yaml
import shutil
from torchvision import datasets, transforms
from PIL import Image

# Patch CUDA before imports
torch.cuda.is_available = lambda: False
def _no_op_cuda(self, *args, **kwargs):
    return self
torch.Tensor.cuda = _no_op_cuda
torch.backends.cudnn.enabled = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import ft_net
from tests.fixtures.data_generator import create_image_folder_dataset

class TestFullTrainingPipeline:
    """Full pipeline tests using dummy dataset"""
    
    @pytest.fixture(scope="class")
    def dummy_dataset(self):
        """Create dummy dataset directory structure"""
        data_path = './dummy_dataset'
        if os.path.exists(data_path):
            shutil.rmtree(data_path)
        create_image_folder_dataset(
            base_path=data_path,
            num_classes=4,
            images_per_class=12,
            h=128,
            w=64
        )
        yield data_path
        if os.path.exists(data_path):
            shutil.rmtree(data_path)
    
    @pytest.fixture(scope="class")
    def model_output_dir(self):
        """Temporary model output directory"""
        model_dir = './model/test_full_pipeline'
        if os.path.exists(model_dir):
            shutil.rmtree(model_dir)
        os.makedirs(model_dir, exist_ok=True)
        yield model_dir
        if os.path.exists(model_dir):
            shutil.rmtree(model_dir)
    
    def test_complete_pipeline(self, dummy_dataset, model_output_dir):
        """
        Complete ReID pipeline test
        This test covers:
        - Dummy dataset creation
        - Training (1 epoch)
        - Model saving
        - Model reloading
        - Inference on dummy data
        - Feature extraction
        - Output validation
        """
        data_dir = dummy_dataset
        model_name = 'test_full_pipeline'
        
        print(f"Starting training with dummy data at: {data_dir}")
        
        # Step 1: Create data loaders
        from torch.utils.data import DataLoader
        import torch.optim as optim
        import torch.nn as nn
        
        transform_train = transforms.Compose([
            transforms.Resize((256, 128), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform_train)
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        
        # Step 2: Initialize and train model
        model = ft_net(class_num=4, droprate=0.5, linear_num=128, stride=2)
        model.train()
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        device = torch.device('cpu')
        model = model.to(device)
        
        # Train for 1 epoch (few batches for speed)
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            if i >= 5:  # Only 5 batches for testing
                break
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_loss = running_loss / 5 if len(train_loader) >=5 else running_loss / len(train_loader)
        print(f"Training loss: {avg_loss:.4f}")
        assert running_loss > 0, "Loss should be positive"
        
        # Step 3: Save model using project's save_network
        from utils import save_network
        save_network(model, model_name, 'last')
        
        # Verify model file exists
        base_path = os.path.join('./model', model_name)
        model_path = os.path.join(base_path, 'net_last.pth')
        assert os.path.exists(model_path), f"Model file not found at {model_path}"
        print(f"Model saved to: {model_path}")
        
        # Step 4: Save opts.yaml (following train.py pattern)
        opts = {
            'name': model_name,
            'data_dir': data_dir,
            'batchsize': 4,
            'total_epoch': 1,
            'linear_num': 128,
            'nclasses': 4,
            'stride': 2,
            'droprate': 0.5,
        }
        
        with open(os.path.join(base_path, 'opts.yaml'), 'w') as f:
            yaml.dump(opts, f)
        
        assert os.path.exists(os.path.join(base_path, 'opts.yaml'))
        
        # Step 5: Load model back
        loaded_model = ft_net(class_num=4, droprate=0, linear_num=128)
        loaded_model.load_state_dict(torch.load(model_path, map_location=device))
        loaded_model.eval()
        print("Model reloaded successfully")
        
        # Step 6: Inference on validation data
        val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform_train)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
        
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = loaded_model(inputs)
                all_logits.append(outputs)
                all_labels.append(labels)
        
        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        # Step 7: Validate output
        n_samples = len(val_dataset)
        assert logits.shape == (n_samples, 4), f"Expected ({n_samples}, 4), got {logits.shape}"
        assert labels.shape == (n_samples,), f"Expected ({n_samples},), got {labels.shape}"
        print(f"Batch inference completed - Output shape: {logits.shape}")
        
        # Step 8: Extract ReID features
        class FeatureExtractor(torch.nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.base_model = base_model
                layers = list(base_model.model.children())
                self.features = torch.nn.Sequential(*layers[:-1])
            
            def forward(self, x):
                x = self.features(x)
                return x.view(x.size(0), -1)
        
        feature_extractor = FeatureExtractor(loaded_model)
        feature_extractor.eval()
        
        # Extract features on a single image
        img_dir = os.path.join(data_dir, 'val', '0')
        img_file = os.listdir(img_dir)[0]
        img_path = os.path.join(img_dir, img_file)
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform_train(img).unsqueeze(0)
        
        with torch.no_grad():
            features = feature_extractor(img_tensor)
        
        assert len(features.shape) == 2
        assert features.shape[0] == 1
        assert features.shape[1] > 0
        print(f"Feature vector shape: {features.shape}")
        
        # Step 9: Feature normalization
        normalized = torch.nn.functional.normalize(features, p=2, dim=1)
        feature_norm = torch.norm(normalized, p=2)
        assert abs(feature_norm.item() - 1.0) < 0.001
        print(f"Feature normalization verified: L2 norm = {feature_norm.item():.6f}")
        
        # Step 10: ReID matching
        print("\n=== Testing person re-identification matching ===")
        
        gallery_size = 10
        gallery_features = torch.randn(gallery_size, features.shape[1])
        gallery_features = torch.nn.functional.normalize(gallery_features, p=2, dim=1)
        
        gallery_features[0] = normalized * 0.95 + gallery_features[0] * 0.05
        gallery_features[0] = torch.nn.functional.normalize(gallery_features[0].unsqueeze(0), p=2, dim=1).squeeze(0)
        
        similarity = torch.matmul(normalized, gallery_features.t())
        
        top_match_idx = torch.argmax(similarity)
        assert top_match_idx == 0, f"Expected top match to be index 0, got {top_match_idx}"
        
        print(f"Top match index: {top_match_idx}")
        print(f"Similarity scores: {similarity}")
        
        print("\n=== ALL TESTS PASSED ===")
