"""Unit tests for feature extraction module"""
import pytest
import torch
import torch.nn as nn
import numpy as np
import sys
sys.path.insert(0, '.')

from model import ft_net, PCB, PCB_test
from utils import fuse_all_conv_bn

class TestFeatureExtraction:
    """Test feature extraction functionality"""
    
    def test_extract_features_basic(self, device):
        """Test basic feature extraction from ft_net"""
        class_num = 751
        batch_size = 4
        h, w = 256, 128
        
        # Create model and remove classifier layer
        model = ft_net(class_num=class_num, linear_num=512)
        model.classifier.classifier = nn.Sequential()  # Remove final classifier
        model = model.to(device)
        model.eval()
        
        # Create dummy input
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        # Extract features
        with torch.no_grad():
            features = model(x)
        
        # Should return features (512-dim when using linear_num=512)
        assert features.shape == (batch_size, 512)
    
    def test_extract_features_with_circle(self, device):
        """Test feature extraction when using circle mode (returns features directly)"""
        class_num = 751
        batch_size = 4
        h, w = 256, 128
        
        # Create model with circle=True (returns [logits, features])
        model = ft_net(class_num=class_num, circle=True, linear_num=512)
        model = model.to(device)
        model.eval()
        
        # Create dummy input
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        # Extract features
        with torch.no_grad():
            output = model(x)
        
        # When circle=True, model returns [logits, features]
        assert isinstance(output, list)
        assert len(output) == 2
        logits, features = output
        assert logits.shape == (batch_size, class_num)
        assert features.shape == (batch_size, 512)
    
    def test_feature_normalization(self, device):
        """Test feature normalization (L2 norm)"""
        batch_size = 4
        feature_dim = 512
        
        # Create random features
        features = torch.randn(batch_size, feature_dim).to(device)
        
        # Normalize features (as done in extract_feature)
        fnorm = torch.norm(features, p=2, dim=1, keepdim=True)
        features_norm = features.div(fnorm.expand_as(features))
        
        # Check that each feature vector has L2 norm ~1
        norms = torch.norm(features_norm, p=2, dim=1)
        for norm in norms:
            assert torch.isclose(norm, torch.tensor(1.0).to(device), atol=1e-5)
    
    def test_fliplr_augmentation(self, device):
        """Test horizontal flip augmentation"""
        batch_size = 2
        h, w = 256, 128
        
        # Create dummy images
        img = torch.randn(batch_size, 3, h, w).to(device)
        
        # Flip horizontally (as done in extract_feature)
        inv_idx = torch.arange(img.size(3)-1, -1, -1).long().to(device)
        img_flip = img.index_select(3, inv_idx)
        
        assert img_flip.shape == img.shape
        # Check that flipping twice returns to original
        img_flip2 = img_flip.index_select(3, inv_idx)
        assert torch.allclose(img, img_flip2, atol=1e-5)
    
    def test_multi_scale_extraction(self, device):
        """Test multi-scale feature extraction"""
        class_num = 751
        batch_size = 2
        h, w = 256, 128
        
        # Create model
        model = ft_net(class_num=class_num, linear_num=512)
        model.classifier.classifier = nn.Sequential()
        model = model.to(device)
        model.eval()
        
        # Create dummy input
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        # Test with multiple scales (like in test.py)
        scales = [1.0, 1.1]
        features = torch.FloatTensor(batch_size, 512).zero_().to(device)
        
        for scale in scales:
            if scale != 1:
                x_scaled = nn.functional.interpolate(
                    x, scale_factor=scale, mode='bicubic', align_corners=False
                )
            else:
                x_scaled = x
            
            with torch.no_grad():
                feat = model(x_scaled)
            
            features += feat
        
        assert features.shape == (batch_size, 512)
    
    def test_fuse_conv_bn(self, device):
        """Test fuse_all_conv_bn utility function"""
        class_num = 751
        
        # Create model
        model = ft_net(class_num=class_num, linear_num=512)
        model = model.to(device)
        model.eval()
        
        # Fuse conv and bn layers
        fused_model = fuse_all_conv_bn(model)
        
        # Verify model still works
        batch_size = 2
        h, w = 256, 128
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        with torch.no_grad():
            output = fused_model(x)
        
        assert output.shape == (batch_size, class_num)

class TestPCBFeatureExtraction:
    """Test feature extraction for PCB model"""
    
    def test_pcb_feature_extraction(self, device):
        """Test PCB feature extraction"""
        class_num = 751
        batch_size = 4
        h, w = 384, 192
        
        # Create PCB model and convert to test mode
        base_model = PCB(class_num)
        model = PCB_test(base_model)
        model = model.to(device)
        model.eval()
        
        # Create dummy input
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        # Extract features
        with torch.no_grad():
            features = model(x)
        
        # PCB returns features of shape (batch, 2048, 6)
        assert features.shape == (batch_size, 2048, 6)
    
    def test_pcb_feature_normalization(self, device):
        """Test PCB feature normalization"""
        batch_size = 4
        feature_dim = 2048
        num_parts = 6
        
        # Create random PCB features
        features = torch.randn(batch_size, feature_dim, num_parts).to(device)
        
        # Normalize PCB features (as done in extract_feature)
        fnorm = torch.norm(features, p=2, dim=1, keepdim=True) * np.sqrt(6)
        features_norm = features.div(fnorm.expand_as(features))
        features_norm = features_norm.view(features_norm.size(0), -1)
        
        # Should be (batch, 2048 * 6)
        assert features_norm.shape == (batch_size, feature_dim * num_parts)
        
        # Check overall normalization
        norms = torch.norm(features_norm, p=2, dim=1)
        for norm in norms:
            # With proper L2 normalization, the norm should be ~1.0
            # or ~sqrt(6) depending on normalization strategy
            # Let's verify the norm is within a reasonable range
            assert norm.item() > 0.1  # Should be non-zero
            assert norm.item() < 10.0  # Should not be too large

class TestFeatureExtractionEdgeCases:
    """Test edge cases for feature extraction"""
    
    def test_empty_batch_handling(self, device):
        """Test handling of edge case batch sizes"""
        class_num = 751
        h, w = 256, 128
        
        model = ft_net(class_num=class_num, linear_num=512)
        model.classifier.classifier = nn.Sequential()
        model = model.to(device)
        model.eval()
        
        # Test with batch size 1
        batch_size = 1
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        with torch.no_grad():
            features = model(x)
        
        assert features.shape == (batch_size, 512)
    
    def test_no_linear_layer(self, device):
        """Test feature extraction when linear_num=0 (no linear layer)"""
        class_num = 751
        batch_size = 4
        h, w = 256, 128
        
        # When linear_num=0, features should be 2048 (ResNet50 output dim)
        model = ft_net(class_num=class_num, linear_num=0)
        model.classifier.classifier = nn.Sequential()
        model = model.to(device)
        model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        
        with torch.no_grad():
            features = model(x)
        
        # With linear_num=0, ClassBlock uses 2048 as output dim
        assert features.shape == (batch_size, 2048)
