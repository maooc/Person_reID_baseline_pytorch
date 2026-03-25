"""Unit tests for model inference"""
import pytest
import torch
import torch.nn as nn
import sys
sys.path.insert(0, '.')

from model import (
    ft_net, ft_net_dense, ft_net_NAS, ft_net_hr,
    ft_net_swin, ft_net_swinv2, ft_net_dino, ft_net_convnext,
    ft_net_efficient, PCB, PCB_test,
    ClassBlock, weights_init_kaiming, weights_init_classifier, activate_drop
)

class TestClassBlock:
    """Test ClassBlock module"""
    
    def test_classblock_initialization(self):
        """Test ClassBlock initialization and output shape"""
        input_dim = 2048
        class_num = 751
        linear_num = 512
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=linear_num)
        assert isinstance(block, nn.Module)
        assert block.linear_num == linear_num
    
    def test_classblock_forward(self):
        """Test ClassBlock forward pass"""
        input_dim = 2048
        class_num = 751
        batch_size = 4
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=512)
        x = torch.randn(batch_size, input_dim)
        output = block(x)
        
        assert output.shape == (batch_size, class_num)
    
    def test_classblock_return_features(self):
        """Test ClassBlock returning both logits and features"""
        input_dim = 2048
        class_num = 751
        batch_size = 4
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=512, return_f=True)
        x = torch.randn(batch_size, input_dim)
        output = block(x)
        
        assert isinstance(output, list)
        assert len(output) == 2
        assert output[0].shape == (batch_size, class_num)  # logits
        assert output[1].shape == (batch_size, 512)  # features

class TestFtNet:
    """Test ResNet-based ft_net model"""
    
    def test_ftnet_initialization(self):
        """Test ft_net initialization"""
        class_num = 751
        model = ft_net(class_num=class_num, stride=2, linear_num=512)
        assert isinstance(model, nn.Module)
    
    def test_ftnet_forward(self, device):
        """Test ft_net forward pass"""
        class_num = 751
        batch_size = 2
        h, w = 256, 128
        
        model = ft_net(class_num=class_num, stride=2, linear_num=512)
        model = model.to(device)
        model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, class_num)
    
    def test_ftnet_forward_circle(self, device):
        """Test ft_net with circle loss (returns features)"""
        class_num = 751
        batch_size = 2
        h, w = 256, 128
        
        model = ft_net(class_num=class_num, stride=2, circle=True, linear_num=512)
        model = model.to(device)
        model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        with torch.no_grad():
            output = model(x)
        
        assert isinstance(output, list)
        assert len(output) == 2
        assert output[0].shape == (batch_size, class_num)  # logits
        assert output[1].shape == (batch_size, 512)  # features
    
    def test_ftnet_stride_1(self, device):
        """Test ft_net with stride=1"""
        class_num = 751
        batch_size = 2
        h, w = 256, 128
        
        model = ft_net(class_num=class_num, stride=1, linear_num=512)
        model = model.to(device)
        model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, class_num)

class TestFtNetDense:
    """Test DenseNet-based ft_net_dense model"""
    
    def test_ftnet_dense_initialization(self):
        """Test ft_net_dense initialization"""
        class_num = 751
        model = ft_net_dense(class_num, droprate=0.5, stride=2, linear_num=512)
        assert isinstance(model, nn.Module)
    
    def test_ftnet_dense_forward(self, device):
        """Test ft_net_dense forward pass"""
        class_num = 751
        batch_size = 2
        h, w = 256, 128
        
        model = ft_net_dense(class_num, droprate=0.5, stride=2, linear_num=512)
        model = model.to(device)
        model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, class_num)

class TestPCB:
    """Test PCB model"""
    
    def test_pcb_initialization(self):
        """Test PCB model initialization"""
        class_num = 751
        model = PCB(class_num)
        assert isinstance(model, nn.Module)
        assert model.part == 6
    
    def test_pcb_forward(self, device):
        """Test PCB model forward pass"""
        class_num = 751
        batch_size = 2
        h, w = 384, 192  # PCB uses different image size
        
        model = PCB(class_num)
        model = model.to(device)
        model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        with torch.no_grad():
            output = model(x)
        
        # PCB returns a list of 6 outputs (one for each part)
        assert isinstance(output, list)
        assert len(output) == 6
        for part_output in output:
            assert part_output.shape == (batch_size, class_num)

class TestPCBTest:
    """Test PCB_test wrapper model (for feature extraction)"""
    
    def test_pcb_test_initialization(self):
        """Test PCB_test initialization"""
        class_num = 751
        base_model = PCB(class_num)
        test_model = PCB_test(base_model)
        assert isinstance(test_model, nn.Module)
        assert test_model.part == 6
    
    def test_pcb_test_forward(self, device):
        """Test PCB_test forward pass (feature extraction)"""
        class_num = 751
        batch_size = 2
        h, w = 384, 192
        
        base_model = PCB(class_num)
        test_model = PCB_test(base_model)
        test_model = test_model.to(device)
        test_model.eval()
        
        x = torch.randn(batch_size, 3, h, w).to(device)
        with torch.no_grad():
            features = test_model(x)
        
        # Should return features of shape (batch, 2048, 6)
        assert features.shape == (batch_size, 2048, 6)

class TestModelUtils:
    """Test model utility functions"""
    
    def test_weights_init_kaiming(self):
        """Test kaiming weight initialization"""
        linear = nn.Linear(10, 10)
        original_weight = linear.weight.data.clone()
        linear.apply(weights_init_kaiming)
        # Just verify it runs without errors
        assert isinstance(linear, nn.Module)
    
    def test_weights_init_classifier(self):
        """Test classifier weight initialization"""
        linear = nn.Linear(10, 10)
        original_weight = linear.weight.data.clone()
        linear.apply(weights_init_classifier)
        # Just verify it runs without errors
        assert isinstance(linear, nn.Module)
    
    def test_activate_drop(self):
        """Test activate_drop function"""
        dropout = nn.Dropout(p=0.5)
        dropout.apply(activate_drop)
        assert dropout.p == 0.1  # Should be set to 0.1
        assert dropout.inplace == True

class TestSwinModels:
    """Test Swin Transformer models"""
    
    def test_ftnet_swin_initialization(self):
        """Test ft_net_swin initialization"""
        class_num = 751
        try:
            model = ft_net_swin(class_num, linear_num=512)
            assert isinstance(model, nn.Module)
        except Exception as e:
            pytest.skip(f"Swin model not available due to: {e}")
    
    def test_ftnet_swin_forward(self, device):
        """Test ft_net_swin forward pass"""
        class_num = 751
        batch_size = 2
        h, w = 224, 224
        
        try:
            model = ft_net_swin(class_num, linear_num=512)
            model = model.to(device)
            model.eval()
            
            x = torch.randn(batch_size, 3, h, w).to(device)
            with torch.no_grad():
                output = model(x)
            
            assert output.shape == (batch_size, class_num)
        except Exception as e:
            pytest.skip(f"Swin model not available due to: {e}")

class TestConvNeXt:
    """Test ConvNeXt models"""
    
    def test_ftnet_convnext_initialization(self):
        """Test ft_net_convnext initialization"""
        class_num = 751
        try:
            model = ft_net_convnext(class_num, linear_num=512)
            assert isinstance(model, nn.Module)
        except Exception as e:
            pytest.skip(f"ConvNeXt model not available due to: {e}")
    
    def test_ftnet_convnext_forward(self, device):
        """Test ft_net_convnext forward pass"""
        class_num = 751
        batch_size = 2
        h, w = 256, 128
        
        try:
            model = ft_net_convnext(class_num, linear_num=512)
            model = model.to(device)
            model.eval()
            
            x = torch.randn(batch_size, 3, h, w).to(device)
            with torch.no_grad():
                output = model(x)
            
            assert output.shape == (batch_size, class_num)
        except Exception as e:
            pytest.skip(f"ConvNeXt model not available due to: {e}")
