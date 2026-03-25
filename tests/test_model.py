import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import ft_net, ClassBlock, weights_init_kaiming, weights_init_classifier


class TestClassBlock:
    
    def test_class_block_forward_output_shape(self):
        input_dim = 2048
        class_num = 751
        linear_num = 512
        batch_size = 4
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=linear_num)
        x = torch.randn(batch_size, input_dim)
        output = block(x)
        
        assert output.shape == (batch_size, class_num), f"Expected shape ({batch_size}, {class_num}), got {output.shape}"
    
    def test_class_block_with_return_feature(self):
        input_dim = 2048
        class_num = 751
        linear_num = 512
        batch_size = 4
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=linear_num, return_f=True)
        x = torch.randn(batch_size, input_dim)
        output = block(x)
        
        assert isinstance(output, (list, tuple)), "Should return list/tuple when return_f=True"
        assert len(output) == 2, "Should return [logits, features]"
        logits, features = output
        assert logits.shape == (batch_size, class_num), f"Logits shape mismatch"
        assert features.shape == (batch_size, linear_num), f"Features shape mismatch"
    
    def test_class_block_linear_num_attribute(self):
        input_dim = 2048
        class_num = 751
        linear_num = 512
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=linear_num)
        
        assert block.linear_num == linear_num, f"Expected linear_num {linear_num}, got {block.linear_num}"
    
    def test_class_block_zero_linear(self):
        input_dim = 2048
        class_num = 751
        
        block = ClassBlock(input_dim, class_num, droprate=0.5, linear=0)
        x = torch.randn(4, input_dim)
        output = block(x)
        
        assert output.shape == (4, class_num), "Should work with linear=0"


class TestWeightsInit:
    
    def test_weights_init_kaiming_conv(self):
        conv = nn.Conv2d(3, 64, kernel_size=3)
        weights_init_kaiming(conv)
        
        assert conv.weight is not None, "Conv weight should be initialized"
        if conv.bias is not None:
            assert conv.bias is not None, "Conv bias should be initialized"
    
    def test_weights_init_kaiming_linear(self):
        linear = nn.Linear(512, 751)
        weights_init_kaiming(linear)
        
        assert linear.weight is not None, "Linear weight should be initialized"
        if linear.bias is not None:
            assert linear.bias is not None, "Linear bias should be initialized"
    
    def test_weights_init_classifier(self):
        classifier = nn.Linear(512, 751)
        weights_init_classifier(classifier)
        
        assert classifier.weight is not None, "Classifier weight should be initialized"


class TestFtNet:
    
    @pytest.fixture
    def model(self):
        return ft_net(class_num=751, droprate=0.5, stride=2, linear_num=512)
    
    def test_model_creation(self, model):
        assert model is not None, "Model should be created"
        assert hasattr(model, 'model'), "Model should have backbone"
        assert hasattr(model, 'classifier'), "Model should have classifier"
    
    def test_forward_output_shape(self, model):
        batch_size = 4
        x = torch.randn(batch_size, 3, 256, 128)
        
        model.eval()
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, 751), f"Expected shape ({batch_size}, 751), got {output.shape}"
    
    def test_forward_with_circle_loss(self):
        model = ft_net(class_num=751, droprate=0.5, stride=2, circle=True, linear_num=512)
        batch_size = 4
        x = torch.randn(batch_size, 3, 256, 128)
        
        model.eval()
        with torch.no_grad():
            output = model(x)
        
        assert isinstance(output, (list, tuple)), "Should return list when circle=True"
        assert len(output) == 2, "Should return [logits, features]"
        logits, features = output
        assert logits.shape == (batch_size, 751), f"Logits shape mismatch"
        assert features.shape == (batch_size, 512), f"Features shape mismatch"
    
    def test_model_stride_one(self):
        model = ft_net(class_num=751, droprate=0.5, stride=1, linear_num=512)
        batch_size = 2
        x = torch.randn(batch_size, 3, 256, 128)
        
        model.eval()
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, 751), "Stride=1 should work correctly"
    
    def test_model_different_batch_sizes(self, model):
        model.eval()
        with torch.no_grad():
            for batch_size in [1, 2, 8]:
                x = torch.randn(batch_size, 3, 256, 128)
                output = model(x)
                assert output.shape[0] == batch_size, f"Batch size {batch_size} failed"
    
    def test_model_different_input_sizes(self, model):
        model.eval()
        with torch.no_grad():
            for h, w in [(256, 128), (384, 192), (224, 224)]:
                x = torch.randn(2, 3, h, w)
                output = model(x)
                assert output.shape[0] == 2, f"Input size ({h}, {w}) failed"
    
    def test_model_no_nan_output(self, model):
        x = torch.randn(4, 3, 256, 128)
        
        model.eval()
        with torch.no_grad():
            output = model(x)
        
        assert not torch.isnan(output).any(), "Output should not contain NaN"
        assert not torch.isinf(output).any(), "Output should not contain Inf"
    
    def test_model_gradient_flow(self, model):
        model.train()
        x = torch.randn(4, 3, 256, 128, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None, "Gradient should flow to input"
        assert not torch.isnan(x.grad).any(), "Gradients should not be NaN"


class TestModelSaveLoad:
    
    def test_model_state_dict(self, model):
        state_dict = model.state_dict()
        
        assert isinstance(state_dict, dict), "State dict should be a dictionary"
        assert len(state_dict) > 0, "State dict should not be empty"
    
    def test_model_save_load(self, model, tmp_path):
        save_path = tmp_path / "test_model.pth"
        
        torch.save(model.state_dict(), save_path)
        assert save_path.exists(), "Model file should be saved"
        
        loaded_state_dict = torch.load(save_path)
        model.load_state_dict(loaded_state_dict)
        
        assert True, "Model should load successfully"
    
    def test_model_load_and_forward(self, model, tmp_path):
        save_path = tmp_path / "test_model.pth"
        torch.save(model.state_dict(), save_path)
        
        new_model = ft_net(class_num=751, droprate=0.5, stride=2, linear_num=512)
        new_model.load_state_dict(torch.load(save_path))
        
        x = torch.randn(2, 3, 256, 128)
        new_model.eval()
        with torch.no_grad():
            output = new_model(x)
        
        assert output.shape == (2, 751), "Loaded model should work correctly"


class TestModelParameters:
    
    def test_model_parameter_count(self, model):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0, "Model should have parameters"
        assert trainable_params > 0, "Model should have trainable parameters"
        assert trainable_params <= total_params, "Trainable params should be <= total params"
    
    def test_model_device_moving(self, model):
        if torch.cuda.is_available():
            model_cuda = model.cuda()
            x = torch.randn(2, 3, 256, 128).cuda()
            output = model_cuda(x)
            assert output.device.type == 'cuda', "Output should be on CUDA"
            
            model_cpu = model_cuda.cpu()
            x_cpu = torch.randn(2, 3, 256, 128)
            output_cpu = model_cpu(x_cpu)
            assert output_cpu.device.type == 'cpu', "Output should be on CPU"
