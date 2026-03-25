"""
Unit tests for model forward pass.
Tests different network architectures with small batches.
"""

import pytest
import torch
import torch.nn as nn

from tests.fixtures.model_configs import ModelConfig, get_test_batch, QUICK_TEST_CONFIGS


class TestModelForward:
    """Test model forward passes."""

    @pytest.mark.parametrize("model_name,kwargs", [
        ('ft_net', {'class_num': 3, 'linear_num': 128}),
        ('ft_net', {'class_num': 3, 'linear_num': 128, 'usam': True}),
        ('ft_net_dense', {'class_num': 3, 'linear_num': 128}),
        ('PCB', {'class_num': 3}),
    ])
    def test_model_output_shape(self, model_name, kwargs, device):
        """Test that model produces correct output shape."""
        config = ModelConfig(model_name, **kwargs)
        model = config.create_model().to(device)
        model.eval()

        batch = get_test_batch(config, batch_size=2, device=device)

        with torch.no_grad():
            output = model(batch)

        # Check output structure
        if model_name == 'PCB':
            # PCB returns list of 6 outputs
            assert isinstance(output, list)
            assert len(output) == 6
            for part_out in output:
                assert part_out.shape[0] == 2  # Batch size
                assert part_out.shape[1] == kwargs['class_num']
        else:
            # Standard models return (B, num_classes)
            assert output.shape[0] == 2  # Batch size
            assert output.shape[1] == kwargs['class_num']

    @pytest.mark.parametrize("model_name,kwargs", [
        ('ft_net', {'class_num': 3, 'linear_num': 128}),
        ('ft_net_dense', {'class_num': 3, 'linear_num': 128}),
    ])
    def test_model_backward(self, model_name, kwargs, device):
        """Test that model supports backward pass."""
        config = ModelConfig(model_name, **kwargs)
        model = config.create_model().to(device)
        model.train()

        batch = get_test_batch(config, batch_size=2, device=device)
        labels = torch.randint(0, kwargs['class_num'], (2,)).to(device)

        # Forward
        output = model(batch)
        loss = nn.CrossEntropyLoss()(output, labels)

        # Backward
        loss.backward()

        # Check gradients exist
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad, "Model should have gradients after backward"

    def test_ft_net_stride_variations(self, device):
        """Test ft_net with different stride settings."""
        from model import ft_net

        for stride in [1, 2]:
            model = ft_net(class_num=3, stride=stride, linear_num=128).to(device)
            model.eval()

            batch = torch.randn(2, 3, 256, 128).to(device)

            with torch.no_grad():
                output = model(batch)

            assert output.shape == (2, 3)

    def test_ft_net_circle_loss_mode(self, device):
        """Test ft_net with circle loss (returns features)."""
        from model import ft_net

        model = ft_net(class_num=3, linear_num=128, circle=True).to(device)
        model.eval()

        batch = torch.randn(2, 3, 256, 128).to(device)

        with torch.no_grad():
            output = model(batch)

        # In circle mode, returns [logits, features]
        assert isinstance(output, (list, tuple))
        assert len(output) == 2
        logits, features = output
        assert logits.shape == (2, 3)
        assert features.shape == (2, 128)  # linear_num

    def test_pcb_structure(self, device):
        """Test PCB model structure."""
        from model import PCB, PCB_test

        # Create PCB model
        model = PCB(class_num=3).to(device)
        model.eval()

        batch = torch.randn(2, 3, 384, 192).to(device)

        with torch.no_grad():
            output = model(batch)

        # Should return 6 parts
        assert len(output) == 6
        for i, part in enumerate(output):
            assert part.shape == (2, 3), f"Part {i} has wrong shape"

        # Test PCB_test (inference version)
        model_test = PCB_test(model).to(device)
        model_test.eval()

        with torch.no_grad():
            features = model_test(batch)

        # Should return features of shape (B, 2048, 6)
        assert features.shape[0] == 2
        assert features.shape[1] == 2048
        assert features.shape[2] == 6

    def test_model_different_batch_sizes(self, device):
        """Test model handles different batch sizes."""
        from model import ft_net

        model = ft_net(class_num=3, linear_num=128).to(device)
        model.eval()

        for batch_size in [1, 2, 4]:
            batch = torch.randn(batch_size, 3, 256, 128).to(device)

            with torch.no_grad():
                output = model(batch)

            assert output.shape[0] == batch_size
            assert output.shape[1] == 3

    def test_model_save_load_state_dict(self, temp_model_dir, device):
        """Test model state dict save and load."""
        from model import ft_net

        # Create and save model
        model1 = ft_net(class_num=3, linear_num=128).to(device)
        state_dict = model1.state_dict()

        save_path = temp_model_dir + '/test_model.pth'
        torch.save(state_dict, save_path)

        # Load into new model
        model2 = ft_net(class_num=3, linear_num=128).to(device)
        model2.load_state_dict(torch.load(save_path, map_location=device))

        # Check parameters match
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)


class TestClassBlock:
    """Test ClassBlock component."""

    def test_class_block_forward(self):
        """Test ClassBlock forward pass."""
        from model import ClassBlock

        block = ClassBlock(input_dim=2048, class_num=3, droprate=0.5, linear=512)
        x = torch.randn(2, 2048)

        output = block(x)
        assert output.shape == (2, 3)

    def test_class_block_no_linear(self):
        """Test ClassBlock without linear layer."""
        from model import ClassBlock

        block = ClassBlock(input_dim=2048, class_num=3, droprate=0.5, linear=0)
        x = torch.randn(2, 2048)

        output = block(x)
        assert output.shape == (2, 3)

    def test_class_block_return_feature(self):
        """Test ClassBlock returns feature when return_f=True."""
        from model import ClassBlock

        block = ClassBlock(input_dim=2048, class_num=3, droprate=0.5, linear=512, return_f=True)
        x = torch.randn(2, 2048)

        output = block(x)
        assert isinstance(output, (list, tuple))
        assert len(output) == 2
        logits, features = output
        assert logits.shape == (2, 3)
        assert features.shape == (2, 512)


class TestUSAM:
    """Test USAM attention module."""

    def test_usam_forward(self):
        """Test USAM module forward pass."""
        from model import USAM

        usam = USAM(kernel_size=3, padding=1, polish=True)
        x = torch.randn(2, 64, 32, 16)

        output = usam(x)
        assert output.shape == x.shape

    def test_usam_output_range(self):
        """Test USAM output is reasonable."""
        from model import USAM

        usam = USAM(kernel_size=3, padding=1, polish=True)
        x = torch.randn(2, 64, 32, 16)

        output = usam(x)
        # Output should not be too different from input (residual connection)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestWeightInitialization:
    """Test weight initialization functions."""

    def test_weights_init_kaiming(self):
        """Test Kaiming weight initialization."""
        from model import weights_init_kaiming

        conv = nn.Conv2d(3, 64, 3)
        weights_init_kaiming(conv)

        # Check weights are initialized (not all zeros)
        assert not torch.all(conv.weight == 0)
        assert conv.bias is not None

    def test_weights_init_classifier(self):
        """Test classifier weight initialization."""
        from model import weights_init_classifier

        linear = nn.Linear(512, 3)
        weights_init_classifier(linear)

        # Check weights have small std
        assert linear.weight.std() < 0.001  # std=0.0001
        assert torch.all(linear.bias == 0)
