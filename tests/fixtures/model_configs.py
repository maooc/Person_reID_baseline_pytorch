"""
Model configurations and fixtures for testing different network architectures.
"""

import torch
import pytest


class ModelConfig:
    """Configuration for model testing."""

    def __init__(self, name, class_num=10, linear_num=512, **kwargs):
        self.name = name
        self.class_num = class_num
        self.linear_num = linear_num
        self.kwargs = kwargs

    def create_model(self):
        """Create model instance based on configuration."""
        from model import (
            ft_net, ft_net_dense, ft_net_swin, ft_net_swinv2,
            ft_net_efficient, ft_net_hr, ft_net_convnext, PCB
        )

        model_creators = {
            'ft_net': lambda: ft_net(
                class_num=self.class_num,
                droprate=0.5,
                stride=2,
                linear_num=self.linear_num,
                **{k: v for k, v in self.kwargs.items() if k in ['ibn', 'usam']}
            ),
            'ft_net_dense': lambda: ft_net_dense(
                class_num=self.class_num,
                droprate=0.5,
                linear_num=self.linear_num
            ),
            'ft_net_swin': lambda: ft_net_swin(
                class_num=self.class_num,
                droprate=0.5,
                linear_num=self.linear_num
            ),
            'ft_net_swinv2': lambda: ft_net_swinv2(
                class_num=self.class_num,
                input_size=(256, 128),
                droprate=0.5,
                linear_num=self.linear_num
            ),
            'ft_net_hr': lambda: ft_net_hr(
                class_num=self.class_num,
                droprate=0.5,
                linear_num=self.linear_num
            ),
            'ft_net_convnext': lambda: ft_net_convnext(
                class_num=self.class_num,
                droprate=0.5,
                linear_num=self.linear_num
            ),
            'PCB': lambda: PCB(class_num=self.class_num),
        }

        if self.name not in model_creators:
            raise ValueError(f"Unknown model: {self.name}")

        return model_creators[self.name]()

    def get_input_size(self):
        """Get expected input size for this model."""
        if 'swin' in self.name:
            return (224, 224)
        elif self.name == 'PCB':
            return (384, 192)
        return (256, 128)


# Predefined model configurations for testing
TEST_MODEL_CONFIGS = [
    ModelConfig('ft_net', class_num=5, linear_num=256),
    ModelConfig('ft_net', class_num=5, linear_num=256, ibn=True),
    ModelConfig('ft_net', class_num=5, linear_num=256, usam=True),
    ModelConfig('ft_net_dense', class_num=5, linear_num=256),
    ModelConfig('PCB', class_num=5),
]

# Lightweight configs for quick testing
QUICK_TEST_CONFIGS = [
    ModelConfig('ft_net', class_num=3, linear_num=128),
]


def get_test_batch(config, batch_size=2, device='cpu'):
    """Create a test input batch for a given model config.

    Args:
        config: ModelConfig instance
        batch_size: Batch size
        device: Device to place tensor on

    Returns:
        torch.Tensor of appropriate size
    """
    h, w = config.get_input_size()
    return torch.randn(batch_size, 3, h, w).to(device)
