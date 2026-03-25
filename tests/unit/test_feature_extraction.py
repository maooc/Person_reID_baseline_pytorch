"""
Unit tests for feature extraction.
Tests feature extraction logic and output validity.
"""

import pytest
import torch
import numpy as np


class TestFeatureExtraction:
    """Test feature extraction functionality."""

    def test_extract_feature_basic(self, device):
        """Test basic feature extraction from model."""
        from model import ft_net

        # Create model
        model = ft_net(class_num=3, linear_num=256).to(device)
        model.eval()

        # Remove classifier for feature extraction
        model.classifier.classifier = torch.nn.Sequential()

        batch = torch.randn(4, 3, 256, 128).to(device)

        with torch.no_grad():
            features = model(batch)

        # Features should be normalized
        assert features.shape == (4, 256)  # linear_num
        assert not torch.isnan(features).any()
        assert not torch.isinf(features).any()

    def test_feature_normalization(self, device):
        """Test that extracted features can be L2 normalized."""
        from model import ft_net

        model = ft_net(class_num=3, linear_num=256).to(device)
        model.eval()
        model.classifier.classifier = torch.nn.Sequential()

        batch = torch.randn(4, 3, 256, 128).to(device)

        with torch.no_grad():
            features = model(batch)

        # L2 normalize
        fnorm = torch.norm(features, p=2, dim=1, keepdim=True)
        normalized = features.div(fnorm.expand_as(features))

        # Check normalization
        norms = torch.norm(normalized, p=2, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_feature_consistency(self, device):
        """Test that same input produces same features."""
        from model import ft_net

        model = ft_net(class_num=3, linear_num=256).to(device)
        model.eval()

        batch = torch.randn(2, 3, 256, 128).to(device)

        with torch.no_grad():
            features1 = model(batch)
            features2 = model(batch)

        assert torch.allclose(features1, features2)

    def test_feature_differentiability(self, device):
        """Test that features are differentiable."""
        from model import ft_net

        model = ft_net(class_num=3, linear_num=128).to(device)
        model.train()

        batch = torch.randn(2, 3, 256, 128).to(device)
        batch.requires_grad = True

        features = model(batch)
        loss = features.sum()
        loss.backward()

        assert batch.grad is not None
        assert not torch.isnan(batch.grad).any()


class TestFliplr:
    """Test horizontal flip utility."""

    def test_fliplr_shape(self):
        """Test fliplr maintains shape."""
        # Simulate fliplr from test.py
        img = torch.randn(2, 3, 256, 128)
        inv_idx = torch.arange(img.size(3) - 1, -1, -1).long()
        img_flip = img.index_select(3, inv_idx)

        assert img_flip.shape == img.shape

    def test_fliplr_effect(self):
        """Test fliplr actually flips."""
        img = torch.arange(12).float().reshape(1, 1, 3, 4)
        inv_idx = torch.arange(img.size(3) - 1, -1, -1).long()
        img_flip = img.index_select(3, inv_idx)

        # Check first and last columns are swapped
        assert img[0, 0, 0, 0] == img_flip[0, 0, 0, 3]
        assert img[0, 0, 0, 3] == img_flip[0, 0, 0, 0]


class TestMultiScaleExtraction:
    """Test multi-scale feature extraction."""

    def test_multiscale_features(self, device):
        """Test feature extraction with multiple scales."""
        from model import ft_net

        model = ft_net(class_num=3, linear_num=256).to(device)
        model.eval()
        # Remove classifier for feature extraction
        model.classifier.classifier = torch.nn.Sequential()

        img = torch.randn(2, 3, 256, 128).to(device)
        scales = [1.0, 1.1]

        features = torch.zeros(2, 256).to(device)

        for scale in scales:
            if scale != 1.0:
                input_img = torch.nn.functional.interpolate(
                    img, scale_factor=scale, mode='bicubic', align_corners=False
                )
            else:
                input_img = img

            with torch.no_grad():
                output = model(input_img)
                features += output

        # Features should accumulate
        assert features.shape == (2, 256)
        assert not torch.all(features == 0)


class TestPCBFeatureExtraction:
    """Test PCB-specific feature extraction."""

    def test_pcb_part_features(self, device):
        """Test PCB part-based features."""
        from model import PCB, PCB_test

        model = PCB(class_num=3).to(device)
        model.eval()

        batch = torch.randn(2, 3, 384, 192).to(device)

        with torch.no_grad():
            outputs = model(batch)

        # Get features using PCB_test
        model_test = PCB_test(model).to(device)
        model_test.eval()

        with torch.no_grad():
            features = model_test(batch)

        # Features should be (B, 2048, 6)
        assert features.shape == (2, 2048, 6)

        # Normalize PCB features
        fnorm = torch.norm(features, p=2, dim=1, keepdim=True) * np.sqrt(6)
        normalized = features.div(fnorm.expand_as(features))

        assert not torch.isnan(normalized).any()

    def test_pcb_feature_flattening(self, device):
        """Test PCB feature flattening."""
        from model import PCB, PCB_test

        model = PCB(class_num=3).to(device)
        model_test = PCB_test(model).to(device)
        model_test.eval()

        batch = torch.randn(2, 3, 384, 192).to(device)

        with torch.no_grad():
            features = model_test(batch)

        # Flatten to (B, 2048*6)
        flattened = features.view(features.size(0), -1)
        assert flattened.shape == (2, 2048 * 6)


class TestFeatureSimilarity:
    """Test feature similarity calculations."""

    def test_cosine_similarity(self):
        """Test cosine similarity between features."""
        # Create normalized features
        f1 = torch.tensor([[1.0, 0.0, 0.0]])
        f2 = torch.tensor([[1.0, 0.0, 0.0]])  # Same as f1
        f3 = torch.tensor([[0.0, 1.0, 0.0]])  # Orthogonal to f1

        # Same features should have similarity 1
        sim_same = torch.nn.functional.cosine_similarity(f1, f2, dim=1)
        assert torch.allclose(sim_same, torch.tensor([1.0]))

        # Orthogonal features should have similarity 0
        sim_orth = torch.nn.functional.cosine_similarity(f1, f3, dim=1)
        assert torch.allclose(sim_orth, torch.tensor([0.0]), atol=1e-6)

    def test_feature_distance_matrix(self):
        """Test computing distance matrix between query and gallery."""
        query = torch.randn(3, 512)
        gallery = torch.randn(10, 512)

        # Compute cosine similarity
        score = torch.mm(query, gallery.t())

        assert score.shape == (3, 10)
        assert not torch.isnan(score).any()

        # All scores should be in [-1, 1] for normalized features
        query_norm = query / query.norm(dim=1, keepdim=True)
        gallery_norm = gallery / gallery.norm(dim=1, keepdim=True)
        score_norm = torch.mm(query_norm, gallery_norm.t())

        assert score_norm.min() >= -1.0 - 1e-5
        assert score_norm.max() <= 1.0 + 1e-5
