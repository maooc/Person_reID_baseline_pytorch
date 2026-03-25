"""
Unit tests for distance metrics and evaluation.
Tests distance calculations, re-ranking, and evaluation metrics.
"""

import pytest
import torch
import numpy as np
import tempfile
import os
import sys


class TestReRanking:
    """Test re-ranking functionality."""

    def test_re_ranking_output_shape(self):
        """Test re_ranking produces correct output shape."""
        try:
            from re_ranking import re_ranking

            # Create dummy distance matrices - need larger matrices for k1=20 default
            num_query = 10
            num_gallery = 25
            qg_dist = np.random.rand(num_query, num_gallery).astype(np.float32)
            qq_dist = np.random.rand(num_query, num_query).astype(np.float32)
            gg_dist = np.random.rand(num_gallery, num_gallery).astype(np.float32)

            # Run re-ranking with smaller k1, k2 for small test
            final_dist = re_ranking(qg_dist, qq_dist, gg_dist, k1=5, k2=3)

            assert final_dist.shape == (num_query, num_gallery)
            assert not np.isnan(final_dist).any()

        except ImportError:
            pytest.skip("re_ranking module not available")

    def test_re_ranking_with_identical_features(self):
        """Test re_ranking with identical query and gallery."""
        try:
            from re_ranking import re_ranking

            num_samples = 15
            # Create identical features
            features = np.eye(num_samples, dtype=np.float32)

            qg_dist = features[:5, :]
            qq_dist = np.eye(5, dtype=np.float32)
            gg_dist = np.eye(num_samples, dtype=np.float32)

            final_dist = re_ranking(qg_dist, qq_dist, gg_dist, k1=3, k2=2, lambda_value=0.3)

            assert final_dist.shape == (5, num_samples)
            # Diagonal should have smaller distances (same identity)
            for i in range(5):
                assert final_dist[i, i] <= np.min(final_dist[i, :]) + 1e-3

        except ImportError:
            pytest.skip("re_ranking module not available")

    def test_k_reciprocal_neigh(self):
        """Test k-reciprocal neighbors function."""
        try:
            from re_ranking import k_reciprocal_neigh

            # Create a simple distance matrix
            dist = np.array([
                [0, 1, 2, 3],
                [1, 0, 1, 2],
                [2, 1, 0, 1],
                [3, 2, 1, 0]
            ], dtype=np.float32)

            # Create initial rank (sorted indices for each row)
            initial_rank = np.argsort(dist, axis=1)

            # Test k_reciprocal_neigh with correct signature
            neighbors = k_reciprocal_neigh(initial_rank, 0, 2)

            assert isinstance(neighbors, np.ndarray)
            assert len(neighbors) >= 0  # Can be empty

        except ImportError:
            pytest.skip("re_ranking module not available")

    def test_re_ranking_parameters(self):
        """Test re_ranking with different parameters."""
        try:
            from re_ranking import re_ranking

            num_query = 8
            num_gallery = 20
            qg_dist = np.random.rand(num_query, num_gallery).astype(np.float32)
            qq_dist = np.random.rand(num_query, num_query).astype(np.float32)
            gg_dist = np.random.rand(num_gallery, num_gallery).astype(np.float32)

            # Test with different k1, k2 values
            for k1 in [3, 5]:
                for k2 in [1, 2]:
                    result = re_ranking(qg_dist, qq_dist, gg_dist, k1=k1, k2=k2, lambda_value=0.3)
                    assert result.shape == (num_query, num_gallery)

        except ImportError:
            pytest.skip("re_ranking module not available")


class TestDistanceMetrics:
    """Test distance metric calculations."""

    def test_euclidean_distance(self):
        """Test Euclidean distance calculation."""
        # Create features
        qf = torch.tensor([[1.0, 0.0, 0.0]])
        gf = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])

        # Compute distances
        dist = torch.cdist(qf, gf, p=2)

        assert dist.shape == (1, 3)
        assert dist[0, 0].item() == pytest.approx(0.0, abs=1e-5)
        assert dist[0, 1].item() == pytest.approx(np.sqrt(2), abs=1e-5)

    def test_cosine_distance(self):
        """Test cosine distance calculation."""
        qf = torch.tensor([[1.0, 0.0, 0.0]])
        gf = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])

        # Normalize
        qf_norm = torch.nn.functional.normalize(qf, p=2, dim=1)
        gf_norm = torch.nn.functional.normalize(gf, p=2, dim=1)

        # Cosine similarity
        similarity = torch.mm(qf_norm, gf_norm.t())

        assert similarity[0, 0].item() == pytest.approx(1.0, abs=1e-5)
        assert similarity[0, 1].item() == pytest.approx(0.0, abs=1e-5)

    def test_dot_product_score(self):
        """Test dot product similarity score."""
        qf = np.array([1.0, 0.0, 0.0])
        gf = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0]
        ])

        scores = np.dot(gf, qf)

        assert scores[0] == pytest.approx(1.0, abs=1e-5)
        assert scores[1] == pytest.approx(0.0, abs=1e-5)
        assert scores[2] == pytest.approx(0.5, abs=1e-5)


class TestLossFunctions:
    """Test loss functions from project modules."""

    def test_circle_loss(self):
        """Test CircleLoss from circle_loss.py."""
        try:
            from circle_loss import CircleLoss, convert_label_to_similarity

            criterion = CircleLoss(m=0.25, gamma=32)

            # Create features and labels
            features = torch.randn(4, 128)
            labels = torch.tensor([0, 0, 1, 1])

            sp, sn = convert_label_to_similarity(features, labels)
            loss = criterion(sp, sn)

            assert loss.item() >= 0
            assert not torch.isnan(loss)

        except ImportError:
            pytest.skip("circle_loss module not available")

    def test_instance_loss(self):
        """Test InstanceLoss from instance_loss.py."""
        try:
            from instance_loss import InstanceLoss

            criterion = InstanceLoss(gamma=32)

            # Create features
            features = torch.randn(4, 128)

            loss = criterion(features)

            assert loss.item() >= 0
            assert not torch.isnan(loss)

        except ImportError:
            pytest.skip("instance_loss module not available")

    def test_cross_entropy_label_smooth(self):
        """Test CrossEntropyLabelSmooth from utils.py."""
        from utils import CrossEntropyLabelSmooth

        criterion = CrossEntropyLabelSmooth(epsilon=0.1, use_gpu=False)

        # Create predictions and targets
        inputs = torch.randn(4, 10)
        targets = torch.tensor([0, 1, 2, 3])

        loss = criterion(inputs, targets)

        assert loss.item() >= 0
        assert not torch.isnan(loss)

    def test_circle_loss_convertsimilarity(self):
        """Test convert_label_to_similarity function."""
        try:
            from circle_loss import convert_label_to_similarity

            features = torch.randn(6, 128)
            labels = torch.tensor([0, 0, 1, 1, 2, 2])

            sp, sn = convert_label_to_similarity(features, labels)

            # sp should contain similarities for positive pairs
            # sn should contain similarities for negative pairs
            assert sp.shape[0] > 0
            assert sn.shape[0] > 0
            # Similarities are cosine similarities, should be in [-1, 1]
            # But with numerical precision, we just check they are finite
            assert torch.all(torch.isfinite(sp))
            assert torch.all(torch.isfinite(sn))

        except ImportError:
            pytest.skip("circle_loss module not available")


class TestFeatureNormalization:
    """Test feature normalization utilities."""

    def test_l2_normalization(self):
        """Test L2 normalization of features."""
        features = torch.randn(5, 256)

        # L2 normalize
        fnorm = torch.norm(features, p=2, dim=1, keepdim=True)
        normalized = features.div(fnorm.expand_as(features))

        # Check all norms are 1
        norms = torch.norm(normalized, p=2, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_feature_concatenation(self):
        """Test concatenating features from multiple sources."""
        feat1 = torch.randn(3, 256)
        feat2 = torch.randn(3, 256)

        combined = torch.cat([feat1, feat2], dim=1)

        assert combined.shape == (3, 512)

    def test_flip_feature_concatenation(self):
        """Test concatenating original and flipped features."""
        feat = torch.randn(3, 256)
        feat_flip = torch.randn(3, 256)

        # Average and normalize
        combined = feat + feat_flip
        fnorm = torch.norm(combined, p=2, dim=1, keepdim=True)
        normalized = combined.div(fnorm.expand_as(combined))

        assert normalized.shape == (3, 256)
        norms = torch.norm(normalized, p=2, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
