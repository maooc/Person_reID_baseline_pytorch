"""Unit tests for distance/similarity calculation and evaluation metrics"""
import pytest
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate_gpu import evaluate, compute_mAP

class TestDistanceMetrics:
    """Test distance/similarity calculation"""
    
    def test_cosine_similarity(self, device):
        """Test cosine similarity calculation"""
        batch_size = 8
        feature_dim = 512
        
        # Create normalized features (as done in feature extraction)
        features = torch.randn(batch_size, feature_dim).to(device)
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        
        # Compute similarity matrix (like in evaluate_gpu.py)
        query = features[0].view(-1, 1)  # First sample as query
        score = torch.mm(features, query)
        
        assert score.shape == (batch_size, 1)
        # Cosine similarity should be in [-1, 1] range
        assert score.min() >= -1.0 and score.max() <= 1.0
    
    def test_cosine_similarity_identical(self, device):
        """Test cosine similarity with identical vectors"""
        feature_dim = 512
        
        # Create two identical normalized vectors
        feat = torch.randn(feature_dim).to(device)
        feat = torch.nn.functional.normalize(feat, p=2, dim=0)
        
        # Similarity of a vector with itself should be 1.0
        score = torch.dot(feat, feat)
        assert torch.isclose(score, torch.tensor(1.0).to(device), atol=1e-5)
    
    def test_cosine_similarity_orthogonal(self, device):
        """Test cosine similarity with orthogonal vectors"""
        feature_dim = 512
        
        # Create orthogonal vectors
        feat1 = torch.zeros(feature_dim).to(device)
        feat1[0] = 1.0
        feat2 = torch.zeros(feature_dim).to(device)
        feat2[1] = 1.0
        
        # Similarity of orthogonal vectors should be ~0
        score = torch.dot(feat1, feat2)
        assert torch.isclose(score, torch.tensor(0.0).to(device), atol=1e-5)
    
    def test_similarity_matrix(self, device):
        """Test full similarity matrix computation"""
        num_query = 5
        num_gallery = 10
        feature_dim = 512
        
        query_features = torch.randn(num_query, feature_dim).to(device)
        gallery_features = torch.randn(num_gallery, feature_dim).to(device)
        
        # Normalize
        query_features = torch.nn.functional.normalize(query_features, p=2, dim=1)
        gallery_features = torch.nn.functional.normalize(gallery_features, p=2, dim=1)
        
        # Compute full similarity matrix
        similarity = torch.mm(gallery_features, query_features.t())
        
        assert similarity.shape == (num_gallery, num_query)
        assert similarity.min() >= -1.0 and similarity.max() <= 1.0

class TestComputeMAP:
    """Test mAP and CMC computation"""
    
    def test_compute_mAP_basic(self):
        """Test basic mAP and CMC computation"""
        # Create a simple test case
        index = np.array([2, 0, 3, 1, 4])  # Sorted results (best to worst)
        good_index = np.array([1, 3])  # Indices of correct matches
        junk_index = np.array([4])  # Indices of junk matches
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        # CMC length matches the index array length (includes positions before junk)
        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        assert cmc.shape == (5,)  # CMC length equals index length
    
    def test_compute_mAP_perfect(self):
        """Test mAP with perfect ranking"""
        index = np.array([0, 1, 2, 3, 4])
        good_index = np.array([0, 1])  # First two are correct
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        # With perfect ranking at rank 1
        assert ap > 0.9  # Should be high
        assert cmc[0] == 1  # Rank 1 accuracy = 1
    
    def test_compute_mAP_empty_good(self):
        """Test mAP with no good matches"""
        index = np.array([0, 1, 2, 3])
        good_index = np.array([])  # No correct matches
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        assert cmc[0] == -1  # Special marker for no good index
        assert ap == 0
    
    def test_compute_mAP_with_junk(self):
        """Test mAP computation with junk indices"""
        index = np.array([0, 1, 2, 3, 4, 5])
        good_index = np.array([2, 4])
        junk_index = np.array([0, 1])  # First two are junk (e.g., same camera)
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        # CMC length matches index array length
        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        # CMC length equals index length
        assert cmc.shape == (6,)

class TestEvaluate:
    """Test full evaluation function"""
    
    def test_evaluate_single_query(self, device):
        """Test evaluation with a single query"""
        feature_dim = 512
        num_gallery = 10
        
        # Create features
        qf = torch.randn(feature_dim).to(device)
        gf = torch.randn(num_gallery, feature_dim).to(device)
        
        # Normalize
        qf = torch.nn.functional.normalize(qf, p=2, dim=0)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        
        # Labels and cameras
        ql = 0  # Query label
        qc = 0  # Query camera
        gl = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])  # Gallery labels
        gc = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])  # Gallery cameras
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        if cmc[0] != -1:  # If there were valid matches
            assert isinstance(ap, float)
            assert isinstance(cmc, torch.Tensor)
            assert cmc.shape == (num_gallery,)
    
    def test_evaluate_known_case(self, device):
        """Test evaluation with known expected results"""
        feature_dim = 512
        num_gallery = 5
        
        # Create identical feature for first gallery item to ensure match
        qf = torch.randn(feature_dim).to(device)
        qf = torch.nn.functional.normalize(qf, p=2, dim=0)
        
        gf = torch.randn(num_gallery, feature_dim).to(device)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        
        # Make first gallery item very similar to query
        gf[0] = qf * 0.95 + torch.randn_like(qf) * 0.05
        gf[0] = torch.nn.functional.normalize(gf[0], p=2, dim=0)
        
        # Setup labels: query label 0 matches first gallery item (label 0, different camera)
        ql = 0
        qc = 0
        gl = np.array([0, 1, 2, 3, 4])  # Gallery labels
        gc = np.array([1, 1, 1, 1, 1])  # All gallery from different camera
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        # With the first item being the best match, Rank@1 should be 1
        assert cmc[0] == 1
        assert ap > 0.9  # AP should be high for a perfect match at rank 1

class TestReIDMetrics:
    """Test ReID-specific metrics"""
    
    def test_cmc_ranks(self, device):
        """Test CMC rank computation at various thresholds"""
        feature_dim = 512
        num_gallery = 100
        num_queries = 10
        
        # Create synthetic data
        qf = torch.randn(num_queries, feature_dim).to(device)
        gf = torch.randn(num_gallery, feature_dim).to(device)
        
        qf = torch.nn.functional.normalize(qf, p=2, dim=1)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        
        # Create predictable labels (each query has one matching gallery item)
        ql = np.arange(num_queries)
        gl = np.tile(np.arange(num_queries), 10)[:num_gallery]  # Repeat labels
        
        # Cameras (query cam 0, gallery cam 1 to avoid same camera filtering)
        qc = np.zeros(num_queries)
        gc = np.ones(num_gallery)
        
        # Compute metrics
        CMC = torch.IntTensor(num_gallery).zero_()
        ap = 0.0
        valid_queries = 0
        
        for i in range(num_queries):
            ap_tmp, CMC_tmp = evaluate(qf[i], ql[i], qc[i], gf, gl, gc)
            if CMC_tmp[0] == -1:
                continue
            valid_queries += 1
            CMC = CMC + CMC_tmp
            ap += ap_tmp
        
        if valid_queries > 0:
            CMC = CMC.float() / valid_queries
            mAP = ap / valid_queries
            
            # Check various ranks
            rank1 = CMC[0].item()
            rank5 = CMC[4].item() if len(CMC) > 4 else CMC[-1].item()
            rank10 = CMC[9].item() if len(CMC) > 9 else CMC[-1].item()
            
            assert 0 <= rank1 <= 1.0
            assert 0 <= rank5 <= 1.0
            assert 0 <= rank10 <= 1.0
            assert rank1 <= rank5 <= rank10  # Higher ranks should have better or equal accuracy
            assert 0 <= mAP <= 1.0

class TestEdgeCases:
    """Test edge cases in evaluation"""
    
    def test_single_gallery_item(self, device):
        """Test with single gallery item"""
        feature_dim = 512
        
        qf = torch.randn(feature_dim).to(device)
        gf = torch.randn(1, feature_dim).to(device)
        
        qf = torch.nn.functional.normalize(qf, p=2, dim=0)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        
        ql = 0
        qc = 0
        gl = np.array([0])
        gc = np.array([1])
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        assert cmc.shape == (1,)
    
    def test_all_junk(self, device):
        """Test when all gallery items are junk (same camera as query)"""
        feature_dim = 512
        num_gallery = 5
        
        qf = torch.randn(feature_dim).to(device)
        gf = torch.randn(num_gallery, feature_dim).to(device)
        
        qf = torch.nn.functional.normalize(qf, p=2, dim=0)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        
        ql = 0
        qc = 0
        gl = np.array([0, 0, 0, 0, 0])
        gc = np.array([0, 0, 0, 0, 0])  # All same camera
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        # No valid matches since all are same camera
        assert cmc[0] == -1
        assert ap == 0
    
    def test_no_matching_identity(self, device):
        """Test when query identity not present in gallery"""
        feature_dim = 512
        num_gallery = 5
        
        qf = torch.randn(feature_dim).to(device)
        gf = torch.randn(num_gallery, feature_dim).to(device)
        
        qf = torch.nn.functional.normalize(qf, p=2, dim=0)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        
        ql = 99  # Query identity 99
        qc = 0
        gl = np.array([0, 1, 2, 3, 4])  # Gallery has identities 0-4
        gc = np.array([1, 1, 1, 1, 1])
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        # No matches since query identity not in gallery
        assert cmc[0] == -1
        assert ap == 0
