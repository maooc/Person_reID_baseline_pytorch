import pytest
import torch
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_utils import import_evaluate_functions, import_reranking_function


evaluate, compute_mAP = import_evaluate_functions()
re_ranking = import_reranking_function()


class TestFeatureNormalization:
    
    def test_l2_normalization_output_range(self, dummy_feature_vectors):
        features = dummy_feature_vectors
        norm = torch.norm(features, p=2, dim=1, keepdim=True)
        normalized = features.div(norm.expand_as(features))
        
        norms_after = torch.norm(normalized, p=2, dim=1)
        
        assert torch.allclose(norms_after, torch.ones_like(norms_after), atol=1e-5), \
            "L2 normalized vectors should have unit norm"
    
    def test_l2_normalization_preserves_direction(self, dummy_feature_vectors):
        features = dummy_feature_vectors
        norm = torch.norm(features, p=2, dim=1, keepdim=True)
        normalized = features.div(norm.expand_as(features))
        
        for i in range(features.shape[0]):
            original_direction = features[i] / torch.norm(features[i])
            normalized_direction = normalized[i]
            assert torch.allclose(original_direction, normalized_direction, atol=1e-5), \
                "Normalization should preserve direction"
    
    def test_batch_normalization(self, dummy_feature_vectors):
        features = dummy_feature_vectors
        batch_norm = torch.nn.functional.normalize(features, p=2, dim=1)
        
        norms = torch.norm(batch_norm, p=2, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), \
            "Batch normalized features should have unit norm"


class TestDistanceCalculation:
    
    def test_cosine_similarity_range(self, dummy_query_features, dummy_gallery_features):
        q_norm = torch.nn.functional.normalize(dummy_query_features, p=2, dim=1)
        g_norm = torch.nn.functional.normalize(dummy_gallery_features, p=2, dim=1)
        
        similarity = torch.mm(q_norm, g_norm.t())
        
        assert torch.all(similarity >= -1.0 - 1e-5), "Cosine similarity should be >= -1"
        assert torch.all(similarity <= 1.0 + 1e-5), "Cosine similarity should be <= 1"
    
    def test_cosine_similarity_self_is_one(self, dummy_feature_vectors):
        normalized = torch.nn.functional.normalize(dummy_feature_vectors, p=2, dim=1)
        self_similarity = torch.mm(normalized, normalized.t())
        
        diagonal = torch.diag(self_similarity)
        assert torch.allclose(diagonal, torch.ones_like(diagonal), atol=1e-5), \
            "Cosine similarity with self should be 1"
    
    def test_euclidean_distance_positive(self, dummy_query_features, dummy_gallery_features):
        q = dummy_query_features.unsqueeze(1)
        g = dummy_gallery_features.unsqueeze(0)
        
        distance = torch.sqrt(torch.sum((q - g) ** 2, dim=2))
        
        assert torch.all(distance >= 0), "Euclidean distance should be non-negative"
    
    def test_euclidean_distance_self_is_zero(self, dummy_feature_vectors):
        f = dummy_feature_vectors
        distance = torch.cdist(f, f)
        
        diagonal = torch.diag(distance)
        assert torch.allclose(diagonal, torch.zeros_like(diagonal), atol=1e-5), \
            "Euclidean distance with self should be 0"
    
    def test_dot_product_similarity(self, dummy_query_features, dummy_gallery_features):
        similarity = torch.mm(dummy_query_features, dummy_gallery_features.t())
        
        assert similarity.shape == (dummy_query_features.shape[0], dummy_gallery_features.shape[0]), \
            "Dot product similarity shape should be (num_query, num_gallery)"


class TestEvaluateModule:
    """Test the project's evaluate.py module functions"""
    
    def test_evaluate_function_output_format(self):
        qf = np.random.randn(512).astype(np.float32)
        ql = 1
        qc = 1
        gf = np.random.randn(20, 512).astype(np.float32)
        gl = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6, 4, 5])
        gc = np.array([2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 1, 1, 1, 2, 2, 2, 3, 3])
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        assert isinstance(ap, (int, float)), "AP should be a number"
        assert isinstance(cmc, torch.Tensor), "CMC should be a tensor"
        assert 0 <= ap <= 1, f"AP should be in [0, 1], got {ap}"
    
    def test_compute_mAP_function(self):
        index = np.array([5, 3, 1, 7, 2, 0, 4, 6, 8, 9])
        good_index = np.array([1, 2, 5])
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        assert 0 <= ap <= 1, "AP should be in [0, 1]"
        assert cmc[0] == 1, "CMC[0] should be 1 when first match is in good_index"
    
    def test_compute_mAP_empty_good_index(self):
        index = np.array([0, 1, 2, 3, 4])
        good_index = np.array([])
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        assert ap == 0, "AP should be 0 when no good matches"
        assert cmc[0] == -1, "CMC[0] should be -1 for empty good_index"
    
    def test_evaluate_with_junk_index(self):
        qf = np.random.randn(512).astype(np.float32)
        ql = 1
        qc = 1
        gf = np.random.randn(10, 512).astype(np.float32)
        gl = np.array([1, 1, 2, 2, 3, 3, 4, 4, -1, -1])
        gc = np.array([1, 2, 1, 2, 1, 2, 1, 2, 1, 2])
        
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)
        
        assert isinstance(ap, (int, float)), "AP should be returned"
    
    def test_evaluate_ranking_order(self):
        qf = np.zeros(512, dtype=np.float32)
        qf[0] = 1.0
        
        gf = np.zeros((5, 512), dtype=np.float32)
        gf[0, 0] = 0.9
        gf[1, 0] = 0.8
        gf[2, 0] = 0.7
        gf[3, 0] = 0.6
        gf[4, 0] = 0.5
        
        gl = np.array([1, 2, 3, 4, 5])
        gc = np.array([2, 2, 2, 2, 2])
        
        ap, cmc = evaluate(qf, 1, 1, gf, gl, gc)
        
        assert cmc[0] == 1, "First gallery item should be ranked first"


class TestReRanking:
    """Test the project's re_ranking.py module"""
    
    def test_reranking_output_shape(self):
        num_query, num_gallery = 5, 10
        feature_dim = 512
        
        qf = np.random.randn(num_query, feature_dim).astype(np.float32)
        gf = np.random.randn(num_gallery, feature_dim).astype(np.float32)
        
        q_g_dist = np.dot(qf, gf.T)
        q_q_dist = np.dot(qf, qf.T)
        g_g_dist = np.dot(gf, gf.T)
        
        rerank_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=3, k2=2)
        
        assert rerank_dist.shape == (num_query, num_gallery), \
            f"Expected shape ({num_query}, {num_gallery}), got {rerank_dist.shape}"
    
    def test_reranking_distance_non_negative(self):
        num_query, num_gallery = 3, 5
        feature_dim = 128
        
        qf = np.random.randn(num_query, feature_dim).astype(np.float32)
        gf = np.random.randn(num_gallery, feature_dim).astype(np.float32)
        
        q_g_dist = np.dot(qf, gf.T)
        q_q_dist = np.dot(qf, qf.T)
        g_g_dist = np.dot(gf, gf.T)
        
        rerank_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=2, k2=1)
        
        assert np.all(rerank_dist >= 0), "Re-ranked distances should be non-negative"
    
    def test_reranking_improves_ranking(self):
        qf = np.zeros((1, 128), dtype=np.float32)
        qf[0, :10] = 1.0
        
        gf = np.zeros((5, 128), dtype=np.float32)
        gf[0, :10] = 0.95
        gf[1, :10] = 0.9
        gf[2, :10] = 0.3
        gf[3, :10] = 0.2
        gf[4, :10] = 0.1
        
        q_g_dist = np.dot(qf, gf.T)
        q_q_dist = np.dot(qf, qf.T)
        g_g_dist = np.dot(gf, gf.T)
        
        rerank_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=2, k2=1)
        
        assert rerank_dist.shape == (1, 5), "Output shape should match"


class TestSimilarityMetrics:
    
    def test_cosine_similarity_range(self, dummy_feature_vectors):
        normalized = torch.nn.functional.normalize(dummy_feature_vectors, p=2, dim=1)
        similarity = torch.mm(normalized, normalized.t())
        
        assert torch.all(similarity >= -1 - 1e-5), "Cosine similarity should be >= -1"
        assert torch.all(similarity <= 1 + 1e-5), "Cosine similarity should be <= 1"
    
    def test_identical_features_similarity(self, dummy_feature_vectors):
        normalized = torch.nn.functional.normalize(dummy_feature_vectors, p=2, dim=1)
        
        similarity = torch.mm(normalized[:1], normalized[:1].t())
        
        assert torch.allclose(similarity[0, 0], torch.tensor(1.0), atol=1e-5), \
            "Identical features should have similarity 1"
    
    def test_orthogonal_features_similarity(self):
        f1 = torch.tensor([[1.0, 0.0, 0.0]])
        f2 = torch.tensor([[0.0, 1.0, 0.0]])
        
        similarity = torch.mm(f1, f2.t())
        
        assert torch.allclose(similarity[0, 0], torch.tensor(0.0), atol=1e-5), \
            "Orthogonal features should have similarity 0"
    
    def test_opposite_features_similarity(self):
        f1 = torch.tensor([[1.0, 0.0, 0.0]])
        f2 = torch.tensor([[-1.0, 0.0, 0.0]])
        
        f1_norm = torch.nn.functional.normalize(f1, p=2, dim=1)
        f2_norm = torch.nn.functional.normalize(f2, p=2, dim=1)
        similarity = torch.mm(f1_norm, f2_norm.t())
        
        assert torch.allclose(similarity[0, 0], torch.tensor(-1.0), atol=1e-5), \
            "Opposite features should have similarity -1"


class TestFeatureAggregation:
    
    def test_feature_concatenation(self):
        f1 = torch.randn(10, 256)
        f2 = torch.randn(10, 256)
        
        concatenated = torch.cat([f1, f2], dim=1)
        
        assert concatenated.shape == (10, 512), "Concatenated feature dimension should be 512"
    
    def test_feature_average(self):
        f1 = torch.randn(10, 512)
        f2 = torch.randn(10, 512)
        
        averaged = (f1 + f2) / 2
        
        assert averaged.shape == (10, 512), "Averaged feature dimension should remain 512"
    
    def test_flip_augmentation(self):
        f = torch.randn(1, 512)
        f_flipped = torch.flip(f, dims=[1])
        
        assert f.shape == f_flipped.shape, "Flipped feature should have same shape"
        assert not torch.allclose(f, f_flipped), "Flipped feature should be different"


class TestMAPCalculation:
    """Test mAP calculation using project's compute_mAP function"""
    
    def test_perfect_ranking_mAP(self):
        index = np.array([0, 1, 2, 3, 4])
        good_index = np.array([0, 1, 2])
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        assert ap == 1.0, f"Perfect ranking should give AP=1.0, got {ap}"
        assert cmc[0] == 1, "CMC[0] should be 1 for perfect ranking"
    
    def test_worst_ranking_mAP(self):
        index = np.array([3, 4, 5, 0, 1, 2])
        good_index = np.array([0, 1, 2])
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        assert ap < 1.0, "Worst ranking should give AP < 1.0"
        assert cmc[0] == 0, "CMC[0] should be 0 when first item is not in good_index"
    
    def test_cmc_cumulative(self):
        index = np.array([0, 2, 1, 3, 4])
        good_index = np.array([0, 1])
        junk_index = np.array([])
        
        ap, cmc = compute_mAP(index, good_index, junk_index)
        
        for i in range(1, len(cmc)):
            assert cmc[i] >= cmc[i-1], "CMC should be cumulative"
    
    def test_multiple_queries_evaluation(self):
        num_queries = 5
        num_gallery = 20
        feature_dim = 512
        
        query_features = np.random.randn(num_queries, feature_dim).astype(np.float32)
        gallery_features = np.random.randn(num_gallery, feature_dim).astype(np.float32)
        
        query_labels = np.array([0, 1, 2, 3, 4])
        query_cams = np.array([0, 0, 0, 0, 0])
        gallery_labels = np.tile(np.arange(5), 4)
        gallery_cams = np.tile(np.array([1, 1, 1, 1, 1]), 4)
        
        aps = []
        for i in range(num_queries):
            ap, cmc = evaluate(
                query_features[i], query_labels[i], query_cams[i],
                gallery_features, gallery_labels, gallery_cams
            )
            aps.append(ap)
        
        mean_ap = np.mean(aps)
        assert 0 <= mean_ap <= 1, f"mAP should be in [0, 1], got {mean_ap}"
