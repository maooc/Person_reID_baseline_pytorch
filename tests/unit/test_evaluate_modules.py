"""
Unit tests for evaluate modules.
Directly tests the evaluate.py and evaluate_gpu.py modules.
"""

import pytest
import torch
import numpy as np
import tempfile
import os
import sys
import scipy.io


class TestEvaluateModule:
    """Test evaluate.py module functions directly."""

    def _import_evaluate_functions(self):
        """Import evaluate functions by reading and executing the relevant parts."""
        # Read evaluate.py and extract just the functions
        import sys
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        evaluate_path = os.path.join(project_root, 'evaluate.py')

        with open(evaluate_path, 'r') as f:
            content = f.read()

        # Extract only the function definitions (before the main execution block)
        function_code = []
        for line in content.split('\n'):
            if line.startswith('result = scipy.io.loadmat'):
                break
            function_code.append(line)

        # Create a module namespace
        namespace = {
            'scipy': __import__('scipy'),
            'torch': __import__('torch'),
            'np': __import__('numpy'),
            'os': __import__('os'),
        }

        # Execute the function definitions
        exec('\n'.join(function_code), namespace)

        return namespace['evaluate'], namespace['compute_mAP']

    def test_evaluate_function_from_module(self):
        """Test the actual evaluate function from evaluate.py."""
        evaluate, compute_mAP = self._import_evaluate_functions()

        # Create test data
        qf = np.array([1.0, 0.0, 0.0, 0.0])
        ql = 1
        qc = 1

        gf = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        gl = np.array([1, 2, 3, 4])
        gc = np.array([2, 1, 1, 1])

        # Call the actual evaluate function
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)

        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        assert cmc.shape[0] == len(gf)

    def test_compute_mAP_from_module(self):
        """Test the actual compute_mAP function from evaluate.py."""
        evaluate, compute_mAP = self._import_evaluate_functions()

        # Test case 1: Perfect match at position 0
        index = np.array([0, 1, 2, 3])
        good_index = np.array([0])
        junk_index = np.array([])

        ap, cmc = compute_mAP(index, good_index, junk_index)

        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        assert cmc[0] == 1  # Rank-1 should be 1

        # Test case 2: Match at position 1
        index = np.array([1, 0, 2, 3])
        good_index = np.array([0])
        junk_index = np.array([])

        ap, cmc = compute_mAP(index, good_index, junk_index)

        assert cmc[0] == 0  # Rank-1 should be 0
        assert cmc[1] == 1  # But eventually found

        # Test case 3: Empty good_index
        index = np.array([0, 1, 2])
        good_index = np.array([])
        junk_index = np.array([])

        ap, cmc = compute_mAP(index, good_index, junk_index)

        assert ap == 0
        assert cmc[0] == -1

        # Test case 4: With junk indices
        index = np.array([0, 1, 2, 3, 4])
        good_index = np.array([2, 4])
        junk_index = np.array([0])

        ap, cmc = compute_mAP(index, good_index, junk_index)

        assert isinstance(ap, float)
        assert ap >= 0


class TestEvaluateGpuModule:
    """Test evaluate_gpu.py module functions directly."""

    def _import_evaluate_gpu_functions(self):
        """Import evaluate_gpu functions by reading and executing the relevant parts."""
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        evaluate_gpu_path = os.path.join(project_root, 'evaluate_gpu.py')

        with open(evaluate_gpu_path, 'r') as f:
            content = f.read()

        # Extract only the function definitions
        function_code = []
        for line in content.split('\n'):
            if line.startswith('result = scipy.io.loadmat'):
                break
            function_code.append(line)

        # Create a module namespace
        namespace = {
            'scipy': __import__('scipy'),
            'torch': __import__('torch'),
            'np': __import__('numpy'),
            'os': __import__('os'),
        }

        # Execute the function definitions
        exec('\n'.join(function_code), namespace)

        return namespace['evaluate'], namespace['compute_mAP']

    def test_evaluate_gpu_function(self):
        """Test the actual evaluate function from evaluate_gpu.py."""
        evaluate, compute_mAP = self._import_evaluate_gpu_functions()

        # Create test data (using torch tensors for GPU version)
        qf = torch.tensor([1.0, 0.0, 0.0, 0.0])
        ql = 1
        qc = 1

        gf = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        gl = np.array([1, 2, 3, 4])
        gc = np.array([2, 1, 1, 1])

        # Call the actual evaluate function
        ap, cmc = evaluate(qf, ql, qc, gf, gl, gc)

        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        assert cmc.shape[0] == len(gf)

    def test_compute_mAP_gpu_version(self):
        """Test compute_mAP from evaluate_gpu.py."""
        evaluate, compute_mAP = self._import_evaluate_gpu_functions()

        # Test basic functionality
        index = np.array([0, 1, 2, 3])
        good_index = np.array([0])
        junk_index = np.array([])

        ap, cmc = compute_mAP(index, good_index, junk_index)

        assert isinstance(ap, float)
        assert isinstance(cmc, torch.Tensor)
        assert cmc[0] == 1


class TestEvaluateWithMatFile:
    """Test evaluate scripts with actual .mat files."""

    def test_evaluate_script_with_dummy_mat_file(self, tmp_path):
        """Test running evaluate.py logic with a dummy .mat file."""
        import subprocess

        # Create a dummy result .mat file
        num_query = 3
        num_gallery = 10
        feature_dim = 512

        result = {
            'query_f': np.random.randn(num_query, feature_dim).astype(np.float32),
            'query_cam': np.array([[1], [2], [1]]),
            'query_label': np.array([[0], [1], [2]]),
            'gallery_f': np.random.randn(num_gallery, feature_dim).astype(np.float32),
            'gallery_cam': np.array([[1], [2], [1], [2], [1], [2], [1], [2], [1], [2]]),
            'gallery_label': np.array([[0], [0], [1], [1], [2], [2], [3], [3], [4], [4]])
        }

        # Save to temp file
        mat_path = os.path.join(tmp_path, 'pytorch_result.mat')
        scipy.io.savemat(mat_path, result)

        # Now test by creating a script that runs the evaluate logic
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        script = f'''
import sys
sys.path.insert(0, "{project_root}")

import scipy.io
import torch
import numpy as np
import os

# Change to temp directory so evaluate.py can find the .mat file
os.chdir("{tmp_path}")

# Read the result file
result = scipy.io.loadmat('pytorch_result.mat')
query_feature = result['query_f']
query_cam = result['query_cam'][0]
query_label = result['query_label'][0]
gallery_feature = result['gallery_f']
gallery_cam = result['gallery_cam'][0]
gallery_label = result['gallery_label'][0]

# Import evaluate functions
exec(open("{project_root}/evaluate.py").read().split('result = scipy.io.loadmat')[0])

# Run evaluation
CMC = torch.IntTensor(len(gallery_label)).zero_()
ap = 0.0

for i in range(len(query_label)):
    ap_tmp, CMC_tmp = evaluate(query_feature[i], query_label[i], query_cam[i],
                                gallery_feature, gallery_label, gallery_cam)
    if CMC_tmp[0] != -1:
        CMC = CMC + CMC_tmp
        ap += ap_tmp

CMC = CMC.float() / len(query_label)
mAP = ap / len(query_label)

print(f"Rank@1: {{CMC[0]:.4f}}")
print(f"mAP: {{mAP:.4f}}")
print("Evaluation completed successfully!")
'''
        # Run the script
        result = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True,
            text=True,
            timeout=60
        )

        print("STDOUT:", result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        assert result.returncode == 0, f"Script failed: {result.stderr}"
        assert "Evaluation completed successfully!" in result.stdout


class TestReRankingModule:
    """Test re_ranking.py module."""

    def test_re_ranking_import(self):
        """Test that re_ranking module can be imported."""
        try:
            import re_ranking
            assert hasattr(re_ranking, 're_ranking')
            assert hasattr(re_ranking, 'k_reciprocal_neigh')
        except ImportError:
            pytest.skip("re_ranking.py not found")

    def test_re_ranking_function(self):
        """Test the re_ranking function."""
        try:
            from re_ranking import re_ranking

            # Create dummy distance matrices
            qg_dist = np.random.rand(5, 10).astype(np.float32)
            qq_dist = np.random.rand(5, 5).astype(np.float32)
            gg_dist = np.random.rand(10, 10).astype(np.float32)

            # Run re-ranking
            final_dist = re_ranking(qg_dist, qq_dist, gg_dist, k1=3, k2=2, lambda_value=0.3)

            assert final_dist.shape == (5, 10)
            assert not np.isnan(final_dist).any()
            assert not np.isinf(final_dist).any()

        except ImportError:
            pytest.skip("re_ranking.py not found")


class TestRandomErasingModule:
    """Test random_erasing.py module."""

    def test_random_erasing_import(self):
        """Test that RandomErasing can be imported."""
        from random_erasing import RandomErasing
        assert RandomErasing is not None

    def test_random_erasing_transform(self):
        """Test RandomErasing transformation."""
        from random_erasing import RandomErasing
        import torchvision.transforms as transforms

        # Create transform
        re = RandomErasing(probability=1.0, mean=[0.0, 0.0, 0.0])  # Always erase

        # Create dummy image tensor (C, H, W)
        img = torch.ones(3, 256, 128)

        # Apply transform
        result = re(img)

        # Check shape is preserved
        assert result.shape == img.shape

    def test_random_erasing_probability_zero(self):
        """Test RandomErasing with zero probability."""
        from random_erasing import RandomErasing

        re = RandomErasing(probability=0.0, mean=[0.0, 0.0, 0.0])

        img = torch.ones(3, 256, 128)
        result = re(img)

        # Should be unchanged
        assert torch.allclose(result, img)


class TestDGFolderModule:
    """Test dgfolder.py module."""

    def test_dgfolder_import(self):
        """Test that DGFolder can be imported."""
        try:
            from dgfolder import DGFolder
            assert DGFolder is not None
        except ImportError as e:
            pytest.skip(f"DGFolder import failed: {e}")

    def test_dgfolder_initialization(self, tmp_path):
        """Test DGFolder initialization."""
        try:
            from dgfolder import DGFolder
            from torchvision import transforms

            # Create a dummy directory structure
            dg_dir = os.path.join(tmp_path, 'DG-Market')
            os.makedirs(dg_dir, exist_ok=True)

            # Create some dummy images
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])

            # DGFolder expects a specific structure, so we'll just test import
            # Full testing would require the actual DG-Market dataset
            assert DGFolder is not None

        except ImportError:
            pytest.skip("dgfolder.py not found")
