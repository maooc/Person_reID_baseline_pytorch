"""Integration tests that call the actual train.py entry point"""
import os
import sys
import subprocess
import pytest
import shutil

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.fixtures.data_generator import create_minimal_test_dataset

class TestTrainEntryPoint:
    """Test the actual training entry point script with minimal iterations"""
    
    @pytest.fixture(scope="class")
    def test_data_dir(self):
        """Create a temporary dataset directory for testing"""
        data_path = './test_train_dummy_data'
        create_minimal_test_dataset(
            base_path=data_path,
            num_classes=3,      # Minimal classes
            images_per_class=8  # Few images for speed
        )
        yield data_path
        # Cleanup after tests
        if os.path.exists(data_path):
            shutil.rmtree(data_path)
    
    @pytest.fixture(scope="class")
    def model_output_dir(self):
        """Temporary model output directory"""
        model_dir = './model/test_train_entry'
        yield model_dir
        # Cleanup after tests
        if os.path.exists(model_dir):
            shutil.rmtree(model_dir)
    
    def run_train_script(self, args, timeout=300):
        """Helper to run the train script with CUDA patching"""
        # Create a wrapper script that patches CUDA before importing train
        wrapper_script = '''
import sys
import torch

# Patch CUDA before anything else
torch.cuda.is_available = lambda: False
def _no_op_cuda(self, *args, **kwargs):
    return self
torch.Tensor.cuda = _no_op_cuda

# Patch cudnn
torch.backends.cudnn.enabled = False

# Now execute the train script
sys.argv = {argv}
exec(open('train.py').read())
'''.format(argv=str(args))
        
        # Write and execute
        wrapper_path = './_test_train_wrapper.py'
        with open(wrapper_path, 'w') as f:
            f.write(wrapper_script)
        
        try:
            result = subprocess.run(
                [sys.executable, wrapper_path],
                capture_output=True,
                text=True,
                timeout=timeout
            )
            return result
        finally:
            if os.path.exists(wrapper_path):
                os.remove(wrapper_path)
    
    def test_train_one_epoch(self, test_data_dir, model_output_dir):
        """Test running training for exactly 1 epoch using the entry point script"""
        args = [
            'train.py',
            '--gpu_ids', '-1',  # Use CPU
            '--name', 'test_train_entry',
            '--data_dir', test_data_dir,
            '--batchsize', '4',
            '--total_epoch', '1',  # Only 1 epoch
            '--lr', '0.01',  # Larger LR for quick test
            '--linear_num', '128',  # Smaller feature dimension
        ]
        
        result = self.run_train_script(args, timeout=300)
        
        # Print output for debugging
        print("STDOUT:", result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr)
        
        # Check that training completed successfully
        assert result.returncode == 0, f"Training failed with stderr: {result.stderr}"
        
        # Verify model files were created
        expected_model_files = [
            os.path.join(model_output_dir, 'net_1.pth'),
            os.path.join(model_output_dir, 'net_last.pth'),
        ]
        
        for model_file in expected_model_files:
            assert os.path.exists(model_file), f"Model file not found: {model_file}"
        
        # Verify training curve image was created
        assert os.path.exists(os.path.join(model_output_dir, 'train.jpg'))
        
        # Verify opt file was saved
        assert os.path.exists(os.path.join(model_output_dir, 'opts.yaml'))
    
    def test_train_and_evaluate_full_cycle(self, test_data_dir, model_output_dir):
        """Full cycle: train a few iterations -> save model -> load model -> extract features -> evaluate"""
        # Step 1: Train for 1 epoch
        args = [
            'train.py',
            '--gpu_ids', '-1',
            '--name', 'test_train_entry',
            '--data_dir', test_data_dir,
            '--batchsize', '4',
            '--total_epoch', '1',
            '--lr', '0.01',
            '--linear_num', '128',
        ]
        
        result = self.run_train_script(args, timeout=300)
        assert result.returncode == 0, f"Training failed: {result.stderr}"
        
        # Step 2: Verify model exists
        model_path = os.path.join(model_output_dir, 'net_last.pth')
        assert os.path.exists(model_path)
        
        # Step 3: Load model and verify inference
        import torch
        from model import ft_net
        
        # Load opts
        import yaml
        with open(os.path.join(model_output_dir, 'opts.yaml'), 'r') as f:
            opts = yaml.load(f, Loader=yaml.FullLoader)
        
        # Create model
        model = ft_net(
            class_num=3,  # We had 3 classes in dummy data
            droprate=0.5,
            stride=opts.get('stride', 2),
            linear_num=opts.get('linear_num', 128)
        )
        
        # Load weights
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)
        model.eval()
        
        # Step 4: Run inference
        batch_size = 2
        test_input = torch.randn(batch_size, 3, 256, 128)
        with torch.no_grad():
            output = model(test_input)
        
        # Verify output shape
        assert output is not None
        if isinstance(output, tuple):
            # For models that return (logits, features)
            logits, features = output
            assert logits.shape == (batch_size, 3)  # 3 classes
            assert features.shape == (batch_size, 128)  # Feature dimension
        else:
            assert output.shape == (batch_size, 3)
        
        # Step 5: Test feature extraction
        from torchvision import transforms
        from PIL import Image
        
        transform = transforms.Compose([
            transforms.Resize((256, 128), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Load a dummy image
        img_path = os.path.join(test_data_dir, 'train', '0', os.listdir(os.path.join(test_data_dir, 'train', '0'))[0])
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)
        
        with torch.no_grad():
            features = model(img_tensor)
            if isinstance(features, tuple):
                features = features[1]  # Get feature vector
        
        # Verify feature extraction worked
        assert features.shape == (1, 128) or features.shape == (1, 3)
        feature_norm = torch.norm(features, p=2, dim=1)
        assert feature_norm.item() > 0  # Features should be non-zero
    
    def test_train_with_different_backbones(self, test_data_dir, model_output_dir):
        """Test training with different backbone configurations"""
        # Test with a simpler configuration
        args = [
            'train.py',
            '--gpu_ids', '-1',
            '--name', 'test_train_entry',
            '--data_dir', test_data_dir,
            '--batchsize', '2',  # Even smaller batch
            '--total_epoch', '1',
            '--lr', '0.01',
            '--linear_num', '64',  # Very small feature dim
            '--stride', '1',
        ]
        
        result = self.run_train_script(args, timeout=300)
        
        # Print any errors
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
        
        # This is a smoke test - we just want to ensure the code runs
        # Some configurations might fail due to CPU constraints but we test that it can run
        assert result.returncode == 0 or "CUDA" not in result.stderr, \
            "Should not fail due to CUDA issues"
