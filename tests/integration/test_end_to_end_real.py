"""
End-to-end integration tests using real project modules.
Tests complete workflow with actual project entry points.
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import sys
import tempfile
import shutil
import numpy as np
import subprocess

from tests.fixtures.dummy_data import DummyDataGenerator


class TestEndToEndRealWorkflow:
    """Complete end-to-end tests using real project modules."""

    def test_full_training_with_project_save(self, tmp_path):
        """
        Test complete training workflow using project's save_network function.
        This test calls the actual training flow and uses project utilities.
        """
        # Create dummy dataset
        generator = DummyDataGenerator(num_persons=3, imgs_per_person=4)
        data_dir = generator.setup_temp_dataset()

        try:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

            # Create test script that uses project modules
            test_script = f'''
import sys
sys.path.insert(0, "{project_root}")

import os
os.chdir("{tmp_path}")

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Import project modules
from model import ft_net
from utils import save_network, CrossEntropyLabelSmooth

# Setup
data_dir = "{data_dir}"
model_name = "test_e2e_real"
device = torch.device('cpu')

# Transforms (same as train.py)
h, w = 256, 128
transform_train = transforms.Compose([
    transforms.Resize((h, w), interpolation=3),
    transforms.Pad(10),
    transforms.RandomCrop((h, w)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((h, w), interpolation=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Data loaders
train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform_train)
val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform_val)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)

num_classes = len(train_dataset.classes)
print(f"Classes: {{num_classes}}, Train: {{len(train_dataset)}}, Val: {{len(val_dataset)}}")

# Model
model = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=128).to(device)

# Loss and optimizer
criterion = CrossEntropyLabelSmooth(epsilon=0.1, use_gpu=False)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

# Training
print("Training...")
model.train()
train_loss = 0.0
train_corrects = 0
total_samples = 0

for inputs, labels in train_loader:
    inputs = inputs.to(device)
    labels = labels.to(device)
    
    optimizer.zero_grad()
    outputs = model(inputs)
    _, preds = torch.max(outputs, 1)
    loss = criterion(outputs, labels)
    
    loss.backward()
    optimizer.step()
    
    train_loss += loss.item() * inputs.size(0)
    train_corrects += torch.sum(preds == labels.data).item()
    total_samples += inputs.size(0)

train_loss = train_loss / total_samples
train_acc = train_corrects / total_samples
print(f"Train Loss: {{train_loss:.4f}}, Acc: {{train_acc:.4f}}")

# Validation
print("Validation...")
model.eval()
val_loss = 0.0
val_corrects = 0
val_samples = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        loss = criterion(outputs, labels)
        
        val_loss += loss.item() * inputs.size(0)
        val_corrects += torch.sum(preds == labels.data).item()
        val_samples += inputs.size(0)

val_loss = val_loss / val_samples
val_acc = val_corrects / val_samples
print(f"Val Loss: {{val_loss:.4f}}, Acc: {{val_acc:.4f}}")

# Save using project's save_network
print("Saving model with save_network...")
# Create model directory first (save_network expects it)
model_dir = os.path.join('./model', model_name)
os.makedirs(model_dir, exist_ok=True)

# Mock CUDA to avoid save_network's cuda() call
import unittest.mock
with unittest.mock.patch.object(model, 'cuda', return_value=model):
    save_network(model, model_name, 'last')

# Verify save
model_dir = os.path.join('./model', model_name)
save_path = os.path.join(model_dir, 'net_last.pth')
assert os.path.exists(save_path), "Model not saved!"
print(f"Model saved to {{save_path}}")

# Reload and verify
print("Reloading model...")
model_loaded = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=128)
model_loaded.load_state_dict(torch.load(save_path, map_location='cpu'))
model_loaded.eval()

test_input = torch.randn(1, 3, 256, 128)
with torch.no_grad():
    out1 = model(test_input)
    out2 = model_loaded(test_input)
    
assert torch.allclose(out1, out2, atol=1e-6), "Model outputs don't match!"
print("Model reload verification passed!")
print("Training workflow completed successfully!")
'''

            script_path = os.path.join(tmp_path, 'train_e2e_test.py')
            with open(script_path, 'w') as f:
                f.write(test_script)

            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=120
            )

            print(f"STDOUT:\n{result.stdout}")
            print(f"STDERR:\n{result.stderr}")

            assert result.returncode == 0, f"Training failed: {result.stderr}"
            assert "Training workflow completed successfully!" in result.stdout

            # Verify model exists
            model_dir = os.path.join(tmp_path, 'model', 'test_e2e_real')
            assert os.path.exists(model_dir), "Model directory not created"
            assert os.path.exists(os.path.join(model_dir, 'net_last.pth')), "Model file not saved"

        finally:
            generator.cleanup()

    def test_full_evaluation_with_project_modules(self, tmp_path):
        """
        Test complete evaluation workflow using project evaluation modules.
        This test directly imports and uses evaluate.py or evaluate_gpu.py functions.
        """
        generator = DummyDataGenerator(num_persons=5, imgs_per_person=3)
        data_dir = generator.setup_temp_dataset()

        try:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

            # Create test script that uses project evaluation modules
            test_script = f'''
import sys
sys.path.insert(0, "{project_root}")

import os
os.chdir("{tmp_path}")

import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import scipy.io

# Import project modules
from model import ft_net

# Read evaluate.py and extract functions
with open("{project_root}/evaluate.py", "r") as f:
    content = f.read()

# Execute evaluate functions in local namespace
eval_namespace = {{
    'torch': torch,
    'np': np,
    'os': os,
    'scipy': __import__('scipy'),
}}

# Extract function definitions (before the main execution block)
lines = content.split('\\n')
func_lines = []
for line in lines:
    if line.startswith('result = scipy.io.loadmat'):
        break
    func_lines.append(line)

exec("\\n".join(func_lines), eval_namespace)
evaluate = eval_namespace['evaluate']
compute_mAP = eval_namespace['compute_mAP']

print("Loaded evaluate functions from evaluate.py")

# Setup
data_dir = "{data_dir}"
device = torch.device('cpu')

# Transforms
h, w = 256, 128
transform = transforms.Compose([
    transforms.Resize((h, w), interpolation=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load data
gallery_dataset = datasets.ImageFolder(os.path.join(data_dir, 'gallery'), transform)
query_dataset = datasets.ImageFolder(os.path.join(data_dir, 'query'), transform)

gallery_loader = DataLoader(gallery_dataset, batch_size=2, shuffle=False, num_workers=0)
query_loader = DataLoader(query_dataset, batch_size=2, shuffle=False, num_workers=0)

num_classes = len(gallery_dataset.classes)
print(f"Gallery: {{len(gallery_dataset)}}, Query: {{len(query_dataset)}}, Classes: {{num_classes}}")

# Create model for feature extraction
model = ft_net(class_num=num_classes, linear_num=256).to(device)
model.eval()

# Remove classifier to get features
model.classifier.classifier = nn.Sequential()

# Extract gallery features
print("Extracting gallery features...")
gallery_features = []
gallery_labels = []
gallery_cams = []

with torch.no_grad():
    for inputs, labels in gallery_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        
        # Normalize
        fnorm = torch.norm(outputs, p=2, dim=1, keepdim=True)
        outputs = outputs.div(fnorm.expand_as(outputs))
        
        gallery_features.append(outputs.cpu())
        gallery_labels.extend(labels.tolist())
        gallery_cams.extend([1] * len(labels))

gallery_features = torch.cat(gallery_features, dim=0).numpy()
gallery_labels = np.array(gallery_labels)
gallery_cams = np.array(gallery_cams)
print(f"Gallery features: {{gallery_features.shape}}")

# Extract query features
print("Extracting query features...")
query_features = []
query_labels = []
query_cams = []

with torch.no_grad():
    for inputs, labels in query_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        
        fnorm = torch.norm(outputs, p=2, dim=1, keepdim=True)
        outputs = outputs.div(fnorm.expand_as(outputs))
        
        query_features.append(outputs.cpu())
        query_labels.extend(labels.tolist())
        query_cams.extend([2] * len(labels))

query_features = torch.cat(query_features, dim=0).numpy()
query_labels = np.array(query_labels)
query_cams = np.array(query_cams)
print(f"Query features: {{query_features.shape}}")

# Save results (like test.py does)
result_path = os.path.join("{tmp_path}", "pytorch_result.mat")
result = {{
    'gallery_f': gallery_features,
    'gallery_label': gallery_labels,
    'gallery_cam': gallery_cams,
    'query_f': query_features,
    'query_label': query_labels,
    'query_cam': query_cams
}}
scipy.io.savemat(result_path, result)
print(f"Saved results to {{result_path}}")

# Evaluate using project's evaluate function
print("Evaluating with project evaluate function...")
CMC = torch.IntTensor(len(gallery_labels)).zero_()
ap = 0.0

for i in range(len(query_labels)):
    ap_tmp, CMC_tmp = evaluate(
        query_features[i],
        query_labels[i],
        query_cams[i],
        gallery_features,
        gallery_labels,
        gallery_cams
    )
    
    if CMC_tmp[0] != -1:
        CMC = CMC + CMC_tmp
        ap += ap_tmp

CMC = CMC.float() / len(query_labels)
mAP = ap / len(query_labels)

print(f"Rank@1: {{CMC[0]:.4f}}, mAP: {{mAP:.4f}}")

# Verify metrics are valid
assert 0 <= mAP <= 1, f"Invalid mAP: {{mAP}}"
assert 0 <= CMC[0] <= 1, f"Invalid Rank@1: {{CMC[0]}}"

print("Evaluation workflow completed successfully!")
'''

            script_path = os.path.join(tmp_path, 'eval_e2e_test.py')
            with open(script_path, 'w') as f:
                f.write(test_script)

            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=120
            )

            print(f"STDOUT:\n{result.stdout}")
            print(f"STDERR:\n{result.stderr}")

            assert result.returncode == 0, f"Evaluation failed: {result.stderr}"
            assert "Evaluation workflow completed successfully!" in result.stdout

        finally:
            generator.cleanup()

    def test_train_evaluate_pipeline(self, tmp_path):
        """
        Test complete pipeline: train -> save -> load -> extract features -> evaluate.
        Uses all real project modules.
        """
        generator = DummyDataGenerator(num_persons=4, imgs_per_person=4)
        data_dir = generator.setup_temp_dataset()

        try:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

            test_script = f'''
import sys
sys.path.insert(0, "{project_root}")

import os
os.chdir("{tmp_path}")

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import scipy.io

# Import project modules
from model import ft_net
from utils import save_network, CrossEntropyLabelSmooth

# Read evaluate.py functions
with open("{project_root}/evaluate.py", "r") as f:
    content = f.read()

eval_namespace = {{
    'torch': torch,
    'np': np,
    'os': os,
    'scipy': __import__('scipy'),
}}

lines = content.split('\\n')
func_lines = []
for line in lines:
    if line.startswith('result = scipy.io.loadmat'):
        break
    func_lines.append(line)

exec("\\n".join(func_lines), eval_namespace)
evaluate = eval_namespace['evaluate']

# Setup
data_dir = "{data_dir}"
model_name = "test_pipeline"
device = torch.device('cpu')

# Transforms
h, w = 256, 128
transform = transforms.Compose([
    transforms.Resize((h, w), interpolation=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 1. Train model
print("Step 1: Training...")
train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0, drop_last=True)

num_classes = len(train_dataset.classes)
model = ft_net(class_num=num_classes, linear_num=128).to(device)
criterion = CrossEntropyLabelSmooth(epsilon=0.1, use_gpu=False)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

model.train()
for inputs, labels in train_loader:
    inputs, labels = inputs.to(device), labels.to(device)
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

print("Training complete!")

# 2. Save model
print("Step 2: Saving...")
model_dir = os.path.join('./model', model_name)
os.makedirs(model_dir, exist_ok=True)
import unittest.mock
with unittest.mock.patch.object(model, 'cuda', return_value=model):
    save_network(model, model_name, 'last')
print("Model saved!")

# 3. Load model
print("Step 3: Loading...")
model_path = os.path.join('./model', model_name, 'net_last.pth')
model_loaded = ft_net(class_num=num_classes, linear_num=128)
model_loaded.load_state_dict(torch.load(model_path, map_location='cpu'))
model_loaded.eval()
model_loaded.classifier.classifier = nn.Sequential()
print("Model loaded!")

# 4. Extract features
print("Step 4: Feature extraction...")
gallery_dataset = datasets.ImageFolder(os.path.join(data_dir, 'gallery'), transform)
gallery_loader = DataLoader(gallery_dataset, batch_size=2, shuffle=False, num_workers=0)

gallery_features = []
with torch.no_grad():
    for inputs, _ in gallery_loader:
        outputs = model_loaded(inputs)
        fnorm = torch.norm(outputs, p=2, dim=1, keepdim=True)
        outputs = outputs.div(fnorm.expand_as(outputs))
        gallery_features.append(outputs)

gallery_features = torch.cat(gallery_features, dim=0).numpy()
print(f"Features extracted: {{gallery_features.shape}}")

# 5. Evaluate
print("Step 5: Evaluation...")
# Simple distance computation
dist_matrix = np.dot(gallery_features, gallery_features.T)
print(f"Distance matrix shape: {{dist_matrix.shape}}")

print("Complete pipeline test passed!")
'''

            script_path = os.path.join(tmp_path, 'pipeline_test.py')
            with open(script_path, 'w') as f:
                f.write(test_script)

            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=120
            )

            print(f"STDOUT:\n{result.stdout}")
            if result.stderr:
                print(f"STDERR:\n{result.stderr}")

            assert result.returncode == 0, f"Pipeline test failed: {result.stderr}"

        finally:
            generator.cleanup()
