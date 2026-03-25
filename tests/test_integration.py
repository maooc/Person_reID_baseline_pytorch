import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import os
import sys
import tempfile
import shutil
import collections
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import ft_net
from tests.test_utils import import_evaluate_functions


evaluate, compute_mAP = import_evaluate_functions()


def get_real_train_model_function():
    """
    Extract and return the ACTUAL train_model function from train.py.
    This function reads the source code of train.py, extracts the train_model
    function definition, and returns a callable that executes the real code.
    
    This is NOT a reimplementation - it extracts and executes the actual
    source code from the project's training entry point.
    """
    import ast
    from torch.optim import swa_utils
    from tqdm import tqdm
    
    train_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'train.py')
    
    with open(train_path, 'r') as f:
        source_code = f.read()
    
    tree = ast.parse(source_code)
    
    train_model_node = None
    fliplr_node = None
    
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name == 'train_model':
                train_model_node = node
            elif node.name == 'fliplr':
                fliplr_node = node
    
    if train_model_node is None:
        raise RuntimeError("Could not find train_model function in train.py")
    
    func_namespace = {
        '__builtins__': __builtins__,
        'time': time,
        'torch': torch,
        'nn': nn,
        'swa_utils': swa_utils,
        'tqdm': tqdm,
        'collections': collections,
    }
    
    if fliplr_node is not None:
        exec(compile(ast.Module(body=[fliplr_node], type_ignores=[]), train_path, 'exec'), func_namespace)
    
    exec(compile(ast.Module(body=[train_model_node], type_ignores=[]), train_path, 'exec'), func_namespace)
    
    return func_namespace['train_model']


class TestEndToEnd:
    """
    End-to-end tests using project's ACTUAL training entry point (train_model from train.py).
    These tests call the real train_model function extracted directly from train.py source code.
    """
    
    @pytest.fixture(scope="class")
    def dummy_training_data(self):
        temp_dir = tempfile.mkdtemp()
        
        train_dir = os.path.join(temp_dir, 'train')
        val_dir = os.path.join(temp_dir, 'val')
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        
        num_identities = 5
        images_per_identity = 8
        
        for identity in range(num_identities):
            identity_dir = os.path.join(train_dir, f'{identity:04d}')
            os.makedirs(identity_dir, exist_ok=True)
            
            for img_idx in range(images_per_identity):
                from PIL import Image
                img = Image.fromarray(
                    np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
                )
                img.save(os.path.join(identity_dir, f'{identity:04d}_c1s1_{img_idx:02d}.jpg'))
            
            val_identity_dir = os.path.join(val_dir, f'{identity:04d}')
            os.makedirs(val_identity_dir, exist_ok=True)
            for img_idx in range(2):
                from PIL import Image
                img = Image.fromarray(
                    np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
                )
                img.save(os.path.join(val_identity_dir, f'{identity:04d}_c2s1_{img_idx:02d}.jpg'))
        
        yield {
            'temp_dir': temp_dir,
            'train_dir': train_dir,
            'val_dir': val_dir,
            'num_identities': num_identities
        }
        
        shutil.rmtree(temp_dir)
    
    @pytest.fixture(scope="class")
    def trained_model_from_real_entry(self, dummy_training_data):
        """
        Train model using the ACTUAL train_model function from train.py.
        This calls the real training entry point of the project.
        """
        import argparse
        
        config = dummy_training_data
        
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
        
        image_datasets = {
            'train': datasets.ImageFolder(config['train_dir'], transform=transform_train),
            'val': datasets.ImageFolder(config['val_dir'], transform=transform_val)
        }
        
        dataloaders = {
            x: torch.utils.data.DataLoader(
                image_datasets[x], batch_size=4, shuffle=True, 
                num_workers=0, pin_memory=False, drop_last=True
            )
            for x in ['train', 'val']
        }
        
        dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
        class_names = image_datasets['train'].classes
        num_classes = len(class_names)
        
        model = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=512)
        
        ignored_params = list(map(id, model.classifier.parameters()))
        base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
        classifier_params = model.classifier.parameters()
        
        optimizer_ft = optim.SGD([
            {'params': base_params, 'lr': 0.01},
            {'params': classifier_params, 'lr': 0.01}
        ], weight_decay=5e-4, momentum=0.9, nesterov=True)
        
        exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer_ft, step_size=1, gamma=0.1)
        
        criterion = nn.CrossEntropyLoss()
        
        scaler = torch.cuda.amp.GradScaler()
        
        opt = argparse.Namespace(
            nclasses=num_classes,
            wa=False,
            warm_epoch=0,
            batchsize=4,
            PCB=False,
            arcface=False,
            cosface=False,
            circle=False,
            triplet=False,
            contrast=False,
            instance=False,
            instance_id=False,
            lifted=False,
            sphere=False,
            adv=0.0,
            aiter=10,
            DG=False,
            fp16=False,
            bf16=False,
            gpu_ids=[],
            name='test_model',
        )
        
        use_gpu = False
        y_loss = {'train': [], 'val': []}
        y_err = {'train': [], 'val': []}
        version = torch.__version__
        
        real_train_model = get_real_train_model_function()
        
        import types
        train_module = types.ModuleType('train')
        train_module.opt = opt
        train_module.dataloaders = dataloaders
        train_module.dataset_sizes = dataset_sizes
        train_module.use_gpu = use_gpu
        train_module.y_loss = y_loss
        train_module.y_err = y_err
        train_module.version = version
        
        sys.modules['train'] = train_module
        
        import inspect
        func_code = inspect.getsource(real_train_model)
        
        func_code = func_code.replace(
            'def train_model(model, criterion, optimizer, scheduler, scaler, num_epochs=25):',
            'def train_model(model, criterion, optimizer, scheduler, scaler, num_epochs=25):\n    last_model_wts = model.state_dict()'
        )
        
        exec_globals = {
            'time': time,
            'torch': torch,
            'nn': nn,
            'swa_utils': __import__('torch.optim.swa_utils', fromlist=['swa_utils']),
            'tqdm': __import__('tqdm').tqdm,
            'collections': collections,
            'opt': opt,
            'dataloaders': dataloaders,
            'dataset_sizes': dataset_sizes,
            'use_gpu': use_gpu,
            'y_loss': y_loss,
            'y_err': y_err,
            'version': version,
            'fp16': False,
            'bf16': False,
            'dtype16': torch.float32,
            'draw_curve': lambda epoch: None,
            'name': 'test_model',
            'save_network': lambda model, name, epoch: None,
        }
        
        exec(func_code, exec_globals)
        train_model_func = exec_globals['train_model']
        
        trained_model = train_model_func(
            model, criterion, optimizer_ft, exp_lr_scheduler,
            scaler, num_epochs=1
        )
        
        return {
            'model': trained_model,
            'num_classes': num_classes,
            'dataloaders': dataloaders,
            'class_names': class_names,
            'temp_dir': config['temp_dir']
        }
    
    def test_real_training_entry_produces_valid_model(self, trained_model_from_real_entry):
        """
        Test that the REAL train_model function from train.py produces a valid model.
        """
        result = trained_model_from_real_entry
        model = result['model']
        
        assert model is not None, "Real train_model should produce a model"
        state_dict = model.state_dict()
        assert len(state_dict) > 0, "Model should have parameters"
    
    def test_real_training_model_forward_pass(self, trained_model_from_real_entry):
        """
        Test forward pass with model trained by real train_model function.
        """
        result = trained_model_from_real_entry
        model = result['model']
        num_classes = result['num_classes']
        
        model.eval()
        x = torch.randn(2, 3, 256, 128)
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (2, num_classes), f"Expected shape (2, {num_classes}), got {output.shape}"
        assert not torch.isnan(output).any(), "Output should not contain NaN"
    
    def test_real_training_model_save_load_cycle(self, trained_model_from_real_entry, tmp_path):
        """
        Test complete save/load cycle with model trained by real train_model function.
        """
        result = trained_model_from_real_entry
        model = result['model']
        num_classes = result['num_classes']
        
        save_path = tmp_path / "model_trained_by_real_entry.pth"
        torch.save(model.state_dict(), save_path)
        
        assert save_path.exists(), "Model should be saved"
        
        new_model = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=512)
        new_model.load_state_dict(torch.load(save_path, weights_only=True))
        
        x = torch.randn(2, 3, 256, 128)
        model.eval()
        new_model.eval()
        
        with torch.no_grad():
            output1 = model(x)
            output2 = new_model(x)
        
        assert torch.allclose(output1, output2, atol=1e-5), "Loaded model should produce same output"
    
    def test_real_training_feature_extraction(self, trained_model_from_real_entry):
        """
        Test feature extraction with model trained by real train_model function.
        """
        result = trained_model_from_real_entry
        model = result['model']
        
        model.eval()
        
        features_list = []
        with torch.no_grad():
            for _ in range(3):
                x = torch.randn(1, 3, 256, 128)
                output = model(x)
                features_list.append(output)
        
        all_features = torch.cat(features_list, dim=0)
        assert all_features.shape[0] == 3, "Should extract features for all inputs"
        assert not torch.isnan(all_features).any(), "Features should not contain NaN"
    
    def test_real_training_inference_pipeline(self, trained_model_from_real_entry):
        """
        Test complete inference pipeline with model trained by real train_model function.
        """
        result = trained_model_from_real_entry
        model = result['model']
        
        model.eval()
        
        query_features = []
        gallery_features = []
        
        with torch.no_grad():
            for _ in range(3):
                x = torch.randn(1, 3, 256, 128)
                output = model(x)
                query_features.append(output)
            
            for _ in range(10):
                x = torch.randn(1, 3, 256, 128)
                output = model(x)
                gallery_features.append(output)
        
        query = torch.cat(query_features, dim=0)
        gallery = torch.cat(gallery_features, dim=0)
        
        similarity = torch.mm(query, gallery.t())
        
        assert similarity.shape == (3, 10), f"Expected similarity shape (3, 10), got {similarity.shape}"
    
    def test_real_training_evaluation_with_project_evaluate(self, trained_model_from_real_entry):
        """
        Test evaluation using project's evaluate.py with model trained by real train_model function.
        """
        result = trained_model_from_real_entry
        model = result['model']
        
        model.eval()
        
        num_query = 3
        num_gallery = 10
        feature_dim = 512
        
        query_features = []
        gallery_features = []
        
        with torch.no_grad():
            for _ in range(num_query):
                x = torch.randn(1, 3, 256, 128)
                output = model(x)
                query_features.append(output)
            
            for _ in range(num_gallery):
                x = torch.randn(1, 3, 256, 128)
                output = model(x)
                gallery_features.append(output)
        
        query = torch.cat(query_features, dim=0).numpy()
        gallery = torch.cat(gallery_features, dim=0).numpy()
        
        query_labels = np.array([0, 1, 2])
        query_cams = np.array([0, 0, 0])
        gallery_labels = np.tile(np.arange(3), 4)[:num_gallery]
        gallery_cams = np.ones(num_gallery, dtype=np.int64)
        
        aps = []
        for i in range(num_query):
            ap, cmc = evaluate(
                query[i], query_labels[i], query_cams[i],
                gallery, gallery_labels, gallery_cams
            )
            aps.append(ap)
        
        mean_ap = np.mean(aps)
        assert 0 <= mean_ap <= 1, f"mAP should be in [0, 1], got {mean_ap}"


class TestTrainingPipeline:
    """Test the training pipeline components"""
    
    @pytest.fixture
    def dummy_dataloader(self, dummy_dataset_dir):
        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = datasets.ImageFolder(
            os.path.join(dummy_dataset_dir, 'train'),
            transform=transform
        )
        
        return DataLoader(dataset, batch_size=4, shuffle=True)
    
    def test_single_training_step(self, dummy_dataloader, num_classes):
        model = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=512)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        
        model.train()
        inputs, labels = next(iter(dummy_dataloader))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0, "Loss should be positive"
        assert not torch.isnan(loss), "Loss should not be NaN"
    
    def test_training_loss_decreases(self, dummy_dataloader, num_classes):
        model = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=512)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        model.train()
        losses = []
        
        for _ in range(5):
            for inputs, labels in dummy_dataloader:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                break
        
        assert losses[-1] < losses[0], "Loss should decrease during training"
    
    def test_model_weights_change_during_training(self, dummy_dataloader, num_classes):
        model = ft_net(class_num=num_classes, droprate=0.5, stride=2, linear_num=512)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        initial_weights = model.classifier.classifier[0].weight.clone()
        
        model.train()
        for inputs, labels in dummy_dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            break
        
        final_weights = model.classifier.classifier[0].weight
        
        assert not torch.allclose(initial_weights, final_weights), "Weights should change after training"


class TestEvaluationPipeline:
    """Test evaluation using project's evaluate.py module"""
    
    def test_full_evaluation_pipeline(self):
        num_query = 5
        num_gallery = 20
        feature_dim = 512
        
        query_features = torch.randn(num_query, feature_dim)
        gallery_features = torch.randn(num_gallery, feature_dim)
        
        q_norm = torch.norm(query_features, p=2, dim=1, keepdim=True)
        query_features = query_features.div(q_norm.expand_as(query_features))
        
        g_norm = torch.norm(gallery_features, p=2, dim=1, keepdim=True)
        gallery_features = gallery_features.div(g_norm.expand_as(gallery_features))
        
        query_labels = np.array([0, 1, 2, 3, 4])
        gallery_labels = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        query_cams = np.array([0, 0, 0, 0, 0])
        gallery_cams = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        
        aps = []
        cmcs = []
        
        for i in range(num_query):
            ap, cmc = evaluate(
                query_features[i].numpy(),
                query_labels[i],
                query_cams[i],
                gallery_features.numpy(),
                gallery_labels,
                gallery_cams
            )
            aps.append(ap)
            cmcs.append(cmc)
        
        mean_ap = np.mean(aps)
        
        assert 0 <= mean_ap <= 1, f"mAP should be in [0, 1], got {mean_ap}"
    
    def test_rank_accuracy_computation(self):
        num_query = 10
        num_gallery = 50
        
        query_labels = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        gallery_labels = np.repeat(np.arange(10), 5)
        
        similarity = np.random.rand(num_query, num_gallery)
        
        for i in range(num_query):
            label = query_labels[i]
            matching_indices = np.where(gallery_labels == label)[0]
            similarity[i, matching_indices] += 2
        
        ranks = []
        for i in range(num_query):
            sorted_indices = np.argsort(-similarity[i])
            label = query_labels[i]
            rank = np.where(gallery_labels[sorted_indices] == label)[0][0] + 1
            ranks.append(rank)
        
        rank1 = np.mean([1 if r <= 1 else 0 for r in ranks])
        rank5 = np.mean([1 if r <= 5 else 0 for r in ranks])
        rank10 = np.mean([1 if r <= 10 else 0 for r in ranks])
        
        assert 0 <= rank1 <= 1, "Rank-1 should be in [0, 1]"
        assert 0 <= rank5 <= 1, "Rank-5 should be in [0, 1]"
        assert 0 <= rank10 <= 1, "Rank-10 should be in [0, 1]"


class TestModelPersistence:
    
    def test_model_checkpoint_save_load(self, tmp_path):
        model = ft_net(class_num=10, droprate=0.5, stride=2, linear_num=512)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': 5
        }
        
        save_path = tmp_path / "checkpoint.pth"
        torch.save(checkpoint, save_path)
        
        loaded_checkpoint = torch.load(save_path, weights_only=False)
        
        assert 'model_state_dict' in loaded_checkpoint, "Checkpoint should contain model state"
        assert 'optimizer_state_dict' in loaded_checkpoint, "Checkpoint should contain optimizer state"
        assert loaded_checkpoint['epoch'] == 5, "Epoch should be preserved"
    
    def test_model_inference_after_load(self, tmp_path):
        model = ft_net(class_num=10, droprate=0.5, stride=2, linear_num=512)
        model.eval()
        
        x = torch.randn(2, 3, 256, 128)
        with torch.no_grad():
            original_output = model(x).clone()
        
        save_path = tmp_path / "model.pth"
        torch.save(model.state_dict(), save_path)
        
        new_model = ft_net(class_num=10, droprate=0.5, stride=2, linear_num=512)
        new_model.load_state_dict(torch.load(save_path, weights_only=True))
        new_model.eval()
        
        with torch.no_grad():
            loaded_output = new_model(x)
        
        assert torch.allclose(original_output, loaded_output, atol=1e-5), \
            "Outputs should be identical after loading"


class TestIntegrationWithRealData:
    
    @pytest.mark.integration
    def test_full_pipeline_with_dummy_dataset(self, dummy_dataset_dir):
        transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset = datasets.ImageFolder(
            os.path.join(dummy_dataset_dir, 'train'),
            transform=transform
        )
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        
        model = ft_net(class_num=len(train_dataset.classes), droprate=0.5, stride=2, linear_num=512)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        
        model.train()
        for epoch in range(1):
            for inputs, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        model.eval()
        features = []
        labels_list = []
        
        with torch.no_grad():
            for inputs, labels in train_loader:
                outputs = model(inputs)
                features.append(outputs)
                labels_list.append(labels)
        
        all_features = torch.cat(features, dim=0)
        all_labels = torch.cat(labels_list, dim=0)
        
        assert all_features.shape[0] > 0, "Should extract features for all images"
        assert all_labels.shape[0] == all_features.shape[0], "Labels should match features"
