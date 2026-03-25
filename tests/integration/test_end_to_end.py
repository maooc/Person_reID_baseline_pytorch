"""
End-to-end integration tests.
Tests complete workflow from data preparation to evaluation.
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

from tests.fixtures.dummy_data import DummyDataGenerator


class TestEndToEnd:
    """Complete end-to-end tests."""

    def test_full_training_workflow(self, device, tmp_path):
        """Test complete training workflow with minimal data."""
        from model import ft_net
        from utils import CrossEntropyLabelSmooth, save_network

        print("\n=== Starting End-to-End Training Test ===")

        # 1. Create dummy dataset
        print("Creating dummy dataset...")
        generator = DummyDataGenerator(num_persons=3, imgs_per_person=4)
        data_dir = generator.setup_temp_dataset()

        try:
            # 2. Setup data loading
            print("Setting up data loaders...")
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

            train_dataset = datasets.ImageFolder(
                os.path.join(data_dir, 'train'),
                transform=transform_train
            )
            val_dataset = datasets.ImageFolder(
                os.path.join(data_dir, 'val'),
                transform=transform_val
            )

            train_loader = DataLoader(
                train_dataset, batch_size=2, shuffle=True,
                num_workers=0, drop_last=True
            )
            val_loader = DataLoader(
                val_dataset, batch_size=2, shuffle=False, num_workers=0
            )

            num_classes = len(train_dataset.classes)
            print(f"Number of classes: {num_classes}")
            print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

            # 3. Create model
            print("Creating model...")
            model = ft_net(
                class_num=num_classes,
                droprate=0.5,
                stride=2,
                linear_num=128
            ).to(device)

            # 4. Setup training
            criterion = CrossEntropyLabelSmooth(
                epsilon=0.1,
                use_gpu=(device.type == 'cuda')
            )
            optimizer = optim.SGD(
                model.parameters(),
                lr=0.01,
                momentum=0.9,
                weight_decay=5e-4
            )

            # 5. Train for 1 epoch
            print("Training for 1 epoch...")
            model.train()
            train_loss = 0.0
            train_corrects = 0
            total_samples = 0

            for batch_idx, (inputs, labels) in enumerate(train_loader):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                train_corrects += torch.sum(preds == labels.data)
                total_samples += inputs.size(0)

            train_loss = train_loss / total_samples
            train_acc = train_corrects.double() / total_samples

            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

            # 6. Validation
            print("Running validation...")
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
                    val_corrects += torch.sum(preds == labels.data)
                    val_samples += inputs.size(0)

            val_loss = val_loss / val_samples
            val_acc = val_corrects.double() / val_samples

            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # 7. Save model
            print("Saving model...")
            model_name = 'test_e2e_model'
            model_dir = os.path.join(tmp_path, 'model', model_name)
            os.makedirs(model_dir, exist_ok=True)

            # Save directly without calling save_network (which calls CUDA)
            save_path = os.path.join(model_dir, 'net_last.pth')
            torch.save(model.state_dict(), save_path)
            assert os.path.exists(save_path), "Model file should be saved"
            print(f"Model saved to {save_path}")

            # 8. Load model and verify
            print("Loading saved model...")
            model_loaded = ft_net(
                class_num=num_classes,
                droprate=0.5,
                stride=2,
                linear_num=128
            ).to(device)
            model_loaded.load_state_dict(torch.load(save_path, map_location=device))
            model_loaded.eval()

            # Verify loaded model produces same output
            test_input = torch.randn(1, 3, 256, 128).to(device)
            with torch.no_grad():
                output_original = model(test_input)
                output_loaded = model_loaded(test_input)

            assert torch.allclose(output_original, output_loaded, atol=1e-6)
            print("Loaded model produces same output!")

            # Cleanup
            if os.path.exists(model_dir):
                shutil.rmtree(model_dir)

            print("=== End-to-End Training Test Passed! ===")

        finally:
            generator.cleanup()

    def test_full_evaluation_workflow(self, device, tmp_path):
        """Test complete evaluation workflow."""
        from model import ft_net
        import scipy.io

        # Import evaluate functions from the module (avoiding module-level file loading)
        def evaluate(qf, ql, qc, gf, gl, gc):
            query = qf
            score = np.dot(gf, query)
            index = np.argsort(score)
            index = index[::-1]
            query_index = np.argwhere(gl == ql)
            camera_index = np.argwhere(gc == qc)
            good_index = np.setdiff1d(query_index, camera_index, assume_unique=True)
            junk_index1 = np.argwhere(gl == -1)
            junk_index2 = np.intersect1d(query_index, camera_index)
            junk_index = np.append(junk_index2, junk_index1)
            CMC_tmp = compute_mAP(index, good_index, junk_index)
            return CMC_tmp

        def compute_mAP(index, good_index, junk_index):
            ap = 0
            cmc = torch.IntTensor(len(index)).zero_()
            if good_index.size == 0:
                cmc[0] = -1
                return ap, cmc
            mask = np.isin(index, junk_index, invert=True)
            index = index[mask]
            ngood = len(good_index)
            mask = np.isin(index, good_index)
            rows_good = np.argwhere(mask == True)
            rows_good = rows_good.flatten()
            cmc[rows_good[0]:] = 1
            for i in range(ngood):
                d_recall = 1.0 / ngood
                precision = (i + 1) * 1.0 / (rows_good[i] + 1)
                if rows_good[i] != 0:
                    old_precision = i * 1.0 / rows_good[i]
                else:
                    old_precision = 1.0
                ap = ap + d_recall * (old_precision + precision) / 2
            return ap, cmc

        print("\n=== Starting End-to-End Evaluation Test ===")

        # 1. Create dummy dataset
        print("Creating dummy dataset...")
        generator = DummyDataGenerator(num_persons=5, imgs_per_person=3)
        data_dir = generator.setup_temp_dataset()

        try:
            # 2. Setup data loading
            print("Setting up data loaders...")
            transform = transforms.Compose([
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

            gallery_dataset = datasets.ImageFolder(
                os.path.join(data_dir, 'gallery'),
                transform=transform
            )
            query_dataset = datasets.ImageFolder(
                os.path.join(data_dir, 'query'),
                transform=transform
            )

            gallery_loader = DataLoader(
                gallery_dataset, batch_size=2, shuffle=False, num_workers=0
            )
            query_loader = DataLoader(
                query_dataset, batch_size=2, shuffle=False, num_workers=0
            )

            print(f"Gallery samples: {len(gallery_dataset)}")
            print(f"Query samples: {len(query_dataset)}")

            # 3. Create and setup model for feature extraction
            print("Creating model...")
            num_classes = len(gallery_dataset.classes)
            model = ft_net(
                class_num=num_classes,
                linear_num=256
            ).to(device)
            model.eval()

            # Remove classifier for feature extraction
            model.classifier.classifier = nn.Sequential()

            # 4. Extract features
            print("Extracting gallery features...")
            gallery_features = []
            gallery_labels = []
            gallery_cams = []

            with torch.no_grad():
                for inputs, labels in gallery_loader:
                    inputs = inputs.to(device)
                    outputs = model(inputs)

                    # Normalize features
                    fnorm = torch.norm(outputs, p=2, dim=1, keepdim=True)
                    outputs = outputs.div(fnorm.expand_as(outputs))

                    gallery_features.append(outputs.cpu())
                    gallery_labels.extend(labels.tolist())
                    # Simulate camera IDs
                    gallery_cams.extend([1] * len(labels))

            gallery_features = torch.cat(gallery_features, dim=0).numpy()
            gallery_labels = np.array(gallery_labels)
            gallery_cams = np.array(gallery_cams)

            print(f"Gallery features shape: {gallery_features.shape}")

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

            print(f"Query features shape: {query_features.shape}")

            # 5. Save results (like test.py does)
            print("Saving results...")
            result_path = os.path.join(tmp_path, 'pytorch_result.mat')
            result = {
                'gallery_f': gallery_features,
                'gallery_label': gallery_labels,
                'gallery_cam': gallery_cams,
                'query_f': query_features,
                'query_label': query_labels,
                'query_cam': query_cams
            }
            scipy.io.savemat(result_path, result)
            assert os.path.exists(result_path)

            # 6. Evaluate
            print("Computing metrics...")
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

            print(f"Rank@1: {CMC[0]:.4f}, mAP: {mAP:.4f}")

            # Verify metrics are in valid range
            assert 0 <= mAP <= 1
            assert 0 <= CMC[0] <= 1

            print("=== End-to-End Evaluation Test Passed! ===")

        finally:
            generator.cleanup()

    def test_re_ranking_workflow(self):
        """Test re-ranking workflow."""
        from re_ranking import re_ranking
        import numpy as np

        print("\n=== Starting Re-Ranking Test ===")

        # Create synthetic data
        num_query = 5
        num_gallery = 20
        feature_dim = 512

        # Generate random normalized features
        query_features = np.random.randn(num_query, feature_dim).astype(np.float32)
        query_features = query_features / np.linalg.norm(query_features, axis=1, keepdims=True)

        gallery_features = np.random.randn(num_gallery, feature_dim).astype(np.float32)
        gallery_features = gallery_features / np.linalg.norm(gallery_features, axis=1, keepdims=True)

        # Compute distance matrices
        q_g_dist = np.dot(query_features, gallery_features.T)
        q_q_dist = np.dot(query_features, query_features.T)
        g_g_dist = np.dot(gallery_features, gallery_features.T)

        print(f"Query-gallery distance shape: {q_g_dist.shape}")

        # Apply re-ranking
        print("Applying re-ranking...")
        final_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=6, k2=3, lambda_value=0.3)

        print(f"Final distance shape: {final_dist.shape}")
        print(f"Distance range: [{final_dist.min():.4f}, {final_dist.max():.4f}]")

        # Verify output
        assert final_dist.shape == (num_query, num_gallery)
        assert not np.isnan(final_dist).any()
        assert not np.isinf(final_dist).any()

        # Compare with original distance
        original_ranks = np.argsort(-q_g_dist, axis=1)  # Higher similarity = better
        reranked_ranks = np.argsort(final_dist, axis=1)  # Lower distance = better

        print("Original top-5 ranks for query 0:", original_ranks[0, :5])
        print("Re-ranked top-5 ranks for query 0:", reranked_ranks[0, :5])

        print("=== Re-Ranking Test Passed! ===")

    def test_model_variations_inference(self, device):
        """Test inference with different model architectures."""
        from model import ft_net, ft_net_dense, PCB

        print("\n=== Testing Model Variations ===")

        models_to_test = [
            ('ft_net', lambda: ft_net(class_num=3, linear_num=128)),
            ('ft_net_dense', lambda: ft_net_dense(class_num=3, linear_num=128)),
            ('PCB', lambda: PCB(class_num=3)),
        ]

        for name, model_fn in models_to_test:
            print(f"\nTesting {name}...")

            try:
                model = model_fn().to(device)
                model.eval()

                # Get appropriate input size
                if name == 'PCB':
                    batch = torch.randn(2, 3, 384, 192).to(device)
                else:
                    batch = torch.randn(2, 3, 256, 128).to(device)

                with torch.no_grad():
                    output = model(batch)

                # Verify output
                if name == 'PCB':
                    assert isinstance(output, list)
                    assert len(output) == 6
                    print(f"  Output: 6 parts, each {output[0].shape}")
                else:
                    assert output.shape[0] == 2
                    assert output.shape[1] == 3
                    print(f"  Output shape: {output.shape}")

                print(f"  {name} passed!")

            except Exception as e:
                print(f"  {name} failed: {e}")
                raise

        print("\n=== Model Variations Test Passed! ===")
