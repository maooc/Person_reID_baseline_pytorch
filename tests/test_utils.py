import sys
import os
import ast
import types


def extract_functions_from_file(file_path, function_names):
    """
    Extract specific functions from a Python file without executing module-level code.
    """
    with open(file_path, 'r') as f:
        source_code = f.read()
    
    tree = ast.parse(source_code)
    
    module = types.ModuleType(name=os.path.basename(file_path))
    module.__dict__['torch'] = __import__('torch')
    module.__dict__['np'] = __import__('numpy')
    module.__dict__['numpy'] = __import__('numpy')
    
    functions = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name in function_names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), file_path, 'exec'), module.__dict__)
                functions[node.name] = module.__dict__[node.name]
    
    return functions


def import_evaluate_functions():
    """
    Import evaluate and compute_mAP functions from evaluate.py
    without executing module-level code that loads pytorch_result.mat
    """
    evaluate_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'evaluate.py')
    functions = extract_functions_from_file(evaluate_path, ['evaluate', 'compute_mAP'])
    return functions['evaluate'], functions['compute_mAP']


def import_reranking_function():
    """
    Import re_ranking function from re_ranking.py
    """
    rerank_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 're_ranking.py')
    functions = extract_functions_from_file(rerank_path, ['re_ranking', 'k_reciprocal_neigh'])
    return functions['re_ranking']


def import_evaluate_rerank_functions():
    """
    Import evaluate and compute_mAP functions from evaluate_rerank.py
    """
    eval_rerank_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'evaluate_rerank.py')
    functions = extract_functions_from_file(eval_rerank_path, ['evaluate', 'compute_mAP'])
    return functions['evaluate'], functions['compute_mAP']


def get_real_train_model_function():
    """
    Extract and return the ACTUAL train_model function from train.py.
    This function reads the source code of train.py, extracts the train_model
    function definition, and returns a callable that executes the real code.
    
    This is NOT a reimplementation - it extracts and executes the actual
    source code from the project's training entry point.
    """
    import torch
    import torch.nn as nn
    from torch.optim import swa_utils
    from tqdm import tqdm
    import collections
    import time
    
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


def create_training_config(data_dir, name='test_model', total_epoch=1, batchsize=4, lr=0.01, 
                           linear_num=512, stride=2, droprate=0.5, gpu_ids=''):
    import argparse
    config = argparse.Namespace(
        gpu_ids=gpu_ids,
        name=name,
        data_dir=data_dir,
        train_all=False,
        batchsize=batchsize,
        color_jitter=False,
        erasing_p=0,
        DG=False,
        lr=lr,
        weight_decay=5e-4,
        total_epoch=total_epoch,
        fp16=False,
        bf16=False,
        cosine=False,
        FSGD=False,
        wa=False,
        linear_num=linear_num,
        stride=stride,
        droprate=droprate,
        use_dense=False,
        use_swin=False,
        use_swinv2=False,
        use_dino=False,
        use_efficient=False,
        use_NAS=False,
        use_hr=False,
        use_convnext=False,
        ibn=False,
        usam=False,
        PCB=False,
        warm_epoch=0,
        arcface=False,
        circle=False,
        cosface=False,
        contrast=False,
        instance=False,
        instance_id=False,
        ins_gamma=32,
        triplet=False,
        lifted=False,
        sphere=False,
        adv=0.0,
        aiter=10,
        nclasses=None
    )
    return config
