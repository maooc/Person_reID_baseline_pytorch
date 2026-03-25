"""CUDA patching utilities to handle non-CUDA environments"""
import torch
import sys

# Store original methods
_original_methods = {}

def patch_cuda():
    """Patch torch.cuda to work in non-CUDA environments"""
    global _original_methods
    
    # Store original methods if not already stored
    if not _original_methods:
        _original_methods.update({
            'is_available': torch.cuda.is_available,
            'Tensor_cuda': torch.Tensor.cuda,
            'device_class': torch.device,
        })
    
    # Disable CUDA availability
    torch.cuda.is_available = lambda: False
    
    # Patch .cuda() method to return the tensor itself
    def _no_op_cuda(self, *args, **kwargs):
        return self
    
    torch.Tensor.cuda = _no_op_cuda
    
    # Create a mock device class that behaves like torch.device
    class MockDevice:
        def __init__(self, device_type='cpu', *args):
            self.type = device_type
            self.index = None
        
        def __eq__(self, other):
            if isinstance(other, str):
                return self.type == other
            return isinstance(other, MockDevice) and self.type == other.type
        
        def __repr__(self):
            return f"device(type='{self.type}')"
    
    torch.device = MockDevice

def unpatch_cuda():
    """Restore original torch methods"""
    global _original_methods
    if _original_methods:
        torch.cuda.is_available = _original_methods['is_available']
        torch.Tensor.cuda = _original_methods['Tensor_cuda']
        torch.device = _original_methods['device_class']
