import time
from collections import defaultdict
from typing import Dict

import torch
import torch.nn as nn
import torchvision.models as models


class ConvLayerProfiler:
    """Profiler to measure execution time of convolutional layers."""

    def __init__(self):
        self.forward_times = defaultdict(list)
        self.backward_times = defaultdict(list)
        self.hooks = []
        self.forward_start_times = {}
        self.backward_start_times = {}
        self.layer_info = {}

    def _forward_pre_hook(self, name):
        def hook_fn(module, input):
            torch.cuda.synchronize()
            self.forward_start_times[name] = time.perf_counter()
        return hook_fn

    def _forward_post_hook(self, name):
        def hook_fn(module, input, output):
            if name in self.forward_start_times:
                end_time = time.perf_counter()
                duration = end_time - self.forward_start_times[name]
                self.forward_times[name].append(duration)
                del self.forward_start_times[name]
        return hook_fn

    def _backward_pre_hook(self, name):
        def hook_fn(module, grad_output):
            torch.cuda.synchronize()
            self.backward_start_times[name] = time.perf_counter()
        return hook_fn

    def _backward_post_hook(self, name):
        def hook_fn(module, grad_input, grad_output):
            if name in self.backward_start_times:
                end_time = time.perf_counter()
                duration = end_time - self.backward_start_times[name]
                self.backward_times[name].append(duration)
                del self.backward_start_times[name]
        return hook_fn

    def register_hooks(self, model: nn.Module):
        """Register hooks on all convolutional layers."""
        for name, module in model.named_modules():
            is_conv = isinstance(module, (nn.Conv2d, nn.ConvTranspose2d))
            if is_conv:
                self.layer_info[name] = {
                    'in_channels': getattr(module, 'in_channels', None),
                    'out_channels': getattr(module, 'out_channels', None),
                }
                forward_pre_hook = module.register_forward_pre_hook(self._forward_pre_hook(name))
                forward_post_hook = module.register_forward_hook(self._forward_post_hook(name))
                backward_pre_hook = module.register_full_backward_pre_hook(self._backward_pre_hook(name))
                backward_post_hook = module.register_full_backward_hook(self._backward_post_hook(name))
                self.hooks.extend([forward_pre_hook, forward_post_hook, backward_pre_hook, backward_post_hook])
            else:
                module_type_name = type(module).__name__
                if module_type_name in ('Im2ColConv', 'QuantizedIm2ColConv'):
                    self.layer_info[name] = {
                        'in_channels': getattr(module, 'in_channels', None),
                        'out_channels': getattr(module, 'out_channels', None),
                    }
                    forward_pre_hook = module.register_forward_pre_hook(self._forward_pre_hook(name))
                    forward_post_hook = module.register_forward_hook(self._forward_post_hook(name))
                    backward_pre_hook = module.register_full_backward_pre_hook(self._backward_pre_hook(name))
                    backward_post_hook = module.register_full_backward_hook(self._backward_post_hook(name))
                    self.hooks.extend([forward_pre_hook, forward_post_hook, backward_pre_hook, backward_post_hook])
        return self

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            try:
                hook.remove()
            except Exception:
                pass
        self.hooks.clear()

    def get_forward_stats(self) -> Dict[str, Dict]:
        stats = {}
        for name, times in self.forward_times.items():
            if times:
                stats[name] = {
                    'total_time': sum(times),
                    'mean_time': sum(times) / len(times),
                    'min_time': min(times),
                    'max_time': max(times),
                    'count': len(times)
                }
        return stats

    def get_backward_stats(self) -> Dict[str, Dict]:
        stats = {}
        for name, times in self.backward_times.items():
            if times:
                stats[name] = {
                    'total_time': sum(times),
                    'mean_time': sum(times) / len(times),
                    'min_time': min(times),
                    'max_time': max(times),
                    'count': len(times)
                }
        return stats

    def get_total_forward_conv_time(self) -> float:
        """Get total forward time spent in all convolutional layers (in seconds)."""
        stats = self.get_forward_stats()
        return sum(stat['total_time'] for stat in stats.values())

    def get_total_backward_conv_time(self) -> float:
        """Get total backward time spent in all convolutional layers (in seconds)."""
        stats = self.get_backward_stats()
        return sum(stat['total_time'] for stat in stats.values())

    def reset(self):
        self.forward_times.clear()
        self.backward_times.clear()


class ResNet18Profiler:
    """Wrapper for ResNet18 with profiling capabilities for training."""

    def __init__(self, model: nn.Module = None, pretrained: bool = True, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if model is None:
            self.model = models.resnet18(pretrained=pretrained)
        else:
            self.model = model
        self.model.to(self.device)
        self.model.train()

        self.profiler = ConvLayerProfiler()
        self.profiler.register_hooks(self.model)

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            x = x.to(self.device)
        return self.model(x)

