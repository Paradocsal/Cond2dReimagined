#!/usr/bin/env python3
"""
tt_train.py

Training version of prune_resnet_rebuild.py with forward and backward time measurements.

L1 channel pruning (rebuild) for torchvision ResNet-18 + layer-level conv profiler with training.

Usage:
    python tt_train.py
"""

import copy
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.models as models

from conv_layers import Im2ColConv, QuantizedIm2ColConv
from profiler import ConvLayerProfiler, ResNet18Profiler


def _access_child(module: nn.Module, key: str):
    """Access child module by attribute name or sequential index (string)."""
    # if key can be parsed as integer index, treat module as sequence
    if key.isdigit():
        return module[int(key)]
    else:
        return getattr(module, key)


def get_module_by_name(model: nn.Module, module_name: str) -> nn.Module:
    """Return module by dotted name like 'layer1.0.conv1'."""
    parts = module_name.split('.')
    m = model
    for p in parts:
        m = _access_child(m, p)
    return m


def get_parent_and_attr(model: nn.Module, module_name: str) -> Tuple[nn.Module, str]:
    parts = module_name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = _access_child(parent, p)
    return parent, parts[-1]
def l1_filter_scores(conv: nn.Conv2d) -> torch.Tensor:
    with torch.no_grad():
        w = conv.weight.abs().view(conv.out_channels, -1)
        scores = w.sum(dim=1)
    return scores


def rebuild_conv_out_channels(conv: nn.Conv2d, keep_out_idxs: List[int]) -> nn.Conv2d:
    keep_out_idxs = list(keep_out_idxs)
    new_out = len(keep_out_idxs)
    assert conv.groups == 1
    new_conv = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=new_out,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[keep_out_idxs].clone())
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias[keep_out_idxs].clone())
    return new_conv


def rebuild_conv_in_channels(conv: nn.Conv2d, keep_in_idxs: List[int]) -> nn.Conv2d:
    keep_in_idxs = list(keep_in_idxs)
    new_in = len(keep_in_idxs)
    assert conv.groups == 1
    new_conv = nn.Conv2d(
        in_channels=new_in,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[:, keep_in_idxs, ...].clone())
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias.clone())
    return new_conv


def rebuild_bn_channels(bn: nn.BatchNorm2d, keep_idxs: List[int]) -> nn.BatchNorm2d:
    keep_idxs = list(keep_idxs)
    num_features = len(keep_idxs)
    new_bn = nn.BatchNorm2d(num_features=num_features)
    with torch.no_grad():
        new_bn.weight.copy_(bn.weight[keep_idxs].clone())
        new_bn.bias.copy_(bn.bias[keep_idxs].clone())
        new_bn.running_mean.copy_(bn.running_mean[keep_idxs].clone())
        new_bn.running_var.copy_(bn.running_var[keep_idxs].clone())
    return new_bn


def list_resnet18_conv_bn_pairs(model: nn.Module) -> List[Dict]:
    pairs = []
    pairs.append({
        "conv_name": "conv1",
        "bn_name": "bn1",
        "next_conv_names": ["layer1.0.conv1"],
    })

    for layer_idx in range(1, 5):
        layer_name = f"layer{layer_idx}"
        layer = getattr(model, layer_name)
        num_blocks = len(layer)

        for block_idx in range(num_blocks):
            block_name = f"{layer_name}.{block_idx}"
            conv1_name = f"{block_name}.conv1"
            bn1_name = f"{block_name}.bn1"
            conv2_name = f"{block_name}.conv2"
            bn2_name = f"{block_name}.bn2"

            pairs.append({
                "conv_name": conv1_name,
                "bn_name": bn1_name,
                "next_conv_names": [conv2_name],
            })

            next_convs = []
            if block_idx + 1 < num_blocks:
                next_convs.append(f"{layer_name}.{block_idx+1}.conv1")
            else:
                if layer_idx < 4:
                    next_convs.append(f"layer{layer_idx+1}.0.conv1")
            pairs.append({
                "conv_name": conv2_name,
                "bn_name": bn2_name,
                "next_conv_names": next_convs,
            })

    return pairs


def apply_l1_channel_pruning_resnet18(
    model: nn.Module,
    prune_ratio: float = 0.5,
    min_channels: int = 8,
) -> nn.Module:
    conv_bn_graph = list_resnet18_conv_bn_pairs(model)
    kept_out_channels: Dict[str, List[int]] = {}

    for node in conv_bn_graph:
        conv_name = node["conv_name"]
        bn_name = node["bn_name"]

        conv: nn.Conv2d = get_module_by_name(model, conv_name)
        old_out = conv.out_channels

        scores = l1_filter_scores(conv)
        keep_n = max(int(old_out * (1.0 - prune_ratio)), min_channels)
        keep_n = min(keep_n, old_out)

        sorted_idxs = scores.argsort(descending=True)
        keep_idxs = sorted_idxs[:keep_n].tolist()
        keep_idxs = sorted(keep_idxs)

        parent, attr = get_parent_and_attr(model, conv_name)
        new_conv = rebuild_conv_out_channels(conv, keep_idxs)
        setattr(parent, attr, new_conv)
        kept_out_channels[conv_name] = keep_idxs
        # rebuild bn following this conv
        if bn_name is not None:
            try:
                bn = get_module_by_name(model, bn_name)
                parent_bn, attr_bn = get_parent_and_attr(model, bn_name)
                new_bn = rebuild_bn_channels(bn, keep_idxs)
                setattr(parent_bn, attr_bn, new_bn)
            except Exception as e:
                print(f"[WARN] Could not rebuild BN for {bn_name}: {e}")

    # Step 2: shrink inputs of next convs according to kept_out_channels
    processed_in_convs = set()
    for node in conv_bn_graph:
        conv_name = node["conv_name"]
        next_conv_names = node["next_conv_names"]
        keep_idxs = kept_out_channels[conv_name]

        for next_name in next_conv_names:
            if not next_name:
                continue
            if next_name in processed_in_convs:
                continue

            try:
                next_conv: nn.Conv2d = get_module_by_name(model, next_name)
            except Exception:
                print(f"[WARN] next conv {next_name} not found; skipping.")
                continue

            if len(keep_idxs) > next_conv.in_channels:
                print(f"[WARN] {next_name}: cannot shrink because len(keep_idxs)={len(keep_idxs)} > next_conv.in_channels={next_conv.in_channels}. Skipping.")
                continue

            parent_next, attr_next = get_parent_and_attr(model, next_name)
            try:
                new_next_conv = rebuild_conv_in_channels(next_conv, keep_idxs)
                setattr(parent_next, attr_next, new_next_conv)
                processed_in_convs.add(next_name)
            except Exception as e:
                print(f"[WARN] Failed to rebuild in-channels of {next_name}: {e}")
                continue

    for layer_idx in range(1, 5):
        layer_name = f"layer{layer_idx}"
        layer = getattr(model, layer_name)
        num_blocks = len(layer)
        for block_idx in range(num_blocks):
            block = getattr(layer, str(block_idx))
            if block.downsample is None:
                continue

            ds_conv: nn.Conv2d = block.downsample[0]
            ds_bn: nn.BatchNorm2d = block.downsample[1]

            conv2_name = f"{layer_name}.{block_idx}.conv2"
            conv1_name = f"{layer_name}.{block_idx}.conv1"

            conv2: nn.Conv2d = get_module_by_name(model, conv2_name)
            conv1: nn.Conv2d = get_module_by_name(model, conv1_name)

            target_out = conv2.out_channels
            target_in = conv1.in_channels

            new_ds_conv = nn.Conv2d(
                in_channels=target_in,
                out_channels=target_out,
                kernel_size=ds_conv.kernel_size,
                stride=ds_conv.stride,
                padding=ds_conv.padding,
                dilation=ds_conv.dilation,
                groups=ds_conv.groups,
                bias=(ds_conv.bias is not None),
            )

            with torch.no_grad():
                old_w = ds_conv.weight
                out_min = min(target_out, old_w.shape[0])
                in_min = min(target_in, old_w.shape[1])
                new_ds_conv.weight[:out_min, :in_min, ...].copy_(old_w[:out_min, :in_min, ...])
                if ds_conv.bias is not None and new_ds_conv.bias is not None:
                    new_ds_conv.bias[:out_min].copy_(ds_conv.bias[:out_min])

            new_ds_bn = nn.BatchNorm2d(num_features=target_out)
            with torch.no_grad():
                old_bn = ds_bn
                out_min = min(target_out, old_bn.num_features)
                new_ds_bn.weight[:out_min].copy_(old_bn.weight[:out_min])
                new_ds_bn.bias[:out_min].copy_(old_bn.bias[:out_min])
                new_ds_bn.running_mean[:out_min].copy_(old_bn.running_mean[:out_min])
                new_ds_bn.running_var[:out_min].copy_(old_bn.running_var[:out_min])

            block.downsample[0] = new_ds_conv
            block.downsample[1] = new_ds_bn

    final_conv_name = None
    for node in reversed(conv_bn_graph):
        if node["conv_name"].startswith("layer4") and node["conv_name"].endswith(".conv2"):
            final_conv_name = node["conv_name"]
            break
    
    if final_conv_name is None:
        for node in reversed(conv_bn_graph):
            if not node["next_conv_names"]:
                final_conv_name = node["conv_name"]
                break
    
    if final_conv_name:
        try:
            final_conv = get_module_by_name(model, final_conv_name)
            model.fc = nn.Linear(final_conv.out_channels, 1000)
        except Exception as e:
            print(f"[WARN] Could not update FC layer: {e}")

    return model


def replace_conv_with_im2col(model: nn.Module):
    replacements = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Conv2d):
            parent, attr = get_parent_and_attr(model, name)
            im_conv = Im2ColConv(module)
            setattr(parent, attr, im_conv)
            replacements += 1
    return replacements


def quantize_conv_layers(model: nn.Module):
    replacements = 0
    for name, module in list(model.named_modules()):
        is_conv = isinstance(module, nn.Conv2d)
        is_im2col = type(module).__name__ == 'Im2ColConv'
        
        if is_conv or is_im2col:
            parent, attr = get_parent_and_attr(model, name)
            quantized_conv = QuantizedIm2ColConv(module)
            setattr(parent, attr, quantized_conv)
            replacements += 1
    return replacements


def write_results_to_file(
    filename: str,
    prune_ratios: List[float],
    batch_sizes: List[int],
    min_channels: int,
    num_profiles: int,
    num_runs: int,
    num_warmups: int,
    num_classes: int,
    use_quantization_values: List[bool],
    forward_results: Dict,
    backward_results: Dict,
    total_results: Dict,
    model_params: Dict,
    model_vram: Dict,
    mean_forward_times: Dict,
    mean_backward_times: Dict,
    mean_total_times: Dict,
):
    """Write training results summary to a text file."""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 160 + "\n")
        f.write("TRAINING PRUNING COMPARISON RESULTS\n")
        f.write("=" * 160 + "\n\n")
        
        f.write("TRAINING PARAMETERS:\n")
        f.write("-" * 160 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Prune ratios: {prune_ratios}\n")
        f.write(f"Batch sizes: {batch_sizes}\n")
        f.write(f"Min channels: {min_channels}\n")
        f.write(f"Profiles per ratio: {num_profiles}\n")
        f.write(f"Runs per profile: {num_runs}\n")
        f.write(f"Warmups per profile: {num_warmups}\n")
        f.write(f"Number of classes: {num_classes}\n")
        f.write(f"Quantization (int8) values: {use_quantization_values}\n")
        f.write(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}\n")
        if torch.cuda.is_available():
            f.write(f"CUDA Device: {torch.cuda.get_device_name(0)}\n")
            f.write(f"CUDA Version: {torch.version.cuda}\n")
        f.write(f"PyTorch Version: {torch.__version__}\n")
        f.write("-" * 160 + "\n\n")
        
        f.write("RESULTS SUMMARY:\n")
        f.write("-" * 160 + "\n")
        f.write(f"{'Prune Ratio':<15} {'Batch Size':<15} {'Quantized':<12} {'Mean Forward (ms)':<20} {'Mean Backward (ms)':<20} {'Mean Total (ms)':<20} {'Speedup vs 0.0':<15} {'Parameters':<15} {'VRAM (MB)':<15}\n")
        f.write("-" * 160 + "\n")
        
        for batch_size in batch_sizes:
            for prune_ratio in prune_ratios:
                for use_quantization in use_quantization_values:
                    forward_ms = [t * 1000 for t in forward_results[batch_size][prune_ratio][use_quantization]]
                    backward_ms = [t * 1000 for t in backward_results[batch_size][prune_ratio][use_quantization]]
                    total_ms = [t * 1000 for t in total_results[batch_size][prune_ratio][use_quantization]]
                    
                    base_time = mean_total_times[batch_size][0][False]
                    if base_time and base_time > 0:
                        speedup = base_time / mean_total_times[batch_size][prune_ratio][use_quantization] if mean_total_times[batch_size][prune_ratio][use_quantization] > 0 else float('inf')
                    else:
                        speedup = 1.0
                    
                    num_params = model_params[batch_size][prune_ratio][use_quantization]
                    params_str = f"{num_params:,}" if num_params is not None else "N/A"
                    vram_bytes = model_vram[batch_size][prune_ratio][use_quantization]
                    if vram_bytes is not None and vram_bytes > 0:
                        vram_mb = vram_bytes / (1024 ** 2)
                        vram_str = f"{vram_mb:.2f}"
                    else:
                        vram_str = "N/A (CPU)"
                    
                    quant_str = "Yes" if use_quantization else "No"
                    f.write(f"{prune_ratio:<15} {batch_size:<15} {quant_str:<12} {mean_forward_times[batch_size][prune_ratio][use_quantization]:<20.4f} {mean_backward_times[batch_size][prune_ratio][use_quantization]:<20.4f} {mean_total_times[batch_size][prune_ratio][use_quantization]:<20.4f} {speedup:<15.4f}x {params_str:<15} {vram_str:<15}\n")
        
        f.write("-" * 160 + "\n\n")
        
        # Write detailed results
        f.write("DETAILED RESULTS:\n")
        f.write("-" * 160 + "\n")
        for batch_size in batch_sizes:
            for prune_ratio in prune_ratios:
                for use_quantization in use_quantization_values:
                    forward_ms = [t * 1000 for t in forward_results[batch_size][prune_ratio][use_quantization]]
                    backward_ms = [t * 1000 for t in backward_results[batch_size][prune_ratio][use_quantization]]
                    total_ms = [t * 1000 for t in total_results[batch_size][prune_ratio][use_quantization]]
                    num_params = model_params[batch_size][prune_ratio][use_quantization]
                    vram_bytes = model_vram[batch_size][prune_ratio][use_quantization]
                    
                    quant_str = "Quantized" if use_quantization else "FP32"
                    f.write(f"\nPrune ratio {prune_ratio}, Batch size {batch_size}, {quant_str}:\n")
                    f.write(f"  Forward times (ms): Mean={mean_forward_times[batch_size][prune_ratio][use_quantization]:.4f}, Min={min(forward_ms):.4f}, Max={max(forward_ms):.4f}\n")
                    f.write(f"  Backward times (ms): Mean={mean_backward_times[batch_size][prune_ratio][use_quantization]:.4f}, Min={min(backward_ms):.4f}, Max={max(backward_ms):.4f}\n")
                    f.write(f"  Total times (ms): Mean={mean_total_times[batch_size][prune_ratio][use_quantization]:.4f}, Min={min(total_ms):.4f}, Max={max(total_ms):.4f}\n")
                    if num_params is not None:
                        f.write(f"  Parameters: {num_params:,}\n")
                    if vram_bytes is not None and vram_bytes > 0:
                        vram_mb = vram_bytes / (1024 ** 2)
                        f.write(f"  VRAM usage: {vram_mb:.2f} MB\n")
                    elif vram_bytes == 0:
                        f.write(f"  VRAM usage: N/A (CPU mode)\n")
                    
                    f.write(f"  Individual forward times (ms): {[f'{t:.4f}' for t in forward_ms]}\n")
                    f.write(f"  Individual backward times (ms): {[f'{t:.4f}' for t in backward_ms]}\n")
                    f.write(f"  Individual total times (ms): {[f'{t:.4f}' for t in total_ms]}\n")
        
        f.write("\n" + "=" * 160 + "\n")
        f.write("END OF RESULTS\n")
        f.write("=" * 160 + "\n")


def plot_backward_time(
    mean_backward_times: Dict[int, Dict[float, Dict[bool, float]]],
    batch_sizes: List[int],
    prune_ratios: List[float],
    use_quantization_values: List[bool],
    timestamp: str,
):
    """
    Визуализация backward time в зависимости от prune ratio.
    Каждая комбинация batch_size/use_quantization представлена отдельной линией на графике.
    
    Args:
        mean_backward_times: Словарь {batch_size: {prune_ratio: {use_quantization: mean_time_ms}}}
        batch_sizes: Список размеров батчей
        prune_ratios: Список коэффициентов прунинга
        use_quantization_values: Список значений квантизации
        timestamp: Метка времени для имени файла
    """
    plt.figure(figsize=(12, 7))
    
    # Для каждой комбинации batch_size/use_quantization создаем отдельную линию
    for batch_size in batch_sizes:
        for use_quantization in use_quantization_values:
            backward_times = []
            for prune_ratio in prune_ratios:
                if mean_backward_times[batch_size][prune_ratio][use_quantization] is not None:
                    backward_times.append(mean_backward_times[batch_size][prune_ratio][use_quantization])
                else:
                    backward_times.append(0)
            
            quant_label = "Quantized" if use_quantization else "FP32"
            plt.plot(
                prune_ratios,
                backward_times,
                marker='o',
                linewidth=2,
                markersize=8,
                label=f'Batch={batch_size}, {quant_label}'
            )
    
    plt.xlabel('Prune Ratio', fontsize=12)
    plt.ylabel('Backward Time (ms)', fontsize=12)
    plt.title('Backward Time vs Prune Ratio', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=10)
    plt.tight_layout()
    
    # Сохраняем график
    plot_filename = f"backward_time_plot_{timestamp}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Backward time plot saved to: {plot_filename}")
    plt.close()


def main():
    print("=" * 80)
    print("TRAINING PRUNING COMPARISON: Profiling ResNet-18 with different prune ratios")
    print("=" * 80)
    
    prune_ratios = [0, 0.5, 0.9]
    min_channels = 2
    num_profiles = 5
    num_runs = 100
    num_warmups = 20
    batch_sizes = [ 5,]
    num_classes = 1000
    use_quantization_values = [False, True]
    
    forward_results = {bs: {pr: {uq: [] for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    backward_results = {bs: {pr: {uq: [] for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    total_results = {bs: {pr: {uq: [] for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    
    model_params = {bs: {pr: {uq: None for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    model_vram = {bs: {pr: {uq: None for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    
    print(f"\nConfiguration:")
    print(f"  Prune ratios: {prune_ratios}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Min channels: {min_channels}")
    print(f"  Profiles per ratio: {num_profiles}")
    print(f"  Runs per profile: {num_runs}")
    print(f"  Warmups per profile: {num_warmups}")
    print(f"  Number of classes: {num_classes}")
    print(f"  Quantization (int8) values: {use_quantization_values}\n")
    
    torch.manual_seed(0)
    
    for batch_size in batch_sizes:
        dummy_input = torch.randn(batch_size, 3, 224, 224)
        dummy_target = torch.randint(0, num_classes, (batch_size,))
        
        for prune_ratio in prune_ratios:
            for use_quantization in use_quantization_values:
                print("\n" + "=" * 80)
                print(f"PRUNE RATIO: {prune_ratio}, BATCH SIZE: {batch_size}, QUANTIZATION: {use_quantization}")
                print("=" * 80)
                
                for profile_idx in range(num_profiles):
                    print(f"\n[Profile {profile_idx + 1}/{num_profiles}]")
                    
                    print("Loading base ResNet-18 (pretrained=True)...")
                    base_model = models.resnet18(pretrained=True)
                    pruned_model = copy.deepcopy(base_model)
                    
                    replace_conv_with_im2col(pruned_model)
                    
                    if prune_ratio > 0:
                        print(f"Applying L1 channel pruning: prune_ratio={prune_ratio}, min_channels={min_channels}...")
                        pruned_model = apply_l1_channel_pruning_resnet18(
                            pruned_model, 
                            prune_ratio=prune_ratio, 
                            min_channels=min_channels
                        )
                        print("Pruning completed.")
                    else:
                        print("No pruning applied (prune_ratio=0).")
                    
                    if use_quantization:
                        print("Applying int8 quantization to convolutional layers...")
                        num_quantized = quantize_conv_layers(pruned_model)
                        print(f"Quantized {num_quantized} convolutional layers.")
                    
                    profiler = ResNet18Profiler(model=pruned_model, pretrained=False)
                    profiler.profiler.remove_hooks()
                    profiler.profiler.register_hooks(profiler.model)
                    
                    optimizer = torch.optim.SGD(profiler.model.parameters(), lr=0.01, momentum=0.9)
                    criterion = nn.CrossEntropyLoss()
                    
                    if model_params[batch_size][prune_ratio][use_quantization] is None:
                        num_params = sum(p.numel() for p in profiler.model.parameters())
                        model_params[batch_size][prune_ratio][use_quantization] = num_params
                        
                        if profiler.device.startswith('cuda'):
                            torch.cuda.reset_peak_memory_stats()
                            torch.cuda.empty_cache()
                            dummy_input_gpu = dummy_input.to(profiler.device)
                            dummy_target_gpu = dummy_target.to(profiler.device)
                            output = profiler.model(dummy_input_gpu)
                            loss = criterion(output, dummy_target_gpu)
                            loss.backward()
                            torch.cuda.synchronize()
                            vram_bytes = torch.cuda.max_memory_allocated()
                            model_vram[batch_size][prune_ratio][use_quantization] = vram_bytes
                            optimizer.zero_grad()
                        else:
                            model_vram[batch_size][prune_ratio][use_quantization] = 0
                    
                    print("Warming up...")
                    if profiler.device.startswith('cuda'):
                        torch.cuda.synchronize()
                    
                    dummy_input_gpu = dummy_input.to(profiler.device)
                    dummy_target_gpu = dummy_target.to(profiler.device)
                    
                    for _ in range(num_warmups):
                        optimizer.zero_grad()
                        output = profiler.model(dummy_input_gpu)
                        loss = criterion(output, dummy_target_gpu)
                        loss.backward()
                        optimizer.step()
                    
                    if profiler.device.startswith('cuda'):
                        torch.cuda.synchronize()
                    
                    profiler.profiler.reset()
                    
                    print("Profiling training runs...")
                    forward_times = []
                    backward_times = []
                    total_times = []
                    
                    for i in range(num_runs):
                        if profiler.device.startswith('cuda'):
                            torch.cuda.synchronize()
                        
                        forward_start = time.perf_counter()
                        output = profiler.model(dummy_input_gpu)
                        loss = criterion(output, dummy_target_gpu)
                        if profiler.device.startswith('cuda'):
                            torch.cuda.synchronize()
                        forward_end = time.perf_counter()
                        forward_time = forward_end - forward_start
                        forward_times.append(forward_time)
                        
                        optimizer.zero_grad()
                        backward_start = time.perf_counter()
                        loss.backward()
                        if profiler.device.startswith('cuda'):
                            torch.cuda.synchronize()
                        backward_end = time.perf_counter()
                        backward_time = backward_end - backward_start
                        backward_times.append(backward_time)
                        
                        optimizer.step()
                        
                        total_time = forward_time + backward_time
                        total_times.append(total_time)
                        
                        if (i + 1) % 100 == 0:
                            print(f"  Completed {i + 1}/{num_runs} runs...", end='\r')
                    
                    total_forward_conv_time = profiler.profiler.get_total_forward_conv_time()
                    total_backward_conv_time = profiler.profiler.get_total_backward_conv_time()
                    
                    mean_forward_time = sum(forward_times) / len(forward_times)
                    mean_backward_time = sum(backward_times) / len(backward_times)
                    mean_total_time = sum(total_times) / len(total_times)
                    
                    forward_results[batch_size][prune_ratio][use_quantization].append(mean_forward_time)
                    backward_results[batch_size][prune_ratio][use_quantization].append(mean_backward_time)
                    total_results[batch_size][prune_ratio][use_quantization].append(mean_total_time)
                    
                    print(f"\n  Mean forward time: {mean_forward_time * 1000:.4f} ms")
                    print(f"  Mean backward time: {mean_backward_time * 1000:.4f} ms")
                    print(f"  Mean total time: {mean_total_time * 1000:.4f} ms")
                    print(f"  Total forward conv time: {total_forward_conv_time * 1000:.4f} ms")
                    print(f"  Total backward conv time: {total_backward_conv_time * 1000:.4f} ms")
                    
                    device = profiler.device
                    profiler.profiler.remove_hooks()
                    del profiler, pruned_model, base_model, optimizer, criterion
                    if device.startswith('cuda'):
                        torch.cuda.empty_cache()
    
    # Calculate and display results
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"\n{'Prune Ratio':<15} {'Batch Size':<15} {'Quantized':<12} {'Mean Forward (ms)':<20} {'Mean Backward (ms)':<20} {'Mean Total (ms)':<20} {'Speedup vs 0.0':<15} {'Parameters':<15} {'VRAM (MB)':<15}")
    print("-" * 160)
    
    mean_forward_times = {bs: {pr: {uq: None for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    mean_backward_times = {bs: {pr: {uq: None for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    mean_total_times = {bs: {pr: {uq: None for uq in use_quantization_values} for pr in prune_ratios} for bs in batch_sizes}
    
    for batch_size in batch_sizes:
        for prune_ratio in prune_ratios:
            for use_quantization in use_quantization_values:
                forward_ms = [t * 1000 for t in forward_results[batch_size][prune_ratio][use_quantization]]
                backward_ms = [t * 1000 for t in backward_results[batch_size][prune_ratio][use_quantization]]
                total_ms = [t * 1000 for t in total_results[batch_size][prune_ratio][use_quantization]]
                
                mean_forward = sum(forward_ms) / len(forward_ms) if forward_ms else 0
                mean_backward = sum(backward_ms) / len(backward_ms) if backward_ms else 0
                mean_total = sum(total_ms) / len(total_ms) if total_ms else 0
                
                mean_forward_times[batch_size][prune_ratio][use_quantization] = mean_forward
                mean_backward_times[batch_size][prune_ratio][use_quantization] = mean_backward
                mean_total_times[batch_size][prune_ratio][use_quantization] = mean_total
                
                # Speedup сравниваем с базовым случаем (prune_ratio=0, use_quantization=False)
                base_time = mean_total_times[batch_size][0][False]
                if base_time and base_time > 0:
                    speedup = base_time / mean_total if mean_total > 0 else float('inf')
                else:
                    speedup = 1.0
                
                # Format parameters and VRAM
                num_params = model_params[batch_size][prune_ratio][use_quantization]
                params_str = f"{num_params:,}" if num_params is not None else "N/A"
                vram_bytes = model_vram[batch_size][prune_ratio][use_quantization]
                if vram_bytes is not None and vram_bytes > 0:
                    vram_mb = vram_bytes / (1024 ** 2)
                    vram_str = f"{vram_mb:.2f}"
                else:
                    vram_str = "N/A (CPU)"
                
                quant_str = "Yes" if use_quantization else "No"
                print(f"{prune_ratio:<15} {batch_size:<15} {quant_str:<12} {mean_forward:<20.4f} {mean_backward:<20.4f} {mean_total:<20.4f} {speedup:<15.4f}x {params_str:<15} {vram_str:<15}")
    
    print("-" * 160)
    print("\nDetailed results:")
    for batch_size in batch_sizes:
        for prune_ratio in prune_ratios:
            for use_quantization in use_quantization_values:
                forward_ms = [t * 1000 for t in forward_results[batch_size][prune_ratio][use_quantization]]
                backward_ms = [t * 1000 for t in backward_results[batch_size][prune_ratio][use_quantization]]
                total_ms = [t * 1000 for t in total_results[batch_size][prune_ratio][use_quantization]]
                num_params = model_params[batch_size][prune_ratio][use_quantization]
                vram_bytes = model_vram[batch_size][prune_ratio][use_quantization]
                
                quant_str = "Quantized" if use_quantization else "FP32"
                print(f"\nPrune ratio {prune_ratio}, Batch size {batch_size}, {quant_str}:")
                print(f"  Forward times (ms): Mean={mean_forward_times[batch_size][prune_ratio][use_quantization]:.4f}, Min={min(forward_ms):.4f}, Max={max(forward_ms):.4f}")
                print(f"  Backward times (ms): Mean={mean_backward_times[batch_size][prune_ratio][use_quantization]:.4f}, Min={min(backward_ms):.4f}, Max={max(backward_ms):.4f}")
                print(f"  Total times (ms): Mean={mean_total_times[batch_size][prune_ratio][use_quantization]:.4f}, Min={min(total_ms):.4f}, Max={max(total_ms):.4f}")
                if num_params is not None:
                    print(f"  Parameters: {num_params:,}")
                if vram_bytes is not None and vram_bytes > 0:
                    vram_mb = vram_bytes / (1024 ** 2)
                    print(f"  VRAM usage: {vram_mb:.2f} MB")
                elif vram_bytes == 0:
                    print(f"  VRAM usage: N/A (CPU mode)")
    
    # Write results to file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_filename = f"training_results_{timestamp}.txt"
    print(f"\n{'=' * 80}")
    print(f"Writing results to file: {results_filename}")
    print(f"{'=' * 80}\n")
    
    write_results_to_file(
        filename=results_filename,
        prune_ratios=prune_ratios,
        batch_sizes=batch_sizes,
        min_channels=min_channels,
        num_profiles=num_profiles,
        num_runs=num_runs,
        num_warmups=num_warmups,
        num_classes=num_classes,
        use_quantization_values=use_quantization_values,
        forward_results=forward_results,
        backward_results=backward_results,
        total_results=total_results,
        model_params=model_params,
        model_vram=model_vram,
        mean_forward_times=mean_forward_times,
        mean_backward_times=mean_backward_times,
        mean_total_times=mean_total_times,
    )
    
    print(f"Results saved to: {results_filename}")
    
    # Визуализация backward time
    print(f"\n{'=' * 80}")
    print("Generating backward time visualization...")
    print(f"{'=' * 80}\n")
    plot_backward_time(
        mean_backward_times=mean_backward_times,
        batch_sizes=batch_sizes,
        prune_ratios=prune_ratios,
        use_quantization_values=use_quantization_values,
        timestamp=timestamp,
    )


if __name__ == "__main__":
    main()

