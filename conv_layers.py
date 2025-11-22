import torch
import torch.nn as nn
import torch.nn.functional as F


class Im2ColConv(nn.Module):
    """Conv2d implemented as im2col (F.unfold) + GEMM (matmul)."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        assert conv.groups == 1, "Im2ColConv currently supports groups==1 only."
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

        self.weight = nn.Parameter(conv.weight.detach().clone())
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor):
        N, C_in, H, W = x.shape
        Kh, Kw = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)

        x_col = F.unfold(x, kernel_size=(Kh, Kw), dilation=self.dilation, padding=self.padding, stride=self.stride)
        N, K, L = x_col.shape

        W_mat = self.weight.view(self.out_channels, -1)
        out = torch.matmul(W_mat.unsqueeze(0), x_col)

        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)

        H_out = (H + 2 * self.padding[0] - self.dilation[0] * (Kh - 1) - 1) // self.stride[0] + 1
        W_out = (W + 2 * self.padding[1] - self.dilation[1] * (Kw - 1) - 1) // self.stride[1] + 1

        out = out.view(N, self.out_channels, H_out, W_out)
        return out


class QuantizedIm2ColConv(nn.Module):
    """Quantized Conv2d with int8 weights using per-channel quantization."""

    def __init__(self, conv: nn.Module):
        super().__init__()
        assert conv.groups == 1, "QuantizedIm2ColConv currently supports groups==1 only."
        
        if isinstance(conv, nn.Conv2d):
            weight = conv.weight.detach().clone()
            bias = conv.bias.detach().clone() if conv.bias is not None else None
        elif type(conv).__name__ == 'Im2ColConv':
            weight = conv.weight.detach().clone()
            bias = conv.bias.detach().clone() if conv.bias is not None else None
        else:
            raise ValueError(f"Unsupported conv type: {type(conv)}")
        
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        
        weight_reshaped = weight.view(self.out_channels, -1)
        weight_abs_max = weight_reshaped.abs().max(dim=1, keepdim=True)[0]
        
        qmin, qmax = -128, 127
        scale = weight_abs_max / qmax
        scale = torch.clamp(scale, min=1e-8)
        
        weight_quantized = torch.round(weight_reshaped / scale)
        weight_quantized = torch.clamp(weight_quantized, qmin, qmax).to(torch.int8)
        
        zero_point = torch.zeros(self.out_channels, dtype=torch.int32)
        
        self.register_buffer('weight_quantized', weight_quantized)
        self.register_buffer('scale', scale.squeeze(1))
        self.register_buffer('zero_point', zero_point)
        
        if bias is not None:
            self.bias = nn.Parameter(bias.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor):
        N, C_in, H, W = x.shape
        Kh, Kw = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)

        x_col = F.unfold(x, kernel_size=(Kh, Kw), dilation=self.dilation, padding=self.padding, stride=self.stride)
        N, K, L = x_col.shape

        weight_fp32 = self.weight_quantized.float() * self.scale.unsqueeze(1)
        out = torch.matmul(weight_fp32.unsqueeze(0), x_col)

        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)

        H_out = (H + 2 * self.padding[0] - self.dilation[0] * (Kh - 1) - 1) // self.stride[0] + 1
        W_out = (W + 2 * self.padding[1] - self.dilation[1] * (Kw - 1) - 1) // self.stride[1] + 1

        out = out.view(N, self.out_channels, H_out, W_out)
        return out

