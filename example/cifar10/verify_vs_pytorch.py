#!/usr/bin/env python3
"""Generate PyTorch FP32 reference fixtures for CPU alignment checks."""
import os
import sys
import torch
import torch.nn as nn

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vision_fixtures"
os.makedirs(out, exist_ok=True)
torch.manual_seed(2026)

def save(name, t):
    t.detach().cpu().to(torch.float32).contiguous().numpy().tofile(
        os.path.join(out, f"{name}.bin")
    )

# 1. Conv2d standard 3x3 s1 p1 bias=True
x = torch.randn(2, 3, 8, 8, requires_grad=True)
conv = nn.Conv2d(3, 4, 3, stride=1, padding=1, groups=1, bias=True)
y = conv(x)
dy = torch.randn_like(y)
y.backward(dy)
save("conv_std_x", x); save("conv_std_w", conv.weight); save("conv_std_b", conv.bias)
save("conv_std_y", y); save("conv_std_dy", dy)
save("conv_std_dx", x.grad); save("conv_std_dw", conv.weight.grad); save("conv_std_db", conv.bias.grad)

# 2. Conv2d 1x1 pointwise s2 p0 bias=False
x = torch.randn(2, 4, 8, 8, requires_grad=True)
conv = nn.Conv2d(4, 6, 1, stride=2, padding=0, groups=1, bias=False)
y = conv(x)
dy = torch.randn_like(y)
y.backward(dy)
save("conv_pw_x", x); save("conv_pw_w", conv.weight)
save("conv_pw_y", y); save("conv_pw_dy", dy)
save("conv_pw_dx", x.grad); save("conv_pw_dw", conv.weight.grad)

# 3. Conv2d depthwise 3x3 s1 p1 groups=4 bias=True
x = torch.randn(2, 4, 8, 8, requires_grad=True)
conv = nn.Conv2d(4, 4, 3, stride=1, padding=1, groups=4, bias=True)
y = conv(x)
dy = torch.randn_like(y)
y.backward(dy)
save("conv_dw_x", x); save("conv_dw_w", conv.weight); save("conv_dw_b", conv.bias)
save("conv_dw_y", y); save("conv_dw_dy", dy)
save("conv_dw_dx", x.grad); save("conv_dw_dw", conv.weight.grad); save("conv_dw_db", conv.bias.grad)

# 4. BatchNorm2d train + eval
x = torch.randn(2, 4, 6, 6, requires_grad=True)
bn = nn.BatchNorm2d(4, eps=1e-5, momentum=0.1)
with torch.no_grad():
    bn.weight.copy_(torch.randn(4))
    bn.bias.copy_(torch.randn(4))
save("bn_x", x); save("bn_w", bn.weight); save("bn_b", bn.bias)
y = bn(x)
dy = torch.randn_like(y)
y.backward(dy)
save("bn_y", y); save("bn_dy", dy)
save("bn_rm", bn.running_mean); save("bn_rv", bn.running_var)
save("bn_dx", x.grad); save("bn_dw", bn.weight.grad); save("bn_db", bn.bias.grad)
bn.eval()
with torch.no_grad():
    y_eval = bn(x.detach())
save("bn_eval_y", y_eval)

# 5. MaxPool2d 2x2 s2
x = torch.randn(2, 3, 8, 8, requires_grad=True)
mp = nn.MaxPool2d(2, stride=2, padding=0)
y = mp(x)
dy = torch.randn_like(y)
y.backward(dy)
save("mp_x", x); save("mp_y", y); save("mp_dy", dy); save("mp_dx", x.grad)

# 6. AdaptiveAvgPool2d 1x1 (odd spatial 7x7)
x = torch.randn(2, 3, 7, 7, requires_grad=True)
gap = nn.AdaptiveAvgPool2d(1)
y = gap(x)
dy = torch.randn_like(y)
y.backward(dy)
save("gap_x", x); save("gap_y", y); save("gap_dy", dy); save("gap_dx", x.grad)

# 7. ReLU6
x = torch.randn(2, 4, 5, 5) * 4.0
x.requires_grad_(True)
y = nn.ReLU6()(x)
dy = torch.randn_like(y)
y.backward(dy)
save("relu6_x", x); save("relu6_y", y); save("relu6_dy", dy); save("relu6_dx", x.grad)

print(f"Saved fixtures to {out} using PyTorch {torch.__version__}")
