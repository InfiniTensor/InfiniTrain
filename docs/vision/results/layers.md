# CIFAR-10 逐层结构

通过 PyTorch FX 在 CPU 上执行评估态参考图并记录输出形状，省略批维 1。按名称核对 InfiniTrain 单步导出的每个 FP32 参数和 BN 运行统计的形状。中间激活来自参考图，未逐层测量原生内核。

卷积标记 s 表示步长，g 表示分组数。每个卷积输出元素计入每组输入通道数乘以卷积核面积次乘加。全连接层按输入维度乘输出维度计数。不含归一化、激活、相加和反向传播。

## resnet18

核对 102 个状态张量。可训练参数共 11,173,962 个。32 和 64 两种边长的单图卷积与全连接乘加次数分别为 555,422,720、2,221,675,520。

| 模块或节点 | 操作 | 输入边长 32 时的输出 | 输入边长 64 时的输出 | 可训练参数 |
|---|---|---|---|---:|
| `conv1` | Conv 3×3 s1 g1 | 64×32×32 | 64×64×64 | 1,728 |
| `bn1` | BatchNorm2d | 64×32×32 | 64×64×64 | 128 |
| `relu` | ReLU | 64×32×32 | 64×64×64 | 0 |
| `layer1.0.conv1` | Conv 3×3 s1 g1 | 64×32×32 | 64×64×64 | 36,864 |
| `layer1.0.bn1` | BatchNorm2d | 64×32×32 | 64×64×64 | 128 |
| `layer1.0.relu1` | ReLU | 64×32×32 | 64×64×64 | 0 |
| `layer1.0.conv2` | Conv 3×3 s1 g1 | 64×32×32 | 64×64×64 | 36,864 |
| `layer1.0.bn2` | BatchNorm2d | 64×32×32 | 64×64×64 | 128 |
| `add` | 残差相加 | 64×32×32 | 64×64×64 | 0 |
| `layer1.0.relu2` | ReLU | 64×32×32 | 64×64×64 | 0 |
| `layer1.1.conv1` | Conv 3×3 s1 g1 | 64×32×32 | 64×64×64 | 36,864 |
| `layer1.1.bn1` | BatchNorm2d | 64×32×32 | 64×64×64 | 128 |
| `layer1.1.relu1` | ReLU | 64×32×32 | 64×64×64 | 0 |
| `layer1.1.conv2` | Conv 3×3 s1 g1 | 64×32×32 | 64×64×64 | 36,864 |
| `layer1.1.bn2` | BatchNorm2d | 64×32×32 | 64×64×64 | 128 |
| `add_1` | 残差相加 | 64×32×32 | 64×64×64 | 0 |
| `layer1.1.relu2` | ReLU | 64×32×32 | 64×64×64 | 0 |
| `layer2.0.downsample.0` | Conv 1×1 s2 g1 | 128×16×16 | 128×32×32 | 8,192 |
| `layer2.0.downsample.1` | BatchNorm2d | 128×16×16 | 128×32×32 | 256 |
| `layer2.0.conv1` | Conv 3×3 s2 g1 | 128×16×16 | 128×32×32 | 73,728 |
| `layer2.0.bn1` | BatchNorm2d | 128×16×16 | 128×32×32 | 256 |
| `layer2.0.relu1` | ReLU | 128×16×16 | 128×32×32 | 0 |
| `layer2.0.conv2` | Conv 3×3 s1 g1 | 128×16×16 | 128×32×32 | 147,456 |
| `layer2.0.bn2` | BatchNorm2d | 128×16×16 | 128×32×32 | 256 |
| `add_2` | 残差相加 | 128×16×16 | 128×32×32 | 0 |
| `layer2.0.relu2` | ReLU | 128×16×16 | 128×32×32 | 0 |
| `layer2.1.conv1` | Conv 3×3 s1 g1 | 128×16×16 | 128×32×32 | 147,456 |
| `layer2.1.bn1` | BatchNorm2d | 128×16×16 | 128×32×32 | 256 |
| `layer2.1.relu1` | ReLU | 128×16×16 | 128×32×32 | 0 |
| `layer2.1.conv2` | Conv 3×3 s1 g1 | 128×16×16 | 128×32×32 | 147,456 |
| `layer2.1.bn2` | BatchNorm2d | 128×16×16 | 128×32×32 | 256 |
| `add_3` | 残差相加 | 128×16×16 | 128×32×32 | 0 |
| `layer2.1.relu2` | ReLU | 128×16×16 | 128×32×32 | 0 |
| `layer3.0.downsample.0` | Conv 1×1 s2 g1 | 256×8×8 | 256×16×16 | 32,768 |
| `layer3.0.downsample.1` | BatchNorm2d | 256×8×8 | 256×16×16 | 512 |
| `layer3.0.conv1` | Conv 3×3 s2 g1 | 256×8×8 | 256×16×16 | 294,912 |
| `layer3.0.bn1` | BatchNorm2d | 256×8×8 | 256×16×16 | 512 |
| `layer3.0.relu1` | ReLU | 256×8×8 | 256×16×16 | 0 |
| `layer3.0.conv2` | Conv 3×3 s1 g1 | 256×8×8 | 256×16×16 | 589,824 |
| `layer3.0.bn2` | BatchNorm2d | 256×8×8 | 256×16×16 | 512 |
| `add_4` | 残差相加 | 256×8×8 | 256×16×16 | 0 |
| `layer3.0.relu2` | ReLU | 256×8×8 | 256×16×16 | 0 |
| `layer3.1.conv1` | Conv 3×3 s1 g1 | 256×8×8 | 256×16×16 | 589,824 |
| `layer3.1.bn1` | BatchNorm2d | 256×8×8 | 256×16×16 | 512 |
| `layer3.1.relu1` | ReLU | 256×8×8 | 256×16×16 | 0 |
| `layer3.1.conv2` | Conv 3×3 s1 g1 | 256×8×8 | 256×16×16 | 589,824 |
| `layer3.1.bn2` | BatchNorm2d | 256×8×8 | 256×16×16 | 512 |
| `add_5` | 残差相加 | 256×8×8 | 256×16×16 | 0 |
| `layer3.1.relu2` | ReLU | 256×8×8 | 256×16×16 | 0 |
| `layer4.0.downsample.0` | Conv 1×1 s2 g1 | 512×4×4 | 512×8×8 | 131,072 |
| `layer4.0.downsample.1` | BatchNorm2d | 512×4×4 | 512×8×8 | 1,024 |
| `layer4.0.conv1` | Conv 3×3 s2 g1 | 512×4×4 | 512×8×8 | 1,179,648 |
| `layer4.0.bn1` | BatchNorm2d | 512×4×4 | 512×8×8 | 1,024 |
| `layer4.0.relu1` | ReLU | 512×4×4 | 512×8×8 | 0 |
| `layer4.0.conv2` | Conv 3×3 s1 g1 | 512×4×4 | 512×8×8 | 2,359,296 |
| `layer4.0.bn2` | BatchNorm2d | 512×4×4 | 512×8×8 | 1,024 |
| `add_6` | 残差相加 | 512×4×4 | 512×8×8 | 0 |
| `layer4.0.relu2` | ReLU | 512×4×4 | 512×8×8 | 0 |
| `layer4.1.conv1` | Conv 3×3 s1 g1 | 512×4×4 | 512×8×8 | 2,359,296 |
| `layer4.1.bn1` | BatchNorm2d | 512×4×4 | 512×8×8 | 1,024 |
| `layer4.1.relu1` | ReLU | 512×4×4 | 512×8×8 | 0 |
| `layer4.1.conv2` | Conv 3×3 s1 g1 | 512×4×4 | 512×8×8 | 2,359,296 |
| `layer4.1.bn2` | BatchNorm2d | 512×4×4 | 512×8×8 | 1,024 |
| `add_7` | 残差相加 | 512×4×4 | 512×8×8 | 0 |
| `layer4.1.relu2` | ReLU | 512×4×4 | 512×8×8 | 0 |
| `avgpool` | AdaptiveAvgPool2d | 512×1×1 | 512×1×1 | 0 |
| `flatten` | Flatten | 512 | 512 | 0 |
| `fc` | Linear | 10 | 10 | 5,130 |

## mobilenetv2

核对 262 个状态张量。可训练参数共 2,236,682 个。32 和 64 两种边长的单图卷积与全连接乘加次数分别为 87,976,448、351,867,392。

| 模块或节点 | 操作 | 输入边长 32 时的输出 | 输入边长 64 时的输出 | 可训练参数 |
|---|---|---|---|---:|
| `features.0.0` | Conv 3×3 s1 g1 | 32×32×32 | 32×64×64 | 864 |
| `features.0.1` | BatchNorm2d | 32×32×32 | 32×64×64 | 64 |
| `features.0.2` | ReLU6 | 32×32×32 | 32×64×64 | 0 |
| `features.1.conv.0.0` | Conv 3×3 s1 g32 | 32×32×32 | 32×64×64 | 288 |
| `features.1.conv.0.1` | BatchNorm2d | 32×32×32 | 32×64×64 | 64 |
| `features.1.conv.0.2` | ReLU6 | 32×32×32 | 32×64×64 | 0 |
| `features.1.conv.1` | Conv 1×1 s1 g1 | 16×32×32 | 16×64×64 | 512 |
| `features.1.conv.2` | BatchNorm2d | 16×32×32 | 16×64×64 | 32 |
| `features.2.conv.0.0` | Conv 1×1 s1 g1 | 96×32×32 | 96×64×64 | 1,536 |
| `features.2.conv.0.1` | BatchNorm2d | 96×32×32 | 96×64×64 | 192 |
| `features.2.conv.0.2` | ReLU6 | 96×32×32 | 96×64×64 | 0 |
| `features.2.conv.1.0` | Conv 3×3 s1 g96 | 96×32×32 | 96×64×64 | 864 |
| `features.2.conv.1.1` | BatchNorm2d | 96×32×32 | 96×64×64 | 192 |
| `features.2.conv.1.2` | ReLU6 | 96×32×32 | 96×64×64 | 0 |
| `features.2.conv.2` | Conv 1×1 s1 g1 | 24×32×32 | 24×64×64 | 2,304 |
| `features.2.conv.3` | BatchNorm2d | 24×32×32 | 24×64×64 | 48 |
| `features.3.conv.0.0` | Conv 1×1 s1 g1 | 144×32×32 | 144×64×64 | 3,456 |
| `features.3.conv.0.1` | BatchNorm2d | 144×32×32 | 144×64×64 | 288 |
| `features.3.conv.0.2` | ReLU6 | 144×32×32 | 144×64×64 | 0 |
| `features.3.conv.1.0` | Conv 3×3 s1 g144 | 144×32×32 | 144×64×64 | 1,296 |
| `features.3.conv.1.1` | BatchNorm2d | 144×32×32 | 144×64×64 | 288 |
| `features.3.conv.1.2` | ReLU6 | 144×32×32 | 144×64×64 | 0 |
| `features.3.conv.2` | Conv 1×1 s1 g1 | 24×32×32 | 24×64×64 | 3,456 |
| `features.3.conv.3` | BatchNorm2d | 24×32×32 | 24×64×64 | 48 |
| `add` | 残差相加 | 24×32×32 | 24×64×64 | 0 |
| `features.4.conv.0.0` | Conv 1×1 s1 g1 | 144×32×32 | 144×64×64 | 3,456 |
| `features.4.conv.0.1` | BatchNorm2d | 144×32×32 | 144×64×64 | 288 |
| `features.4.conv.0.2` | ReLU6 | 144×32×32 | 144×64×64 | 0 |
| `features.4.conv.1.0` | Conv 3×3 s2 g144 | 144×16×16 | 144×32×32 | 1,296 |
| `features.4.conv.1.1` | BatchNorm2d | 144×16×16 | 144×32×32 | 288 |
| `features.4.conv.1.2` | ReLU6 | 144×16×16 | 144×32×32 | 0 |
| `features.4.conv.2` | Conv 1×1 s1 g1 | 32×16×16 | 32×32×32 | 4,608 |
| `features.4.conv.3` | BatchNorm2d | 32×16×16 | 32×32×32 | 64 |
| `features.5.conv.0.0` | Conv 1×1 s1 g1 | 192×16×16 | 192×32×32 | 6,144 |
| `features.5.conv.0.1` | BatchNorm2d | 192×16×16 | 192×32×32 | 384 |
| `features.5.conv.0.2` | ReLU6 | 192×16×16 | 192×32×32 | 0 |
| `features.5.conv.1.0` | Conv 3×3 s1 g192 | 192×16×16 | 192×32×32 | 1,728 |
| `features.5.conv.1.1` | BatchNorm2d | 192×16×16 | 192×32×32 | 384 |
| `features.5.conv.1.2` | ReLU6 | 192×16×16 | 192×32×32 | 0 |
| `features.5.conv.2` | Conv 1×1 s1 g1 | 32×16×16 | 32×32×32 | 6,144 |
| `features.5.conv.3` | BatchNorm2d | 32×16×16 | 32×32×32 | 64 |
| `add_1` | 残差相加 | 32×16×16 | 32×32×32 | 0 |
| `features.6.conv.0.0` | Conv 1×1 s1 g1 | 192×16×16 | 192×32×32 | 6,144 |
| `features.6.conv.0.1` | BatchNorm2d | 192×16×16 | 192×32×32 | 384 |
| `features.6.conv.0.2` | ReLU6 | 192×16×16 | 192×32×32 | 0 |
| `features.6.conv.1.0` | Conv 3×3 s1 g192 | 192×16×16 | 192×32×32 | 1,728 |
| `features.6.conv.1.1` | BatchNorm2d | 192×16×16 | 192×32×32 | 384 |
| `features.6.conv.1.2` | ReLU6 | 192×16×16 | 192×32×32 | 0 |
| `features.6.conv.2` | Conv 1×1 s1 g1 | 32×16×16 | 32×32×32 | 6,144 |
| `features.6.conv.3` | BatchNorm2d | 32×16×16 | 32×32×32 | 64 |
| `add_2` | 残差相加 | 32×16×16 | 32×32×32 | 0 |
| `features.7.conv.0.0` | Conv 1×1 s1 g1 | 192×16×16 | 192×32×32 | 6,144 |
| `features.7.conv.0.1` | BatchNorm2d | 192×16×16 | 192×32×32 | 384 |
| `features.7.conv.0.2` | ReLU6 | 192×16×16 | 192×32×32 | 0 |
| `features.7.conv.1.0` | Conv 3×3 s2 g192 | 192×8×8 | 192×16×16 | 1,728 |
| `features.7.conv.1.1` | BatchNorm2d | 192×8×8 | 192×16×16 | 384 |
| `features.7.conv.1.2` | ReLU6 | 192×8×8 | 192×16×16 | 0 |
| `features.7.conv.2` | Conv 1×1 s1 g1 | 64×8×8 | 64×16×16 | 12,288 |
| `features.7.conv.3` | BatchNorm2d | 64×8×8 | 64×16×16 | 128 |
| `features.8.conv.0.0` | Conv 1×1 s1 g1 | 384×8×8 | 384×16×16 | 24,576 |
| `features.8.conv.0.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.8.conv.0.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.8.conv.1.0` | Conv 3×3 s1 g384 | 384×8×8 | 384×16×16 | 3,456 |
| `features.8.conv.1.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.8.conv.1.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.8.conv.2` | Conv 1×1 s1 g1 | 64×8×8 | 64×16×16 | 24,576 |
| `features.8.conv.3` | BatchNorm2d | 64×8×8 | 64×16×16 | 128 |
| `add_3` | 残差相加 | 64×8×8 | 64×16×16 | 0 |
| `features.9.conv.0.0` | Conv 1×1 s1 g1 | 384×8×8 | 384×16×16 | 24,576 |
| `features.9.conv.0.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.9.conv.0.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.9.conv.1.0` | Conv 3×3 s1 g384 | 384×8×8 | 384×16×16 | 3,456 |
| `features.9.conv.1.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.9.conv.1.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.9.conv.2` | Conv 1×1 s1 g1 | 64×8×8 | 64×16×16 | 24,576 |
| `features.9.conv.3` | BatchNorm2d | 64×8×8 | 64×16×16 | 128 |
| `add_4` | 残差相加 | 64×8×8 | 64×16×16 | 0 |
| `features.10.conv.0.0` | Conv 1×1 s1 g1 | 384×8×8 | 384×16×16 | 24,576 |
| `features.10.conv.0.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.10.conv.0.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.10.conv.1.0` | Conv 3×3 s1 g384 | 384×8×8 | 384×16×16 | 3,456 |
| `features.10.conv.1.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.10.conv.1.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.10.conv.2` | Conv 1×1 s1 g1 | 64×8×8 | 64×16×16 | 24,576 |
| `features.10.conv.3` | BatchNorm2d | 64×8×8 | 64×16×16 | 128 |
| `add_5` | 残差相加 | 64×8×8 | 64×16×16 | 0 |
| `features.11.conv.0.0` | Conv 1×1 s1 g1 | 384×8×8 | 384×16×16 | 24,576 |
| `features.11.conv.0.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.11.conv.0.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.11.conv.1.0` | Conv 3×3 s1 g384 | 384×8×8 | 384×16×16 | 3,456 |
| `features.11.conv.1.1` | BatchNorm2d | 384×8×8 | 384×16×16 | 768 |
| `features.11.conv.1.2` | ReLU6 | 384×8×8 | 384×16×16 | 0 |
| `features.11.conv.2` | Conv 1×1 s1 g1 | 96×8×8 | 96×16×16 | 36,864 |
| `features.11.conv.3` | BatchNorm2d | 96×8×8 | 96×16×16 | 192 |
| `features.12.conv.0.0` | Conv 1×1 s1 g1 | 576×8×8 | 576×16×16 | 55,296 |
| `features.12.conv.0.1` | BatchNorm2d | 576×8×8 | 576×16×16 | 1,152 |
| `features.12.conv.0.2` | ReLU6 | 576×8×8 | 576×16×16 | 0 |
| `features.12.conv.1.0` | Conv 3×3 s1 g576 | 576×8×8 | 576×16×16 | 5,184 |
| `features.12.conv.1.1` | BatchNorm2d | 576×8×8 | 576×16×16 | 1,152 |
| `features.12.conv.1.2` | ReLU6 | 576×8×8 | 576×16×16 | 0 |
| `features.12.conv.2` | Conv 1×1 s1 g1 | 96×8×8 | 96×16×16 | 55,296 |
| `features.12.conv.3` | BatchNorm2d | 96×8×8 | 96×16×16 | 192 |
| `add_6` | 残差相加 | 96×8×8 | 96×16×16 | 0 |
| `features.13.conv.0.0` | Conv 1×1 s1 g1 | 576×8×8 | 576×16×16 | 55,296 |
| `features.13.conv.0.1` | BatchNorm2d | 576×8×8 | 576×16×16 | 1,152 |
| `features.13.conv.0.2` | ReLU6 | 576×8×8 | 576×16×16 | 0 |
| `features.13.conv.1.0` | Conv 3×3 s1 g576 | 576×8×8 | 576×16×16 | 5,184 |
| `features.13.conv.1.1` | BatchNorm2d | 576×8×8 | 576×16×16 | 1,152 |
| `features.13.conv.1.2` | ReLU6 | 576×8×8 | 576×16×16 | 0 |
| `features.13.conv.2` | Conv 1×1 s1 g1 | 96×8×8 | 96×16×16 | 55,296 |
| `features.13.conv.3` | BatchNorm2d | 96×8×8 | 96×16×16 | 192 |
| `add_7` | 残差相加 | 96×8×8 | 96×16×16 | 0 |
| `features.14.conv.0.0` | Conv 1×1 s1 g1 | 576×8×8 | 576×16×16 | 55,296 |
| `features.14.conv.0.1` | BatchNorm2d | 576×8×8 | 576×16×16 | 1,152 |
| `features.14.conv.0.2` | ReLU6 | 576×8×8 | 576×16×16 | 0 |
| `features.14.conv.1.0` | Conv 3×3 s2 g576 | 576×4×4 | 576×8×8 | 5,184 |
| `features.14.conv.1.1` | BatchNorm2d | 576×4×4 | 576×8×8 | 1,152 |
| `features.14.conv.1.2` | ReLU6 | 576×4×4 | 576×8×8 | 0 |
| `features.14.conv.2` | Conv 1×1 s1 g1 | 160×4×4 | 160×8×8 | 92,160 |
| `features.14.conv.3` | BatchNorm2d | 160×4×4 | 160×8×8 | 320 |
| `features.15.conv.0.0` | Conv 1×1 s1 g1 | 960×4×4 | 960×8×8 | 153,600 |
| `features.15.conv.0.1` | BatchNorm2d | 960×4×4 | 960×8×8 | 1,920 |
| `features.15.conv.0.2` | ReLU6 | 960×4×4 | 960×8×8 | 0 |
| `features.15.conv.1.0` | Conv 3×3 s1 g960 | 960×4×4 | 960×8×8 | 8,640 |
| `features.15.conv.1.1` | BatchNorm2d | 960×4×4 | 960×8×8 | 1,920 |
| `features.15.conv.1.2` | ReLU6 | 960×4×4 | 960×8×8 | 0 |
| `features.15.conv.2` | Conv 1×1 s1 g1 | 160×4×4 | 160×8×8 | 153,600 |
| `features.15.conv.3` | BatchNorm2d | 160×4×4 | 160×8×8 | 320 |
| `add_8` | 残差相加 | 160×4×4 | 160×8×8 | 0 |
| `features.16.conv.0.0` | Conv 1×1 s1 g1 | 960×4×4 | 960×8×8 | 153,600 |
| `features.16.conv.0.1` | BatchNorm2d | 960×4×4 | 960×8×8 | 1,920 |
| `features.16.conv.0.2` | ReLU6 | 960×4×4 | 960×8×8 | 0 |
| `features.16.conv.1.0` | Conv 3×3 s1 g960 | 960×4×4 | 960×8×8 | 8,640 |
| `features.16.conv.1.1` | BatchNorm2d | 960×4×4 | 960×8×8 | 1,920 |
| `features.16.conv.1.2` | ReLU6 | 960×4×4 | 960×8×8 | 0 |
| `features.16.conv.2` | Conv 1×1 s1 g1 | 160×4×4 | 160×8×8 | 153,600 |
| `features.16.conv.3` | BatchNorm2d | 160×4×4 | 160×8×8 | 320 |
| `add_9` | 残差相加 | 160×4×4 | 160×8×8 | 0 |
| `features.17.conv.0.0` | Conv 1×1 s1 g1 | 960×4×4 | 960×8×8 | 153,600 |
| `features.17.conv.0.1` | BatchNorm2d | 960×4×4 | 960×8×8 | 1,920 |
| `features.17.conv.0.2` | ReLU6 | 960×4×4 | 960×8×8 | 0 |
| `features.17.conv.1.0` | Conv 3×3 s1 g960 | 960×4×4 | 960×8×8 | 8,640 |
| `features.17.conv.1.1` | BatchNorm2d | 960×4×4 | 960×8×8 | 1,920 |
| `features.17.conv.1.2` | ReLU6 | 960×4×4 | 960×8×8 | 0 |
| `features.17.conv.2` | Conv 1×1 s1 g1 | 320×4×4 | 320×8×8 | 307,200 |
| `features.17.conv.3` | BatchNorm2d | 320×4×4 | 320×8×8 | 640 |
| `features.18.0` | Conv 1×1 s1 g1 | 1280×4×4 | 1280×8×8 | 409,600 |
| `features.18.1` | BatchNorm2d | 1280×4×4 | 1280×8×8 | 2,560 |
| `features.18.2` | ReLU6 | 1280×4×4 | 1280×8×8 | 0 |
| `avgpool` | AdaptiveAvgPool2d | 1280×1×1 | 1280×1×1 | 0 |
| `flatten` | Flatten | 1280 | 1280 | 0 |
| `classifier` | Linear | 10 | 10 | 12,810 |
