# Technical References (`REFERENCE.md`)

This document discloses the upstream codebase, academic papers, and external resources referenced for the midterm submission of **Track 2 Problem 2 (`T2-2-2`): Small Vision Model Training Support in InfiniTrain** by team **你说的都队** (`Dreamt-Deer-Waking-Fish`).

## 1. Upstream Codebase & Pinned Submodules

| Resource | Link | License | Referenced Scope | Independent Modifications & Contributions |
|---|---|---|---|---|
| **InfiniTrain** | `https://github.com/InfiniTensor/InfiniTrain` (`master` @ `4503ea0e8cb8a1687bfb58a0856a06d361f4e411`) | Apache-2.0 / upstream license | Existing autograd `Function` / `nn::Module` abstractions, CPU/CUDA kernel dispatch, SGD optimizer, checkpointing, and CTest infrastructure | Independently implemented CPU & CUDA vision operators (`Conv2d` incl. depthwise/grouped, `BatchNorm2d`, `MaxPool2d`, `AdaptiveAvgPool2d`, `ReLU`, `ReLU6`), `nn::Module` train/eval and buffer/checkpoint support, ResNet-18 & MobileNetV2 CIFAR-10 models, deterministic data loading/augmentation, checkpoint resume, numerical alignment probes, and unit tests. |

## 2. Academic Papers & Standard Specifications

1. **ResNet-18 (CIFAR-10 3×3 stem variant)**
   - He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016. (`https://arxiv.org/abs/1512.03385`)
   - Referenced for the residual block topology and CIFAR-10 3×3 stride-1 stem architecture implemented in `example/cifar10/models.{h,cc}` and `models.csv`.

2. **MobileNetV2**
   - Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018. (`https://arxiv.org/abs/1801.04381`)
   - Referenced for inverted residual bottleneck stages, depthwise separable convolutions, and `ReLU6` activations.

3. **Batch Normalization**
   - Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. (`https://arxiv.org/abs/1502.03167`)
   - Referenced for training-mode batch statistics, running mean/variance exponential moving average, and backward gradients in `BatchNorm2d`.

4. **Cosine Annealing LR Schedule**
   - Loshchilov, I., & Hutter, F. (2017). *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017. (`https://arxiv.org/abs/1608.03983`)
   - Referenced for step-wise cosine learning-rate decay in the CIFAR-10 trainer.

5. **CIFAR-10 Dataset Specification**
   - Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. (`https://www.cs.toronto.edu/~kriz/cifar.html`)
   - Referenced for the binary batch format, checksum verification (`c32a1d4ab5d03f1284b67883e8d87530`), and standard channel normalization constants.

6. **PyTorch Numerical Reference (Validation Only)**
   - PyTorch (`https://github.com/pytorch/pytorch`, BSD-3-Clause)
   - Used strictly in optional Python validation scripts (`example/cifar10/validation/`) to generate reference tensors for numerical parity checking against our native C++/CUDA implementation. No PyTorch C++/CUDA kernel code was copied.

## 3. Statement on Originality & Updates

All operator kernels, model implementations, training loops, checkpoint resume logic, and tests in this midterm PR were independently implemented on top of upstream `InfiniTensor/InfiniTrain`. Subsequent performance optimizations and additional references (if any) will be updated on this branch and disclosed here prior to the final submission deadline (`2027-01-19`).
