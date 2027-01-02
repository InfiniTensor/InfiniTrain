# CPU 完整网络对齐矩阵自动生成报告（48 configs, seed=20261219, 最终代码）

### resnet18 bs1_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 7.451e-09 | 2.515e-09 | 1.397e-09 | 7.451e-09 | 7.451e-09 | 1.240e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.026e-07 | PASS |
| input_grad | 3072 | 2.910e-10 | 2.717e-11 | 1.819e-11 | 8.731e-11 | 1.466e-10 | 4.253e-07 | PASS |
| param_grads | 11173962 | 5.960e-08 | 3.553e-11 | 1.182e-11 | 1.455e-10 | 2.910e-10 | 1.909e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 3.636e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.687e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| reload_logits | 10 | 9.313e-09 | 4.889e-09 | 3.725e-09 | 9.313e-09 | 9.313e-09 | 1.904e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs2_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.096e-09 | PASS |
| reload_logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs4_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.410e-09 | PASS |
| reload_logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.527e-10 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs16_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 1.490e-08 | 3.929e-09 | 3.725e-09 | 1.029e-08 | 1.194e-08 | 1.672e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.036e-07 | PASS |
| input_grad | 49152 | 1.819e-11 | 2.982e-13 | 0.000e+00 | 1.933e-12 | 4.547e-12 | 2.039e-07 | PASS |
| param_grads | 11173962 | 7.451e-09 | 2.079e-12 | 5.684e-14 | 1.000e-11 | 2.910e-11 | 1.450e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 2.089e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.103e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.024e-07 | PASS |
| reload_logits | 160 | 2.049e-08 | 4.435e-09 | 3.725e-09 | 1.304e-08 | 1.753e-08 | 1.922e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 1.490e-08 | 3.872e-09 | 3.725e-09 | 1.118e-08 | 1.118e-08 | 1.645e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 9.095e-12 | 7.455e-14 | 0.000e+00 | 4.547e-13 | 1.819e-12 | 1.428e-07 | PASS |
| param_grads | 11173962 | 1.863e-09 | 1.049e-12 | 0.000e+00 | 5.457e-12 | 1.455e-11 | 1.312e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.101e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.605e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.835e-09 | PASS |
| reload_logits | 320 | 2.235e-08 | 4.299e-09 | 3.725e-09 | 1.304e-08 | 1.676e-08 | 1.895e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs64_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 2.049e-08 | 3.966e-09 | 3.725e-09 | 1.118e-08 | 1.304e-08 | 1.694e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 4.547e-12 | 5.054e-14 | 0.000e+00 | 3.411e-13 | 9.095e-13 | 1.578e-07 | PASS |
| param_grads | 11173962 | 3.725e-09 | 9.360e-13 | 1.137e-13 | 3.638e-12 | 1.091e-11 | 2.040e-07 | PASS |
| after_params | 11173962 | 1.863e-09 | 8.000e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.055e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.611e-09 | PASS |
| reload_logits | 640 | 2.049e-08 | 4.011e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.735e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 2.421e-08 | 3.990e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.720e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 2.501e-12 | 3.213e-14 | 0.000e+00 | 2.274e-13 | 5.116e-13 | 1.760e-07 | PASS |
| param_grads | 11173962 | 3.725e-09 | 7.893e-13 | 1.421e-13 | 3.638e-12 | 9.095e-12 | 3.318e-07 | PASS |
| after_params | 11173962 | 3.725e-09 | 7.934e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.220e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.794e-10 | PASS |
| reload_logits | 1280 | 2.421e-08 | 4.216e-09 | 3.725e-09 | 1.118e-08 | 1.676e-08 | 1.827e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs1_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 2.910e-11 | 9.661e-13 | 4.547e-13 | 3.638e-12 | 7.276e-12 | 8.023e-08 | PASS |
| param_grads | 11173962 | 6.985e-10 | 1.607e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.240e-09 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.139e-09 | PASS |
| reload_logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.874e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 2.980e-08 | 4.715e-09 | 3.725e-09 | 1.313e-08 | 1.827e-08 | 1.975e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 2.956e-12 | 5.217e-14 | 0.000e+00 | 3.268e-13 | 6.821e-13 | 2.205e-07 | PASS |
| param_grads | 11173962 | 7.451e-09 | 1.984e-12 | 2.274e-13 | 9.095e-12 | 2.183e-11 | 2.471e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 2.044e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.018e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.606e-09 | PASS |
| reload_logits | 320 | 1.863e-08 | 4.271e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.747e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.010e-10 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs32_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 1.490e-08 | 3.872e-09 | 3.725e-09 | 1.118e-08 | 1.118e-08 | 1.645e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 9.095e-12 | 7.455e-14 | 0.000e+00 | 4.547e-13 | 1.819e-12 | 1.428e-07 | PASS |
| param_grads | 11173962 | 1.863e-09 | 1.049e-12 | 0.000e+00 | 5.457e-12 | 1.455e-11 | 1.312e-07 | PASS |
| after_params | 11173962 | 5.960e-08 | 1.224e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.564e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.835e-09 | PASS |
| reload_logits | 320 | 2.608e-08 | 4.584e-09 | 3.725e-09 | 1.118e-08 | 1.566e-08 | 2.024e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs1_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 4.470e-07 | 1.453e-07 | 1.192e-07 | 3.532e-07 | 4.283e-07 | 4.456e-07 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.013e-07 | PASS |
| input_grad | 3072 | 2.906e-07 | 4.520e-08 | 3.539e-08 | 1.196e-07 | 1.707e-07 | 3.003e-06 | PASS |
| param_grads | 11173962 | 2.310e-06 | 2.195e-08 | 1.211e-08 | 6.985e-08 | 1.676e-07 | 2.935e-06 | PASS |
| after_params | 11173962 | 1.192e-07 | 2.195e-10 | 0.000e+00 | 9.313e-10 | 1.863e-09 | 2.385e-08 | PASS |
| buffers | 9600 | 1.192e-07 | 8.194e-09 | 0.000e+00 | 5.960e-08 | 5.960e-08 | 2.878e-08 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.013e-07 | PASS |
| reload_logits | 10 | 3.725e-08 | 7.916e-09 | 3.725e-09 | 2.552e-08 | 3.491e-08 | 2.914e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs2_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.033e-10 | PASS |
| reload_logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs4_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.268e-09 | PASS |
| reload_logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.128e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs16_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 4.768e-07 | 1.191e-07 | 8.941e-08 | 3.215e-07 | 4.295e-07 | 3.428e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 1.071e-08 | 1.345e-09 | 9.895e-10 | 3.725e-09 | 5.209e-09 | 8.910e-07 | PASS |
| param_grads | 11173962 | 3.837e-07 | 1.787e-09 | 5.821e-10 | 6.519e-09 | 2.092e-08 | 9.480e-07 | PASS |
| after_params | 11173962 | 1.192e-07 | 1.793e-11 | 0.000e+00 | 0.000e+00 | 4.657e-10 | 6.902e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.702e-09 | PASS |
| reload_logits | 160 | 1.956e-08 | 4.588e-09 | 3.725e-09 | 1.136e-08 | 1.753e-08 | 1.903e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 4.768e-07 | 1.147e-07 | 8.941e-08 | 2.980e-07 | 3.640e-07 | 3.151e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 5.646e-09 | 6.685e-10 | 4.948e-10 | 1.863e-09 | 2.561e-09 | 8.753e-07 | PASS |
| param_grads | 11173962 | 3.166e-07 | 1.378e-09 | 4.657e-10 | 5.020e-09 | 1.630e-08 | 1.075e-06 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.381e-11 | 0.000e+00 | 0.000e+00 | 4.657e-10 | 5.545e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.147e-09 | PASS |
| reload_logits | 320 | 2.235e-08 | 4.061e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.727e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs64_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 5.066e-07 | 1.160e-07 | 9.639e-08 | 2.980e-07 | 4.172e-07 | 3.189e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 2.590e-09 | 3.340e-10 | 2.474e-10 | 9.313e-10 | 1.281e-09 | 8.696e-07 | PASS |
| param_grads | 11173962 | 2.459e-07 | 1.031e-09 | 3.492e-10 | 3.725e-09 | 1.211e-08 | 1.075e-06 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.027e-11 | 0.000e+00 | 0.000e+00 | 2.328e-10 | 4.739e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.571e-10 | PASS |
| reload_logits | 640 | 2.049e-08 | 4.206e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.735e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 5.364e-07 | 1.131e-07 | 8.941e-08 | 2.980e-07 | 4.172e-07 | 3.198e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 1.426e-09 | 1.659e-10 | 1.164e-10 | 4.657e-10 | 6.403e-10 | 8.647e-07 | PASS |
| param_grads | 11173962 | 2.114e-07 | 7.551e-10 | 2.619e-10 | 2.736e-09 | 8.382e-09 | 1.136e-06 | PASS |
| after_params | 11173962 | 1.192e-07 | 7.601e-12 | 0.000e+00 | 0.000e+00 | 1.164e-10 | 4.390e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.985e-09 | PASS |
| reload_logits | 1280 | 1.863e-08 | 4.141e-09 | 3.725e-09 | 1.118e-08 | 1.490e-08 | 1.751e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.039e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs32_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 4.768e-07 | 1.147e-07 | 8.941e-08 | 2.980e-07 | 3.640e-07 | 3.151e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 5.646e-09 | 6.685e-10 | 4.948e-10 | 1.863e-09 | 2.561e-09 | 8.753e-07 | PASS |
| param_grads | 11173962 | 3.166e-07 | 1.378e-09 | 4.657e-10 | 5.020e-09 | 1.630e-08 | 1.075e-06 | PASS |
| after_params | 11173962 | 1.505e-03 | 1.559e-05 | 8.540e-06 | 5.297e-05 | 1.221e-04 | 1.247e-03 | INFO |
| buffers | 9600 | 7.113e-03 | 4.701e-04 | 2.996e-04 | 1.509e-03 | 2.438e-03 | 1.438e-03 | INFO |
| losses | 5 | 2.594e-03 | 1.016e-03 | 6.652e-05 | 2.559e-03 | 2.587e-03 | 2.321e-03 | PASS |
| reload_logits | 320 | 1.250e-03 | 5.044e-04 | 4.885e-04 | 1.036e-03 | 1.148e-03 | 4.667e-03 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 1.505e-03 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 7.113e-03 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 1.250e-03 > 1e-04)

### resnet18 bs8_64_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.772e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.027e-07 | PASS |
| input_grad | 3072 | 1.323e-16 | 2.153e-17 | 1.561e-17 | 6.072e-17 | 8.327e-17 | 8.582e-07 | PASS |
| param_grads | 2237770 | 5.960e-08 | 1.107e-12 | 8.674e-19 | 4.901e-17 | 2.220e-16 | 1.122e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 1.119e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.455e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.028e-07 | PASS |
| reload_logits | 10 | 1.863e-09 | 5.821e-10 | 1.164e-10 | 1.863e-09 | 1.863e-09 | 6.001e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs2_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 9.714e-17 | 1.212e-17 | 8.674e-18 | 3.469e-17 | 4.857e-17 | 9.626e-07 | PASS |
| param_grads | 2237770 | 5.960e-08 | 9.363e-13 | 1.177e-18 | 4.163e-17 | 2.220e-16 | 1.532e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 9.125e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.293e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.569e-10 | PASS |
| reload_logits | 20 | 1.863e-09 | 2.095e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 3.794e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs4_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.061e-07 | PASS |
| input_grad | 12288 | 4.857e-17 | 5.790e-18 | 4.337e-18 | 1.648e-17 | 2.364e-17 | 9.060e-07 | PASS |
| param_grads | 2237770 | 5.960e-08 | 7.703e-13 | 8.674e-19 | 2.776e-17 | 1.665e-16 | 2.325e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 8.034e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.417e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.047e-07 | PASS |
| reload_logits | 40 | 1.863e-09 | 3.201e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.199e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 24576 | 2.429e-17 | 2.482e-18 | 1.735e-18 | 6.939e-18 | 1.041e-17 | 7.699e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 6.837e-13 | 8.132e-19 | 2.082e-17 | 1.110e-16 | 5.173e-07 | PASS |
| after_params | 2237770 | 9.313e-10 | 6.250e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.822e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.022e-07 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.193e-10 | 0.000e+00 | 9.313e-10 | 9.313e-10 | 1.869e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs16_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 1.863e-09 | 4.016e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.426e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.070e-07 | PASS |
| input_grad | 49152 | 1.344e-17 | 1.248e-18 | 8.674e-19 | 3.469e-18 | 5.204e-18 | 7.552e-07 | PASS |
| param_grads | 2237770 | 4.098e-08 | 6.464e-13 | 6.505e-19 | 1.735e-17 | 9.021e-17 | 8.266e-07 | PASS |
| after_params | 2237770 | 9.313e-10 | 6.778e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.137e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.054e-07 | PASS |
| reload_logits | 160 | 1.863e-09 | 7.101e-10 | 4.657e-10 | 1.863e-09 | 1.863e-09 | 6.127e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 3.725e-09 | 4.482e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.973e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.070e-07 | PASS |
| input_grad | 98304 | 6.722e-18 | 6.255e-19 | 4.337e-19 | 1.735e-18 | 2.602e-18 | 7.576e-07 | PASS |
| param_grads | 2237770 | 4.843e-08 | 6.155e-13 | 4.879e-19 | 1.475e-17 | 7.980e-17 | 1.750e-06 | PASS |
| after_params | 2237770 | 4.002e-11 | 5.154e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.291e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.068e-07 | PASS |
| reload_logits | 320 | 1.863e-09 | 4.700e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.977e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs64_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 3.725e-09 | 4.635e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.867e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.070e-07 | PASS |
| input_grad | 196608 | 3.361e-18 | 3.097e-19 | 2.168e-19 | 8.674e-19 | 1.301e-18 | 7.534e-07 | PASS |
| param_grads | 2237770 | 4.098e-08 | 5.907e-13 | 4.337e-19 | 1.388e-17 | 7.459e-17 | 2.384e-06 | PASS |
| after_params | 2237770 | 4.002e-11 | 5.041e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.263e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.083e-07 | PASS |
| reload_logits | 640 | 3.725e-09 | 7.247e-10 | 4.657e-10 | 1.863e-09 | 3.725e-09 | 6.779e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 1.863e-09 | 4.060e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.452e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.071e-07 | PASS |
| input_grad | 393216 | 1.681e-18 | 1.532e-19 | 1.084e-19 | 4.337e-19 | 6.505e-19 | 7.493e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 5.816e-13 | 3.795e-19 | 1.301e-17 | 6.939e-17 | 4.620e-06 | PASS |
| after_params | 2237770 | 4.657e-10 | 5.193e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.822e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.087e-07 | PASS |
| reload_logits | 1280 | 3.725e-09 | 5.177e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.215e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs1_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.027e-07 | PASS |
| input_grad | 12288 | 7.373e-17 | 8.122e-18 | 6.072e-18 | 2.385e-17 | 3.383e-17 | 7.655e-07 | PASS |
| param_grads | 2237770 | 5.960e-08 | 9.462e-13 | 1.301e-18 | 4.510e-17 | 2.220e-16 | 1.091e-07 | PASS |
| after_params | 2237770 | 1.863e-09 | 9.614e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.442e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.028e-07 | PASS |
| reload_logits | 10 | 1.863e-09 | 3.958e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.370e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 98304 | 1.041e-17 | 9.766e-19 | 7.047e-19 | 2.819e-18 | 4.120e-18 | 7.617e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 6.458e-13 | 7.047e-19 | 2.342e-17 | 1.388e-16 | 5.238e-07 | PASS |
| after_params | 2237770 | 9.313e-10 | 5.876e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.809e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.022e-07 | PASS |
| reload_logits | 80 | 1.863e-09 | 1.426e-10 | 0.000e+00 | 9.313e-10 | 1.127e-09 | 2.258e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_64_eval_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 1.863e-09 | 4.366e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.694e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.070e-07 | PASS |
| input_grad | 393216 | 2.711e-18 | 2.467e-19 | 1.796e-19 | 7.047e-19 | 1.030e-18 | 7.377e-07 | PASS |
| param_grads | 2237770 | 4.843e-08 | 6.051e-13 | 4.608e-19 | 1.908e-17 | 1.171e-16 | 1.901e-06 | PASS |
| after_params | 2237770 | 4.911e-11 | 5.047e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.313e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.068e-07 | PASS |
| reload_logits | 320 | 1.863e-09 | 4.846e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 5.176e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 1.034e-07 | PASS |
| input_grad | 24576 | 2.429e-17 | 2.482e-18 | 1.735e-18 | 6.939e-18 | 1.041e-17 | 7.699e-07 | PASS |
| param_grads | 2237770 | 4.470e-08 | 6.837e-13 | 8.132e-19 | 2.082e-17 | 1.110e-16 | 5.173e-07 | PASS |
| after_params | 2237770 | 3.725e-09 | 6.216e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.218e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 2.384e-07 | 4.768e-08 | 0.000e+00 | 1.907e-07 | 2.289e-07 | 1.022e-07 | PASS |
| reload_logits | 80 | 2.794e-09 | 6.716e-10 | 2.328e-10 | 1.863e-09 | 2.058e-09 | 6.777e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs32_32_eval_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 3.725e-09 | 4.482e-10 | 0.000e+00 | 1.863e-09 | 1.863e-09 | 4.973e-08 | PASS |
| loss | 1 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 4.768e-07 | 2.070e-07 | PASS |
| input_grad | 98304 | 6.722e-18 | 6.255e-19 | 4.337e-19 | 1.735e-18 | 2.602e-18 | 7.576e-07 | PASS |
| param_grads | 2237770 | 4.843e-08 | 6.155e-13 | 4.879e-19 | 1.475e-17 | 7.980e-17 | 1.750e-06 | PASS |
| after_params | 2237770 | 1.460e-05 | 3.413e-10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.162e-07 | INFO |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 4.768e-07 | 1.431e-07 | 0.000e+00 | 4.292e-07 | 4.673e-07 | 2.068e-07 | PASS |
| reload_logits | 320 | 1.000e-06 | 3.704e-07 | 2.907e-07 | 9.993e-07 | 1.000e-06 | 2.891e-05 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 1.460e-05 > 1e-05); buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 1.526e-05 | 9.823e-07 | 4.768e-07 | 3.815e-06 | 5.045e-06 | 8.186e-08 | PASS |
| param_grads | 2237770 | 3.662e-04 | 2.999e-08 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.084e-07 | PASS |
| after_params | 2237770 | 3.815e-06 | 2.982e-10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.213e-07 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.560e-10 | PASS |
| reload_logits | 10 | 7.451e-09 | 2.794e-09 | 2.794e-09 | 7.451e-09 | 7.451e-09 | 2.430e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs2_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.108e-09 | PASS |
| reload_logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs4_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.350e-09 | PASS |
| reload_logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.262e-10 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs16_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 2.533e-07 | 6.565e-08 | 5.960e-08 | 1.788e-07 | 2.384e-07 | 3.203e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 2.980e-07 | 3.473e-08 | 2.608e-08 | 9.686e-08 | 1.416e-07 | 1.182e-06 | PASS |
| param_grads | 2237770 | 1.073e-05 | 1.051e-08 | 1.397e-09 | 3.260e-08 | 1.490e-07 | 1.343e-06 | PASS |
| after_params | 2237770 | 1.192e-07 | 1.048e-10 | 0.000e+00 | 5.821e-11 | 3.725e-09 | 9.957e-09 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.856e-10 | PASS |
| reload_logits | 160 | 3.725e-09 | 1.038e-09 | 9.313e-10 | 2.340e-09 | 3.725e-09 | 9.062e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 3.092e-07 | 6.241e-08 | 5.960e-08 | 1.647e-07 | 2.086e-07 | 3.074e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.732e-07 | 1.609e-08 | 1.164e-08 | 4.470e-08 | 6.706e-08 | 1.150e-06 | PASS |
| param_grads | 2237770 | 5.722e-06 | 6.957e-09 | 9.313e-10 | 2.235e-08 | 1.006e-07 | 1.359e-06 | PASS |
| after_params | 2237770 | 1.192e-07 | 6.933e-11 | 0.000e+00 | 0.000e+00 | 1.863e-09 | 7.192e-09 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.415e-10 | PASS |
| reload_logits | 320 | 4.657e-09 | 1.018e-09 | 9.313e-10 | 1.863e-09 | 3.725e-09 | 8.884e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs64_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 3.576e-07 | 6.828e-08 | 5.960e-08 | 1.641e-07 | 2.384e-07 | 3.231e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 7.451e-08 | 7.734e-09 | 5.588e-09 | 2.235e-08 | 3.166e-08 | 1.152e-06 | PASS |
| param_grads | 2237770 | 5.126e-06 | 4.869e-09 | 6.985e-10 | 1.490e-08 | 6.706e-08 | 1.345e-06 | PASS |
| after_params | 2237770 | 1.192e-07 | 4.863e-11 | 0.000e+00 | 0.000e+00 | 9.313e-10 | 5.892e-09 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.158e-09 | PASS |
| reload_logits | 640 | 5.588e-09 | 1.122e-09 | 9.313e-10 | 3.725e-09 | 3.725e-09 | 9.784e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_train_1step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 4.172e-07 | 7.018e-08 | 5.960e-08 | 1.788e-07 | 2.682e-07 | 3.418e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 4.284e-08 | 3.803e-09 | 2.794e-09 | 1.071e-08 | 1.583e-08 | 1.141e-06 | PASS |
| param_grads | 2237770 | 5.066e-06 | 3.529e-09 | 4.657e-10 | 1.024e-08 | 4.843e-08 | 1.604e-06 | PASS |
| after_params | 2237770 | 5.960e-08 | 3.540e-11 | 0.000e+00 | 0.000e+00 | 9.313e-10 | 4.778e-09 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.264e-09 | PASS |
| reload_logits | 1280 | 5.588e-09 | 1.163e-09 | 9.313e-10 | 3.725e-09 | 3.725e-09 | 1.002e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.658e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs32_32_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 3.092e-07 | 6.241e-08 | 5.960e-08 | 1.647e-07 | 2.086e-07 | 3.074e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.732e-07 | 1.609e-08 | 1.164e-08 | 4.470e-08 | 6.706e-08 | 1.150e-06 | PASS |
| param_grads | 2237770 | 5.722e-06 | 6.957e-09 | 9.313e-10 | 2.235e-08 | 1.006e-07 | 1.359e-06 | PASS |
| after_params | 2237770 | 1.303e-01 | 2.884e-04 | 8.716e-05 | 9.638e-04 | 3.542e-03 | 1.210e-02 | INFO |
| buffers | 34176 | 9.856e-02 | 3.366e-03 | 9.530e-04 | 1.647e-02 | 3.507e-02 | 1.426e-02 | INFO |
| losses | 5 | 1.787e-02 | 6.734e-03 | 4.670e-03 | 1.652e-02 | 1.760e-02 | 7.835e-03 | PASS |
| reload_logits | 320 | 2.792e-03 | 1.349e-03 | 1.347e-03 | 2.792e-03 | 2.792e-03 | 8.235e-02 | INFO |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic (max_abs 1.303e-01 > 1e-05); buffers: end-of-multistep diagnostic (max_abs 9.856e-02 > 1e-05); losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic (max_abs 2.792e-03 > 1e-04)

### mobilenetv2 bs8_64_train_5step [cpu] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.202e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic


All alignment matrix cases passed.
