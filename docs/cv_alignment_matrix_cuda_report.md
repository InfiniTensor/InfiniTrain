# CUDA 完整网络对齐矩阵自动生成报告（48 configs, seed=20261219）


### resnet18 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 3.783e-10 | 3.595e-11 | 2.365e-11 | 1.091e-10 | 2.037e-10 | 5.608e-07 | PASS |
| param_grads | 11173962 | 1.537e-08 | 2.459e-11 | 1.819e-12 | 1.164e-10 | 3.492e-10 | 2.204e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 2.525e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.586e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.588e-10 | PASS |
| reload_logits | 10 | 9.313e-09 | 2.841e-09 | 1.863e-09 | 8.475e-09 | 9.146e-09 | 1.414e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs2_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 2.183e-10 | 1.986e-11 | 1.455e-11 | 5.821e-11 | 1.091e-10 | 6.662e-07 | PASS |
| param_grads | 11173962 | 1.444e-08 | 1.946e-11 | 2.728e-12 | 8.731e-11 | 2.328e-10 | 2.290e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.957e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.200e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.096e-09 | PASS |
| reload_logits | 20 | 7.451e-09 | 2.794e-09 | 2.794e-09 | 7.451e-09 | 7.451e-09 | 1.182e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs4_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 1.091e-10 | 9.344e-12 | 6.821e-12 | 2.728e-11 | 5.093e-11 | 6.812e-07 | PASS |
| param_grads | 11173962 | 9.313e-09 | 1.470e-11 | 1.819e-12 | 5.821e-11 | 1.892e-10 | 3.045e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.418e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.321e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.410e-09 | PASS |
| reload_logits | 40 | 5.588e-09 | 2.142e-09 | 1.863e-09 | 3.818e-09 | 5.588e-09 | 8.592e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.457e-11 | 4.713e-12 | 3.411e-12 | 1.410e-11 | 2.547e-11 | 6.625e-07 | PASS |
| param_grads | 11173962 | 9.022e-09 | 1.452e-11 | 3.638e-12 | 5.821e-11 | 1.528e-10 | 6.290e-07 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.428e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.308e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.476e-11 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.794e-09 | 3.725e-09 | 5.635e-09 | 7.451e-09 | 1.130e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs16_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 4.002e-11 | 2.324e-12 | 1.705e-12 | 6.821e-12 | 1.273e-11 | 6.687e-07 | PASS |
| param_grads | 11173962 | 6.519e-09 | 1.164e-11 | 3.638e-12 | 4.366e-11 | 1.201e-10 | 8.274e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.179e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.569e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.900e-09 | PASS |
| reload_logits | 160 | 1.118e-08 | 3.100e-09 | 1.863e-09 | 7.451e-09 | 1.008e-08 | 1.341e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.455e-11 | 1.086e-12 | 7.958e-13 | 3.183e-12 | 5.457e-12 | 6.084e-07 | PASS |
| param_grads | 11173962 | 7.683e-09 | 1.260e-11 | 3.183e-12 | 4.911e-11 | 1.492e-10 | 1.683e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.305e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.715e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.819e-09 | PASS |
| reload_logits | 320 | 9.313e-09 | 2.593e-09 | 1.863e-09 | 7.451e-09 | 7.451e-09 | 1.127e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs64_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 9.095e-12 | 5.503e-13 | 3.979e-13 | 1.592e-12 | 2.728e-12 | 6.237e-07 | PASS |
| param_grads | 11173962 | 5.850e-09 | 1.084e-11 | 2.728e-12 | 4.275e-11 | 1.346e-10 | 2.705e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.083e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.288e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.046e-09 | PASS |
| reload_logits | 640 | 1.863e-08 | 3.532e-09 | 3.725e-09 | 7.451e-09 | 1.118e-08 | 1.509e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 4.547e-12 | 2.780e-13 | 1.990e-13 | 7.958e-13 | 1.364e-12 | 6.288e-07 | PASS |
| param_grads | 11173962 | 3.995e-09 | 8.894e-12 | 2.046e-12 | 3.456e-11 | 1.128e-10 | 3.869e-06 | PASS |
| after_params | 11173962 | 3.725e-09 | 8.919e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.794e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.794e-10 | PASS |
| reload_logits | 1280 | 1.863e-08 | 3.417e-09 | 3.725e-09 | 8.382e-09 | 1.118e-08 | 1.475e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs1_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 1.746e-10 | 1.059e-11 | 7.276e-12 | 2.910e-11 | 5.821e-11 | 6.440e-07 | PASS |
| param_grads | 11173962 | 2.165e-08 | 2.975e-11 | 1.819e-12 | 1.164e-10 | 4.657e-10 | 2.418e-07 | PASS |
| after_params | 11173962 | 1.490e-08 | 2.872e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.992e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.139e-09 | PASS |
| reload_logits | 10 | 6.519e-09 | 2.095e-09 | 1.164e-09 | 6.100e-09 | 6.435e-09 | 9.839e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.819e-11 | 1.201e-12 | 9.095e-13 | 3.411e-12 | 5.912e-12 | 6.072e-07 | PASS |
| param_grads | 11173962 | 7.065e-09 | 1.588e-11 | 3.638e-12 | 6.548e-11 | 1.746e-10 | 6.079e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.524e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.158e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.186e-09 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.410e-09 | 1.863e-09 | 7.451e-09 | 7.451e-09 | 1.005e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 5.457e-12 | 3.052e-13 | 2.274e-13 | 8.953e-13 | 1.478e-12 | 6.306e-07 | PASS |
| param_grads | 11173962 | 5.573e-09 | 9.955e-12 | 2.501e-12 | 4.002e-11 | 1.032e-10 | 1.330e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 9.913e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.114e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.606e-09 | PASS |
| reload_logits | 320 | 1.118e-08 | 2.730e-09 | 1.863e-09 | 7.451e-09 | 7.451e-09 | 1.123e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.457e-11 | 4.713e-12 | 3.411e-12 | 1.410e-11 | 2.547e-11 | 6.625e-07 | PASS |
| param_grads | 11173962 | 9.022e-09 | 1.452e-11 | 3.638e-12 | 5.821e-11 | 1.528e-10 | 6.290e-07 | PASS |
| after_params | 11173962 | 2.483e-06 | 4.447e-10 | 0.000e+00 | 2.328e-09 | 5.588e-09 | 9.345e-08 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.010e-10 | PASS |
| reload_logits | 80 | 4.154e-07 | 1.782e-07 | 1.676e-07 | 3.507e-07 | 3.918e-07 | 5.456e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs32_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.455e-11 | 1.086e-12 | 7.958e-13 | 3.183e-12 | 5.457e-12 | 6.084e-07 | PASS |
| param_grads | 11173962 | 7.683e-09 | 1.260e-11 | 3.183e-12 | 4.911e-11 | 1.492e-10 | 1.683e-06 | PASS |
| after_params | 11173962 | 5.960e-08 | 1.591e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.292e-09 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.819e-09 | PASS |
| reload_logits | 320 | 1.490e-08 | 2.734e-09 | 1.863e-09 | 7.451e-09 | 9.313e-09 | 1.265e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs1_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.113e-10 | PASS |
| reload_logits | 10 | 1.490e-08 | 2.887e-09 | 1.863e-09 | 1.029e-08 | 1.398e-08 | 1.156e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs2_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.527e-10 | PASS |
| reload_logits | 20 | 1.118e-08 | 3.679e-09 | 3.725e-09 | 7.637e-09 | 1.047e-08 | 1.378e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs4_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.900e-10 | PASS |
| reload_logits | 40 | 7.451e-09 | 1.676e-09 | 0.000e+00 | 7.451e-09 | 7.451e-09 | 7.137e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.128e-09 | PASS |
| reload_logits | 80 | 7.451e-09 | 2.549e-09 | 2.328e-09 | 7.451e-09 | 7.451e-09 | 1.028e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs16_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.030e-09 | PASS |
| reload_logits | 160 | 1.304e-08 | 3.137e-09 | 3.725e-09 | 7.451e-09 | 1.063e-08 | 1.304e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.672e-09 | PASS |
| reload_logits | 320 | 1.490e-08 | 2.974e-09 | 1.863e-09 | 7.451e-09 | 1.268e-08 | 1.306e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs64_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.571e-10 | PASS |
| reload_logits | 640 | 1.490e-08 | 3.303e-09 | 3.725e-09 | 7.451e-09 | 1.490e-08 | 1.406e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.546e-09 | PASS |
| reload_logits | 1280 | 1.490e-08 | 3.277e-09 | 3.725e-09 | 7.451e-09 | 1.118e-08 | 1.420e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.822e-09 | PASS |
| reload_logits | 80 | 5.960e-08 | 1.532e-08 | 1.490e-08 | 4.470e-08 | 5.960e-08 | 1.147e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs32_32_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.289e-09 | PASS |
| reload_logits | 320 | 4.470e-08 | 1.072e-08 | 7.451e-09 | 2.980e-08 | 2.980e-08 | 1.165e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs8_64_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 11173962 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.504e-09 | PASS |
| reload_logits | 80 | 5.960e-08 | 1.406e-08 | 7.451e-09 | 4.470e-08 | 5.960e-08 | 1.074e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 2.498e-16 | 4.054e-17 | 3.123e-17 | 1.110e-16 | 1.665e-16 | 1.613e-06 | PASS |
| param_grads | 2237770 | 7.451e-09 | 5.384e-13 | 8.674e-19 | 5.551e-17 | 3.331e-16 | 3.835e-08 | PASS |
| after_params | 2237770 | 5.821e-11 | 5.359e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.655e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.040e-10 | PASS |
| reload_logits | 10 | 9.313e-10 | 9.313e-11 | 0.000e+00 | 5.122e-10 | 8.475e-10 | 1.892e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs2_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 1.388e-16 | 2.091e-17 | 1.561e-17 | 5.725e-17 | 8.327e-17 | 1.634e-06 | PASS |
| param_grads | 2237770 | 9.313e-09 | 3.800e-13 | 1.071e-18 | 4.163e-17 | 2.359e-16 | 4.185e-08 | PASS |
| after_params | 2237770 | 8.731e-11 | 3.798e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.926e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.569e-10 | PASS |
| reload_logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs4_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 8.674e-17 | 1.053e-17 | 7.806e-18 | 2.949e-17 | 4.337e-17 | 1.634e-06 | PASS |
| param_grads | 2237770 | 3.725e-09 | 2.767e-13 | 8.674e-19 | 2.776e-17 | 1.763e-16 | 4.637e-08 | PASS |
| after_params | 2237770 | 3.638e-11 | 2.766e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.306e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.555e-09 | PASS |
| reload_logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 4.337e-17 | 5.369e-18 | 3.903e-18 | 1.561e-17 | 2.255e-17 | 1.668e-06 | PASS |
| param_grads | 2237770 | 2.328e-09 | 1.902e-13 | 8.403e-19 | 2.082e-17 | 1.249e-16 | 7.789e-08 | PASS |
| after_params | 2237770 | 2.365e-11 | 1.912e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.206e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs16_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 2.602e-17 | 2.724e-18 | 1.952e-18 | 7.806e-18 | 1.171e-17 | 1.660e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.771e-13 | 6.031e-19 | 1.561e-17 | 9.714e-17 | 1.071e-07 | PASS |
| after_params | 2237770 | 1.819e-11 | 1.763e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.757e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.450e-10 | PASS |
| reload_logits | 160 | 4.657e-10 | 2.910e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.225e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.561e-17 | 1.368e-18 | 9.758e-19 | 3.903e-18 | 5.855e-18 | 1.669e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.643e-13 | 4.337e-19 | 1.214e-17 | 7.633e-17 | 2.154e-07 | PASS |
| after_params | 2237770 | 1.910e-11 | 1.647e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.225e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.570e-09 | PASS |
| reload_logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs64_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 7.806e-18 | 6.801e-19 | 4.879e-19 | 1.952e-18 | 2.927e-18 | 1.669e-06 | PASS |
| param_grads | 2237770 | 1.630e-09 | 1.424e-13 | 4.337e-19 | 1.041e-17 | 5.898e-17 | 2.994e-07 | PASS |
| after_params | 2237770 | 1.637e-11 | 1.425e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.689e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.001e-11 | PASS |
| reload_logits | 640 | 1.863e-09 | 2.910e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.442e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 3.903e-18 | 3.392e-19 | 2.439e-19 | 9.758e-19 | 1.464e-18 | 1.666e-06 | PASS |
| param_grads | 2237770 | 1.572e-09 | 1.343e-13 | 2.982e-19 | 7.806e-18 | 4.337e-17 | 5.766e-07 | PASS |
| after_params | 2237770 | 1.572e-11 | 1.338e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.589e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.618e-09 | PASS |
| reload_logits | 1280 | 9.313e-10 | 7.276e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.568e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs1_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 1.249e-16 | 1.755e-17 | 1.301e-17 | 4.857e-17 | 7.286e-17 | 1.645e-06 | PASS |
| param_grads | 2237770 | 7.451e-09 | 4.172e-13 | 1.355e-18 | 5.551e-17 | 3.886e-16 | 3.142e-08 | PASS |
| after_params | 2237770 | 8.731e-11 | 4.147e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.155e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.040e-10 | PASS |
| reload_logits | 10 | 9.313e-10 | 9.313e-11 | 0.000e+00 | 5.122e-10 | 8.475e-10 | 1.891e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 2.082e-17 | 2.123e-18 | 1.518e-18 | 6.072e-18 | 8.674e-18 | 1.649e-06 | PASS |
| param_grads | 2237770 | 1.630e-09 | 1.461e-13 | 7.047e-19 | 1.995e-17 | 1.422e-16 | 6.225e-08 | PASS |
| after_params | 2237770 | 1.637e-11 | 1.462e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.214e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.164e-11 | 0.000e+00 | 0.000e+00 | 1.956e-10 | 6.341e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 6.939e-18 | 5.506e-19 | 3.998e-19 | 1.572e-18 | 2.385e-18 | 1.655e-06 | PASS |
| param_grads | 2237770 | 1.659e-09 | 1.510e-13 | 4.337e-19 | 1.128e-17 | 7.633e-17 | 2.257e-07 | PASS |
| after_params | 2237770 | 1.637e-11 | 1.512e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.959e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.570e-09 | PASS |
| reload_logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 4.337e-17 | 5.369e-18 | 3.903e-18 | 1.561e-17 | 2.255e-17 | 1.668e-06 | PASS |
| param_grads | 2237770 | 2.328e-09 | 1.902e-13 | 8.403e-19 | 2.082e-17 | 1.249e-16 | 7.789e-08 | PASS |
| after_params | 2237770 | 2.328e-10 | 1.560e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.135e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 1.863e-09 | 7.931e-11 | 0.000e+00 | 2.328e-10 | 1.863e-09 | 2.371e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs32_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.561e-17 | 1.368e-18 | 9.758e-19 | 3.903e-18 | 5.855e-18 | 1.669e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.643e-13 | 4.337e-19 | 1.214e-17 | 7.633e-17 | 2.154e-07 | PASS |
| after_params | 2237770 | 8.712e-08 | 2.222e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.395e-09 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.128e-09 | PASS |
| reload_logits | 320 | 1.863e-09 | 4.802e-11 | 0.000e+00 | 2.328e-10 | 9.313e-10 | 1.509e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 5.960e-08 | 2.794e-08 | 2.980e-08 | 5.960e-08 | 5.960e-08 | 1.543e-07 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 1.068e-04 | 1.811e-05 | 1.431e-05 | 4.768e-05 | 6.731e-05 | 1.287e-06 | PASS |
| param_grads | 2237770 | 9.155e-04 | 8.969e-07 | 3.725e-09 | 2.861e-06 | 1.597e-05 | 1.158e-06 | PASS |
| after_params | 2237770 | 9.060e-06 | 8.971e-09 | 0.000e+00 | 2.980e-08 | 1.639e-07 | 6.486e-07 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.438e-09 | PASS |
| reload_logits | 10 | 1.490e-08 | 8.009e-09 | 6.985e-09 | 1.448e-08 | 1.482e-08 | 5.844e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs2_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.104e-09 | PASS |
| reload_logits | 20 | 1.863e-09 | 6.985e-10 | 6.985e-10 | 1.863e-09 | 1.863e-09 | 6.953e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs4_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.620e-10 | PASS |
| reload_logits | 40 | 3.725e-09 | 8.033e-10 | 9.313e-10 | 1.863e-09 | 2.999e-09 | 7.601e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.804e-09 | PASS |
| reload_logits | 80 | 3.725e-09 | 8.586e-10 | 5.821e-10 | 1.863e-09 | 2.622e-09 | 8.013e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs16_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.955e-09 | PASS |
| reload_logits | 160 | 3.725e-09 | 7.276e-10 | 4.657e-10 | 1.863e-09 | 2.794e-09 | 7.065e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.714e-09 | PASS |
| reload_logits | 320 | 2.328e-09 | 6.970e-10 | 4.657e-10 | 1.863e-09 | 1.863e-09 | 6.604e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs64_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.554e-09 | PASS |
| reload_logits | 640 | 3.725e-09 | 8.953e-10 | 6.985e-10 | 1.863e-09 | 3.725e-09 | 8.067e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.913e-10 | PASS |
| reload_logits | 1280 | 3.725e-09 | 8.669e-10 | 4.657e-10 | 1.863e-09 | 3.725e-09 | 8.007e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.221e-09 | PASS |
| reload_logits | 80 | 2.980e-08 | 4.936e-09 | 3.725e-09 | 1.490e-08 | 1.803e-08 | 9.576e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs32_32_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.714e-09 | PASS |
| reload_logits | 320 | 1.304e-08 | 3.693e-09 | 3.725e-09 | 1.029e-08 | 1.211e-08 | 2.506e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs8_64_train_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.226e-09 | PASS |
| reload_logits | 80 | 2.980e-08 | 3.749e-09 | 3.725e-09 | 1.118e-08 | 1.803e-08 | 8.517e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic


All alignment matrix cases passed.
