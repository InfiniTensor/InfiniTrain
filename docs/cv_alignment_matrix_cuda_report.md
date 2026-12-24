# Full alignment matrix (seed=20261219)

### resnet18 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 1.513e-09 | 1.044e-10 | 6.548e-11 | 3.201e-10 | 5.530e-10 | 1.658e-06 | PASS |
| param_grads | 11173962 | 5.541e-08 | 2.541e-11 | 1.819e-12 | 1.164e-10 | 3.929e-10 | 2.482e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 2.506e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.557e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.588e-10 | PASS |
| reload_logits | 10 | 2.608e-08 | 1.136e-08 | 9.779e-09 | 2.608e-08 | 2.608e-08 | 4.829e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs2_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 5.239e-10 | 4.629e-11 | 3.229e-11 | 1.382e-10 | 2.084e-10 | 1.501e-06 | PASS |
| param_grads | 11173962 | 3.609e-08 | 3.081e-11 | 2.046e-12 | 1.419e-10 | 5.020e-10 | 4.351e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 3.066e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.302e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.096e-09 | PASS |
| reload_logits | 20 | 2.794e-08 | 1.243e-08 | 1.118e-08 | 2.617e-08 | 2.759e-08 | 4.899e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs4_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 1.528e-10 | 1.436e-11 | 9.550e-12 | 4.366e-11 | 7.276e-11 | 1.048e-06 | PASS |
| param_grads | 11173962 | 1.292e-08 | 1.683e-11 | 1.819e-12 | 5.821e-11 | 2.765e-10 | 4.352e-07 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.681e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.290e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.410e-09 | PASS |
| reload_logits | 40 | 3.725e-08 | 1.283e-08 | 1.211e-08 | 2.990e-08 | 3.507e-08 | 4.921e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 1.310e-10 | 9.392e-12 | 6.366e-12 | 2.774e-11 | 4.729e-11 | 1.305e-06 | PASS |
| param_grads | 11173962 | 1.385e-08 | 1.989e-11 | 1.819e-12 | 9.459e-11 | 3.110e-10 | 1.060e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.974e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.475e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.527e-10 | PASS |
| reload_logits | 80 | 3.353e-08 | 1.120e-08 | 1.118e-08 | 2.254e-08 | 3.206e-08 | 4.302e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs16_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 7.276e-11 | 5.377e-12 | 3.638e-12 | 1.592e-11 | 2.524e-11 | 1.512e-06 | PASS |
| param_grads | 11173962 | 2.107e-08 | 1.702e-11 | 1.364e-12 | 7.640e-11 | 2.692e-10 | 1.625e-06 | PASS |
| after_params | 11173962 | 1.490e-08 | 1.802e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.787e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.900e-09 | PASS |
| reload_logits | 160 | 3.818e-08 | 1.122e-08 | 9.313e-09 | 2.980e-08 | 3.725e-08 | 4.636e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 5.957e-11 | 2.982e-12 | 2.046e-12 | 8.868e-12 | 1.432e-11 | 1.675e-06 | PASS |
| param_grads | 11173962 | 1.109e-08 | 1.912e-11 | 2.274e-12 | 8.731e-11 | 2.619e-10 | 2.790e-06 | PASS |
| after_params | 11173962 | 3.725e-09 | 1.922e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.259e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.819e-09 | PASS |
| reload_logits | 320 | 4.843e-08 | 1.203e-08 | 9.313e-09 | 3.078e-08 | 3.725e-08 | 4.954e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs64_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 2.979e-11 | 1.479e-12 | 1.023e-12 | 4.434e-12 | 7.162e-12 | 1.674e-06 | PASS |
| param_grads | 11173962 | 8.018e-09 | 1.794e-11 | 3.638e-12 | 7.276e-11 | 2.256e-10 | 4.370e-06 | PASS |
| after_params | 11173962 | 3.725e-09 | 1.805e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.799e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.611e-09 | PASS |
| reload_logits | 640 | 4.470e-08 | 1.136e-08 | 9.313e-09 | 2.892e-08 | 3.596e-08 | 4.682e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 1.489e-11 | 7.419e-13 | 5.116e-13 | 2.217e-12 | 3.581e-12 | 1.673e-06 | PASS |
| param_grads | 11173962 | 5.632e-09 | 1.460e-11 | 3.183e-12 | 5.821e-11 | 1.883e-10 | 6.273e-06 | PASS |
| after_params | 11173962 | 3.725e-09 | 1.439e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.156e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.794e-10 | PASS |
| reload_logits | 1280 | 5.588e-08 | 1.154e-08 | 9.313e-09 | 2.980e-08 | 3.951e-08 | 4.735e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs1_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 2.401e-10 | 2.179e-11 | 1.546e-11 | 6.366e-11 | 1.019e-10 | 1.260e-06 | PASS |
| param_grads | 11173962 | 2.573e-08 | 3.746e-11 | 1.819e-12 | 1.746e-10 | 5.821e-10 | 2.925e-07 | PASS |
| after_params | 11173962 | 7.451e-09 | 3.782e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.986e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.594e-10 | PASS |
| reload_logits | 10 | 1.490e-08 | 5.355e-09 | 5.355e-09 | 1.155e-08 | 1.423e-08 | 2.182e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 3.820e-11 | 2.898e-12 | 2.046e-12 | 8.299e-12 | 1.319e-11 | 1.449e-06 | PASS |
| param_grads | 11173962 | 1.689e-08 | 2.530e-11 | 3.638e-12 | 1.091e-10 | 3.347e-10 | 1.188e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 2.521e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.238e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.186e-09 | PASS |
| reload_logits | 80 | 2.235e-08 | 4.430e-09 | 3.725e-09 | 1.136e-08 | 1.647e-08 | 1.873e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs32_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 1.342e-11 | 8.420e-13 | 6.128e-13 | 2.387e-12 | 3.851e-12 | 1.716e-06 | PASS |
| param_grads | 11173962 | 1.027e-08 | 1.681e-11 | 3.638e-12 | 6.673e-11 | 1.965e-10 | 2.536e-06 | PASS |
| after_params | 11173962 | 7.451e-09 | 1.702e-13 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.704e-10 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.606e-09 | PASS |
| reload_logits | 320 | 2.235e-08 | 5.525e-09 | 3.725e-09 | 1.490e-08 | 2.164e-08 | 2.220e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### resnet18 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 1.310e-10 | 9.392e-12 | 6.366e-12 | 2.774e-11 | 4.729e-11 | 1.305e-06 | PASS |
| param_grads | 11173962 | 1.385e-08 | 1.989e-11 | 1.819e-12 | 9.459e-11 | 3.110e-10 | 1.060e-06 | PASS |
| after_params | 11173962 | 2.214e-06 | 6.892e-10 | 0.000e+00 | 3.725e-09 | 1.118e-08 | 1.332e-07 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 2.384e-07 | 4.768e-08 | 0.000e+00 | 1.907e-07 | 2.289e-07 | 1.044e-07 | PASS |
| reload_logits | 80 | 6.109e-07 | 3.166e-07 | 3.250e-07 | 5.674e-07 | 6.036e-07 | 9.734e-06 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### resnet18 bs32_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 5.957e-11 | 2.982e-12 | 2.046e-12 | 8.868e-12 | 1.432e-11 | 1.675e-06 | PASS |
| param_grads | 11173962 | 1.109e-08 | 1.912e-11 | 2.274e-12 | 8.731e-11 | 2.619e-10 | 2.790e-06 | PASS |
| after_params | 11173962 | 3.295e-06 | 1.361e-09 | 0.000e+00 | 6.985e-09 | 1.676e-08 | 2.073e-07 | PASS |
| buffers | 9600 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.819e-09 | PASS |
| reload_logits | 320 | 1.116e-06 | 5.647e-07 | 6.501e-07 | 9.054e-07 | 1.045e-06 | 2.146e-05 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.304e-09 | PASS |
| reload_logits | 10 | 2.608e-08 | 1.425e-08 | 1.583e-08 | 2.356e-08 | 2.557e-08 | 3.548e-07 | PASS |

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
| reload_logits | 20 | 3.725e-08 | 1.355e-08 | 1.211e-08 | 3.371e-08 | 3.655e-08 | 4.782e-07 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.072e-10 | PASS |
| reload_logits | 40 | 2.794e-08 | 9.895e-09 | 7.451e-09 | 2.421e-08 | 2.649e-08 | 3.197e-07 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.588e-09 | PASS |
| reload_logits | 80 | 4.470e-08 | 1.064e-08 | 1.024e-08 | 2.617e-08 | 4.470e-08 | 4.225e-07 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.702e-09 | PASS |
| reload_logits | 160 | 4.657e-08 | 1.192e-08 | 1.118e-08 | 2.608e-08 | 3.505e-08 | 4.579e-07 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.799e-09 | PASS |
| reload_logits | 320 | 3.725e-08 | 1.161e-08 | 1.118e-08 | 2.608e-08 | 3.539e-08 | 4.498e-07 | PASS |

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
| reload_logits | 640 | 4.657e-08 | 1.189e-08 | 1.118e-08 | 2.980e-08 | 4.284e-08 | 4.686e-07 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.321e-09 | PASS |
| reload_logits | 1280 | 5.215e-08 | 1.179e-08 | 1.118e-08 | 2.980e-08 | 3.725e-08 | 4.701e-07 | PASS |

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
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.936e-09 | PASS |
| reload_logits | 80 | 8.941e-08 | 2.999e-08 | 2.980e-08 | 7.525e-08 | 8.941e-08 | 1.996e-07 | PASS |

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
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.799e-09 | PASS |
| reload_logits | 320 | 1.192e-07 | 3.206e-08 | 2.980e-08 | 8.587e-08 | 1.043e-07 | 3.278e-07 | PASS |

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
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.951e-09 | PASS |
| reload_logits | 80 | 5.960e-08 | 1.802e-08 | 1.490e-08 | 3.390e-08 | 4.783e-08 | 1.161e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 4.892e-16 | 5.199e-17 | 3.643e-17 | 1.489e-16 | 2.508e-16 | 2.198e-06 | PASS |
| param_grads | 2237770 | 1.118e-08 | 4.750e-13 | 8.674e-19 | 5.551e-17 | 2.776e-16 | 3.897e-08 | PASS |
| after_params | 2237770 | 8.731e-11 | 4.762e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.682e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.040e-10 | PASS |
| reload_logits | 10 | 1.863e-09 | 1.863e-10 | 0.000e+00 | 1.024e-09 | 1.695e-09 | 3.783e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs2_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 6144 | 1.527e-16 | 2.070e-17 | 1.561e-17 | 5.898e-17 | 8.674e-17 | 1.648e-06 | PASS |
| param_grads | 2237770 | 9.313e-09 | 3.339e-13 | 8.674e-19 | 3.513e-17 | 2.220e-16 | 3.989e-08 | PASS |
| after_params | 2237770 | 8.731e-11 | 3.349e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.842e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.569e-10 | PASS |
| reload_logits | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs4_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 1.006e-16 | 1.036e-17 | 7.589e-18 | 2.949e-17 | 4.510e-17 | 1.642e-06 | PASS |
| param_grads | 2237770 | 3.725e-09 | 2.372e-13 | 8.674e-19 | 2.776e-17 | 1.596e-16 | 4.363e-08 | PASS |
| after_params | 2237770 | 3.638e-11 | 2.378e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.232e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.555e-09 | PASS |
| reload_logits | 40 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.031e-17 | 5.065e-18 | 3.686e-18 | 1.475e-17 | 2.179e-17 | 1.594e-06 | PASS |
| param_grads | 2237770 | 2.328e-09 | 1.597e-13 | 6.776e-19 | 1.735e-17 | 1.110e-16 | 7.318e-08 | PASS |
| after_params | 2237770 | 2.365e-11 | 1.608e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.663e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs16_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 160 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 49152 | 2.515e-17 | 2.573e-18 | 1.843e-18 | 7.373e-18 | 1.128e-17 | 1.585e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.537e-13 | 5.150e-19 | 1.388e-17 | 8.327e-17 | 1.020e-07 | PASS |
| after_params | 2237770 | 1.819e-11 | 1.530e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.392e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.450e-10 | PASS |
| reload_logits | 160 | 4.657e-10 | 2.910e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.225e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.821e-17 | 1.365e-18 | 9.758e-19 | 3.903e-18 | 6.072e-18 | 1.680e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.642e-13 | 4.337e-19 | 1.214e-17 | 7.286e-17 | 2.143e-07 | PASS |
| after_params | 2237770 | 1.819e-11 | 1.640e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.157e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.570e-09 | PASS |
| reload_logits | 320 | 4.657e-10 | 1.455e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.573e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs64_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 640 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 196608 | 9.107e-18 | 6.760e-19 | 4.879e-19 | 1.952e-18 | 3.036e-18 | 1.673e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.440e-13 | 4.066e-19 | 9.541e-18 | 5.725e-17 | 3.035e-07 | PASS |
| after_params | 2237770 | 1.910e-11 | 1.442e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.772e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.001e-11 | PASS |
| reload_logits | 640 | 9.313e-10 | 1.455e-12 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.221e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs128_32_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 4.554e-18 | 3.366e-19 | 2.439e-19 | 9.758e-19 | 1.464e-18 | 1.665e-06 | PASS |
| param_grads | 2237770 | 1.804e-09 | 1.390e-13 | 2.982e-19 | 7.806e-18 | 4.510e-17 | 5.893e-07 | PASS |
| after_params | 2237770 | 1.796e-11 | 1.389e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.745e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.618e-09 | PASS |
| reload_logits | 1280 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs1_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 12288 | 1.735e-16 | 1.672e-17 | 1.214e-17 | 4.857e-17 | 7.286e-17 | 1.584e-06 | PASS |
| param_grads | 2237770 | 5.588e-09 | 4.058e-13 | 1.301e-18 | 5.551e-17 | 3.331e-16 | 3.027e-08 | PASS |
| after_params | 2237770 | 5.821e-11 | 4.054e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.067e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 5.040e-10 | PASS |
| reload_logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 3.036e-17 | 2.116e-18 | 1.518e-18 | 6.072e-18 | 9.107e-18 | 1.667e-06 | PASS |
| param_grads | 2237770 | 1.630e-09 | 1.405e-13 | 6.505e-19 | 1.735e-17 | 1.318e-16 | 6.184e-08 | PASS |
| after_params | 2237770 | 1.637e-11 | 1.405e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.167e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 9.313e-10 | 1.164e-11 | 0.000e+00 | 0.000e+00 | 1.956e-10 | 6.341e-09 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs32_64_eval_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 393216 | 7.156e-18 | 5.561e-19 | 4.066e-19 | 1.626e-18 | 2.385e-18 | 1.679e-06 | PASS |
| param_grads | 2237770 | 1.630e-09 | 1.449e-13 | 4.337e-19 | 1.046e-17 | 7.633e-17 | 2.199e-07 | PASS |
| after_params | 2237770 | 1.637e-11 | 1.446e-15 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.765e-13 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.570e-09 | PASS |
| reload_logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); losses: last column is max per-step relative deviation

### mobilenetv2 bs8_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 80 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 24576 | 5.031e-17 | 5.065e-18 | 3.686e-18 | 1.475e-17 | 2.179e-17 | 1.594e-06 | PASS |
| param_grads | 2237770 | 2.328e-09 | 1.597e-13 | 6.776e-19 | 1.735e-17 | 1.110e-16 | 7.318e-08 | PASS |
| after_params | 2237770 | 9.313e-10 | 1.436e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.002e-11 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.863e-09 | PASS |
| reload_logits | 80 | 1.863e-09 | 6.694e-11 | 0.000e+00 | 2.328e-10 | 1.863e-09 | 2.013e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs32_32_eval_5step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 320 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 98304 | 1.821e-17 | 1.365e-18 | 9.758e-19 | 3.903e-18 | 6.072e-18 | 1.680e-06 | PASS |
| param_grads | 2237770 | 1.863e-09 | 1.642e-13 | 4.337e-19 | 1.214e-17 | 7.286e-17 | 2.143e-07 | PASS |
| after_params | 2237770 | 7.751e-10 | 1.790e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.752e-12 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.128e-09 | PASS |
| reload_logits | 320 | 1.863e-09 | 2.401e-11 | 0.000e+00 | 0.000e+00 | 9.313e-10 | 1.030e-08 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic

### mobilenetv2 bs1_32_train_1step [cuda] PASS

| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logits | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| loss | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| input_grad | 3072 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| param_grads | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| after_params | 2237770 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| buffers | 34176 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.438e-09 | PASS |
| reload_logits | 10 | 1.863e-09 | 6.985e-10 | 2.328e-10 | 1.863e-09 | 1.863e-09 | 6.727e-08 | PASS |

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
| reload_logits | 20 | 1.863e-09 | 7.916e-10 | 9.313e-10 | 1.863e-09 | 1.863e-09 | 7.656e-08 | PASS |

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
| reload_logits | 40 | 2.794e-09 | 6.054e-10 | 4.657e-10 | 1.863e-09 | 2.431e-09 | 6.231e-08 | PASS |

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
| reload_logits | 80 | 3.725e-09 | 8.964e-10 | 4.657e-10 | 1.863e-09 | 3.725e-09 | 8.617e-08 | PASS |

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
| reload_logits | 160 | 3.725e-09 | 6.999e-10 | 0.000e+00 | 1.886e-09 | 3.725e-09 | 7.319e-08 | PASS |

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
| reload_logits | 320 | 3.725e-09 | 7.189e-10 | 4.657e-10 | 1.863e-09 | 2.617e-09 | 6.996e-08 | PASS |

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
| losses | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 8.758e-10 | PASS |
| reload_logits | 640 | 3.725e-09 | 7.371e-10 | 4.657e-10 | 1.863e-09 | 3.725e-09 | 7.207e-08 | PASS |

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
| reload_logits | 1280 | 3.725e-09 | 7.267e-10 | 4.657e-10 | 1.863e-09 | 3.725e-09 | 7.054e-08 | PASS |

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
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.161e-09 | PASS |
| reload_logits | 80 | 2.980e-08 | 5.914e-09 | 3.725e-09 | 1.490e-08 | 2.392e-08 | 1.146e-07 | PASS |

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
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.082e-09 | PASS |
| reload_logits | 320 | 1.863e-08 | 4.630e-09 | 3.725e-09 | 1.118e-08 | 1.641e-08 | 3.040e-07 | PASS |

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
| losses | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.771e-09 | PASS |
| reload_logits | 80 | 4.470e-08 | 4.563e-09 | 3.725e-09 | 1.490e-08 | 3.293e-08 | 1.143e-07 | PASS |

Notes: input_grad: diagnostic (not part of the parameter-gradient threshold); after_params: end-of-multistep diagnostic; buffers: end-of-multistep diagnostic; losses: last column is max per-step relative deviation; reload_logits: end-of-multistep diagnostic


All alignment matrix cases passed.
