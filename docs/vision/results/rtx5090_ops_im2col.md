### Operator Forward/Backward Alignment (CUDA)

| Tensor / Check | Category | Shape | `max_abs` | `mean_abs` | `p50` | `p95` | `p99` | `max_abs` Tol | `rel_l2` | `rel_l2` Tol | Status | Note |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `adaptive_avgpool2d_1x1/grad_input` | `op_grad(cuda)` | `[2, 8, 4, 4]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `adaptive_avgpool2d_1x1/output` | `op_fwd(cuda)` | `[2, 8, 1, 1]` | `2.980e-08` | `8.033e-09` | `2.794e-09` | `2.980e-08` | `2.980e-08` | `1.0e-03` | `5.342e-08` | `1.0e-04` | PASS |  |
| `adaptive_avgpool2d_general_2x2/grad_input` | `op_grad(cuda)` | `[2, 4, 7, 7]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `adaptive_avgpool2d_general_2x2/output` | `op_fwd(cuda)` | `[2, 4, 2, 2]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `adaptive_avgpool2d_general_3x4/grad_input` | `op_grad(cuda)` | `[2, 4, 8, 10]` | `2.980e-08` | `1.589e-09` | `0.000e+00` | `1.490e-08` | `2.980e-08` | `—` | `4.836e-08` | `1.0e-03` | PASS |  |
| `adaptive_avgpool2d_general_3x4/output` | `op_fwd(cuda)` | `[2, 4, 3, 4]` | `2.980e-08` | `4.492e-09` | `0.000e+00` | `2.980e-08` | `2.980e-08` | `1.0e-03` | `3.545e-08` | `1.0e-04` | PASS |  |
| `add_residual_nchw/grad_input_a` | `op_grad(cuda)` | `[2, 8, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `add_residual_nchw/grad_input_b` | `op_grad(cuda)` | `[2, 8, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `add_residual_nchw/output` | `op_fwd(cuda)` | `[2, 8, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `bn2d_eval_mode/grad_bias` | `op_grad(cuda)` | `[8]` | `9.537e-07` | `5.364e-07` | `5.364e-07` | `8.702e-07` | `9.370e-07` | `—` | `1.052e-07` | `1.0e-03` | PASS |  |
| `bn2d_eval_mode/grad_input` | `op_grad(cuda)` | `[2, 8, 8, 8]` | `4.768e-07` | `3.238e-08` | `1.490e-08` | `1.192e-07` | `2.384e-07` | `—` | `1.016e-07` | `1.0e-03` | PASS |  |
| `bn2d_eval_mode/grad_weight` | `op_grad(cuda)` | `[8]` | `3.815e-06` | `1.341e-06` | `9.537e-07` | `3.147e-06` | `3.681e-06` | `—` | `1.504e-07` | `1.0e-03` | PASS |  |
| `bn2d_eval_mode/output` | `op_fwd(cuda)` | `[2, 8, 8, 8]` | `4.768e-07` | `7.172e-08` | `2.980e-08` | `2.384e-07` | `4.768e-07` | `1.0e-03` | `6.808e-08` | `1.0e-04` | PASS |  |
| `bn2d_eval_mode/running_mean_out` | `op_bn_stat(cuda)` | `[8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-05` | `0.000e+00` | `—` | PASS |  |
| `bn2d_eval_mode/running_var_out` | `op_bn_stat(cuda)` | `[8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-05` | `0.000e+00` | `—` | PASS |  |
| `bn2d_train_default/grad_bias` | `op_grad(cuda)` | `[8]` | `1.788e-06` | `8.792e-07` | `9.537e-07` | `1.663e-06` | `1.763e-06` | `—` | `1.427e-07` | `1.0e-03` | PASS |  |
| `bn2d_train_default/grad_input` | `op_grad(cuda)` | `[4, 8, 8, 8]` | `2.384e-07` | `1.349e-08` | `1.863e-09` | `5.960e-08` | `1.192e-07` | `—` | `6.307e-08` | `1.0e-03` | PASS |  |
| `bn2d_train_default/grad_weight` | `op_grad(cuda)` | `[8]` | `9.537e-07` | `5.215e-07` | `5.960e-07` | `9.537e-07` | `9.537e-07` | `—` | `9.844e-08` | `1.0e-03` | PASS |  |
| `bn2d_train_default/output` | `op_fwd(cuda)` | `[4, 8, 8, 8]` | `9.537e-07` | `5.697e-08` | `2.980e-08` | `2.384e-07` | `4.768e-07` | `1.0e-03` | `8.374e-08` | `1.0e-04` | PASS |  |
| `bn2d_train_default/running_mean_out` | `op_bn_stat(cuda)` | `[8]` | `3.725e-09` | `4.657e-10` | `0.000e+00` | `2.421e-09` | `3.465e-09` | `1.0e-05` | `2.489e-09` | `—` | PASS |  |
| `bn2d_train_default/running_var_out` | `op_bn_stat(cuda)` | `[8]` | `1.192e-07` | `3.725e-08` | `2.980e-08` | `9.835e-08` | `1.150e-07` | `1.0e-05` | `5.249e-08` | `—` | PASS |  |
| `bn2d_train_small_spatial_custom_eps_mom/grad_bias` | `op_grad(cuda)` | `[16]` | `9.537e-07` | `1.974e-07` | `1.192e-07` | `5.960e-07` | `8.821e-07` | `—` | `9.038e-08` | `1.0e-03` | PASS |  |
| `bn2d_train_small_spatial_custom_eps_mom/grad_input` | `op_grad(cuda)` | `[2, 16, 4, 4]` | `1.788e-07` | `1.579e-08` | `7.451e-09` | `5.960e-08` | `1.192e-07` | `—` | `7.821e-08` | `1.0e-03` | PASS |  |
| `bn2d_train_small_spatial_custom_eps_mom/grad_weight` | `op_grad(cuda)` | `[16]` | `4.768e-07` | `1.574e-07` | `8.941e-08` | `4.768e-07` | `4.768e-07` | `—` | `9.156e-08` | `1.0e-03` | PASS |  |
| `bn2d_train_small_spatial_custom_eps_mom/output` | `op_fwd(cuda)` | `[2, 16, 4, 4]` | `2.384e-07` | `3.804e-08` | `1.490e-08` | `1.192e-07` | `2.384e-07` | `1.0e-03` | `6.507e-08` | `1.0e-04` | PASS |  |
| `bn2d_train_small_spatial_custom_eps_mom/running_mean_out` | `op_bn_stat(cuda)` | `[16]` | `5.960e-08` | `1.624e-08` | `0.000e+00` | `5.960e-08` | `5.960e-08` | `1.0e-05` | `5.625e-08` | `—` | PASS |  |
| `bn2d_train_small_spatial_custom_eps_mom/running_var_out` | `op_bn_stat(cuda)` | `[16]` | `1.192e-07` | `2.235e-08` | `0.000e+00` | `7.451e-08` | `1.103e-07` | `1.0e-05` | `3.995e-08` | `—` | PASS |  |
| `conv2d_depthwise_s1p1_nobias/grad_input` | `op_grad(cuda)` | `[2, 16, 16, 16]` | `2.384e-07` | `1.154e-08` | `0.000e+00` | `5.960e-08` | `5.960e-08` | `—` | `6.087e-08` | `1.0e-03` | PASS |  |
| `conv2d_depthwise_s1p1_nobias/grad_weight` | `op_grad(cuda)` | `[16, 1, 3, 3]` | `1.335e-05` | `2.479e-06` | `1.907e-06` | `6.127e-06` | `1.144e-05` | `—` | `2.955e-07` | `1.0e-03` | PASS |  |
| `conv2d_depthwise_s1p1_nobias/output` | `op_fwd(cuda)` | `[2, 16, 16, 16]` | `2.384e-07` | `2.053e-08` | `0.000e+00` | `1.192e-07` | `1.192e-07` | `1.0e-03` | `5.669e-08` | `1.0e-04` | PASS |  |
| `conv2d_depthwise_s2p1_bias/grad_bias` | `op_grad(cuda)` | `[16]` | `9.537e-07` | `4.694e-07` | `4.768e-07` | `9.537e-07` | `9.537e-07` | `—` | `1.169e-07` | `1.0e-03` | PASS |  |
| `conv2d_depthwise_s2p1_bias/grad_input` | `op_grad(cuda)` | `[2, 16, 16, 16]` | `8.941e-08` | `1.949e-09` | `0.000e+00` | `1.490e-08` | `2.980e-08` | `—` | `3.652e-08` | `1.0e-03` | PASS |  |
| `conv2d_depthwise_s2p1_bias/grad_weight` | `op_grad(cuda)` | `[16, 1, 3, 3]` | `2.861e-06` | `6.242e-07` | `4.768e-07` | `1.907e-06` | `1.907e-06` | `—` | `1.456e-07` | `1.0e-03` | PASS |  |
| `conv2d_depthwise_s2p1_bias/output` | `op_fwd(cuda)` | `[2, 16, 8, 8]` | `3.576e-07` | `3.545e-08` | `1.676e-08` | `1.192e-07` | `2.384e-07` | `1.0e-03` | `7.805e-08` | `1.0e-04` | PASS |  |
| `conv2d_grouped_g2_k3s1p1_bias/grad_bias` | `op_grad(cuda)` | `[12]` | `9.537e-07` | `4.172e-07` | `3.576e-07` | `9.537e-07` | `9.537e-07` | `—` | `9.175e-08` | `1.0e-03` | PASS |  |
| `conv2d_grouped_g2_k3s1p1_bias/grad_input` | `op_grad(cuda)` | `[2, 8, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `conv2d_grouped_g2_k3s1p1_bias/grad_weight` | `op_grad(cuda)` | `[12, 4, 3, 3]` | `3.815e-06` | `4.249e-07` | `3.576e-07` | `9.537e-07` | `1.907e-06` | `—` | `1.100e-07` | `1.0e-03` | PASS |  |
| `conv2d_grouped_g2_k3s1p1_bias/output` | `op_fwd(cuda)` | `[2, 12, 8, 8]` | `9.537e-07` | `1.088e-07` | `5.960e-08` | `3.576e-07` | `4.768e-07` | `1.0e-03` | `1.165e-07` | `1.0e-04` | PASS |  |
| `conv2d_pointwise_k1s1p0_nobias/grad_input` | `op_grad(cuda)` | `[2, 16, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `conv2d_pointwise_k1s1p0_nobias/grad_weight` | `op_grad(cuda)` | `[32, 16, 1, 1]` | `3.815e-06` | `6.192e-07` | `4.768e-07` | `1.907e-06` | `2.609e-06` | `—` | `1.399e-07` | `1.0e-03` | PASS |  |
| `conv2d_pointwise_k1s1p0_nobias/output` | `op_fwd(cuda)` | `[2, 32, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `conv2d_std_k3s1p1_nobias/grad_input` | `op_grad(cuda)` | `[2, 3, 16, 16]` | `1.669e-06` | `1.148e-07` | `8.941e-08` | `3.576e-07` | `4.768e-07` | `—` | `1.604e-07` | `1.0e-03` | PASS |  |
| `conv2d_std_k3s1p1_nobias/grad_weight` | `op_grad(cuda)` | `[8, 3, 3, 3]` | `9.537e-06` | `2.252e-06` | `1.907e-06` | `6.318e-06` | `8.565e-06` | `—` | `2.965e-07` | `1.0e-03` | PASS |  |
| `conv2d_std_k3s1p1_nobias/output` | `op_fwd(cuda)` | `[2, 8, 16, 16]` | `7.153e-07` | `9.206e-08` | `5.960e-08` | `2.384e-07` | `4.768e-07` | `1.0e-03` | `1.093e-07` | `1.0e-04` | PASS |  |
| `conv2d_std_k3s2p1_bias/grad_bias` | `op_grad(cuda)` | `[16]` | `2.861e-06` | `9.071e-07` | `8.345e-07` | `2.503e-06` | `2.789e-06` | `—` | `1.672e-07` | `1.0e-03` | PASS |  |
| `conv2d_std_k3s2p1_bias/grad_input` | `op_grad(cuda)` | `[2, 8, 16, 16]` | `7.153e-07` | `2.470e-08` | `0.000e+00` | `1.192e-07` | `2.384e-07` | `—` | `8.368e-08` | `1.0e-03` | PASS |  |
| `conv2d_std_k3s2p1_bias/grad_weight` | `op_grad(cuda)` | `[16, 8, 3, 3]` | `5.722e-06` | `8.070e-07` | `4.843e-07` | `2.384e-06` | `3.338e-06` | `—` | `2.140e-07` | `1.0e-03` | PASS |  |
| `conv2d_std_k3s2p1_bias/output` | `op_fwd(cuda)` | `[2, 16, 8, 8]` | `2.146e-06` | `2.420e-07` | `2.086e-07` | `7.153e-07` | `9.537e-07` | `1.0e-03` | `1.706e-07` | `1.0e-04` | PASS |  |
| `flatten_1x1/grad_input` | `op_grad(cuda)` | `[4, 16, 1, 1]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `flatten_1x1/output` | `op_fwd(cuda)` | `[4, 16]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `flatten_nchw/grad_input` | `op_grad(cuda)` | `[2, 4, 3, 3]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `flatten_nchw/output` | `op_fwd(cuda)` | `[2, 36]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `maxpool2d_k2s2p0/grad_input` | `op_grad(cuda)` | `[2, 4, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `maxpool2d_k2s2p0/output` | `op_fwd(cuda)` | `[2, 4, 4, 4]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `maxpool2d_k3s2p1/grad_input` | `op_grad(cuda)` | `[2, 4, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `maxpool2d_k3s2p1/output` | `op_fwd(cuda)` | `[2, 4, 4, 4]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `relu6_nchw/grad_input` | `op_grad(cuda)` | `[2, 4, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `relu6_nchw/output` | `op_fwd(cuda)` | `[2, 4, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |
| `relu_nchw/grad_input` | `op_grad(cuda)` | `[2, 4, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `—` | `0.000e+00` | `1.0e-03` | PASS |  |
| `relu_nchw/output` | `op_fwd(cuda)` | `[2, 4, 8, 8]` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.0e-03` | `0.000e+00` | `1.0e-04` | PASS |  |

**Summary**: `60 / 60` checks passed.
