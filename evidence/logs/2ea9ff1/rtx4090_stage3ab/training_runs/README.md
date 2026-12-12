# RTX 4090 training run logs for `2ea9ff1`

These are the unedited 20-step GPT-2 and 10-step Llama-3.2-1B logs from three alternating rounds on the RTX 4090. `fb1` forces the contiguous fallback; `fb0` enables the zero-copy path. The `r1`/`r2`/`r3` suffix identifies the round.

The reported steady-state step time is the mean of steps 2 through 20 for GPT-2, or steps 2 through 10 for Llama-3.2-1B, averaged across three rounds. Recomputed from these files:

| Model and dtype | `fb1` (ms/step) | `fb0` (ms/step) |
| --- | ---: | ---: |
| GPT-2 BF16 | 95.051 | 95.249 |
| GPT-2 FP32 | 129.526 | 143.998 |
| Llama-3.2-1B BF16 | 83.406 | 83.927 |

The FP32 GPT-2 step time regresses despite lower memory use. These logs document that tradeoff; they do not represent a new run on the current documentation-only PR commit.
