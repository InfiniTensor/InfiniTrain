#pragma once

#include <functional>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::utils::checkpoint {

using CheckpointForwardFn = std::function<std::vector<std::shared_ptr<Tensor>>(
    const std::vector<std::shared_ptr<Tensor>> &)>;

// preserve_rng_state=true captures and replays the CPU global mt19937 state
// for recomputation. CUDA RNG states and the USE_OMP thread-local generators
// used by nn::init are not covered; see include/rng.h.
std::vector<std::shared_ptr<Tensor>> Checkpoint(
    const CheckpointForwardFn &forward_fn,
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    bool use_reentrant = false, bool preserve_rng_state = false,
    bool determinism_check = true, bool early_stop = true);

}  // namespace infini_train::utils::checkpoint
