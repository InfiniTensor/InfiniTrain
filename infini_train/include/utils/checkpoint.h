#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "infini_train/include/layout_dispatch.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::utils::checkpoint {

using CheckpointForwardFn = std::function<std::vector<std::shared_ptr<Tensor>>(
    const std::vector<std::shared_ptr<Tensor>> &)>;

// Shared views need reentrant checkpointing to retain saved tensor versions.
// RNG state preservation is not implemented. Random ops such as Dropout cannot
// be replayed consistently; preserve_rng_state=true is rejected.
std::vector<std::shared_ptr<Tensor>> Checkpoint(
    const CheckpointForwardFn &forward_fn,
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    bool use_reentrant = CurrentLayoutOptions().shared_views,
    bool preserve_rng_state = false, bool determinism_check = true,
    bool early_stop = true);

}  // namespace infini_train::utils::checkpoint
