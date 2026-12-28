#pragma once

namespace infini_train::autograd {
// A composed operation must remain visible to saved-tensor hooks and
// checkpoint observers. Both stacks are local to the calling thread.
bool HasTensorObservers();
}  // namespace infini_train::autograd
