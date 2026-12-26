#pragma once

namespace infini_train {

class Tensor;

namespace detail {

bool UseLayoutViews(const Tensor &tensor);

}  // namespace detail
}  // namespace infini_train
