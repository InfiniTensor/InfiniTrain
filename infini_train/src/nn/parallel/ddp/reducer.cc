#include "infini_train/include/nn/parallel/ddp/reducer.h"

#include <algorithm>
#include <mutex>
#include <numeric>
#include <ostream>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn::parallel {
namespace {
void CopyGradToBucket(const std::shared_ptr<Tensor> &grad,
                      const std::shared_ptr<Tensor> &flat,
                      size_t dst_elem_offset) {
  CHECK(grad && flat);
  const size_t element_size_in_bytes = kDataTypeToSize.at(grad->Dtype());
  const size_t bytes = grad->NumElements() * element_size_in_bytes;
  char *dst = static_cast<char *>(flat->DataPtr()) +
              dst_elem_offset * element_size_in_bytes;
  const void *src = grad->DataPtr();

  auto dev = grad->GetDevice();

  core::DeviceGuard guard(dev);
  auto impl = core::GetDeviceGuardImpl(dev.type());
  impl->MemcpyAsync(dst, src, bytes, core::MemcpyKind::kD2D,
                    impl->GetStream(dev));
}

void CopyBucketToGrad(const std::shared_ptr<Tensor> &flat,
                      const std::shared_ptr<Tensor> &grad,
                      size_t src_elem_offset) {
  CHECK(grad && flat);
  const size_t element_size_in_bytes = kDataTypeToSize.at(grad->Dtype());
  const size_t bytes = grad->NumElements() * element_size_in_bytes;
  const char *src = static_cast<const char *>(flat->DataPtr()) +
                    src_elem_offset * element_size_in_bytes;
  void *dst = grad->DataPtr();

  auto dev = grad->GetDevice();

  core::DeviceGuard guard(dev);
  auto impl = core::GetDeviceGuardImpl(dev.type());
  impl->MemcpyAsync(dst, src, bytes, core::MemcpyKind::kD2D,
                    impl->GetStream(dev));
}

std::shared_ptr<Tensor> MakeGradView(const std::shared_ptr<Tensor> &contents,
                                     size_t offset_elems,
                                     const std::vector<int64_t> &dims) {
  // Return a view of contents (same chunk of memory)
  auto view = std::make_shared<Tensor>(
      *contents, offset_elems * kDataTypeToSize.at(contents->Dtype()), dims);
  return view;
}
}  // namespace

const std::vector<std::shared_ptr<Tensor>> &GradBucket::tensors() const {
  return tensors_;
}

std::vector<std::vector<size_t>> ComputeBucketAssignmentBySize(
    const std::vector<std::shared_ptr<Tensor>> &tensors,
    const std::vector<size_t> &bucket_size_limits,
    const std::vector<size_t> &tensor_indices) {
  CHECK(!tensors.empty());
  CHECK(!bucket_size_limits.empty());
  // By default, tensors are bucketed in reverse order, closer to the order that
  // grad goes ready in backward
  auto ReverseOrder = [](size_t n) {
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::reverse(idx.begin(), idx.end());
    return idx;
  };
  std::vector<size_t> order =
      tensor_indices.empty() ? ReverseOrder(tensors.size()) : tensor_indices;

  // Group tensors by device/dtype, make sure that device and dtype is the same
  // in a single bucket
  struct Key {
    int dev;
    DataType dtype;
    bool operator==(const Key &o) const {
      return dev == o.dev && dtype == o.dtype;
    }
  };
  struct KeyHash {
    size_t operator()(const Key &k) const {
      return (std::hash<int>()(k.dev) << 1) ^
             std::hash<int>()(static_cast<int>(k.dtype));
    }
  };

  // Maintain the current state of each bucket
  struct State {
    std::vector<size_t> current_tensors;  // Indices of tensors in the bucket
    size_t current_bytes = 0;             // Total bytes used by the bucket
    size_t limit_idx = 0;  // The index of bucket_size_limits used by the bucket
  };

  std::unordered_map<Key, State, KeyHash> states;
  std::vector<Key> key_order;

  std::vector<std::vector<size_t>> buckets_all;
  buckets_all.reserve(tensors.size());

  auto FlushCurrentBucket = [&](State &s) {
    if (!s.current_tensors.empty()) {
      buckets_all.push_back(std::move(s.current_tensors));
      s.current_tensors.clear();
      s.current_bytes = 0;
      // Iterate along bucket_size_limits till the last one everytime a bucket
      // is completed
      if (s.limit_idx + 1 < bucket_size_limits.size()) {
        ++s.limit_idx;
      }
    }
  };

  for (size_t idx_in_order : order) {
    CHECK_LT(idx_in_order, tensors.size());
    const auto &tensor = tensors[idx_in_order];
    CHECK(tensor);

    const Key k = Key{tensors[idx_in_order]->GetDevice().index(),
                      tensors[idx_in_order]->Dtype()};
    auto it = states.find(k);
    if (it == states.end()) {
      it = states.emplace(k, State{}).first;
      key_order.push_back(k);
    }
    auto &state = it->second;

    const size_t element_size_in_bytes = kDataTypeToSize.at(tensor->Dtype());
    const size_t bytes = tensor->NumElements() * element_size_in_bytes;
    const size_t cap = bucket_size_limits[state.limit_idx];

    // Assign current tensor to current bucket first
    state.current_tensors.push_back(idx_in_order);
    state.current_bytes += bytes;

    // If current bucket is out of capacity, then flush and move on to the next
    // bucket
    if (state.current_bytes >= cap) {
      FlushCurrentBucket(state);
    }
  }

  // Flush the last bucket of each group manually
  for (auto &key : key_order) {
    FlushCurrentBucket(states[key]);
  }

  return buckets_all;
}

Reducer::Reducer(std::vector<std::shared_ptr<Tensor>> parameters,
                 std::vector<std::vector<size_t>> bucket_indices,
                 const DistributedDataParallelConfig ddp_config,
                 const ProcessGroup *process_group,
                 float gradient_scaling_factor)
    : params_(std::move(parameters)),
      ddp_config_(ddp_config),
      process_group_(process_group),
      gradient_scaling_factor_(gradient_scaling_factor) {
  CHECK(process_group_) << "Reducer requires a non-trivial parameter "
                           "synchronization process group.";
  BuildBuckets(bucket_indices);
  ready_seen_this_iter_.assign(params_.size(), 0);
}

void Reducer::InitializeBuckets(
    const std::vector<std::vector<size_t>> &bucket_indices) {
  buckets_.clear();
  locators_.clear();
  next_bucket_ = 0;
  BuildBuckets(bucket_indices);
}

void Reducer::InitializeBucketViews(Bucket &bucket) {
  bucket.bucket_views_in.clear();
  bucket.bucket_views_out.clear();
  bucket.bucket_views_in.reserve(bucket.variables.size());
  bucket.bucket_views_out.reserve(bucket.variables.size());

  for (size_t i = 0; i < bucket.variables.size(); ++i) {
    const auto &v = bucket.variables[i];
    const size_t offset_elems = bucket.offsets[i];
    auto view_in = MakeGradView(bucket.contents, offset_elems, v->Dims());
    bucket.bucket_views_in.push_back(view_in);
  }
  // Set (out == in) by default when all grads are dense
  bucket.bucket_views_out = bucket.bucket_views_in;
}

void Reducer::BuildBuckets(
    const std::vector<std::vector<size_t>> &bucket_indices) {
  locators_.resize(params_.size());
  buckets_.clear();
  buckets_.reserve(bucket_indices.size());

  for (size_t bucket_idx = 0; bucket_idx < bucket_indices.size();
       ++bucket_idx) {
    Bucket bucket;

    CHECK(!bucket_indices[bucket_idx].empty());
    const auto &first_param = params_[bucket_indices[bucket_idx][0]];
    bucket.dtype = first_param->Dtype();

    size_t total_elems = 0;

    for (auto param_idx : bucket_indices[bucket_idx]) {
      const auto &param = params_.at(param_idx);
      CHECK(param);
      CHECK(param->GetDevice() == first_param->GetDevice())
          << "Bucket cannot span devices";
      CHECK(param->Dtype() == first_param->Dtype())
          << "Bucket cannot span dtypes";

      bucket.variables.push_back(param);
      bucket.offsets.push_back(total_elems);
      bucket.lengths.push_back(param->NumElements());
      total_elems += param->NumElements();

      locators_[param_idx] = {bucket_idx, bucket.variables.size() - 1};
    }

    // Assgin 1D (flat) contents
    auto dev = bucket.variables.front()->GetDevice();
    bucket.contents = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(total_elems)}, bucket.dtype,
        dev);
    bucket.pending = bucket.variables.size();

    bucket.variable_indices = bucket_indices[bucket_idx];
    bucket.deferred_flags.assign(bucket.variables.size(), 0);
    bucket.pack_args = {};
    InitializeBucketViews(bucket);
    buckets_.push_back(std::move(bucket));
  }
}

void Reducer::RebuildBuckets() {
  // NOTE(zbl): Assume mutex is on when entering this function
  // If no order is recorded then skip the rebuild
  if (grad_ready_order_indices_.empty()) {
    return;
  }

  // full_order = real ready order + missing index
  std::vector<uint8_t> seen(params_.size(), 0);
  for (auto idx : grad_ready_order_indices_) {
    if (idx < params_.size()) {
      seen[idx] = 1;
    }
  }
  std::vector<size_t> full_order = grad_ready_order_indices_;
  full_order.reserve(params_.size());
  for (size_t i = 0; i < params_.size(); ++i) {
    if (!seen[i]) {
      full_order.push_back(i);
    }
  }

  const size_t first_cap_bytes = ddp_config_.first_bucket_cap_mb * kBytesPerMB;
  const size_t normal_cap_bytes =
      ddp_config_.normal_bucket_cap_mb * kBytesPerMB;
  std::vector<size_t> bucket_size_limits = {first_cap_bytes, normal_cap_bytes};
  // Keep the parameter vector in its original index space and pass the ready
  // order as the permutation. Reordering the vector and then applying the same
  // permutation a second time estimates bucket sizes from the wrong tensors,
  // which can produce poorly balanced buckets and reduce communication overlap.
  auto new_bucket_indices =
      ComputeBucketAssignmentBySize(params_, bucket_size_limits, full_order);

  InitializeBuckets(new_bucket_indices);
}

std::vector<std::vector<std::shared_ptr<Tensor>>> Reducer::GetBucketTensors()
    const {
  std::lock_guard<std::mutex> g(mutex_);
  std::vector<std::vector<std::shared_ptr<Tensor>>> out;
  out.reserve(buckets_.size());
  for (auto const &b : buckets_) {
    out.push_back({b.contents});
  }
  return out;
}

void Reducer::RegisterCommHook(
    std::shared_ptr<autograd::PostAccumulateGradHook> hook) {
  std::lock_guard<std::mutex> g(mutex_);
  comm_hook_ = std::move(hook);
}

void Reducer::PrepareForBackward() {
  std::lock_guard<std::mutex> g(mutex_);
  buckets_finished_.store(0, std::memory_order_relaxed);

  if (need_rebuild_ && !has_rebuilt_bucket_) {
    RebuildBuckets();
    has_rebuilt_bucket_ = true;
    need_rebuild_ = false;
  }
  next_bucket_ = 0;
  grad_ready_order_indices_.clear();
  ready_seen_this_iter_.assign(params_.size(), 0);

  for (auto &bucket : buckets_) {
    bucket.pending = bucket.variables.size();
    bucket.use_deferred_pack = false;
    bucket.deferred_flags.assign(bucket.variables.size(), 0);
    bucket.pack_args = {};
    if (!ddp_config_.gradient_as_bucket_view) {
      continue;
    }
    // Batch fresh gradient outputs into the flat bucket with one kernel launch
    // instead of one D2D copy per parameter. Only CUDA buckets small enough to
    // pass all source descriptors by value use this path; other devices and
    // oversized buckets keep the per-parameter copy strategy.
    const bool defer_eligible =
        bucket.contents->GetDevice().type() == Device::DeviceType::kCUDA &&
        bucket.variables.size() <=
            static_cast<size_t>(kernels::kMaxPackGradParams);
    bucket.use_deferred_pack = defer_eligible;
    for (size_t i = 0; i < bucket.variables.size(); ++i) {
      // Tie each param.grad to slice of contents.
      const auto &param = bucket.variables[i];
      auto view = bucket.bucket_views_in[i];
      auto grad = param->grad();
      if (!grad) {
        if (defer_eligible) {
          // Leave grad null so AccumulateGrad aliases the freshly computed
          // gradient output without a copy; MarkVariableReadyDense gathers all
          // such outputs into the bucket when the bucket becomes ready.
          bucket.deferred_flags[i] = 1;
        } else {
          // In this case, ZeroGrad(set_to_none=true) leaves grad null.
          // Bucket view may contain stale data, so we must overwrite it on
          // next backward.
          param->MarkGradOverwriteOnNextAccum();
          param->set_grad(view);
        }
      } else if (grad.get() != view.get()) {
        // Buckets might be rebuilt between micro-batches when grad
        // accumulation is on. In this case, the old grad may point to a
        // diffrent previous bucket view, the new bucket view should
        // continue accumulating from the same value left in old bucket view
        // on next backward.
        view->CopyFrom(grad);
        param->set_grad(view);
      }
    }
  }
}

void Reducer::SetIsLastMicrobatch(bool is_last_microbatch) {
  std::lock_guard<std::mutex> lock(mutex_);
  is_last_microbatch_ = is_last_microbatch;
}

void Reducer::AttachHooksToParameters() {
  for (size_t param_idx = 0; param_idx < params_.size(); ++param_idx) {
    class BucketHook final : public autograd::PostAccumulateGradHook {
     public:
      BucketHook(std::weak_ptr<Reducer> reducer, size_t var_index)
          : reducer_(std::move(reducer)), var_index_(var_index) {}

      void operator()(const std::shared_ptr<Tensor> &grad) override {
        if (auto r = reducer_.lock()) {
          r->MarkVariableReadyDense(var_index_, grad);
        }
      }

     private:
      std::weak_ptr<Reducer> reducer_;
      size_t var_index_;
    };

    if (!params_[param_idx]->requires_grad()) {
      continue;
    }
    auto hook = std::make_unique<BucketHook>(weak_from_this(), param_idx);
    params_[param_idx]->RegisterPostAccumulateGradHook(std::move(hook));
  }
}

void Reducer::MarkVariableReadyDense(size_t variable_index,
                                     const std::shared_ptr<Tensor> &grad) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!is_last_microbatch_) {
    return;
  }

  const auto loc = locators_.at(variable_index);
  auto &bucket = buckets_.at(loc.bucket_index);

  // Record real order of bucket being ready
  if (!has_rebuilt_bucket_ && !ready_seen_this_iter_[variable_index]) {
    grad_ready_order_indices_.push_back(variable_index);
    ready_seen_this_iter_[variable_index] = 1;
  }

  if (!ddp_config_.gradient_as_bucket_view) {
    auto param_grad = bucket.variables[loc.intra_bucket_index]->grad();
    CHECK(param_grad && param_grad->Dtype() == bucket.dtype &&
          param_grad->GetDevice() == bucket.contents->GetDevice());
    CopyGradToBucket(param_grad, bucket.contents,
                     bucket.offsets[loc.intra_bucket_index]);
  } else if (bucket.use_deferred_pack &&
             bucket.deferred_flags[loc.intra_bucket_index] != 0) {
    CHECK(grad && grad->DataPtr() != nullptr);
    CHECK(grad->Dtype() == bucket.dtype);
    const int64_t element_size =
        static_cast<int64_t>(kDataTypeToSize.at(bucket.dtype));
    const int64_t bytes =
        static_cast<int64_t>(bucket.lengths[loc.intra_bucket_index]) *
        element_size;
    if (bytes > 0) {
      CHECK_LT(bucket.pack_args.num_params, kernels::kMaxPackGradParams);
      auto &entry = bucket.pack_args.params[bucket.pack_args.num_params];
      entry.src = grad->DataPtr();
      entry.dst_offset =
          static_cast<int64_t>(bucket.offsets[loc.intra_bucket_index]) *
          element_size;
      entry.bytes = bytes;
      entry.block_prefix = bucket.pack_args.total_blocks;
      bucket.pack_args.total_blocks +=
          (bytes + kernels::kPackGradBlockBytes - 1) /
          kernels::kPackGradBlockBytes;
      ++bucket.pack_args.num_params;
    }
  }

  CHECK(bucket.pending > 0);
  bucket.pending -= 1;

  bool should_launch_next = (bucket.pending == 0);

  if (should_launch_next) {
    if (bucket.use_deferred_pack) {
      if (bucket.pack_args.num_params > 0) {
        auto kernel = Dispatcher::Instance().GetKernel(
            {bucket.contents->GetDevice().type(), "PackGrads"});
        kernel.Call<void>(bucket.contents, bucket.pack_args);
      }
      // Release the per-parameter gradient outputs only after the gather
      // kernel has been enqueued, then expose the reduced bucket slices to the
      // optimizer through the usual gradient views.
      for (size_t i = 0; i < bucket.variables.size(); ++i) {
        if (bucket.deferred_flags[i] != 0) {
          bucket.variables[i]->set_grad(bucket.bucket_views_in[i]);
        }
      }
    }
    MarkBucketReady(loc.bucket_index);
  }

  // Release mutex
  lock.unlock();

  if (all_buckets_ready_this_iter_) {
    FinalizeBackward();
  }
}

void Reducer::MarkBucketReady(size_t bucket_index) {
  // NOTE(zbl): Assume mutex is on when entering this function
  if (bucket_index > next_bucket_) {
    // Only when bucket_index == next_bucket_ will we launch all-reduce
    // bucket_index > next_bucket_ means that there are still buckets before
    // that are not ready
    return;
  }
  // From next_bucket_, launch ready buckets(pending==0) in turn
  while (next_bucket_ < buckets_.size() &&
         buckets_[next_bucket_].pending == 0) {
    FinalizeBucketDense(next_bucket_);
    ++next_bucket_;
  }

  // If all buckets are ready
  if (next_bucket_ == buckets_.size()) {
    // Mark that it's time to finalize backward
    all_buckets_ready_this_iter_ = true;

    // Try to rebuild them in real order in the first round
    if (!has_rebuilt_bucket_ && !grad_ready_order_indices_.empty()) {
      need_rebuild_ = true;
    }
  }
}

void Reducer::FinalizeBucketDense(size_t bucket_index) {
  // NOTE(zbl): Assume mutex is on when entering this function
  auto &bucket = buckets_.at(bucket_index);
  if (gradient_scaling_factor_ != 1.f) {
    auto kernel = Dispatcher::Instance().GetKernel(
        {bucket.contents->GetDevice().type(), "AccumulateGrad"});
    kernel.Call<void>(bucket.contents, gradient_scaling_factor_ - 1.f,
                      bucket.contents);
  }
  if (comm_hook_) {
    std::vector<std::shared_ptr<Tensor>> bucket_view{bucket.contents};
    // NOTE(zbl): Custom hook should do in-place operations
    //            e.g. comm_hook_(GradBucket{bucket_view})[0];
    // FIXME(zbl): support custom hook later
    LOG(FATAL) << "Custom hook is not supported now";
  } else {
    const auto reduce_op = ddp_config_.average_in_collective
                               ? comm::ReduceOpType::kAvg
                               : comm::ReduceOpType::kSum;
    bucket.work = process_group_->AllReduce(bucket.contents, reduce_op, true);
  }
}

void Reducer::FinalizeBackward() {
  // NOTE(zbl): Assume mutex is off when entering this function
  // Collect all works with mutex on
  std::vector<std::shared_ptr<Work>> works;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &bucket : buckets_) {
      if (bucket.work) {
        works.push_back(bucket.work);
      }
    }
  }

  // Wait for works to be done with mutex off
  // Note(zbl): Use non-blocking stream wait instead of sync on host
  for (auto &work : works) {
    work->WaitNonBlocking();
  }

  // Write grad back and reset with mutex on
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &bucket : buckets_) {
      if (!bucket.work) {
        continue;
      }
      if (!ddp_config_.gradient_as_bucket_view) {
        for (size_t i = 0; i < bucket.variables.size(); ++i) {
          // NOTE(zbl): For better performance, try to directly assgin bucket
          // slice to grad instead of copying
          //            i.e.
          //            bucket.variables[i]->set_grad(bucket.bucket_views_in[i]);
          CopyBucketToGrad(bucket.contents, bucket.variables[i]->grad(),
                           bucket.offsets[i]);
        }
      }
      bucket.work.reset();
    }
    all_buckets_ready_this_iter_ = false;
  }
}
}  // namespace infini_train::nn::parallel
