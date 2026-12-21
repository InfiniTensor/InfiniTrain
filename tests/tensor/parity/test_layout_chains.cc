#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/tensor/parity/parity_test_utils.h"
#include "tests/tensor/parity/tensor_reference.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::test {
namespace {
using parity::CompareReference;
using parity::MakeHostTensor;
using parity::MakeInput;

enum class LayoutOp {
  kPermute,
  kTranspose,
  kSlice,
  kNarrow,
  kUnsqueeze,
  kSqueeze,
  kExpand,
  kView,
  kReshape,
  kFlatten,
  kChunk,
};

struct LayoutStep {
  LayoutOp op;
  std::vector<int64_t> args;
};

struct LayoutContractRow {
  std::vector<int64_t> base_dims;
  std::vector<LayoutStep> steps;
  std::vector<int64_t> expected_dims;
  std::vector<int64_t> expected_strides;
  size_t expected_offset;
  bool expected_contiguous;
  bool expected_aliases;
  bool expect_throw;
};

// Independent host layout and origin-index simulator (does not call
// infini_train::layout helpers) for verifying strides, offsets, values & grads.
struct HostLayoutRef {
  std::shared_ptr<std::vector<float>> storage;
  std::shared_ptr<std::vector<size_t>> origins;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  size_t offset = 0;
  int storage_id = 0;

  static size_t CountElements(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }

  static std::vector<int64_t> RowMajorStrides(
      const std::vector<int64_t>& shape) {
    std::vector<int64_t> out(shape.size(), 1);
    int64_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
      out[i] = acc;
      acc *= std::max<int64_t>(shape[i], 1);
    }
    return out;
  }

  static int64_t NormAxis(int64_t axis, size_t rank) {
    if (axis < 0) axis += static_cast<int64_t>(rank);
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
      throw std::out_of_range("axis");
    }
    return axis;
  }

  size_t PhysicalIndex(size_t linear) const {
    size_t phys = offset;
    for (size_t d = dims.size(); d-- > 0;) {
      const auto extent = static_cast<size_t>(dims[d]);
      phys += (linear % extent) * static_cast<size_t>(strides[d]);
      linear /= extent;
    }
    return phys;
  }

  bool IsContiguous() const {
    const size_t n = CountElements(dims);
    if (n == 0) return true;
    int64_t expected = 1;
    for (size_t d = dims.size(); d-- > 0;) {
      if (dims[d] > 1 && strides[d] != expected) return false;
      expected *= std::max<int64_t>(dims[d], 1);
    }
    return true;
  }

  static std::vector<int64_t> ResolveViewShape(std::vector<int64_t> req,
                                               size_t numel) {
    int infer = -1;
    size_t known = 1;
    for (size_t i = 0; i < req.size(); ++i) {
      if (req[i] == -1) {
        if (infer != -1) throw std::invalid_argument("multiple -1");
        infer = static_cast<int>(i);
      } else {
        known *= static_cast<size_t>(req[i]);
      }
    }
    if (infer >= 0) {
      if (known == 0 || numel % known != 0) {
        throw std::invalid_argument("invalid inferred shape");
      }
      req[infer] = static_cast<int64_t>(numel / known);
    } else if (known != numel) {
      throw std::invalid_argument("numel mismatch");
    }
    return req;
  }

  bool ComputeViewStrides(const std::vector<int64_t>& target,
                          std::vector<int64_t>& out_strides) const {
    const size_t n = CountElements(dims);
    if (n == 0 || dims.empty()) {
      out_strides = (dims == target) ? strides : RowMajorStrides(target);
      return true;
    }
    out_strides.resize(target.size());
    int64_t vd = static_cast<int64_t>(target.size()) - 1;
    int64_t chunk_stride = strides.back();
    int64_t tn = 1;
    int64_t vn = 1;
    for (int64_t d = static_cast<int64_t>(dims.size()) - 1; d >= 0; --d) {
      tn *= dims[d];
      if (d == 0 || (dims[d - 1] != 1 && strides[d - 1] != tn * chunk_stride)) {
        while (vd >= 0 && (vn < tn || target[vd] == 1)) {
          out_strides[vd] = vn * chunk_stride;
          vn *= target[vd--];
        }
        if (vn != tn) return false;
        if (d > 0) {
          chunk_stride = strides[d - 1];
          tn = 1;
          vn = 1;
        }
      }
    }
    return vd == -1;
  }

  HostLayoutRef MaterializeIfNeeded() const {
    if (IsContiguous()) return *this;
    const size_t n = CountElements(dims);
    HostLayoutRef copy;
    copy.storage = std::make_shared<std::vector<float>>(n);
    copy.origins = std::make_shared<std::vector<size_t>>(n);
    for (size_t i = 0; i < n; ++i) {
      const size_t phys = PhysicalIndex(i);
      (*copy.storage)[i] = (*storage)[phys];
      (*copy.origins)[i] = (*origins)[phys];
    }
    copy.dims = dims;
    copy.strides = RowMajorStrides(dims);
    copy.offset = 0;
    copy.storage_id = storage_id + 1;
    return copy;
  }

  HostLayoutRef Apply(const LayoutStep& step) const {
    HostLayoutRef next = *this;
    switch (step.op) {
      case LayoutOp::kPermute: {
        next.dims.resize(step.args.size());
        next.strides.resize(step.args.size());
        for (size_t i = 0; i < step.args.size(); ++i) {
          const auto ax = NormAxis(step.args[i], dims.size());
          next.dims[i] = dims[ax];
          next.strides[i] = strides[ax];
        }
        return next;
      }
      case LayoutOp::kTranspose: {
        if (dims.empty()) {
          NormAxis(step.args[0], 1);
          NormAxis(step.args[1], 1);
          return next;
        }
        const auto a = NormAxis(step.args[0], dims.size());
        const auto b = NormAxis(step.args[1], dims.size());
        std::swap(next.dims[a], next.dims[b]);
        std::swap(next.strides[a], next.strides[b]);
        return next;
      }
      case LayoutOp::kSlice: {
        const auto dim = NormAxis(step.args[0], dims.size());
        const int64_t step_sz = step.args[3];
        int64_t start =
            step.args[1] < 0 ? step.args[1] + dims[dim] : step.args[1];
        int64_t end =
            step.args[2] < 0 ? step.args[2] + dims[dim] : step.args[2];
        start = std::clamp<int64_t>(start, 0, dims[dim]);
        end = std::clamp<int64_t>(end, 0, dims[dim]);
        next.dims[dim] = end > start ? 1 + (end - start - 1) / step_sz : 0;
        // PyTorch retains the logical offset even when a slice is empty.
        next.offset = offset + static_cast<size_t>(start) * strides[dim];
        next.strides[dim] *= step_sz;
        return next;
      }
      case LayoutOp::kNarrow: {
        const auto dim = NormAxis(step.args[0], dims.size());
        const int64_t start =
            step.args[1] < 0 ? step.args[1] + dims[dim] : step.args[1];
        const int64_t len = step.args[2];
        return Apply({LayoutOp::kSlice, {dim, start, start + len, 1}});
      }
      case LayoutOp::kUnsqueeze: {
        const auto dim = NormAxis(step.args[0], dims.size() + 1);
        int64_t ins_stride = 1;
        if (static_cast<size_t>(dim) < dims.size()) {
          ins_stride = dims[dim] * strides[dim];
        }
        next.dims.insert(next.dims.begin() + dim, 1);
        next.strides.insert(next.strides.begin() + dim, ins_stride);
        return next;
      }
      case LayoutOp::kSqueeze: {
        if (dims.empty()) {
          NormAxis(step.args[0], 1);
          return next;
        }
        const auto dim = NormAxis(step.args[0], dims.size());
        if (dims[dim] == 1) {
          next.dims.erase(next.dims.begin() + dim);
          next.strides.erase(next.strides.begin() + dim);
        }
        return next;
      }
      case LayoutOp::kExpand: {
        const size_t pad = step.args.size() - dims.size();
        next.dims = step.args;
        next.strides.assign(step.args.size(), 0);
        for (size_t d = step.args.size(); d-- > 0;) {
          const int64_t old = d < pad ? 1 : dims[d - pad];
          if (next.dims[d] == -1 && d >= pad) next.dims[d] = old;
          if (d >= pad && old == next.dims[d]) {
            next.strides[d] = strides[d - pad];
          } else if (d < pad && next.dims[d] == 1 && !dims.empty()) {
            next.strides[d] = (d + 1 == step.args.size())
                                  ? 1
                                  : next.dims[d + 1] * next.strides[d + 1];
          }
        }
        return next;
      }
      case LayoutOp::kView: {
        auto shape = ResolveViewShape(step.args, CountElements(dims));
        std::vector<int64_t> new_strides;
        if (!ComputeViewStrides(shape, new_strides)) {
          throw std::invalid_argument("incompatible view");
        }
        next.dims = std::move(shape);
        next.strides = std::move(new_strides);
        return next;
      }
      case LayoutOp::kReshape: {
        auto shape = ResolveViewShape(step.args, CountElements(dims));
        std::vector<int64_t> new_strides;
        if (ComputeViewStrides(shape, new_strides)) {
          next.dims = std::move(shape);
          next.strides = std::move(new_strides);
          return next;
        }
        HostLayoutRef packed = MaterializeIfNeeded();
        packed.dims = std::move(shape);
        packed.strides = RowMajorStrides(packed.dims);
        return packed;
      }
      case LayoutOp::kFlatten: {
        const size_t rank = std::max<size_t>(dims.size(), 1);
        const auto s = NormAxis(step.args[0], rank);
        const auto e = NormAxis(step.args[1], rank);
        if (dims.empty()) return Apply({LayoutOp::kReshape, {1}});
        if (s == e) return next;
        std::vector<int64_t> shape;
        int64_t flat = 1;
        for (int64_t i = 0; i < static_cast<int64_t>(dims.size()); ++i) {
          if (i < s || i > e) {
            shape.push_back(dims[i]);
          } else {
            flat *= dims[i];
            if (i == e) shape.push_back(flat);
          }
        }
        return Apply({LayoutOp::kReshape, shape});
      }
      case LayoutOp::kChunk: {
        const int64_t chunks = step.args[0];
        const auto dim = NormAxis(step.args[1], dims.size());
        const size_t idx = static_cast<size_t>(step.args[2]);
        if (dims[dim] == 0) {
          return Apply({LayoutOp::kNarrow, {dim, 0, 0}});
        }
        const int64_t chunk_sz = 1 + (dims[dim] - 1) / chunks;
        std::vector<std::pair<int64_t, int64_t>> ranges;
        for (int64_t pos = 0; pos < dims[dim]; pos += chunk_sz) {
          ranges.emplace_back(pos, std::min(chunk_sz, dims[dim] - pos));
        }
        const auto [start, len] = ranges.at(idx);
        return Apply({LayoutOp::kNarrow, {dim, start, len}});
      }
    }
    throw std::runtime_error("Unhandled LayoutOp");
  }
};

std::shared_ptr<Tensor> ApplyTensorLayoutStep(const std::shared_ptr<Tensor>& x,
                                              const LayoutStep& step) {
  switch (step.op) {
    case LayoutOp::kPermute:
      return x->Permute(step.args);
    case LayoutOp::kTranspose:
      return x->Transpose(static_cast<int>(step.args[0]),
                          static_cast<int>(step.args[1]));
    case LayoutOp::kSlice:
      return x->Slice(step.args[0], step.args[1], step.args[2], step.args[3]);
    case LayoutOp::kNarrow:
      return x->Narrow(step.args[0], step.args[1], step.args[2]);
    case LayoutOp::kUnsqueeze:
      return x->Unsqueeze(step.args[0]);
    case LayoutOp::kSqueeze:
      return x->Squeeze(step.args[0]);
    case LayoutOp::kExpand:
      return x->Expand(step.args);
    case LayoutOp::kView:
      return x->View(step.args);
    case LayoutOp::kReshape:
      return x->Reshape(step.args);
    case LayoutOp::kFlatten:
      return x->Flatten(step.args[0], step.args[1]);
    case LayoutOp::kChunk:
      return x->Chunk(step.args[0], step.args[1])
          .at(static_cast<size_t>(step.args[2]));
  }
  throw std::runtime_error("Unhandled LayoutOp");
}

void VerifyLayoutChain(Device device, DataType dtype,
                       const std::vector<int64_t>& base_dims,
                       const std::vector<LayoutStep>& steps,
                       const LayoutContractRow* contract = nullptr) {
  const size_t base_count = HostLayoutRef::CountElements(base_dims);
  auto host_storage = std::make_shared<std::vector<float>>(base_count);
  auto host_origins = std::make_shared<std::vector<size_t>>(base_count);
  for (size_t i = 0; i < base_count; ++i) {
    (*host_storage)[i] = static_cast<float>(i);
    (*host_origins)[i] = i;
  }
  HostLayoutRef ref{host_storage,
                    host_origins,
                    base_dims,
                    HostLayoutRef::RowMajorStrides(base_dims),
                    0,
                    0};

  auto base =
      MakeInput(device, dtype, base_dims, host_storage->data())->RequiresGrad();
  auto value = base;
  bool saw_throw = false;

  for (size_t s = 0; s < steps.size(); ++s) {
    SCOPED_TRACE("step=" + std::to_string(s));
    bool ref_threw = false;
    HostLayoutRef next_ref = ref;
    try {
      next_ref = ref.Apply(steps[s]);
    } catch (const std::invalid_argument&) {
      ref_threw = true;
    }
    if (ref_threw) {
      saw_throw = true;
      EXPECT_THROW(ApplyTensorLayoutStep(value, steps[s]),
                   std::invalid_argument);
    } else {
      value = ApplyTensorLayoutStep(value, steps[s]);
      ref = std::move(next_ref);
    }
    EXPECT_EQ(value->Dims(), ref.dims);
    EXPECT_EQ(value->Strides(), ref.strides);
    EXPECT_EQ(value->StorageOffset(), ref.offset);
    EXPECT_EQ(value->IsContiguous(), ref.IsContiguous());
    EXPECT_EQ(value->Storage() == base->Storage(), ref.storage_id == 0);

    const size_t out_n = HostLayoutRef::CountElements(ref.dims);
    std::vector<float> expected_vals(out_n);
    for (size_t i = 0; i < out_n; ++i) {
      expected_vals[i] = (*ref.storage)[ref.PhysicalIndex(i)];
    }
    CompareReference(device, dtype, value,
                     MakeHostTensor(ref.dims, expected_vals.data()), "value");
  }

  if (contract != nullptr) {
    EXPECT_EQ(saw_throw, contract->expect_throw);
    EXPECT_EQ(value->Dims(), contract->expected_dims);
    EXPECT_EQ(value->Strides(), contract->expected_strides);
    EXPECT_EQ(value->StorageOffset(), contract->expected_offset);
    EXPECT_EQ(value->IsContiguous(), contract->expected_contiguous);
    EXPECT_EQ(value->Storage() == base->Storage(), contract->expected_aliases);
  }

  const size_t out_n = HostLayoutRef::CountElements(ref.dims);
  std::vector<float> w_vals(out_n);
  std::vector<float> expected_grad(base_count, 0.0f);
  for (size_t i = 0; i < out_n; ++i) {
    w_vals[i] = 1.0f + 0.25f * static_cast<float>(i % 7);
    expected_grad[(*ref.origins)[ref.PhysicalIndex(i)]] += w_vals[i];
  }
  auto weights = MakeInput(device, dtype, ref.dims, w_vals.data());
  auto loss = value->Mul(weights);
  while (!loss->Dims().empty()) loss = loss->Sum(-1);
  loss->Backward();
  CompareReference(device, dtype, base->grad(),
                   MakeHostTensor(base_dims, expected_grad.data()), "gradient");
}

LayoutStep SampleRandomLayoutStep(std::mt19937& rng, const HostLayoutRef& cur) {
  const size_t rank = cur.dims.size();
  std::uniform_int_distribution<int> kind_dist(0, 10);
  int pick = rank > 5 ? 8 : kind_dist(rng);
  if (rank == 0 && (pick == 2 || pick == 3 || pick == 10)) pick = 4;

  switch (pick) {
    case 0: {  // kPermute
      std::vector<int64_t> axes(rank);
      std::iota(axes.begin(), axes.end(), 0);
      std::shuffle(axes.begin(), axes.end(), rng);
      return {LayoutOp::kPermute, axes};
    }
    case 1: {  // kTranspose
      if (rank == 0) return {LayoutOp::kTranspose, {0, -1}};
      std::uniform_int_distribution<int64_t> ax(0,
                                                static_cast<int64_t>(rank) - 1);
      return {LayoutOp::kTranspose, {ax(rng), ax(rng)}};
    }
    case 2: {  // kSlice
      std::uniform_int_distribution<int64_t> ax(0,
                                                static_cast<int64_t>(rank) - 1);
      const int64_t d = ax(rng);
      const int64_t sz = cur.dims[d];
      std::uniform_int_distribution<int64_t> st_dist(-sz - 1, sz + 1);
      std::uniform_int_distribution<int64_t> en_dist(0, sz + 1);
      std::uniform_int_distribution<int64_t> step_dist(1, 3);
      return {LayoutOp::kSlice,
              {d, st_dist(rng), en_dist(rng), step_dist(rng)}};
    }
    case 3: {  // kNarrow
      std::uniform_int_distribution<int64_t> ax(0,
                                                static_cast<int64_t>(rank) - 1);
      const int64_t d = ax(rng);
      std::uniform_int_distribution<int64_t> st_dist(0, cur.dims[d]);
      const int64_t st = st_dist(rng);
      std::uniform_int_distribution<int64_t> len_dist(0, cur.dims[d] - st);
      return {LayoutOp::kNarrow, {d, st, len_dist(rng)}};
    }
    case 4: {  // kUnsqueeze
      std::uniform_int_distribution<int64_t> ax(-static_cast<int64_t>(rank) - 1,
                                                static_cast<int64_t>(rank));
      return {LayoutOp::kUnsqueeze, {ax(rng)}};
    }
    case 5: {  // kSqueeze
      if (rank == 0) return {LayoutOp::kSqueeze, {-1}};
      std::uniform_int_distribution<int64_t> ax(0,
                                                static_cast<int64_t>(rank) - 1);
      return {LayoutOp::kSqueeze, {ax(rng)}};
    }
    case 6: {  // kExpand
      std::vector<int64_t> shape = cur.dims;
      if (rng() % 2 == 0) shape.insert(shape.begin(), 1);
      std::uniform_int_distribution<int64_t> rep(1, 3);
      size_t prod = 1;
      for (auto& d : shape) {
        if (d == 1) d = rep(rng);
        prod *= static_cast<size_t>(d);
      }
      if (prod > 256) shape = cur.dims;
      return {LayoutOp::kExpand, shape};
    }
    case 7:
    case 8: {  // kView / kReshape
      const auto n =
          static_cast<int64_t>(HostLayoutRef::CountElements(cur.dims));
      std::vector<std::vector<int64_t>> choices{{n}, {1, n}, {n, 1}, cur.dims};
      if (n > 0) choices.push_back({-1});
      const auto& shape = choices[rng() % choices.size()];
      return {pick == 7 ? LayoutOp::kView : LayoutOp::kReshape, shape};
    }
    case 9: {  // kFlatten
      const int64_t max_r = static_cast<int64_t>(std::max<size_t>(rank, 1));
      std::uniform_int_distribution<int64_t> s_dist(0, max_r - 1);
      int64_t s = s_dist(rng);
      std::uniform_int_distribution<int64_t> e_dist(s, max_r - 1);
      int64_t e = e_dist(rng);
      if (rng() % 2 == 0) {
        s -= max_r;
        e -= max_r;
      }
      return {LayoutOp::kFlatten, {s, e}};
    }
    default: {  // kChunk
      std::uniform_int_distribution<int64_t> ax(0,
                                                static_cast<int64_t>(rank) - 1);
      const int64_t d = ax(rng);
      std::uniform_int_distribution<int64_t> ch_dist(1, 4);
      const int64_t ch = ch_dist(rng);
      int64_t parts = ch;
      if (cur.dims[d] > 0) {
        const int64_t sz = 1 + (cur.dims[d] - 1) / ch;
        parts = (cur.dims[d] + sz - 1) / sz;
      }
      std::uniform_int_distribution<int64_t> idx_dist(0, parts - 1);
      return {LayoutOp::kChunk, {ch, d, idx_dist(rng)}};
    }
  }
}

void RunLayoutChains(Device device, DataType dtype) {
  // 28-row PyTorch-derived (chain, sizes, strides, storage_offset) contract
  // table covering all layout ops, empty slices, reshape copies, and view errs.
  const std::vector<LayoutContractRow> kContracts = {
      {{2, 3, 4},
       {{LayoutOp::kPermute, {2, 0, 1}}},
       {4, 2, 3},
       {1, 12, 4},
       0,
       false,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kTranspose, {0, 2}}, {LayoutOp::kNarrow, {0, 1, 2}}},
       {2, 3, 2},
       {1, 4, 12},
       1,
       false,
       true,
       false},
      {{3, 6},
       {{LayoutOp::kSlice, {1, 1, 6, 2}}, {LayoutOp::kTranspose, {0, 1}}},
       {3, 3},
       {2, 6},
       1,
       false,
       true,
       false},
      {{2, 4, 3},
       {{LayoutOp::kSlice, {1, -3, 4, 2}}, {LayoutOp::kUnsqueeze, {-1}}},
       {2, 2, 3, 1},
       {12, 6, 1, 1},
       3,
       false,
       true,
       false},
      {{1, 3, 1, 4},
       {{LayoutOp::kSqueeze, {0}}, {LayoutOp::kSqueeze, {1}}},
       {3, 4},
       {4, 1},
       0,
       true,
       true,
       false},
      {{2, 3},
       {{LayoutOp::kSqueeze, {0}},
        {LayoutOp::kUnsqueeze, {1}},
        {LayoutOp::kExpand, {2, 4, 3}}},
       {2, 4, 3},
       {3, 0, 1},
       0,
       false,
       true,
       false},
      {{1, 2, 1},
       {{LayoutOp::kExpand, {3, 2, 4}}, {LayoutOp::kPermute, {2, 0, 1}}},
       {4, 3, 2},
       {0, 0, 1},
       0,
       false,
       true,
       false},
      {{2, 3},
       {{LayoutOp::kExpand, {1, 2, 3}}},
       {1, 2, 3},
       {6, 3, 1},
       0,
       true,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kView, {6, 4}},
        {LayoutOp::kSlice, {0, 1, 5, 2}},
        {LayoutOp::kView, {2, 2, 2}}},
       {2, 2, 2},
       {8, 2, 1},
       4,
       false,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kTranspose, {1, 2}}, {LayoutOp::kView, {6, 4}}},
       {2, 4, 3},
       {12, 1, 4},
       0,
       false,
       true,
       true},
      {{2, 3, 4},
       {{LayoutOp::kTranspose, {1, 2}}, {LayoutOp::kReshape, {6, 4}}},
       {6, 4},
       {4, 1},
       0,
       true,
       false,
       false},
      {{2, 3, 4},
       {{LayoutOp::kNarrow, {2, 1, 2}}, {LayoutOp::kView, {6, 2}}},
       {6, 2},
       {4, 1},
       1,
       false,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kNarrow, {2, 1, 2}},
        {LayoutOp::kReshape, {6, 2}},
        {LayoutOp::kTranspose, {0, 1}}},
       {2, 6},
       {1, 4},
       1,
       false,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kFlatten, {0, 1}}, {LayoutOp::kNarrow, {0, 2, 3}}},
       {3, 4},
       {4, 1},
       8,
       true,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kTranspose, {0, 1}}, {LayoutOp::kFlatten, {-2, -1}}},
       {3, 8},
       {8, 1},
       0,
       true,
       false,
       false},
      {{2, 3, 4},
       {{LayoutOp::kFlatten, {1, 1}}},
       {2, 3, 4},
       {12, 4, 1},
       0,
       true,
       true,
       false},
      {{2, 5, 3},
       {{LayoutOp::kChunk, {3, 1, 0}}},
       {2, 2, 3},
       {15, 3, 1},
       0,
       false,
       true,
       false},
      {{2, 5, 3},
       {{LayoutOp::kChunk, {3, 1, 2}}, {LayoutOp::kTranspose, {1, 2}}},
       {2, 3, 1},
       {15, 1, 3},
       12,
       false,
       true,
       false},
      {{4, 3},
       {{LayoutOp::kSlice, {0, 3, 1, 1}}},
       {0, 3},
       {3, 1},
       9,
       true,
       true,
       false},
      {{2, 0, 3},
       {{LayoutOp::kTranspose, {0, 2}}, {LayoutOp::kReshape, {0, 6}}},
       {0, 6},
       {6, 1},
       0,
       true,
       true,
       false},
      {{},
       {{LayoutOp::kUnsqueeze, {0}},
        {LayoutOp::kExpand, {4}},
        {LayoutOp::kView, {2, 2}}},
       {2, 2},
       {0, 0},
       0,
       false,
       true,
       false},
      {{3, 4},
       {{LayoutOp::kUnsqueeze, {1}},
        {LayoutOp::kExpand, {3, 2, 4}},
        {LayoutOp::kReshape, {6, 4}}},
       {6, 4},
       {4, 1},
       0,
       true,
       false,
       false},
      {{2, 3, 4, 2},
       {{LayoutOp::kPermute, {0, 2, 1, 3}},
        {LayoutOp::kFlatten, {1, 2}},
        {LayoutOp::kSlice, {1, 1, 11, 3}}},
       {2, 4, 2},
       {24, 6, 1},
       2,
       false,
       false,
       false},
      {{3, 2, 4},
       {{LayoutOp::kNarrow, {0, 1, 2}},
        {LayoutOp::kUnsqueeze, {2}},
        {LayoutOp::kExpand, {2, 2, 3, 4}},
        {LayoutOp::kTranspose, {1, 3}}},
       {2, 4, 3, 2},
       {8, 1, 0, 4},
       8,
       false,
       true,
       false},
      {{2, 3, 4},
       {{LayoutOp::kSlice, {2, 0, 4, 2}},
        {LayoutOp::kPermute, {2, 0, 1}},
        {LayoutOp::kReshape, {2, 6}},
        {LayoutOp::kNarrow, {1, 1, 4}}},
       {2, 4},
       {2, 4},
       4,
       false,
       true,
       false},
      {{4, 4},
       {{LayoutOp::kSlice, {0, 0, 4, 2}},
        {LayoutOp::kSlice, {1, 1, 4, 2}},
        {LayoutOp::kUnsqueeze, {0}},
        {LayoutOp::kExpand, {3, 2, 2}}},
       {3, 2, 2},
       {0, 8, 2},
       1,
       false,
       true,
       false},
      {{2, 3, 2},
       {{LayoutOp::kView, {-1}},
        {LayoutOp::kSlice, {0, 2, 11, 2}},
        {LayoutOp::kUnsqueeze, {0}}},
       {1, 5},
       {10, 2},
       2,
       false,
       true,
       false},
      {{2, 2, 3},
       {{LayoutOp::kChunk, {2, 0, 1}},
        {LayoutOp::kSqueeze, {0}},
        {LayoutOp::kTranspose, {0, 1}},
        {LayoutOp::kView, {6}}},
       {3, 2},
       {1, 3},
       6,
       false,
       true,
       true},
  };

  for (size_t i = 0; i < kContracts.size(); ++i) {
    SCOPED_TRACE("contract=" + std::to_string(i));
    VerifyLayoutChain(device, dtype, kContracts[i].base_dims,
                      kContracts[i].steps, &kContracts[i]);
  }

  // Additional 64 seeded 8-step chains checked against independent host layout
  // & gradient arithmetic.
  std::mt19937 rng(20261202);
  for (size_t c = 0; c < 64; ++c) {
    SCOPED_TRACE("seeded_chain=" + std::to_string(c));
    const size_t rank = rng() % 5;
    std::vector<int64_t> base_dims(rank);
    for (size_t d = 0; d < rank; ++d) {
      base_dims[d] = static_cast<int64_t>(1 + (rng() % 4));
    }
    if (rank > 0 && c % 9 == 0) {
      base_dims[rng() % rank] = 0;
    }
    const size_t count = HostLayoutRef::CountElements(base_dims);
    HostLayoutRef sim{std::make_shared<std::vector<float>>(count, 0.0f),
                      std::make_shared<std::vector<size_t>>(count, 0),
                      base_dims,
                      HostLayoutRef::RowMajorStrides(base_dims),
                      0,
                      0};
    std::vector<LayoutStep> steps;
    steps.reserve(8);
    for (size_t s = 0; s < 8; ++s) {
      LayoutStep step = SampleRandomLayoutStep(rng, sim);
      steps.push_back(step);
      try {
        sim = sim.Apply(step);
      } catch (const std::invalid_argument&) {
      }
    }
    VerifyLayoutChain(device, dtype, base_dims, steps);
  }
}

}  // namespace

TEST_P(TensorPyTorch, SeededLayoutChainsAndGradients) {
  const Device device = GetDevice();
  const std::initializer_list<LayoutKernel> kernels{
      "Cast",
      "Fill",
      "MulForward",
      "MulBackward",
      "SumForward",
      "SumBackward",
      Writes("AccumulateGrad", 2)};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  for (const DataType dtype : SupportedParityDtypes(device, kernels)) {
    SCOPED_TRACE(device.ToString() + " " + ParityDtypeName(dtype));
    RunLayoutChains(device, dtype);
  }
}

}  // namespace infini_train::test
