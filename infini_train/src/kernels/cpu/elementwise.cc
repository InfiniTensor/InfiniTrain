#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

std::vector<int64_t> ValidateOneWayBroadcast(
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  CHECK_GE(a_dims.size(), b_dims.size())
      << "One-way broadcast requires a.ndim >= b.ndim";
  const size_t pad = a_dims.size() - b_dims.size();
  std::vector<int64_t> b_padded = b_dims;
  b_padded.insert(b_padded.begin(), pad, 1);
  for (size_t i = 0; i < a_dims.size(); ++i) {
    CHECK(b_padded[i] == 1 || b_padded[i] == a_dims[i])
        << "Incompatible broadcast dims at axis " << i << ": a=" << a_dims[i]
        << ", b=" << b_padded[i];
  }
  return b_padded;
}

bool IsIntegerOrBoolDType(DataType dt) {
  switch (dt) {
    case DataType::kBOOL:
    case DataType::kUINT8:
    case DataType::kINT8:
    case DataType::kUINT16:
    case DataType::kINT16:
    case DataType::kUINT32:
    case DataType::kINT32:
    case DataType::kUINT64:
    case DataType::kINT64:
      return true;
    default:
      return false;
  }
}

bool IsUnsignedDType(DataType dt) {
  switch (dt) {
    case DataType::kBOOL:
    case DataType::kUINT8:
    case DataType::kUINT16:
    case DataType::kUINT32:
    case DataType::kUINT64:
      return true;
    default:
      return false;
  }
}

double ReadAsDouble(const void *ptr, DataType dt, int64_t idx) {
  switch (dt) {
    case DataType::kBOOL:
      return static_cast<double>(static_cast<const bool *>(ptr)[idx]);
    case DataType::kUINT8:
      return static_cast<double>(static_cast<const uint8_t *>(ptr)[idx]);
    case DataType::kINT8:
      return static_cast<double>(static_cast<const int8_t *>(ptr)[idx]);
    case DataType::kUINT16:
      return static_cast<double>(static_cast<const uint16_t *>(ptr)[idx]);
    case DataType::kINT16:
      return static_cast<double>(static_cast<const int16_t *>(ptr)[idx]);
    case DataType::kUINT32:
      return static_cast<double>(static_cast<const uint32_t *>(ptr)[idx]);
    case DataType::kINT32:
      return static_cast<double>(static_cast<const int32_t *>(ptr)[idx]);
    case DataType::kUINT64:
      return static_cast<double>(static_cast<const uint64_t *>(ptr)[idx]);
    case DataType::kINT64:
      return static_cast<double>(static_cast<const int64_t *>(ptr)[idx]);
    case DataType::kFLOAT16:
      return static_cast<double>(
          static_cast<float>(static_cast<const FP16 *>(ptr)[idx]));
    case DataType::kBFLOAT16:
      return static_cast<double>(
          static_cast<float>(static_cast<const BF16 *>(ptr)[idx]));
    case DataType::kFLOAT32:
      return static_cast<double>(static_cast<const float *>(ptr)[idx]);
    case DataType::kFLOAT64:
      return static_cast<const double *>(ptr)[idx];
    default:
      LOG(FATAL) << "Unsupported dtype in ReadAsDouble: "
                 << static_cast<int>(dt);
      return 0.0;
  }
}

void WriteFromDouble(void *ptr, DataType dt, int64_t idx, double v) {
  switch (dt) {
    case DataType::kFLOAT16:
      static_cast<FP16 *>(ptr)[idx] = FP16(static_cast<float>(v));
      break;
    case DataType::kBFLOAT16:
      static_cast<BF16 *>(ptr)[idx] = BF16(static_cast<float>(v));
      break;
    case DataType::kFLOAT32:
      static_cast<float *>(ptr)[idx] = static_cast<float>(v);
      break;
    case DataType::kFLOAT64:
      static_cast<double *>(ptr)[idx] = v;
      break;
    default:
      LOG(FATAL) << "Unsupported dtype in WriteFromDouble: "
                 << static_cast<int>(dt);
  }
}

int64_t ReadAsInt64(const void *ptr, DataType dt, int64_t idx) {
  switch (dt) {
    case DataType::kBOOL:
      return static_cast<int64_t>(static_cast<const bool *>(ptr)[idx]);
    case DataType::kUINT8:
      return static_cast<int64_t>(static_cast<const uint8_t *>(ptr)[idx]);
    case DataType::kINT8:
      return static_cast<int64_t>(static_cast<const int8_t *>(ptr)[idx]);
    case DataType::kUINT16:
      return static_cast<int64_t>(static_cast<const uint16_t *>(ptr)[idx]);
    case DataType::kINT16:
      return static_cast<int64_t>(static_cast<const int16_t *>(ptr)[idx]);
    case DataType::kUINT32:
      return static_cast<int64_t>(static_cast<const uint32_t *>(ptr)[idx]);
    case DataType::kINT32:
      return static_cast<int64_t>(static_cast<const int32_t *>(ptr)[idx]);
    case DataType::kINT64:
      return static_cast<const int64_t *>(ptr)[idx];
    default:
      LOG(FATAL) << "Unsupported dtype in ReadAsInt64: "
                 << static_cast<int>(dt);
      return 0;
  }
}

uint64_t ReadAsUint64(const void *ptr, DataType dt, int64_t idx) {
  switch (dt) {
    case DataType::kBOOL:
      return static_cast<uint64_t>(static_cast<const bool *>(ptr)[idx]);
    case DataType::kUINT8:
      return static_cast<uint64_t>(static_cast<const uint8_t *>(ptr)[idx]);
    case DataType::kUINT16:
      return static_cast<uint64_t>(static_cast<const uint16_t *>(ptr)[idx]);
    case DataType::kUINT32:
      return static_cast<uint64_t>(static_cast<const uint32_t *>(ptr)[idx]);
    case DataType::kUINT64:
      return static_cast<const uint64_t *>(ptr)[idx];
    default:
      LOG(FATAL) << "Unsupported dtype in ReadAsUint64: "
                 << static_cast<int>(dt);
      return 0;
  }
}

void WriteFromUint64Bits(void *ptr, DataType dt, int64_t idx, uint64_t bits) {
  switch (dt) {
    case DataType::kBOOL:
      static_cast<bool *>(ptr)[idx] = (bits != 0);
      break;
    case DataType::kUINT8:
      static_cast<uint8_t *>(ptr)[idx] = static_cast<uint8_t>(bits);
      break;
    case DataType::kINT8:
      static_cast<int8_t *>(ptr)[idx] = static_cast<int8_t>(bits);
      break;
    case DataType::kUINT16:
      static_cast<uint16_t *>(ptr)[idx] = static_cast<uint16_t>(bits);
      break;
    case DataType::kINT16:
      static_cast<int16_t *>(ptr)[idx] = static_cast<int16_t>(bits);
      break;
    case DataType::kUINT32:
      static_cast<uint32_t *>(ptr)[idx] = static_cast<uint32_t>(bits);
      break;
    case DataType::kINT32:
      static_cast<int32_t *>(ptr)[idx] = static_cast<int32_t>(bits);
      break;
    case DataType::kUINT64:
      static_cast<uint64_t *>(ptr)[idx] = bits;
      break;
    case DataType::kINT64:
      static_cast<int64_t *>(ptr)[idx] = static_cast<int64_t>(bits);
      break;
    default:
      LOG(FATAL) << "Unsupported dtype in WriteFromUint64Bits: "
                 << static_cast<int>(dt);
  }
}

bool IsElemNonZero(const void *ptr, DataType dt, int64_t idx) {
  if (IsIntegerOrBoolDType(dt)) {
    return IsUnsignedDType(dt) ? (ReadAsUint64(ptr, dt, idx) != 0)
                               : (ReadAsInt64(ptr, dt, idx) != 0);
  }
  return ReadAsDouble(ptr, dt, idx) != 0.0;
}

int CmpIntElements(const void *a_ptr, DataType a_dt, int64_t a_idx,
                   const void *b_ptr, DataType b_dt, int64_t b_idx) {
  const bool a_uns = IsUnsignedDType(a_dt);
  const bool b_uns = IsUnsignedDType(b_dt);
  if (a_uns && b_uns) {
    const uint64_t av = ReadAsUint64(a_ptr, a_dt, a_idx);
    const uint64_t bv = ReadAsUint64(b_ptr, b_dt, b_idx);
    return (av < bv) ? -1 : (av > bv ? 1 : 0);
  }
  if (!a_uns && !b_uns) {
    const int64_t av = ReadAsInt64(a_ptr, a_dt, a_idx);
    const int64_t bv = ReadAsInt64(b_ptr, b_dt, b_idx);
    return (av < bv) ? -1 : (av > bv ? 1 : 0);
  }
  if (!a_uns && b_uns) {
    const int64_t av = ReadAsInt64(a_ptr, a_dt, a_idx);
    const uint64_t bv = ReadAsUint64(b_ptr, b_dt, b_idx);
    if (av < 0) {
      return -1;
    }
    const uint64_t au = static_cast<uint64_t>(av);
    return (au < bv) ? -1 : (au > bv ? 1 : 0);
  }
  const uint64_t av = ReadAsUint64(a_ptr, a_dt, a_idx);
  const int64_t bv = ReadAsInt64(b_ptr, b_dt, b_idx);
  if (bv < 0) {
    return 1;
  }
  const uint64_t bu = static_cast<uint64_t>(bv);
  return (av < bu) ? -1 : (av > bu ? 1 : 0);
}

int CmpIntElemToFloat(const void *ptr, DataType dt, int64_t idx, float scalar) {
  const double s = static_cast<double>(scalar);
  if (std::isnan(s)) {
    return 2;  // unordered
  }
  double int_part = 0.0;
  const double frac = std::modf(s, &int_part);
  if (IsUnsignedDType(dt)) {
    if (s < 0.0) {
      return 1;
    }
    if (s >= 18446744073709551616.0) {
      return -1;
    }
    const uint64_t x = ReadAsUint64(ptr, dt, idx);
    const uint64_t si = static_cast<uint64_t>(int_part);
    if (x < si) {
      return -1;
    }
    if (x > si) {
      return 1;
    }
    return (frac > 0.0) ? -1 : (frac < 0.0 ? 1 : 0);
  }
  if (s < -9223372036854775808.0) {
    return 1;
  }
  if (s >= 9223372036854775808.0) {
    return -1;
  }
  const int64_t x = ReadAsInt64(ptr, dt, idx);
  const int64_t si = static_cast<int64_t>(int_part);
  if (x < si) {
    return -1;
  }
  if (x > si) {
    return 1;
  }
  return (frac > 0.0) ? -1 : (frac < 0.0 ? 1 : 0);
}

int64_t ComputeBOffset(int64_t idx, int ndim,
                       const std::vector<int64_t> &out_strides,
                       const std::vector<int64_t> &b_padded_dims,
                       const std::vector<int64_t> &b_strides) {
  int64_t tmp = idx;
  int64_t b_offset = 0;
  for (int i = 0; i < ndim; ++i) {
    const int64_t index = tmp / out_strides[i];
    tmp %= out_strides[i];
    b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
  }
  return b_offset;
}

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     std::function<double(double)> unary_fn) {
  const DataType dtype = input->Dtype();
  CHECK(IsFloatingPointDType(dtype))
      << "CPU unary forward: unsupported data type " << static_cast<int>(dtype);
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const int64_t numel = static_cast<int64_t>(output->NumElements());
  if (numel == 0) {
    return output;
  }
  const void *in_ptr = input->DataPtr();
  void *out_ptr = output->DataPtr();
  for (int64_t idx = 0; idx < numel; ++idx) {
    WriteFromDouble(out_ptr, dtype, idx,
                    unary_fn(ReadAsDouble(in_ptr, dtype, idx)));
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, std::function<double(double)> unary_fn) {
  const DataType dtype = grad_output->Dtype();
  const DataType a_dtype = a ? a->Dtype() : dtype;
  const DataType promoted_type = PromoteDataTypes(dtype, a_dtype);
  CHECK(IsFloatingPointDType(promoted_type))
      << "CPU unary backward: unsupported data type "
      << static_cast<int>(promoted_type);
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), promoted_type,
                                             grad_output->GetDevice());
  const int64_t numel = static_cast<int64_t>(grad_input->NumElements());
  if (numel == 0) {
    return grad_input;
  }
  const void *go_ptr = grad_output->DataPtr();
  const void *a_ptr = a ? a->DataPtr() : nullptr;
  void *gi_ptr = grad_input->DataPtr();
  for (int64_t idx = 0; idx < numel; ++idx) {
    const double x = a_ptr ? ReadAsDouble(a_ptr, a_dtype, idx) : 0.0;
    const double grad = ReadAsDouble(go_ptr, dtype, idx);
    WriteFromDouble(gi_ptr, promoted_type, idx, grad * unary_fn(x));
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<double(double, double)> binary_fn) {
  const DataType a_dtype = a->Dtype();
  const DataType b_dtype = b->Dtype();
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  CHECK(IsFloatingPointDType(promoted_type))
      << "CPU binary forward: unsupported data type "
      << static_cast<int>(promoted_type);
  auto out_dims = a->Dims();
  std::vector<int64_t> b_padded_dims =
      ValidateOneWayBroadcast(out_dims, b->Dims());
  auto output =
      std::make_shared<Tensor>(out_dims, promoted_type, a->GetDevice());
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }

  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());
  const int ndim = static_cast<int>(out_dims.size());
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  const void *a_ptr = a->DataPtr();
  const void *b_ptr = b->DataPtr();
  void *out_ptr = output->DataPtr();
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    WriteFromDouble(out_ptr, promoted_type, idx,
                    binary_fn(ReadAsDouble(a_ptr, a_dtype, idx),
                              ReadAsDouble(b_ptr, b_dtype, b_offset)));
  }
  return output;
}

std::shared_ptr<Tensor> IntBinaryCmpForward(const std::shared_ptr<Tensor> &a,
                                            const std::shared_ptr<Tensor> &b,
                                            std::function<bool(int)> pred) {
  const DataType a_dtype = a->Dtype();
  const DataType b_dtype = b->Dtype();
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  CHECK(IsIntegerOrBoolDType(promoted_type));
  auto out_dims = a->Dims();
  auto b_padded_dims = ValidateOneWayBroadcast(out_dims, b->Dims());
  auto output =
      std::make_shared<Tensor>(out_dims, promoted_type, a->GetDevice());
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }
  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());
  const int ndim = static_cast<int>(out_dims.size());
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);
  const void *a_ptr = a->DataPtr();
  const void *b_ptr = b->DataPtr();
  void *out_ptr = output->DataPtr();
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    const int c = CmpIntElements(a_ptr, a_dtype, idx, b_ptr, b_dtype, b_offset);
    WriteFromUint64Bits(out_ptr, promoted_type, idx, pred(c) ? 1ULL : 0ULL);
  }
  return output;
}

std::shared_ptr<Tensor> IntScalarCmpForward(const std::shared_ptr<Tensor> &a,
                                            float scalar,
                                            std::function<bool(int)> pred) {
  const DataType dtype = a->Dtype();
  CHECK(IsIntegerOrBoolDType(dtype));
  auto output = std::make_shared<Tensor>(a->Dims(), dtype, a->GetDevice());
  const int64_t numel = static_cast<int64_t>(output->NumElements());
  if (numel == 0) {
    return output;
  }
  const void *in_ptr = a->DataPtr();
  void *out_ptr = output->DataPtr();
  for (int64_t idx = 0; idx < numel; ++idx) {
    const int c = CmpIntElemToFloat(in_ptr, dtype, idx, scalar);
    WriteFromUint64Bits(out_ptr, dtype, idx, pred(c) ? 1ULL : 0ULL);
  }
  return output;
}

std::shared_ptr<Tensor> IntLogicalForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<bool(bool, bool)> pred) {
  const DataType a_dtype = a->Dtype();
  const DataType b_dtype = b->Dtype();
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  CHECK(IsIntegerOrBoolDType(promoted_type));
  auto out_dims = a->Dims();
  auto b_padded_dims = ValidateOneWayBroadcast(out_dims, b->Dims());
  auto output =
      std::make_shared<Tensor>(out_dims, promoted_type, a->GetDevice());
  const int64_t num_elements = static_cast<int64_t>(output->NumElements());
  if (num_elements == 0) {
    return output;
  }
  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());
  const int ndim = static_cast<int>(out_dims.size());
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);
  const void *a_ptr = a->DataPtr();
  const void *b_ptr = b->DataPtr();
  void *out_ptr = output->DataPtr();
  for (int64_t idx = 0; idx < num_elements; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    const bool az = IsElemNonZero(a_ptr, a_dtype, idx);
    const bool bz = IsElemNonZero(b_ptr, b_dtype, b_offset);
    WriteFromUint64Bits(out_ptr, promoted_type, idx,
                        pred(az, bz) ? 1ULL : 0ULL);
  }
  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<double(double, double)> fn_a,
    std::function<double(double, double)> fn_b) {
  std::vector<int64_t> b_padded_dims = ValidateOneWayBroadcast(a_dims, b_dims);

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());

  CHECK_EQ(a_num_elements, static_cast<int64_t>(grad_output->NumElements()));
  CHECK(a_dims == grad_output->Dims())
      << "BinaryBackward requires a_dims == grad_output->Dims()";
  if (a) {
    CHECK_EQ(a_num_elements, static_cast<int64_t>(a->NumElements()));
  }
  if (b) {
    CHECK_EQ(b_num_elements, static_cast<int64_t>(b->NumElements()));
  }

  const DataType grad_dtype = grad_output->Dtype();
  const DataType a_dtype = a ? a->Dtype() : grad_dtype;
  const DataType b_dtype = b ? b->Dtype() : grad_dtype;
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  CHECK(IsFloatingPointDType(promoted_type))
      << "CPU binary backward: unsupported data type "
      << static_cast<int>(promoted_type);

  const Device device = grad_output->GetDevice();
  auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type, device);
  auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type, device);
  if (a_num_elements == 0 || b_num_elements == 0) {
    if (b_num_elements > 0) {
      grad_b->Fill(0.0);
    }
    return {grad_a, grad_b};
  }

  const int ndim = static_cast<int>(a_dims.size());
  auto out_strides = ComputeStrides(a_dims);
  auto b_strides = ComputeStrides(b_dims);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  std::vector<double> gb_acc(static_cast<size_t>(b_num_elements), 0.0);
  void *ga_ptr = grad_a->DataPtr();
  void *gb_ptr = grad_b->DataPtr();
  const void *go_ptr = grad_output->DataPtr();
  const void *a_ptr = a ? a->DataPtr() : nullptr;
  const void *b_ptr = b ? b->DataPtr() : nullptr;

  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    const double x = a_ptr ? ReadAsDouble(a_ptr, a_dtype, idx) : 0.0;
    const double y = b_ptr ? ReadAsDouble(b_ptr, b_dtype, b_offset) : 0.0;
    const double grad = ReadAsDouble(go_ptr, grad_dtype, idx);
    WriteFromDouble(ga_ptr, promoted_type, idx, grad * fn_a(x, y));
    gb_acc[static_cast<size_t>(b_offset)] += grad * fn_b(x, y);
  }
  for (int64_t i = 0; i < b_num_elements; ++i) {
    WriteFromDouble(gb_ptr, promoted_type, i, gb_acc[static_cast<size_t>(i)]);
  }
  return {grad_a, grad_b};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> IntSubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  std::vector<int64_t> b_padded_dims = ValidateOneWayBroadcast(a_dims, b_dims);
  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());
  CHECK_EQ(a_num_elements, static_cast<int64_t>(grad_output->NumElements()));
  const DataType dtype = grad_output->Dtype();
  const Device device = grad_output->GetDevice();
  auto grad_a = std::make_shared<Tensor>(a_dims, dtype, device);
  auto grad_b = std::make_shared<Tensor>(b_dims, dtype, device);
  if (a_num_elements == 0 || b_num_elements == 0) {
    if (b_num_elements > 0) {
      grad_b->Fill(0.0);
    }
    return {grad_a, grad_b};
  }
  auto out_strides = ComputeStrides(a_dims);
  auto b_strides = ComputeStrides(b_dims);
  const int ndim = static_cast<int>(a_dims.size());
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);
  const bool uns = IsUnsignedDType(dtype);
  std::vector<uint64_t> gb_acc(static_cast<size_t>(b_num_elements), 0ULL);
  const void *go_ptr = grad_output->DataPtr();
  void *ga_ptr = grad_a->DataPtr();
  void *gb_ptr = grad_b->DataPtr();
  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    const uint64_t g =
        uns ? ReadAsUint64(go_ptr, dtype, idx)
            : static_cast<uint64_t>(ReadAsInt64(go_ptr, dtype, idx));
    WriteFromUint64Bits(ga_ptr, dtype, idx, g);
    gb_acc[static_cast<size_t>(b_offset)] -= g;
  }
  for (int64_t i = 0; i < b_num_elements; ++i) {
    WriteFromUint64Bits(gb_ptr, dtype, i, gb_acc[static_cast<size_t>(i)]);
  }
  return {grad_a, grad_b};
}
}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return -x; });
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](double) { return -1.0; });
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return 1.0 / x; });
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](double x) { return -1.0 / (x * x); });
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return std::sin(x); });
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](double x) { return std::cos(x); });
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return std::cos(x); });
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](double x) { return -std::sin(x); });
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return std::tanh(x); });
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output,
                       [](double x) { return 1.0 - x * x; });
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  const double s = static_cast<double>(scalar);
  if (scalar_is_base) {
    return UnaryForward(input, [s](double x) { return std::pow(s, x); });
  }
  return UnaryForward(input, [s](double x) { return std::pow(x, s); });
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  const double s = static_cast<double>(scalar);
  if (scalar_is_base) {
    return UnaryBackward(grad_output, input, [s](double x) {
      return std::log(s) * std::pow(s, x);
    });
  }
  return UnaryBackward(grad_output, input,
                       [s](double x) { return s * std::pow(x, s - 1.0); });
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return 1.0 / std::sqrt(x); });
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](double x) { return -0.5 / (x * std::sqrt(x)); });
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return std::exp(x); });
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output, [](double y) { return y; });
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](double x) { return std::log(x); });
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](double x) { return 1.0 / x; });
}

int CmpInt64ToDouble(int64_t x, double d) {
  if (std::isnan(d)) {
    return 2;  // unordered
  }
  if (d < -9223372036854775808.0) {
    return 1;
  }
  if (d >= 9223372036854775808.0) {
    return -1;
  }
  double int_part = 0.0;
  const double frac = std::modf(d, &int_part);
  const int64_t di = static_cast<int64_t>(int_part);
  if (x < di) {
    return -1;
  }
  if (x > di) {
    return 1;
  }
  return (frac > 0.0) ? -1 : (frac < 0.0 ? 1 : 0);
}

int CmpUint64ToDouble(uint64_t x, double d) {
  if (std::isnan(d)) {
    return 2;  // unordered
  }
  if (d < 0.0) {
    return 1;
  }
  if (d >= 18446744073709551616.0) {
    return -1;
  }
  double int_part = 0.0;
  const double frac = std::modf(d, &int_part);
  const uint64_t du = static_cast<uint64_t>(int_part);
  if (x < du) {
    return -1;
  }
  if (x > du) {
    return 1;
  }
  return (frac > 0.0) ? -1 : (frac < 0.0 ? 1 : 0);
}

enum class DecodedKind : int { kSigned, kUnsigned, kFloat };

struct DecodedVal {
  DecodedKind kind;
  int64_t s;
  uint64_t u;
  double f;
};

DecodedVal DecodeElem(const void *ptr, DataType dt, int64_t idx) {
  if (IsFloatingPointDType(dt)) {
    return {DecodedKind::kFloat, 0, 0, ReadAsDouble(ptr, dt, idx)};
  }
  if (IsUnsignedDType(dt)) {
    return {DecodedKind::kUnsigned, 0, ReadAsUint64(ptr, dt, idx), 0.0};
  }
  return {DecodedKind::kSigned, ReadAsInt64(ptr, dt, idx), 0, 0.0};
}

int CmpDecoded(DecodedVal a, DecodedVal b) {
  if (a.kind == DecodedKind::kSigned && b.kind == DecodedKind::kSigned) {
    return (a.s < b.s) ? -1 : (a.s > b.s ? 1 : 0);
  }
  if (a.kind == DecodedKind::kUnsigned && b.kind == DecodedKind::kUnsigned) {
    return (a.u < b.u) ? -1 : (a.u > b.u ? 1 : 0);
  }
  if (a.kind == DecodedKind::kSigned && b.kind == DecodedKind::kUnsigned) {
    if (a.s < 0) {
      return -1;
    }
    const uint64_t au = static_cast<uint64_t>(a.s);
    return (au < b.u) ? -1 : (au > b.u ? 1 : 0);
  }
  if (a.kind == DecodedKind::kUnsigned && b.kind == DecodedKind::kSigned) {
    if (b.s < 0) {
      return 1;
    }
    const uint64_t bu = static_cast<uint64_t>(b.s);
    return (a.u < bu) ? -1 : (a.u > bu ? 1 : 0);
  }
  if (a.kind == DecodedKind::kFloat && b.kind == DecodedKind::kFloat) {
    if (std::isnan(a.f) || std::isnan(b.f)) {
      return 2;
    }
    return (a.f < b.f) ? -1 : (a.f > b.f ? 1 : 0);
  }
  if (a.kind == DecodedKind::kSigned && b.kind == DecodedKind::kFloat) {
    return CmpInt64ToDouble(a.s, b.f);
  }
  if (a.kind == DecodedKind::kFloat && b.kind == DecodedKind::kSigned) {
    const int c = CmpInt64ToDouble(b.s, a.f);
    return (c == 2) ? 2 : -c;
  }
  if (a.kind == DecodedKind::kUnsigned && b.kind == DecodedKind::kFloat) {
    return CmpUint64ToDouble(a.u, b.f);
  }
  const int c = CmpUint64ToDouble(b.u, a.f);
  return (c == 2) ? 2 : -c;
}

std::shared_ptr<Tensor> CompareBinaryDecoded(const std::shared_ptr<Tensor> &a,
                                             const std::shared_ptr<Tensor> &b,
                                             std::function<bool(int)> pred) {
  const DataType a_dt = a->Dtype();
  const DataType b_dt = b->Dtype();
  const DataType out_dt = PromoteDataTypes(a_dt, b_dt);
  auto out_dims = a->Dims();
  auto b_padded_dims = ValidateOneWayBroadcast(out_dims, b->Dims());
  auto output = std::make_shared<Tensor>(out_dims, out_dt, a->GetDevice());
  const int64_t numel = static_cast<int64_t>(output->NumElements());
  if (numel == 0) {
    return output;
  }
  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());
  const int ndim = static_cast<int>(out_dims.size());
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);
  const void *a_ptr = a->DataPtr();
  const void *b_ptr = b->DataPtr();
  void *out_ptr = output->DataPtr();
  const bool out_float = IsFloatingPointDType(out_dt);
  for (int64_t idx = 0; idx < numel; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    const int c = CmpDecoded(DecodeElem(a_ptr, a_dt, idx),
                             DecodeElem(b_ptr, b_dt, b_offset));
    const bool res = pred(c);
    if (out_float) {
      WriteFromDouble(out_ptr, out_dt, idx, res ? 1.0 : 0.0);
    } else {
      WriteFromUint64Bits(out_ptr, out_dt, idx, res ? 1ULL : 0ULL);
    }
  }
  return output;
}

std::shared_ptr<Tensor> LogicalBinaryDecoded(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    std::function<bool(bool, bool)> pred) {
  const DataType a_dt = a->Dtype();
  const DataType b_dt = b->Dtype();
  const DataType out_dt = PromoteDataTypes(a_dt, b_dt);
  auto out_dims = a->Dims();
  auto b_padded_dims = ValidateOneWayBroadcast(out_dims, b->Dims());
  auto output = std::make_shared<Tensor>(out_dims, out_dt, a->GetDevice());
  const int64_t numel = static_cast<int64_t>(output->NumElements());
  if (numel == 0) {
    return output;
  }
  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());
  const int ndim = static_cast<int>(out_dims.size());
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);
  const void *a_ptr = a->DataPtr();
  const void *b_ptr = b->DataPtr();
  void *out_ptr = output->DataPtr();
  const bool out_float = IsFloatingPointDType(out_dt);
  for (int64_t idx = 0; idx < numel; ++idx) {
    const int64_t b_offset =
        ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
    const bool res = pred(IsElemNonZero(a_ptr, a_dt, idx),
                          IsElemNonZero(b_ptr, b_dt, b_offset));
    if (out_float) {
      WriteFromDouble(out_ptr, out_dt, idx, res ? 1.0 : 0.0);
    } else {
      WriteFromUint64Bits(out_ptr, out_dt, idx, res ? 1ULL : 0ULL);
    }
  }
  return output;
}

int64_t CheckedAddSignedWithFrac(int64_t x, double int_d, double frac_d,
                                 int64_t lo, int64_t hi) {
  CHECK(int_d > -18446744073709551616.0 && int_d < 18446744073709551616.0)
      << "AddScalarForward delta out of 64-bit range";
  const bool x_neg = (x < 0);
  const uint64_t x_mag = x_neg ? (static_cast<uint64_t>(-(x + 1)) + 1ULL)
                               : static_cast<uint64_t>(x);
  const bool k_neg = (int_d < 0.0);
  const uint64_t k_mag = static_cast<uint64_t>(std::fabs(int_d));

  bool m_neg = false;
  uint64_t m_mag = 0;
  if (x_neg == k_neg) {
    CHECK(x_mag <= std::numeric_limits<uint64_t>::max() - k_mag)
        << "AddScalarForward signed overflow";
    m_neg = x_neg;
    m_mag = x_mag + k_mag;
  } else if (x_mag >= k_mag) {
    m_neg = x_neg;
    m_mag = x_mag - k_mag;
  } else {
    m_neg = k_neg;
    m_mag = k_mag - x_mag;
  }

  if (m_mag > 0 && ((!m_neg && frac_d < 0.0) || (m_neg && frac_d > 0.0))) {
    --m_mag;
  }
  if (m_mag == 0) {
    CHECK(0 >= lo && 0 <= hi);
    return 0;
  }
  if (!m_neg) {
    CHECK_GE(hi, 0);
    CHECK_LE(m_mag, static_cast<uint64_t>(hi));
    return static_cast<int64_t>(m_mag);
  }
  CHECK_LT(lo, 0);
  const uint64_t lo_mag = static_cast<uint64_t>(-(lo + 1)) + 1ULL;
  CHECK_LE(m_mag, lo_mag);
  if (m_mag == (uint64_t{1} << 63)) {
    return std::numeric_limits<int64_t>::min();
  }
  return -static_cast<int64_t>(m_mag);
}

uint64_t CheckedAddUnsignedWithFrac(uint64_t x, double int_d, double frac_d,
                                    uint64_t hi) {
  CHECK(int_d > -18446744073709551616.0 && int_d < 18446744073709551616.0)
      << "AddScalarForward delta out of 64-bit range";
  const bool k_neg = (int_d < 0.0);
  const uint64_t k_mag = static_cast<uint64_t>(std::fabs(int_d));
  uint64_t result = 0;
  if (!k_neg) {
    CHECK(x <= std::numeric_limits<uint64_t>::max() - k_mag)
        << "AddScalarForward unsigned overflow";
    result = x + k_mag;
    if (result > 0 && frac_d < 0.0) {
      --result;
    }
  } else if (x >= k_mag) {
    result = x - k_mag;
    if (result > 0 && frac_d < 0.0) {
      --result;
    }
  } else {
    uint64_t m_mag = k_mag - x;
    if (frac_d > 0.0) {
      --m_mag;
    }
    CHECK_EQ(m_mag, 0ULL) << "AddScalarForward unsigned underflow";
    result = 0;
  }
  CHECK_LE(result, hi);
  return result;
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return CompareBinaryDecoded(a, b, [](int c) { return c == 0; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntBinaryCmpForward(a, b, [](int c) { return c == 0; });
  }
  return BinaryForward(a, b,
                       [](double x, double y) { return (x == y) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntScalarCmpForward(a, scalar, [](int c) { return c == 0; });
  }
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return (x == s) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return CompareBinaryDecoded(a, b, [](int c) { return c == -1; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntBinaryCmpForward(a, b, [](int c) { return c == -1; });
  }
  return BinaryForward(a, b,
                       [](double x, double y) { return (x < y) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntScalarCmpForward(a, scalar, [](int c) { return c == -1; });
  }
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return (x < s) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return CompareBinaryDecoded(a, b, [](int c) { return c == -1 || c == 0; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntBinaryCmpForward(a, b, [](int c) { return c == -1 || c == 0; });
  }
  return BinaryForward(a, b,
                       [](double x, double y) { return (x <= y) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntScalarCmpForward(a, scalar,
                               [](int c) { return c == -1 || c == 0; });
  }
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return (x <= s) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return CompareBinaryDecoded(a, b, [](int c) { return c == 1; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntBinaryCmpForward(a, b, [](int c) { return c == 1; });
  }
  return BinaryForward(a, b,
                       [](double x, double y) { return (x > y) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntScalarCmpForward(a, scalar, [](int c) { return c == 1; });
  }
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return (x > s) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return CompareBinaryDecoded(a, b, [](int c) { return c == 1 || c == 0; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntBinaryCmpForward(a, b, [](int c) { return c == 1 || c == 0; });
  }
  return BinaryForward(a, b,
                       [](double x, double y) { return (x >= y) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntScalarCmpForward(a, scalar,
                               [](int c) { return c == 1 || c == 0; });
  }
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return (x >= s) ? 1.0 : 0.0; });
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return LogicalBinaryDecoded(a, b, [](bool x, bool y) { return x || y; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntLogicalForward(a, b, [](bool x, bool y) { return x || y; });
  }
  return BinaryForward(a, b, [](double x, double y) {
    return (x != 0.0 || y != 0.0) ? 1.0 : 0.0;
  });
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != b->Dtype()) {
    return LogicalBinaryDecoded(a, b, [](bool x, bool y) { return x && y; });
  }
  if (IsIntegerOrBoolDType(a->Dtype())) {
    return IntLogicalForward(a, b, [](bool x, bool y) { return x && y; });
  }
  return BinaryForward(a, b, [](double x, double y) {
    return (x != 0.0 && y != 0.0) ? 1.0 : 0.0;
  });
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() == DataType::kFLOAT32 && b->Dtype() == DataType::kFLOAT32 &&
      a->Dims() == b->Dims()) {
    auto output =
        std::make_shared<Tensor>(a->Dims(), DataType::kFLOAT32, a->GetDevice());
    float *out_ptr = static_cast<float *>(output->DataPtr());
    const float *a_ptr = static_cast<const float *>(a->DataPtr());
    const float *b_ptr = static_cast<const float *>(b->DataPtr());
    const int64_t numel = static_cast<int64_t>(output->NumElements());
#pragma omp parallel for simd
    for (int64_t idx = 0; idx < numel; ++idx) {
      out_ptr[idx] = a_ptr[idx] + b_ptr[idx];
    }
    return output;
  }
  return BinaryForward(a, b, [](double x, double y) { return x + y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  if (grad_output->Dtype() == DataType::kFLOAT32 && a_dims == b_dims &&
      a_dims == grad_output->Dims()) {
    auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32,
                                           grad_output->GetDevice());
    auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32,
                                           grad_output->GetDevice());
    float *ga_ptr = static_cast<float *>(grad_a->DataPtr());
    float *gb_ptr = static_cast<float *>(grad_b->DataPtr());
    const float *go_ptr = static_cast<const float *>(grad_output->DataPtr());
    const int64_t numel = static_cast<int64_t>(grad_output->NumElements());
#pragma omp parallel for simd
    for (int64_t idx = 0; idx < numel; ++idx) {
      const float g = go_ptr[idx];
      ga_ptr[idx] = g;
      gb_ptr[idx] = g;
    }
    return {grad_a, grad_b};
  }
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](double, double) { return 1.0; }, [](double, double) { return 1.0; });
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  const DataType dtype = a->Dtype();
  if (IsIntegerOrBoolDType(dtype)) {
    CHECK(std::isfinite(scalar))
        << "AddScalarForward requires finite scalar for integer dtype";
    auto output = std::make_shared<Tensor>(a->Dims(), dtype, a->GetDevice());
    const int64_t numel = static_cast<int64_t>(output->NumElements());
    if (numel == 0) {
      return output;
    }
    const double s = static_cast<double>(scalar);
    double int_part = 0.0;
    const double frac = std::modf(s, &int_part);
    const bool exact_i64 = (frac == 0.0 && s >= -9223372036854775808.0 &&
                            s < 9223372036854775808.0);
    const uint64_t s_bits =
        exact_i64 ? static_cast<uint64_t>(static_cast<int64_t>(int_part)) : 0;
    const bool uns = IsUnsignedDType(dtype);
    const void *in_ptr = a->DataPtr();
    void *out_ptr = output->DataPtr();
    for (int64_t idx = 0; idx < numel; ++idx) {
      if (dtype == DataType::kBOOL) {
        const double v = ReadAsDouble(in_ptr, dtype, idx) + s;
        WriteFromUint64Bits(out_ptr, dtype, idx, (v != 0.0) ? 1ULL : 0ULL);
      } else if (exact_i64) {
        const uint64_t xb =
            uns ? ReadAsUint64(in_ptr, dtype, idx)
                : static_cast<uint64_t>(ReadAsInt64(in_ptr, dtype, idx));
        WriteFromUint64Bits(out_ptr, dtype, idx, xb + s_bits);
      } else if (uns) {
        uint64_t hi = std::numeric_limits<uint64_t>::max();
        if (dtype == DataType::kUINT8) {
          hi = 255ULL;
        } else if (dtype == DataType::kUINT16) {
          hi = 65535ULL;
        } else if (dtype == DataType::kUINT32) {
          hi = 4294967295ULL;
        }
        const uint64_t res = CheckedAddUnsignedWithFrac(
            ReadAsUint64(in_ptr, dtype, idx), int_part, frac, hi);
        WriteFromUint64Bits(out_ptr, dtype, idx, res);
      } else {
        int64_t lo = std::numeric_limits<int64_t>::min();
        int64_t hi = std::numeric_limits<int64_t>::max();
        if (dtype == DataType::kINT8) {
          lo = -128;
          hi = 127;
        } else if (dtype == DataType::kINT16) {
          lo = -32768;
          hi = 32767;
        } else if (dtype == DataType::kINT32) {
          lo = -2147483648LL;
          hi = 2147483647LL;
        }
        const int64_t res = CheckedAddSignedWithFrac(
            ReadAsInt64(in_ptr, dtype, idx), int_part, frac, lo, hi);
        WriteFromUint64Bits(out_ptr, dtype, idx, static_cast<uint64_t>(res));
      }
    }
    return output;
  }
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return x + s; });
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  const DataType dtype = grad_output->Dtype();
  if (IsIntegerOrBoolDType(dtype)) {
    auto out = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                        grad_output->GetDevice());
    const int64_t numel = static_cast<int64_t>(out->NumElements());
    const bool uns = IsUnsignedDType(dtype);
    const void *go_ptr = grad_output->DataPtr();
    void *out_ptr = out->DataPtr();
    for (int64_t idx = 0; idx < numel; ++idx) {
      const uint64_t g =
          uns ? ReadAsUint64(go_ptr, dtype, idx)
              : static_cast<uint64_t>(ReadAsInt64(go_ptr, dtype, idx));
      WriteFromUint64Bits(out_ptr, dtype, idx, g);
    }
    return out;
  }
  return UnaryBackward(grad_output, nullptr, [](double) { return 1.0; });
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  const DataType a_dtype = a->Dtype();
  const DataType b_dtype = b->Dtype();
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  if (IsIntegerOrBoolDType(promoted_type)) {
    auto out_dims = a->Dims();
    auto b_padded_dims = ValidateOneWayBroadcast(out_dims, b->Dims());
    auto output =
        std::make_shared<Tensor>(out_dims, promoted_type, a->GetDevice());
    const int64_t num_elements = static_cast<int64_t>(output->NumElements());
    if (num_elements == 0) {
      return output;
    }
    auto out_strides = ComputeStrides(out_dims);
    auto b_strides = ComputeStrides(b->Dims());
    const int ndim = static_cast<int>(out_dims.size());
    b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);
    const bool a_uns = IsUnsignedDType(a_dtype);
    const bool b_uns = IsUnsignedDType(b_dtype);
    const void *a_ptr = a->DataPtr();
    const void *b_ptr = b->DataPtr();
    void *out_ptr = output->DataPtr();
    for (int64_t idx = 0; idx < num_elements; ++idx) {
      const int64_t b_offset =
          ComputeBOffset(idx, ndim, out_strides, b_padded_dims, b_strides);
      const uint64_t av =
          a_uns ? ReadAsUint64(a_ptr, a_dtype, idx)
                : static_cast<uint64_t>(ReadAsInt64(a_ptr, a_dtype, idx));
      const uint64_t bv =
          b_uns ? ReadAsUint64(b_ptr, b_dtype, b_offset)
                : static_cast<uint64_t>(ReadAsInt64(b_ptr, b_dtype, b_offset));
      WriteFromUint64Bits(out_ptr, promoted_type, idx, av - bv);
    }
    return output;
  }
  return BinaryForward(a, b, [](double x, double y) { return x - y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  if (IsIntegerOrBoolDType(grad_output->Dtype())) {
    return IntSubBackward(grad_output, a_dims, b_dims);
  }
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](double, double) { return 1.0; }, [](double, double) { return -1.0; });
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](double x, double y) { return x * y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(),
      [](double, double y) { return y; }, [](double x, double) { return x; });
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  const double s = static_cast<double>(scalar);
  return UnaryForward(a, [s](double x) { return x * s; });
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  const double s = static_cast<double>(scalar);
  return UnaryBackward(grad_output, nullptr, [s](double) { return s; });
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](double x, double y) { return x / y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(),
      [](double, double y) { return 1.0 / y; },
      [](double x, double y) { return -x / (y * y); });
}

namespace {

std::shared_ptr<Tensor> NegForwardDispatch(std::shared_ptr<Tensor> input) {
  return NegForward(input);
}

std::shared_ptr<Tensor> NegBackwardDispatch(
    std::shared_ptr<Tensor> grad_output) {
  return NegBackward(grad_output);
}

std::shared_ptr<Tensor> ReciprocalForwardDispatch(
    std::shared_ptr<Tensor> input) {
  return ReciprocalForward(input);
}

std::shared_ptr<Tensor> ReciprocalBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> input) {
  return ReciprocalBackward(grad_output, input);
}

std::shared_ptr<Tensor> SinForwardDispatch(std::shared_ptr<Tensor> input) {
  return SinForward(input);
}

std::shared_ptr<Tensor> SinBackwardDispatch(std::shared_ptr<Tensor> grad_output,
                                            std::shared_ptr<Tensor> input) {
  return SinBackward(grad_output, input);
}

std::shared_ptr<Tensor> CosForwardDispatch(std::shared_ptr<Tensor> input) {
  return CosForward(input);
}

std::shared_ptr<Tensor> CosBackwardDispatch(std::shared_ptr<Tensor> grad_output,
                                            std::shared_ptr<Tensor> input) {
  return CosBackward(grad_output, input);
}

std::shared_ptr<Tensor> TanhForwardDispatch(std::shared_ptr<Tensor> input) {
  return TanhForward(input);
}

std::shared_ptr<Tensor> TanhBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> output) {
  return TanhBackward(grad_output, output);
}

std::shared_ptr<Tensor> PowForwardDispatch(std::shared_ptr<Tensor> input,
                                           float scalar, bool scalar_is_base) {
  return PowForward(input, scalar, scalar_is_base);
}

std::shared_ptr<Tensor> PowBackwardDispatch(std::shared_ptr<Tensor> grad_output,
                                            std::shared_ptr<Tensor> input,
                                            float scalar, bool scalar_is_base) {
  return PowBackward(grad_output, input, scalar, scalar_is_base);
}

std::shared_ptr<Tensor> RsqrtForwardDispatch(std::shared_ptr<Tensor> input) {
  return RsqrtForward(input);
}

std::shared_ptr<Tensor> RsqrtBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> input) {
  return RsqrtBackward(grad_output, input);
}

std::shared_ptr<Tensor> ExpForwardDispatch(std::shared_ptr<Tensor> input) {
  return ExpForward(input);
}

std::shared_ptr<Tensor> ExpBackwardDispatch(std::shared_ptr<Tensor> grad_output,
                                            std::shared_ptr<Tensor> output) {
  return ExpBackward(grad_output, output);
}

std::shared_ptr<Tensor> LogForwardDispatch(std::shared_ptr<Tensor> input) {
  return LogForward(input);
}

std::shared_ptr<Tensor> LogBackwardDispatch(std::shared_ptr<Tensor> grad_output,
                                            std::shared_ptr<Tensor> input) {
  return LogBackward(grad_output, input);
}

std::shared_ptr<Tensor> EqualsForwardDispatch(std::shared_ptr<Tensor> a,
                                              std::shared_ptr<Tensor> b) {
  return EqualsForward(a, b);
}

std::shared_ptr<Tensor> EqualsScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                    float scalar) {
  return EqualsScalarForward(a, scalar);
}

std::shared_ptr<Tensor> LtForwardDispatch(std::shared_ptr<Tensor> a,
                                          std::shared_ptr<Tensor> b) {
  return LtForward(a, b);
}

std::shared_ptr<Tensor> LtScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                float scalar) {
  return LtScalarForward(a, scalar);
}

std::shared_ptr<Tensor> LeForwardDispatch(std::shared_ptr<Tensor> a,
                                          std::shared_ptr<Tensor> b) {
  return LeForward(a, b);
}

std::shared_ptr<Tensor> LeScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                float scalar) {
  return LeScalarForward(a, scalar);
}

std::shared_ptr<Tensor> GtForwardDispatch(std::shared_ptr<Tensor> a,
                                          std::shared_ptr<Tensor> b) {
  return GtForward(a, b);
}

std::shared_ptr<Tensor> GtScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                float scalar) {
  return GtScalarForward(a, scalar);
}

std::shared_ptr<Tensor> GeForwardDispatch(std::shared_ptr<Tensor> a,
                                          std::shared_ptr<Tensor> b) {
  return GeForward(a, b);
}

std::shared_ptr<Tensor> GeScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                float scalar) {
  return GeScalarForward(a, scalar);
}

std::shared_ptr<Tensor> OrForwardDispatch(std::shared_ptr<Tensor> a,
                                          std::shared_ptr<Tensor> b) {
  return OrForward(a, b);
}

std::shared_ptr<Tensor> AndForwardDispatch(std::shared_ptr<Tensor> a,
                                           std::shared_ptr<Tensor> b) {
  return AndForward(a, b);
}

std::shared_ptr<Tensor> AddForwardDispatch(std::shared_ptr<Tensor> a,
                                           std::shared_ptr<Tensor> b) {
  return AddForward(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::vector<int64_t> a_dims,
    std::vector<int64_t> b_dims) {
  return AddBackward(grad_output, a_dims, b_dims);
}

std::shared_ptr<Tensor> AddScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                 float scalar) {
  return AddScalarForward(a, scalar);
}

std::shared_ptr<Tensor> AddScalarBackwardDispatch(
    std::shared_ptr<Tensor> grad_output) {
  return AddScalarBackward(grad_output);
}

std::shared_ptr<Tensor> SubForwardDispatch(std::shared_ptr<Tensor> a,
                                           std::shared_ptr<Tensor> b) {
  return SubForward(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::vector<int64_t> a_dims,
    std::vector<int64_t> b_dims) {
  return SubBackward(grad_output, a_dims, b_dims);
}

std::shared_ptr<Tensor> MulForwardDispatch(std::shared_ptr<Tensor> a,
                                           std::shared_ptr<Tensor> b) {
  return MulForward(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> a,
    std::shared_ptr<Tensor> b) {
  return MulBackward(grad_output, a, b);
}

std::shared_ptr<Tensor> MulScalarForwardDispatch(std::shared_ptr<Tensor> a,
                                                 float scalar) {
  return MulScalarForward(a, scalar);
}

std::shared_ptr<Tensor> MulScalarBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, float scalar) {
  return MulScalarBackward(grad_output, scalar);
}

std::shared_ptr<Tensor> DivForwardDispatch(std::shared_ptr<Tensor> a,
                                           std::shared_ptr<Tensor> b) {
  return DivForward(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackwardDispatch(
    std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> a,
    std::shared_ptr<Tensor> b) {
  return DivBackward(grad_output, a, b);
}

}  // namespace

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name##Dispatch)

REGISTER_CPU_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivBackward)

#undef REGISTER_CPU_ELEMENTWISE_KERNEL
