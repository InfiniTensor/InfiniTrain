// InfiniTrain side of the single-operator alignment matrix.
// Mirrors align_ops_torch.py for deterministic inputs, parameter gradients,
// optimizer-free operator checks and batch-norm running statistics.
#include <stddef.h>

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

using namespace infini_train;

DEFINE_string(output_dir, "/tmp/opencode/align_ops/infini", "export directory");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_string(op, "conv", "conv|bn|relu|relu6|maxpool|gap|linear|ce|flatten");
DEFINE_int32(n, 2, "batch size");
DEFINE_int32(c, 2, "channels");
DEFINE_int32(h, 4, "height");
DEFINE_int32(w, 4, "width");
DEFINE_int32(out_channels, 3, "conv output channels");
DEFINE_int32(kernel, 3, "kernel size");
DEFINE_int32(stride, 1, "stride");
DEFINE_int32(padding, 1, "padding");
DEFINE_int32(groups, 1, "conv groups");
DEFINE_bool(bias, true, "use bias");
DEFINE_bool(train, true, "batch-norm training mode");
DEFINE_int32(in_features, 8, "linear input features");
DEFINE_int32(out_features, 4, "linear output features");

namespace {
std::vector<float> MakeData(size_t count, uint64_t offset, float scale) {
  std::vector<float> data(count);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t j = static_cast<uint64_t>(i) + offset;
    const uint64_t hash = (j * 2654435761ULL) & 0xFFFFFFULL;
    const float raw = static_cast<float>(hash) / 16777215.0f - 0.5f;
    data[i] = raw * scale;
  }
  return data;
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &data,
                                   const std::vector<int64_t> &dims,
                                   const Device &device,
                                   bool requires_grad = false) {
  auto tensor =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

void WriteFloats(const std::filesystem::path &path,
                 const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(static_cast<const char *>(cpu.DataPtr()), cpu.SizeInBytes());
}

void WriteEmpty(const std::filesystem::path &path) {
  std::ofstream ofs(path, std::ios::binary);
}

void WriteNames(const std::filesystem::path &path,
                const std::vector<std::string> &names) {
  std::ofstream ofs(path);
  for (const auto &name : names) {
    ofs << name << "\n";
  }
}

using NamedTensor = std::pair<std::string, std::shared_ptr<Tensor>>;

std::vector<NamedTensor> SortedNamed(const std::shared_ptr<nn::Module> &module,
                                     bool buffers) {
  auto items = buffers ? module->NamedBuffers() : module->NamedParameters();
  std::sort(items.begin(), items.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  return items;
}

void WriteGrads(const std::filesystem::path &dir,
                const std::shared_ptr<nn::Module> &module) {
  auto params = SortedNamed(module, false);
  std::vector<std::string> names;
  std::ofstream data(dir / "param_grads.bin", std::ios::binary);
  for (const auto &[name, param] : params) {
    auto grad = param->grad();
    CHECK(grad) << "missing gradient for " << name;
    names.push_back(name);
    auto cpu = grad->To(Device());
    data.write(static_cast<const char *>(cpu.DataPtr()), cpu.SizeInBytes());
  }
  WriteNames(dir / "param_names.txt", names);
}

void WriteBuffers(const std::filesystem::path &dir,
                  const std::shared_ptr<nn::Module> &module) {
  auto buffers = SortedNamed(module, true);
  std::vector<std::string> names;
  std::ofstream data(dir / "buffers.bin", std::ios::binary);
  for (const auto &[name, buffer] : buffers) {
    if (name.find("num_batches_tracked") != std::string::npos) {
      continue;
    }
    names.push_back(name);
    auto cpu = buffer->To(Device());
    data.write(static_cast<const char *>(cpu.DataPtr()), cpu.SizeInBytes());
  }
  WriteNames(dir / "buffer_names.txt", names);
}

void ExportCommon(const std::filesystem::path &dir,
                  const std::shared_ptr<Tensor> &output,
                  const std::shared_ptr<Tensor> &input) {
  WriteFloats(dir / "output.bin", output);
  WriteFloats(dir / "input_grad.bin", input->grad());
}
}  // namespace

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  const Device device =
      FLAGS_device == "cpu" ? Device() : Device(Device::DeviceType::kCUDA, 0);
  const std::filesystem::path dir(FLAGS_output_dir);
  std::filesystem::create_directories(dir);
  CHECK_GT(FLAGS_n, 0);

  if (FLAGS_op == "conv") {
    CHECK_GT(FLAGS_c, 0);
    CHECK_GT(FLAGS_out_channels, 0);
    CHECK_GT(FLAGS_kernel, 0);
    CHECK_GT(FLAGS_stride, 0);
    CHECK_GT(FLAGS_groups, 0);
    auto conv = std::make_shared<nn::Conv2d>(
        FLAGS_c, FLAGS_out_channels, FLAGS_kernel, FLAGS_stride, FLAGS_padding,
        FLAGS_groups, FLAGS_bias, 1, device);
    const auto w_count = static_cast<size_t>(FLAGS_out_channels) *
                         static_cast<size_t>(FLAGS_c / FLAGS_groups) *
                         static_cast<size_t>(FLAGS_kernel) *
                         static_cast<size_t>(FLAGS_kernel);
    *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
        MakeTensor(MakeData(w_count, 12345, 0.5f),
                   {FLAGS_out_channels, FLAGS_c / FLAGS_groups, FLAGS_kernel,
                    FLAGS_kernel},
                   device, true);
    if (FLAGS_bias) {
      *conv->mutable_parameter(nn::Conv2d::kParamBiasName) =
          MakeTensor(MakeData(FLAGS_out_channels, 54321, 0.5f),
                     {FLAGS_out_channels}, device, true);
    }
    const auto x_count =
        static_cast<size_t>(FLAGS_n) * FLAGS_c * FLAGS_h * FLAGS_w;
    auto x = MakeTensor(MakeData(x_count, 0, 3.0f),
                        {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, true);
    auto y = (*conv)({x})[0];
    const int64_t oh =
        (FLAGS_h + 2 * FLAGS_padding - FLAGS_kernel) / FLAGS_stride + 1;
    const int64_t ow =
        (FLAGS_w + 2 * FLAGS_padding - FLAGS_kernel) / FLAGS_stride + 1;
    CHECK_GT(oh, 0);
    CHECK_GT(ow, 0);
    const auto dy_count = static_cast<size_t>(FLAGS_n) * FLAGS_out_channels *
                          static_cast<size_t>(oh) * static_cast<size_t>(ow);
    auto dy = MakeTensor(MakeData(dy_count, 99991, 1.0f),
                         {FLAGS_n, FLAGS_out_channels, oh, ow}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteGrads(dir, conv);
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  if (FLAGS_op == "bn") {
    CHECK_GT(FLAGS_c, 0);
    auto bn = std::make_shared<nn::BatchNorm2d>(FLAGS_c, 1e-5, 0.1f, device);
    const auto weight_data = MakeData(FLAGS_c, 300, 0.2f);
    std::vector<float> weights(weight_data.size());
    for (size_t i = 0; i < weight_data.size(); ++i) {
      weights[i] = 1.0f + weight_data[i];
    }
    const auto var_raw = MakeData(FLAGS_c, 200, 0.5f);
    std::vector<float> var(FLAGS_c);
    for (size_t i = 0; i < var.size(); ++i) {
      var[i] = 0.5f + std::fabs(var_raw[i]);
    }
    *bn->mutable_parameter(nn::BatchNorm2d::kParamWeightName) =
        MakeTensor(weights, {FLAGS_c}, device, true);
    *bn->mutable_parameter(nn::BatchNorm2d::kParamBiasName) =
        MakeTensor(MakeData(FLAGS_c, 400, 0.2f), {FLAGS_c}, device, true);
    *bn->mutable_buffer(nn::BatchNorm2d::kRunningMeanName) =
        MakeTensor(MakeData(FLAGS_c, 100, 1.0f), {FLAGS_c}, device);
    *bn->mutable_buffer(nn::BatchNorm2d::kRunningVarName) =
        MakeTensor(var, {FLAGS_c}, device);
    if (FLAGS_train) {
      bn->Train();
    } else {
      bn->Eval();
    }
    const auto x_count =
        static_cast<size_t>(FLAGS_n) * FLAGS_c * FLAGS_h * FLAGS_w;
    auto x = MakeTensor(MakeData(x_count, 0, 3.0f),
                        {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, true);
    auto y = (*bn)({x})[0];
    auto dy = MakeTensor(MakeData(x_count, 99991, 1.0f),
                         {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteGrads(dir, bn);
    WriteBuffers(dir, bn);
    return 0;
  }

  if (FLAGS_op == "linear") {
    CHECK_GT(FLAGS_in_features, 0);
    CHECK_GT(FLAGS_out_features, 0);
    auto linear = std::make_shared<nn::Linear>(
        FLAGS_in_features, FLAGS_out_features, FLAGS_bias, device);
    *linear->mutable_parameter(nn::Linear::kParamWeightName) = MakeTensor(
        MakeData(static_cast<size_t>(FLAGS_out_features) * FLAGS_in_features,
                 12345, 0.5f),
        {FLAGS_out_features, FLAGS_in_features}, device, true);
    if (FLAGS_bias) {
      *linear->mutable_parameter(nn::Linear::kParamBiasName) =
          MakeTensor(MakeData(FLAGS_out_features, 54321, 0.5f),
                     {FLAGS_out_features}, device, true);
    }
    auto x = MakeTensor(
        MakeData(static_cast<size_t>(FLAGS_n) * FLAGS_in_features, 0, 3.0f),
        {FLAGS_n, FLAGS_in_features}, device, true);
    auto y = (*linear)({x})[0];
    auto dy =
        MakeTensor(MakeData(static_cast<size_t>(FLAGS_n) * FLAGS_out_features,
                            99991, 1.0f),
                   {FLAGS_n, FLAGS_out_features}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteGrads(dir, linear);
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  if (FLAGS_op == "relu" || FLAGS_op == "relu6") {
    std::shared_ptr<nn::Module> act;
    if (FLAGS_op == "relu") {
      act = std::make_shared<nn::ReLU>();
    } else {
      act = std::make_shared<nn::ReLU6>();
    }
    const auto count =
        static_cast<size_t>(FLAGS_n) * FLAGS_c * FLAGS_h * FLAGS_w;
    auto x = MakeTensor(MakeData(count, 0, 3.0f),
                        {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, true);
    auto y = (*act)({x})[0];
    auto dy = MakeTensor(MakeData(count, 99991, 1.0f),
                         {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteNames(dir / "param_names.txt", {});
    WriteEmpty(dir / "param_grads.bin");
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  if (FLAGS_op == "maxpool") {
    CHECK_GT(FLAGS_kernel, 0);
    CHECK_GT(FLAGS_stride, 0);
    nn::MaxPool2d pool(FLAGS_kernel, FLAGS_stride, FLAGS_padding, device);
    const auto count =
        static_cast<size_t>(FLAGS_n) * FLAGS_c * FLAGS_h * FLAGS_w;
    auto x = MakeTensor(MakeData(count, 0, 3.0f),
                        {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, true);
    auto y = pool({x})[0];
    const int64_t oh =
        (FLAGS_h + 2 * FLAGS_padding - FLAGS_kernel) / FLAGS_stride + 1;
    const int64_t ow =
        (FLAGS_w + 2 * FLAGS_padding - FLAGS_kernel) / FLAGS_stride + 1;
    CHECK_GT(oh, 0);
    CHECK_GT(ow, 0);
    auto dy = MakeTensor(
        MakeData(static_cast<size_t>(FLAGS_n) * FLAGS_c * oh * ow, 99991, 1.0f),
        {FLAGS_n, FLAGS_c, oh, ow}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteNames(dir / "param_names.txt", {});
    WriteEmpty(dir / "param_grads.bin");
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  if (FLAGS_op == "gap") {
    nn::AdaptiveAvgPool2d gap;
    const auto count =
        static_cast<size_t>(FLAGS_n) * FLAGS_c * FLAGS_h * FLAGS_w;
    auto x = MakeTensor(MakeData(count, 0, 3.0f),
                        {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, true);
    auto y = gap({x})[0];
    auto dy = MakeTensor(
        MakeData(static_cast<size_t>(FLAGS_n) * FLAGS_c, 99991, 1.0f),
        {FLAGS_n, FLAGS_c, 1, 1}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteNames(dir / "param_names.txt", {});
    WriteEmpty(dir / "param_grads.bin");
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  if (FLAGS_op == "flatten") {
    nn::Flatten flatten;
    const auto count =
        static_cast<size_t>(FLAGS_n) * FLAGS_c * FLAGS_h * FLAGS_w;
    auto x = MakeTensor(MakeData(count, 0, 3.0f),
                        {FLAGS_n, FLAGS_c, FLAGS_h, FLAGS_w}, device, true);
    auto y = flatten({x})[0];
    auto dy = MakeTensor(MakeData(count, 99991, 1.0f),
                         {FLAGS_n, FLAGS_c * FLAGS_h * FLAGS_w}, device, false);
    y->Backward(dy);
    ExportCommon(dir, y, x);
    WriteNames(dir / "param_names.txt", {});
    WriteEmpty(dir / "param_grads.bin");
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  if (FLAGS_op == "ce") {
    CHECK_GT(FLAGS_n, 0);
    auto logits =
        MakeTensor(MakeData(static_cast<size_t>(FLAGS_n) * 10, 0, 3.0f),
                   {FLAGS_n, 10}, device, true);
    std::vector<int64_t> labels(FLAGS_n);
    for (int64_t i = 0; i < FLAGS_n; ++i) {
      labels[i] = (i * 7 + 3) % 10;
    }
    auto target_cpu = std::make_shared<Tensor>(std::vector<int64_t>{FLAGS_n},
                                               DataType::kINT64, Device());
    std::copy(labels.begin(), labels.end(),
              static_cast<int64_t *>(target_cpu->DataPtr()));
    auto target = std::make_shared<Tensor>(target_cpu->To(device));
    nn::CrossEntropyLoss criterion;
    auto loss = criterion.Forward({logits, target})[0];
    loss->Backward();
    WriteFloats(dir / "output.bin", loss);
    WriteFloats(dir / "input_grad.bin", logits->grad());
    WriteNames(dir / "param_names.txt", {});
    WriteEmpty(dir / "param_grads.bin");
    WriteNames(dir / "buffer_names.txt", {});
    WriteEmpty(dir / "buffers.bin");
    return 0;
  }

  LOG(FATAL) << "Unknown op: " << FLAGS_op;
  return 0;
}
