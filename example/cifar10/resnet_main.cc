#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/cifar_dataset.h"
#if defined(CIFAR_MOBILENET_V2)
#include "example/cifar10/mobilenet_v2.h"
#else
#include "example/cifar10/resnet18.h"
#endif

using namespace infini_train;
namespace fs = std::filesystem;
using Ptr = std::shared_ptr<Tensor>;
namespace {
constexpr int kSeed = 5090;
constexpr int kScheduleEpochs = 20;

float EpochLearningRate(int epoch) {
  return 0.05 * (1 + std::cos(std::numbers::pi * epoch / kScheduleEpochs));
}

void Shuffle(std::vector<size_t> &order, int epoch) {
  std::seed_seq seeds{kSeed, epoch};
  std::mt19937 rng(seeds);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
}

#if defined(CIFAR_MOBILENET_V2)
using Model = cifar10::MobileNetV2;
#else
using Model = cifar10::ResNet18;
#endif

void Load(const fs::path &path, const Ptr &tensor) {
  Tensor host(tensor->Dims(), tensor->Dtype());
  std::ifstream f(path, std::ios::binary);
  if (fs::file_size(path) != host.SizeInBytes() ||
      !f.read(static_cast<char *>(host.DataPtr()), host.SizeInBytes()))
    throw std::runtime_error(path.string());
  tensor->CopyFrom(std::make_shared<Tensor>(host.To(tensor->GetDevice())));
}
std::pair<Ptr, Ptr> Batch(const cifar10::CifarDataset &ds,
                          std::span<const size_t> ids, Device device,
                          bool center = false, uint64_t *input_hash = nullptr) {
  auto n = static_cast<int64_t>(ids.size());
  Tensor images({n, 3, 32, 32}, DataType::kFLOAT32),
      labels({n}, DataType::kINT64);
  for (size_t i = 0; i < ids.size(); ++i) {
    auto [x, y] = center ? ds.Sample(ids[i], {}) : ds[ids[i]];
    std::memcpy(static_cast<float *>(images.DataPtr()) + 3072 * i, x->DataPtr(),
                x->SizeInBytes());
    static_cast<int64_t *>(labels.DataPtr())[i] =
        *static_cast<const int64_t *>(y->DataPtr());
  }
  if (input_hash) {
    uint64_t hash = 14695981039346656037ULL;
    for (const auto *tensor : {&images, &labels}) {
      const auto *bytes = static_cast<const unsigned char *>(tensor->DataPtr());
      for (size_t i = 0; i < tensor->SizeInBytes(); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
      }
    }
    *input_hash = hash;
  }
  return {std::make_shared<Tensor>(images.To(device)),
          std::make_shared<Tensor>(labels.To(device))};
}

struct Evaluation {
  size_t correct;
  size_t total;
  double loss;
};

Evaluation Evaluate(nn::Module &model, const cifar10::CifarDataset &test,
                    Device device, size_t batch) {
  model.Eval();
  autograd::NoGradGuard guard;
  nn::CrossEntropyLoss ce;
  std::vector<size_t> test_ids(test.Size());
  std::iota(test_ids.begin(), test_ids.end(), 0);
  double test_sum = 0;
  size_t correct = 0;
  for (size_t i = 0; i < test_ids.size(); i += batch) {
    auto ids =
        std::span(test_ids).subspan(i, std::min(batch, test_ids.size() - i));
    auto [x, y] = Batch(test, ids, device);
    auto logits = model({x})[0];
    auto loss = ce({logits, y})[0]->To(Device());
    test_sum += ids.size() * (*static_cast<const float *>(loss.DataPtr()));
    auto host = logits->To(Device()), labels = y->To(Device());
    for (size_t j = 0; j < ids.size(); ++j) {
      const auto *row = static_cast<const float *>(host.DataPtr()) + 10 * j;
      correct += (std::max_element(row, row + 10) - row ==
                  static_cast<const int64_t *>(labels.DataPtr())[j]);
    }
  }
  if (!std::isfinite(test_sum)) throw std::runtime_error("Nonfinite test loss");
  return {correct, test_ids.size(), test_sum / test_ids.size()};
}

void SyncDevice(Device device) {
  if (!device.IsCPU())
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}

void Epochs(nn::Module &model, optimizers::SGD &opt, Device dev,
            cifar10::CifarDataset &training, const fs::path &data,
            int batch, int end, size_t short_steps, bool benchmark = false) {
  int start = 0, step = 0;
  cifar10::CifarDataset test(data, false);
  std::vector<size_t> order(training.Size());
  nn::CrossEntropyLoss ce;
  std::cout << std::setprecision(10);
  for (int epoch = start; epoch < end; ++epoch) {
    training.SetEpoch(epoch);
    order.resize(training.Size());
    Shuffle(order, epoch);
    if (short_steps) order.resize(std::min(order.size(), short_steps * batch));
    opt.set_learning_rate(EpochLearningRate(epoch));
    model.Train();
    double sum = 0;
    auto begin = std::chrono::steady_clock::now();
    for (size_t i = 0; i < order.size(); i += batch) {
      const auto step_begin = std::chrono::steady_clock::now();
      auto ids = std::span(order).subspan(
          i, std::min<size_t>(batch, order.size() - i));
      auto [x, y] = Batch(training, ids, dev);
      opt.ZeroGrad();
      auto loss = ce({model({x})[0], y})[0];
      loss->Backward();
      opt.Step();
      auto host = loss->To(Device());
      auto value = *static_cast<float *>(host.DataPtr());
      if (benchmark) SyncDevice(dev);
      if (!std::isfinite(value))
        throw std::runtime_error("Nonfinite training loss");
      sum += ids.size() * value;
      if (benchmark) {
        const auto secs = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - step_begin)
                              .count();
        std::cout << "STEP " << ++step << " " << ids.size() << " "
                  << opt.learning_rate() << " " << value << " 0 " << secs
                  << std::endl;
        continue;
      }
      std::cout << "TRAIN " << epoch + 1 << " " << ++step << " " << ids.size()
                << " " << ids.front() << " " << opt.learning_rate() << " "
                << value << std::endl;
      if (short_steps) {
        const auto step_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          step_begin)
                .count();
        std::cout << "STEP_SECONDS " << step << " " << ids.size() << " "
                  << step_seconds << std::endl;
      }
    }
    if (!dev.IsCPU())
      core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
    auto secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    if (benchmark) {
      std::cout << "TRAIN_SECONDS " << secs << std::endl;
      if (order.size() != training.Size()) return;
      const auto evaluation = Evaluate(model, test, dev, batch);
      std::cout << "EVAL " << evaluation.correct << " " << evaluation.total
                << " " << evaluation.loss << "\nEPOCH_TOTAL_SECONDS "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - begin)
                       .count()
                << std::endl;
      return;
    }
    const auto eval_begin = std::chrono::steady_clock::now();
    auto evaluation = Evaluate(model, test, dev, batch);
    if (short_steps)
      std::cout << "EVAL_SECONDS "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - eval_begin)
                       .count()
                << std::endl;
    std::cout << (short_steps ? "SHORT " : "EPOCH ") << epoch + 1 << " " << step
              << " " << opt.learning_rate() << " " << sum / order.size() << " "
              << evaluation.loss << " " << evaluation.correct << " "
              << evaluation.total << " " << secs << " " << order.size() / secs
              << std::endl;
  }
}

}  // namespace
int main(int argc, char **argv) {
  if (argc == 4 && std::string(argv[1]) == "benchmark-order") {
    cifar10::CifarDataset training(argv[2], true, kSeed);
    std::vector<size_t> order(training.Size());
    Shuffle(order, 0);
    std::ofstream out(argv[3]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (auto index : order) {
      const auto crop = cifar10::TrainingCrop(kSeed, 0, index);
      out << index << " " << crop.top << " " << crop.left << " " << crop.flip
          << "\n";
    }
    return 0;
  }
  if (argc != 8)
    throw std::invalid_argument(
        "cifar_resnet18 or cifar_mobilenet_v2 cpu|cuda "
        "train|train-short|benchmark DATA ORACLE OUTPUT BATCH STEPS_OR_END_EPOCH");
  auto device = Device(Device::ParseType(argv[1]).value(), 0);
  std::string mode = argv[2];
  const bool benchmark = mode == "benchmark";
  const bool short_run = mode == "train-short" || benchmark;
  if (mode != "train" && !short_run) throw std::invalid_argument("mode");
  cifar10::CifarDataset ds(argv[3], true);
  fs::path oracle = argv[4], output = argv[5];
  fs::create_directories(output);
  int n = std::stoi(argv[6]), steps = std::stoi(argv[7]);
  if (n <= 0 || size_t(n) > ds.Size() || steps <= 0 ||
      (!short_run && steps > 20) ||
      (short_run && size_t(steps) > (ds.Size() + n - 1) / n))
    throw std::invalid_argument("batch/steps");
  auto model_ptr = std::make_shared<Model>(device);
  auto &model = *model_ptr;
  for (auto &[key, t] : model.StateDict()) Load(oracle / ("init." + key), t);
  auto params = model.NamedParameters();
  optimizers::SGD opt(params, 0.1f, 0.9f, 0.0005f);
  Epochs(model, opt, device, ds, argv[3], n, short_run ? 1 : steps,
         short_run ? steps : 0, benchmark);
  return 0;
}
