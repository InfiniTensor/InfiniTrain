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
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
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
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/utils.h"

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
constexpr char kCheckpointVersion[] = "cifar-mobilenet-v2-cos20-v1";
constexpr bool kIsResNet = false;
#else
using Model = cifar10::ResNet18;
constexpr char kCheckpointVersion[] = "cifar-resnet18-cos20-v1";
constexpr bool kIsResNet = true;
#endif

void Dump(const fs::path &path, const Ptr &tensor) {
  auto host = tensor->To(Device());
  std::ofstream f(path, std::ios::binary);
  if (!f.write(static_cast<const char *>(host.DataPtr()), host.SizeInBytes()))
    throw std::runtime_error(path.string());
}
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

void VerifyReload(const auto &expected, const auto &actual) {
  if (expected.size() != actual.size())
    throw std::runtime_error("Checkpoint key count mismatch");
  for (const auto &[key, tensor] : expected) {
    auto host = actual.at(key)->To(Device());
    if (host.SizeInBytes() != tensor->SizeInBytes() ||
        std::memcmp(host.DataPtr(), tensor->DataPtr(), host.SizeInBytes()))
      throw std::runtime_error("Checkpoint reload mismatch: " + key);
  }
}

#if defined(CIFAR_MOBILENET_V2)
void AlignBlocks(Device device, const fs::path &reference,
                 const fs::path &out) {
  auto model = std::make_shared<Model>(device);
  for (const auto &[key, tensor] : model->StateDict())
    Load(reference / ("init." + key), tensor);
  fs::create_directories(out);
  std::ifstream shapes(reference / "block-shapes.txt");
  if (!shapes) throw std::runtime_error("Cannot open block-shapes.txt");
  int count = 0;
  std::string key;
  int64_t n, c, h, w;
  while (shapes >> key >> n >> c >> h >> w) {
    auto block = model->mutable_module(key);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{n, c, h, w},
                                      DataType::kFLOAT32, device);
    Load(reference / (key + ".x"), x);
    x->RequiresGrad();
    auto y = (*block)({x}).at(0);
    auto dy = std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, device);
    Load(reference / (key + ".upstream"), dy);
    Dump(out / (key + ".y"), y);
    y->Backward(dy);
    Dump(out / (key + ".dx"), x->grad());
    for (const auto &[name, parameter] : block->NamedParameters())
      Dump(out / (key + ".grad." + name), parameter->grad());
    ++count;
  }
  if (!shapes.eof() || count == 0)
    throw std::runtime_error("Invalid InvertedResidual fixture shapes");
}
#endif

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
            const fs::path &out, int batch, int end, const fs::path &resume,
            const std::string &checkpoint_version, size_t short_steps,
            bool benchmark = false) {
  int start = 0, step = 0;
  int batches = (training.Size() + batch - 1) / batch;
  if (!resume.empty()) {
    int saved_batch = 0, saved_seed = 0;
    std::ifstream meta(resume / "epoch.txt");
    std::string version;
    if (!(meta >> version >> start >> step >> saved_batch >> saved_seed) ||
        version != checkpoint_version || saved_batch != batch ||
        saved_seed != kSeed || start < 1 || start >= end ||
        step != start * batches)
      throw std::runtime_error("Incompatible epoch checkpoint");
    auto saved_model = Checkpoint::LoadStateDictFile(resume / "model.bin");
    model.LoadStateDict(saved_model);
    auto momentum = Checkpoint::LoadStateDictFile(resume / "sgd.bin");
    if (momentum.size() != model.NamedParameters().size())
      throw std::runtime_error("Incomplete SGD state");
    opt.LoadStateDict(momentum);
    VerifyReload(saved_model, model.StateDict());
    VerifyReload(momentum, opt.StateDict());
    std::cout << "RELOAD " << start << " " << step << " " << saved_model.size()
              << " " << momentum.size() << std::endl;
  }
  cifar10::CifarDataset test(data, false);
  std::vector<size_t> order(training.Size());
  nn::CrossEntropyLoss ce;
  std::cout << std::setprecision(10);
  for (int epoch = start; epoch < end; ++epoch) {
    auto checkpoint =
        out / (short_steps ? "short-checkpoint"
                           : "epoch-" + std::to_string(epoch + 1));
    if (fs::exists(checkpoint))
      throw std::runtime_error("Checkpoint already exists: " +
                               checkpoint.string());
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
    auto tmp = checkpoint.string() + ".partial";
    if (!fs::create_directory(tmp))
      throw std::runtime_error("Incomplete or active checkpoint: " + tmp);
    Checkpoint::SaveStateDictFile(fs::path(tmp) / "model.bin",
                                  model.StateDict());
    Checkpoint::SaveStateDictFile(fs::path(tmp) / "sgd.bin", opt.StateDict());
    std::ofstream meta(fs::path(tmp) / "epoch.txt");
    meta.exceptions(std::ios::badbit | std::ios::failbit);
    meta << checkpoint_version << (short_steps ? "-short" : "") << " "
         << epoch + 1 << " " << step << " " << batch << " " << kSeed << "\n";
    meta.close();
    fs::rename(tmp, checkpoint);
    std::cout << (short_steps ? "SHORT " : "EPOCH ") << epoch + 1 << " " << step
              << " " << opt.learning_rate() << " " << sum / order.size() << " "
              << evaluation.loss << " " << evaluation.correct << " "
              << evaluation.total << " " << secs << " " << order.size() / secs
              << std::endl;
  }
}

#if !defined(CIFAR_MOBILENET_V2)
namespace parallel = nn::parallel;
using State = std::unordered_map<std::string, Ptr>;
constexpr char kResumeVersion[] = "cifar-resnet18-step-cos20-v1";

State ModelBuffers(const nn::Module &model) {
  auto state = model.StateDict();
  for (const auto &[name, tensor] : model.NamedParameters()) state.erase(name);
  return state;
}

void RankBarrier(const parallel::ProcessGroup *group, Device device) {
  if (!group) return;
  auto token = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, device);
  token->Fill(0.f);
  group->AllReduce(token);
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}

float LossValue(const Ptr &loss) {
  auto host = loss->To(Device());
  const auto value = *static_cast<const float *>(host.DataPtr());
  if (!std::isfinite(value))
    throw std::runtime_error("Nonfinite training loss");
  return value;
}

int RunResNetState(int argc, char **argv, bool gradient_probe,
                   bool benchmark = false) {
  if ((gradient_probe && argc != 7) ||
      (!gradient_probe && argc != 9 && argc != 10))
    throw std::invalid_argument(
        "cuda|cpu grad-probe DATA INIT_DIR OUT LOCAL_BATCH\n"
        "cuda|cpu train-state DATA INIT_DIR OUT GLOBAL_BATCH END_EPOCH "
        "STOP_STEP [RESUME_DIR]");

  parallel::global::InitAllEnv(1);
  const int rank = parallel::global::GetGlobalProcRank();
  const int world = parallel::global::GetWorldSize();
  const int local_rank = parallel::global::GetLocalProcRank();
  auto device = Device(Device::ParseType(argv[1]).value(), local_rank);
  if (world < 1 || world > 2 || local_rank != rank || rank < 0 ||
      rank >= world || (world == 2 && !device.IsCUDA()))
    throw std::invalid_argument("Run on one device or two local CUDA ranks");
  parallel::global::thread_global_rank = rank;
  core::DeviceGuard device_guard(device);

  const fs::path data = argv[3], init = argv[4], out = argv[5];
  const std::string rank_name = "rank-" + std::to_string(rank);
  const fs::path resume = argc == 10 ? argv[9] : "";
  const int batch = std::stoi(argv[6]);
  const int end = gradient_probe ? 1 : std::stoi(argv[7]);
  const int stop = gradient_probe ? 0 : std::stoi(argv[8]);
  cifar10::CifarDataset training(data, true, kSeed);
  const int samples = training.Size();
  if (batch < 1 || batch > samples || end < 1 || end > kScheduleEpochs ||
      stop < 0 ||
      (!gradient_probe && (batch % world || (samples % batch) % world)))
    throw std::invalid_argument(
        "Invalid batch, tail split, epoch or stop step");
  const int batches = (samples + batch - 1) / batch;
  if (stop > batches * end) throw std::invalid_argument("Stop past end epoch");

  auto model = std::make_shared<Model>(device);
  auto params = model->NamedParameters();
  optimizers::SGD opt(params, 0.1f, 0.9f, 0.0005f);
  int step = 0;
  fs::create_directories(out);
  const auto log_path = out / (rank_name + ".log");
  if (fs::exists(log_path)) throw std::runtime_error("Rank log already exists");
  std::ofstream log(log_path);
  log.exceptions(std::ios::failbit | std::ios::badbit);
  log << std::setprecision(10) << "RANK " << rank << " " << world << " "
      << static_cast<int>(device.index()) << std::endl;
  if (resume.empty()) {
    for (const auto &[key, tensor] : model->StateDict())
      Load(init / ("init." + key), tensor);
  } else {
    std::ifstream meta(resume / "progress.txt");
    std::string version;
    int saved_batch, saved_world, saved_seed, saved_samples, saved_epoch;
    int saved_cursor, schedule_epochs;
    float saved_lr;
    if (!(meta >> version >> step >> saved_batch >> saved_world >> saved_seed >>
          saved_samples >> saved_epoch >> saved_cursor >> schedule_epochs >>
          saved_lr) ||
        version != kResumeVersion || step < 1 || step >= batches * end ||
        (stop && step >= stop) || saved_batch != batch ||
        saved_world != world || saved_seed != kSeed ||
        saved_samples != samples || saved_epoch != (step - 1) / batches ||
        saved_cursor != step - saved_epoch * batches ||
        schedule_epochs != kScheduleEpochs ||
        saved_lr != EpochLearningRate(saved_epoch))
      throw std::runtime_error("Incompatible step checkpoint");

    auto state = Checkpoint::LoadStateDictFile(resume / "model.bin");
    if (rank != 0) {
      auto local =
          Checkpoint::LoadStateDictFile(resume / (rank_name + "-bn.bin"));
      auto buffers = ModelBuffers(*model);
      if (local.size() != buffers.size())
        throw std::runtime_error("Incomplete rank buffers");
      for (const auto &[key, tensor] : buffers) state.at(key) = local.at(key);
    }
    auto momentum = Checkpoint::LoadStateDictFile(resume / "sgd.bin");
    if (momentum.size() != params.size())
      throw std::runtime_error("Incomplete SGD state");
    model->LoadStateDict(state);
    opt.LoadStateDict(momentum);
    VerifyReload(state, model->StateDict());
    VerifyReload(momentum, opt.StateDict());
    log << "RELOAD " << step << " " << state.size() << " " << momentum.size()
        << " " << ModelBuffers(*model).size() << " " << saved_lr << std::endl;
  }

  std::unique_ptr<parallel::DistributedDataParallel> ddp;
  const parallel::ProcessGroup *group = nullptr;
  if (world == 2) {
    auto *factory = parallel::ProcessGroupFactory::Instance(device.type());
    group = factory->GetOrCreate(
        parallel::GetDataParallelWithContextProcessGroupName(rank),
        parallel::GetDataParallelWithContextGroupRanks(rank));
    ddp = std::make_unique<parallel::DistributedDataParallel>(
        model, device.Rank(), parallel::DistributedDataParallelConfig{});
  }
  auto named_buffers = ModelBuffers(*model);
  std::vector<std::string> buffer_names;
  for (const auto &[name, tensor] : named_buffers) buffer_names.push_back(name);
  std::sort(buffer_names.begin(), buffer_names.end());
  std::vector<Ptr> buffers;
  for (const auto &name : buffer_names)
    buffers.push_back(named_buffers.at(name));

  nn::CrossEntropyLoss ce;
  const auto backward = [&](const Ptr &x, const Ptr &y) {
    opt.ZeroGrad();
    if (group) group->Broadcast(buffers, 0);
    auto outputs = ddp ? (*ddp)({x}) : (*model)({x});
    auto loss = ce({outputs.at(0), y}).at(0);
    loss->Backward();
    if (ddp) ddp->FinishGradSync();
    return loss;
  };
  std::vector<size_t> order(samples);
  if (gradient_probe) {
    if (rank != 0) {
      for (const auto &buffer : buffers) buffer->Fill(17.f);
    }
    if (group) group->Broadcast(buffers, 0);
    State initial_buffers;
    for (const auto &[name, buffer] : named_buffers) {
      auto host = std::make_shared<Tensor>(buffer->Dims(), buffer->Dtype());
      Load(init / ("init." + name), host);
      initial_buffers.emplace(name, std::move(host));
    }
    VerifyReload(initial_buffers, named_buffers);
    log << "BN_BROADCAST " << buffers.size() << std::endl;
    Shuffle(order, 0);
    uint64_t input_hash;
    auto [x, y] = Batch(training, std::span(order).first(batch), device, false,
                        &input_hash);
    const auto loss = backward(x, y);
    auto grads = out / (rank_name + "-grad");
    if (!fs::create_directory(grads))
      throw std::runtime_error("Gradient output already exists");
    for (const auto &[name, parameter] : params) {
      if (!parameter->grad())
        throw std::runtime_error("Missing gradient: " + name);
      Dump(grads / name, parameter->grad());
    }
    log << "GRAD " << params.size() << " " << input_hash << " "
        << LossValue(loss) << std::endl;
    return 0;
  }

  std::ofstream indices(out / (rank_name + "-indices.txt"));
  indices.exceptions(std::ios::failbit | std::ios::badbit);
  const auto save = [&](const fs::path &checkpoint, int epoch, int cursor) {
    auto tmp = fs::path(checkpoint.string() + ".partial");
    if (rank == 0 && (fs::exists(checkpoint) || !fs::create_directory(tmp)))
      throw std::runtime_error("Checkpoint path already exists");
    RankBarrier(group, device);
    if (rank == 0) {
      Checkpoint::SaveStateDictFile(tmp / "model.bin", model->StateDict());
      Checkpoint::SaveStateDictFile(tmp / "sgd.bin", opt.StateDict());
      std::ofstream meta(tmp / "progress.txt");
      meta.exceptions(std::ios::failbit | std::ios::badbit);
      // Shuffle and augmentation are independently reproducible from this seed,
      // epoch and the next global batch cursor. ResNet-18 has no stochastic
      // layer.
      meta << std::setprecision(10) << kResumeVersion << " " << step << " "
           << batch << " " << world << " " << kSeed << " " << samples << " "
           << epoch << " " << cursor << " " << kScheduleEpochs << " "
           << opt.learning_rate() << "\n";
      meta.close();
    } else {
      Checkpoint::SaveStateDictFile(tmp / (rank_name + "-bn.bin"),
                                    named_buffers);
    }
    RankBarrier(group, device);
    if (rank == 0) fs::rename(tmp, checkpoint);
    RankBarrier(group, device);
  };
  for (int epoch = step / batches; epoch < end; ++epoch) {
    int cursor = step % batches;
    Shuffle(order, epoch);
    training.SetEpoch(epoch);
    opt.set_learning_rate(EpochLearningRate(epoch));
    model->Train();
    RankBarrier(group, device);
    const auto begin = std::chrono::steady_clock::now();
    for (; cursor < batches; ++cursor) {
      const auto step_begin = std::chrono::steady_clock::now();
      const int offset = cursor * batch;
      const int local_batch = std::min(batch, samples - offset) / world;
      auto ids =
          std::span(order).subspan(offset + rank * local_batch, local_batch);
      uint64_t input_hash = 0;
      auto [x, y] = Batch(training, ids, device, false,
                          stop && !benchmark ? &input_hash : nullptr);
      const auto loss = backward(x, y);
      opt.Step();
      const auto value = LossValue(loss);
      if (benchmark) SyncDevice(device);
      const auto seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - step_begin)
                               .count();
      ++step;
      log << "STEP " << step << " " << local_batch << " " << opt.learning_rate()
          << " " << value << " " << input_hash << " " << seconds << std::endl;
      if (benchmark && step == stop && cursor + 1 < batches) return 0;
      if (benchmark) continue;
      indices << step;
      for (auto id : ids) indices << " " << id;
      indices << "\n";
      if (step == stop && cursor + 1 < batches) {
        save(out / ("step-" + std::to_string(step)), epoch, cursor + 1);
        return 0;
      }
    }
    log << "EPOCH_SECONDS " << epoch + 1 << " "
        << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         begin)
               .count()
        << std::endl;
    if (rank == 0) {
      cifar10::CifarDataset test(data, false);
      const auto result = Evaluate(*model, test, device, batch);
      if (benchmark)
        log << "EPOCH_TOTAL_SECONDS "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             begin)
                   .count()
            << std::endl;
      log << "EVAL " << epoch + 1 << " " << result.correct << " "
          << result.total << " " << 100.0 * result.correct / result.total << " "
          << result.loss << std::endl;
    }
    if (benchmark) return 0;
    save(out / ("epoch-" + std::to_string(epoch + 1)), epoch, batches);
    if (step == stop) break;
  }
  return 0;
}
#endif
}  // namespace
int main(int argc, char **argv) {
#if !defined(CIFAR_MOBILENET_V2)
  if (argc > 2 && std::string(argv[2]) == "grad-probe")
    return RunResNetState(argc, argv, true);
  if (argc == 9 && std::string(argv[2]) == "benchmark-ddp")
    return RunResNetState(argc, argv, false, true);
  if (argc > 2 && std::string(argv[2]) == "train-state")
    return RunResNetState(argc, argv, false);
#endif
#if defined(CIFAR_MOBILENET_V2)
  if (argc == 5 && std::string(argv[2]) == "align-blocks") {
    AlignBlocks(Device(Device::ParseType(argv[1]).value(), 0), argv[3],
                argv[4]);
    return 0;
  }
#endif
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
  if (argc == 6 && std::string(argv[2]) == "eval-checkpoint") {
    auto device = Device(Device::ParseType(argv[1]).value(), 0);
    int batch = std::stoi(argv[5]);
    if (batch <= 0) throw std::invalid_argument("batch");
    cifar10::CifarDataset test(argv[3], false);
    auto model = std::make_shared<Model>(device);
    auto state = Checkpoint::LoadStateDictFile(argv[4]);
    model->LoadStateDict(state);
    VerifyReload(state, model->StateDict());
    const auto result = Evaluate(*model, test, device, batch);
    std::cout << std::setprecision(10) << "EVAL_CHECKPOINT " << result.correct
              << " " << result.total << " "
              << 100.0 * result.correct / result.total << " " << result.loss
              << std::endl;
    return 0;
  }
  if (argc != 8 && !(argc == 9 && std::string(argv[2]) == "train"))
    throw std::invalid_argument(
        "cifar_resnet18 or cifar_mobilenet_v2 cpu|cuda "
        "align|align-fixture|bench|benchmark|overfit|eval|diagnose|diagnose-"
        "first|train|train-"
        "short DATA "
        "ORACLE OUTPUT "
        "BATCH STEPS_OR_END_EPOCH [RESUME_DIR]\n"
        "cifar_resnet18 or cifar_mobilenet_v2 cpu|cuda eval-checkpoint DATA "
        "MODEL_BIN BATCH\n"
#if !defined(CIFAR_MOBILENET_V2)
        "cifar_resnet18 cpu|cuda grad-probe DATA INIT_DIR OUT LOCAL_BATCH\n"
        "cifar_resnet18 cpu|cuda train-state DATA INIT_DIR OUT GLOBAL_BATCH "
        "END_EPOCH STOP_STEP [RESUME_DIR]\n"
#endif
        "cifar_mobilenet_v2 cpu|cuda align-blocks ORACLE OUTPUT");
  auto device = Device(Device::ParseType(argv[1]).value(), 0);
  std::string mode = argv[2];
  const bool fixture = mode == "align-fixture";
  const bool align = mode == "align" || fixture;
  const bool overfit = mode == "overfit", eval = mode == "eval";
  const bool benchmark = mode == "benchmark";
  const bool short_run = mode == "train-short" || benchmark;
  const bool first_diagnostic = mode == "diagnose-first";
  const bool diagnose = mode == "diagnose" || first_diagnostic;
  const bool formal = mode == "train" || short_run;
  if (!formal && !diagnose && !align && !overfit && !eval && mode != "bench")
    throw std::invalid_argument("mode");
  cifar10::CifarDataset ds(argv[3], !eval);
  fs::path oracle = argv[4], output = argv[5];
  fs::create_directories(output);
  int n = std::stoi(argv[6]), steps = std::stoi(argv[7]);
  if (n <= 0 || size_t(n) > ds.Size() || steps <= 0 ||
      (mode == "align" && steps != 2))
    throw std::invalid_argument("batch/steps");
  if ((formal && !short_run && steps > 20) ||
      (short_run && size_t(steps) > (ds.Size() + n - 1) / n) ||
      (diagnose && (steps != 1 || 2ULL * n > ds.Size())))
    throw std::invalid_argument("epochs/diagnostic batch");
  auto model_ptr = std::make_shared<Model>(device);
  auto &model = *model_ptr;
  if (argc != 9)
    for (auto &[key, t] : model.StateDict())
      Load(oracle / ((mode == "diagnose" ? "1.state." : "init.") + key), t);
  int side = 32;
  if (fixture) {
    std::ifstream shape(oracle / "input-shape.txt");
    int fixture_batch, fixture_steps;
    if (!(shape >> fixture_batch >> side >> fixture_steps) ||
        fixture_batch != n || (side != 32 && side != 64) ||
        fixture_steps != steps || static_cast<size_t>(n) * steps > ds.Size())
      throw std::invalid_argument("Invalid alignment fixture shape");
  }
  std::string trace_phase;
  std::unordered_map<std::string, int> calls;
  if (align && !fixture)
    for (auto &[name, module] : model.NamedModules()) {
      if (module->type() == "ReLU" || module->type() == "ReLU6")
        module->RegisterForwardPreHook([&, name](auto *, const auto &input) {
          Dump(output / (trace_phase + "relu_input." + name + "." +
                         std::to_string(calls[name]++)),
               input.at(0));
        });
    }
  auto params = model.NamedParameters();
  optimizers::SGD opt(params, 0.1f, 0.9f, 0.0005f);
  nn::CrossEntropyLoss ce;
  if (formal) {
    Epochs(model, opt, device, ds, argv[3], output, n, short_run ? 1 : steps,
           argc == 9 ? argv[8] : "", kCheckpointVersion, short_run ? steps : 0,
           benchmark);
    return 0;
  }
  if (diagnose) {
    std::unordered_map<std::string, int> seen;
    for (auto &[name, mod] : model.NamedModules()) {
      if (mod->type() != "Conv2d" && mod->type() != "BatchNorm2d" &&
          mod->type() != "ReLU" && mod->type() != "ReLU6" && name != "fc" &&
          name != "classifier.1")
        continue;
      mod->RegisterForwardPostHook(
          [&, name](auto *, const auto &inputs, const auto &outputs) {
            auto file = output / (name + "." + std::to_string(seen[name]++));
            Dump(file.string() + ".x", inputs[0]);
            if (first_diagnostic) Dump(file.string() + ".y", outputs[0]);
            outputs[0]->grad_fn()->RegisterBackwardPostHook(
                [file](auto *, const auto &g, const auto &) {
                  if (!g.empty() && g[0]) Dump(file.string() + ".dx", g[0]);
                });
            outputs[0]->grad_fn()->RegisterBackwardPreHook(
                [file](auto *, const auto &g) {
                  Dump(file.string() + ".dy", g[0]);
                });
          });
    }
    std::vector<size_t> ids(n);
    std::iota(ids.begin(), ids.end(), first_diagnostic ? 0 : n);
    auto [x, y] = Batch(ds, ids, device, true);
    x->RequiresGrad();
    model.Train();
    auto loss = ce({model({x})[0], y})[0];
    loss->Backward();
    for (auto &[key, p] : params) Dump(output / ("grad." + key), p->grad());
    return 0;
  }
  auto sync = [&]() {
    if (!device.IsCPU())
      core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  };
  for (int step = 0; step < steps; ++step) {
    size_t batches = (ds.Size() + n - 1) / n;
    auto epoch = size_t(step) / batches;
    auto offset = overfit ? size_t{0} : (step % batches) * n;
    int count = std::min<size_t>(n, ds.Size() - offset);
    ds.SetEpoch(epoch);
    opt.set_learning_rate(0.05 * (1 + std::cos(std::numbers::pi * epoch / 20)));
    sync();
    auto start = std::chrono::steady_clock::now();
    auto prefix = std::to_string(step + 1) + ".";
    Ptr x, y;
    if (fixture) {
      x = std::make_shared<Tensor>(std::vector<int64_t>{count, 3, side, side},
                                   DataType::kFLOAT32, device);
      y = std::make_shared<Tensor>(std::vector<int64_t>{count},
                                   DataType::kINT64, device);
      Load(oracle / ("input." + prefix + "x"), x);
      Load(oracle / ("input." + prefix + "y"), y);
    } else {
      std::vector<size_t> ids(count);
      std::iota(ids.begin(), ids.end(), offset);
      std::tie(x, y) = Batch(ds, ids, device, align || overfit);
    }
    Ptr overfit_logits;
    auto forward = [&](const std::string &phase) {
      trace_phase = phase;
      calls.clear();
      auto trace = [&](const std::string &key, const Ptr &v) {
        const auto path = output / (phase + key);
        Dump(path, v);
        if (!kIsResNet && key.starts_with("features.") && v->requires_grad()) {
          v->grad_fn()->RegisterBackwardPreHook(
              [path](auto *, const auto &grad_outputs) {
                Dump(path.string() + ".dy", grad_outputs.at(0));
              });
        }
      };
      auto logits =
          align && !fixture ? model.ForwardObserved(x, trace) : model({x})[0];
      if (overfit && step + 1 == steps) overfit_logits = logits;
      auto loss = ce({logits, y})[0];
      if (align) {
        trace("logits", logits);
        trace("loss", loss);
      }
      return loss;
    };
    if (eval) {
      model.Eval();
      autograd::NoGradGuard guard;
      auto loss = forward("eval.");
      sync();
      std::cout << "EVAL " << count << " "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                       .count()
                << std::endl;
      continue;
    }
    if (align && step == 0) {
      model.Eval();
      autograd::NoGradGuard guard;
      forward("init_eval.");
    }
    model.Train();
    opt.ZeroGrad();
    if (align) x->RequiresGrad();
    auto loss = forward(prefix);
    loss->Backward();
    opt.Step();
    sync();
    auto seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    auto value = loss->To(Device());
    std::cout << "STEP " << step + 1 << " "
              << *static_cast<float *>(value.DataPtr()) << " " << seconds << " "
              << opt.learning_rate() << std::endl;
    if (overfit_logits) {
      auto host = overfit_logits->To(Device());
      auto host_labels = y->To(Device());
      const auto *scores = static_cast<const float *>(host.DataPtr());
      const auto *labels = static_cast<const int64_t *>(host_labels.DataPtr());
      int correct = 0;
      for (int i = 0; i < count; ++i) {
        const auto *row = scores + 10 * i;
        correct += std::max_element(row, row + 10) - row == labels[i];
      }
      std::cout << "OVERFIT_TRAIN " << correct << " " << count << std::endl;
    }
    if (align) {
      Dump(output / (prefix + "dx"), x->grad());
      for (auto &[key, p] : params)
        Dump(output / (prefix + "grad." + key), p->grad());
      for (auto &[key, t] : model.StateDict())
        Dump(output / (prefix + "state." + key), t);
      for (auto &[key, t] : opt.StateDict()) Dump(output / (prefix + key), t);
      if (step == 0) {
        model.Eval();
        autograd::NoGradGuard guard;
        forward("eval.");
        for (auto &[key, t] : model.StateDict())
          if (key.find("running_") != std::string::npos ||
              key.ends_with("num_batches_tracked"))
            Dump(output / ("eval." + key), t);
      }
    }
  }
}
