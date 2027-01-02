#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
#include <cstdlib>
#endif

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/lora/lora_config.h"
#include "infini_train/include/nn/lora/lora_utils.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"

// Out-of-tree builds inject the selected provider declaration without adding
// a vendor dependency to the upstream example.
#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER
#include INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER
#endif

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
#include "infini_train/include/feedback.h"
#endif

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/distributed_optimizer.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/pp/pipeline_parallel.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "example/common/cli.h"
#include "example/common/tiny_shakespeare_dataset.h"
#include "example/mixtral/checkpoint_loader.h"
#include "example/mixtral/config.h"

// I/O
DEFINE_string(input_bin, "", "input .bin to train on");
DEFINE_string(llmc_filepath, "", "llmc model file path to load from");
// Optional single-rank low-rank adaptation of the attention QKV projection.
DEFINE_int32(lora_rank, 0, "LoRA rank, zero keeps normal training");
DEFINE_double(lora_alpha, 16.0, "LoRA scaling numerator");
DEFINE_string(lora_load_path, "", "Input adapter weights");
DEFINE_string(lora_initial_path, "",
              "Save the pre-training adapter for comparison");
DEFINE_string(lora_save_path, "", "Output adapter weights");
DEFINE_bool(lora_verify_frozen, false,
            "Compare frozen parameters with a host snapshot");
// token layout for each step of the optimization
DEFINE_uint32(micro_batch_size, 4, "batch size, in units of #batch dimensions");
DEFINE_uint32(global_batch_size, 4,
              "total desired batch size, in units of #batch dimensions");
DEFINE_uint32(sequence_length, 64, "sequence length");
// workload (number of steps)
DEFINE_uint32(num_iteration, 10, "number of iterations to run");
// optimization
DEFINE_double(learning_rate, 1e-4, "Peak learning rate.");
DEFINE_int32(zero_stage, 0,
             "ZeRO stage (0/1/2); 0 disables DistributedOptimizer");
// memory management
DEFINE_string(device, "cpu", "Training device.");
// parallel
DEFINE_int32(nthread_per_process, 1,
             "Number of threads to use for each process. "
             "When set > 1, enables data parallelism on the specified "
             "accelerator devices.");
DEFINE_uint32(tensor_parallel, 1, "Tensor Parallel world size");
DEFINE_uint32(
    pipeline_parallel, 1,
    "Pipeline Parallel world size, specified the number of PP stages.");
DEFINE_uint32(virtual_pipeline_parallel, 1, "Number of chunks in PP stage.");
DEFINE_uint32(expert_parallel, 1, "Expert Parallel world size");
DEFINE_uint32(expert_tensor_parallel, 1,
              "Expert Tensor Parallel world size (currently must be 1)");
// precision
DEFINE_string(dtype, "float32",
              "precision used in training (float32/bfloat16)");
DEFINE_string(pipeline_dtype, "float32",
              "dtype used for pipeline parallel communication "
              "(float32/bfloat16)");
// logging
DEFINE_uint32(log_interval, 1,
              "Print train loss every N steps. 0 disables step loss logging.");
DEFINE_bool(print_timing, false,
            "Print training-loop elapsed time and token throughput.");

using namespace infini_train;

namespace {

void ValidateRuntimeFlags(const nn::TransformerConfig &config) {
  CHECK(!FLAGS_input_bin.empty()) << "Mixtral training requires --input_bin";
  CHECK_GT(FLAGS_micro_batch_size, 0);
  CHECK_GT(FLAGS_global_batch_size, 0);
  CHECK_GT(FLAGS_sequence_length, 0);
  CHECK_LE(FLAGS_sequence_length, config.block_size)
      << "sequence_length must be <= model max positions (block_size)";
  CHECK(config.moe_config.has_value());
  CHECK_EQ(config.moe_config->num_experts % FLAGS_expert_parallel, 0)
      << "The number of Mixtral experts must be divisible by expert_parallel";
  CHECK_LE(FLAGS_zero_stage, 2) << "Mixtral supports ZeRO-0/1/2";

  const uint64_t batch_per_micro_step =
      static_cast<uint64_t>(FLAGS_micro_batch_size) *
      nn::parallel::global::GetDataParallelSize();
  CHECK_EQ(FLAGS_global_batch_size % batch_per_micro_step, 0)
      << "global_batch_size must be divisible by micro_batch_size * "
         "data_parallel_size";
}

}  // namespace

DEFINE_validator(device, [](const char *, const std::string &value) {
  return Device::ParseType(value).has_value();
});
DEFINE_validator(zero_stage, [](const char *, int32_t value) {
  return value >= 0 && value <= 2;
});

void Train(const nn::parallel::Rank &rank) {
  using namespace nn::parallel;
  const auto device_type = Device::ParseType(FLAGS_device).value();

  global::thread_global_rank = rank.GlobalRank();

  const int ddp_world_size = global::GetDataParallelSize();
  const int pp_world_size = global::GetPipelineParallelSize();
  int ddp_rank = 0;
  int pp_rank = 0;
  Device device;

  if (rank.IsParallel()) {
    device = Device(device_type, global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory = ProcessGroupFactory::Instance(device.type());
    if (ddp_world_size > 1) {
      const auto *ddp_pg = pg_factory->GetOrCreate(
          GetDataParallelProcessGroupName(rank.GlobalRank()),
          GetDataParallelGroupRanks(rank.GlobalRank()));
      CHECK_NOTNULL(ddp_pg);
      ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
    }
    if (pp_world_size > 1) {
      const auto *pp_pg = pg_factory->GetOrCreate(
          GetPipelineParallelProcessGroupName(rank.GlobalRank()),
          GetPipelineParallelGroupRanks(rank.GlobalRank()));
      CHECK_NOTNULL(pp_pg);
      pp_rank = pp_pg->GetGroupRank(rank.GlobalRank());
      nn::parallel::pp_rank = pp_rank;
    }
    nn::parallel::tp_rank = 0;
  } else {
    device = Device(device_type, 0);
  }

  // Profiling runs before kernel-local guards; keep this rank's device current
  // throughout training so its events and synchronization use the correct
  // stream.
  core::DeviceGuard device_guard(device);
  nn::TransformerConfig model_config = mixtral::TinyMixtralConfig();
  mixtral::SanitizeTinyMixtralConfig(model_config);
  ValidateRuntimeFlags(model_config);

  std::shared_ptr<nn::Module> model;
  if (!FLAGS_llmc_filepath.empty()) {
    model = mixtral::LoadFromLLMC(FLAGS_llmc_filepath, model_config);
  } else {
    model = std::make_shared<nn::TransformerModel>(model_config);
  }
  model->To(device);

  const bool lora = FLAGS_lora_rank > 0;
  CHECK_GE(FLAGS_lora_rank, 0);
  CHECK(lora || (FLAGS_lora_load_path.empty() && FLAGS_lora_save_path.empty() &&
                 FLAGS_lora_initial_path.empty() && !FLAGS_lora_verify_frozen));
  std::unordered_map<std::string, std::shared_ptr<Tensor>> frozen;
  if (lora) {
    CHECK(!rank.IsParallel() && FLAGS_zero_stage == 0)
        << "LoRA requires a single rank and ZeRO-0";
    CHECK_GT(FLAGS_lora_alpha, 0.0);
    CHECK(FLAGS_lora_save_path.empty() ||
          (FLAGS_lora_save_path != FLAGS_lora_load_path &&
           FLAGS_lora_save_path != FLAGS_lora_initial_path));
    CHECK(FLAGS_lora_initial_path.empty() ||
          FLAGS_lora_initial_path != FLAGS_lora_load_path);
    if (FLAGS_lora_verify_frozen) {
      // Snapshot named parameters, including the routing and expert weights,
      // before inserting the adapters. Do not keep any device snapshots.
      for (const auto &[name, p] : model->NamedParameters()) {
        auto cpu = std::make_shared<Tensor>(p->To(Device()));
        core::GetDeviceGuardImpl(p->GetDevice().type())
            ->SynchronizeDevice(p->GetDevice());
        if (cpu->DataPtr() == p->DataPtr()) cpu = cpu->CopiedContiguous();
        frozen.emplace(name, std::move(cpu));
      }
      CHECK(!frozen.empty());
    }
    nn::lora::LoRAConfig cfg{FLAGS_lora_rank,
                             static_cast<float>(FLAGS_lora_alpha), 0.0f,
                             nn::lora::ParseLoRATargetModules("c_attn")};
    model = nn::lora::GetLoRAModel(model, cfg);
    if (!FLAGS_lora_load_path.empty())
      nn::lora::LoadLoRAWeights(model, FLAGS_lora_load_path);
    if (!FLAGS_lora_initial_path.empty())
      nn::lora::SaveLoRAWeights(model, FLAGS_lora_initial_path);
    nn::lora::PrintLoRASummary(model, rank.GlobalRank());
  }

  const uint32_t grad_accum_steps =
      FLAGS_global_batch_size /
      (FLAGS_micro_batch_size * static_cast<uint32_t>(ddp_world_size));
  if (rank.IsMainRank()) {
    LOG(INFO) << "global batch size: " << FLAGS_global_batch_size
              << ", data parallel size: " << ddp_world_size
              << ", gradient accumulation steps: " << grad_accum_steps;
  }

  const uint32_t loader_batch_size =
      pp_world_size > 1 ? FLAGS_micro_batch_size * grad_accum_steps
                        : FLAGS_micro_batch_size;
  DistributedDataLoader train_loader(
      std::make_shared<TinyShakespeareDataset>(FLAGS_input_bin,
                                               FLAGS_sequence_length),
      loader_batch_size, ddp_rank, ddp_world_size);
  auto train_iter = train_loader.begin();

  auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
  loss_fn->To(device);
  const DataType dtype = ParseDtype(FLAGS_dtype);

  if (pp_world_size > 1) {
    const std::vector<std::vector<int64_t>> recv_shapes{
        {FLAGS_micro_batch_size, FLAGS_sequence_length, model_config.n_embd}};
    model = std::make_shared<PipelineParallel>(
        model, pp_world_size, grad_accum_steps, recv_shapes, pp_rank, device,
        model_config.GetChunkSize());
    if (ddp_world_size > 1) {
      auto ddp_config = DistributedDataParallelConfig{};
      ddp_config.handle_unused_parameters = true;
      // Unused experts may never signal readiness; finalize all buckets in a
      // fixed order.
      ddp_config.overlap_grad_reduce = false;
      ddp_config.zero_stage = FLAGS_zero_stage;
      auto *mutable_chunks =
          dynamic_cast<PipelineParallel *>(model.get())->mutable_chunks();
      for (size_t chunk_id = 0; chunk_id < mutable_chunks->size(); ++chunk_id) {
        mutable_chunks->at(chunk_id) =
            std::make_shared<DistributedDataParallel>(
                mutable_chunks->at(chunk_id), rank, ddp_config);
      }
    }
  } else if (ddp_world_size > 1) {
    auto ddp_config = DistributedDataParallelConfig{};
    ddp_config.handle_unused_parameters = true;
    // Unused experts may never signal readiness; finalize all buckets in a
    // fixed order.
    ddp_config.overlap_grad_reduce = false;
    ddp_config.zero_stage = FLAGS_zero_stage;
    model = std::make_shared<DistributedDataParallel>(model, rank, ddp_config);
  }

  auto optimizer_creator =
      optimizers::Adam::CreateNamed(static_cast<float>(FLAGS_learning_rate));
  auto params_to_optimize = model->NamedParameters();
  if (lora) {
    const auto trainable = nn::lora::GetLoRAParameters(model);
    CHECK_EQ(trainable.size(), static_cast<size_t>(model_config.n_layer) * 2);
    std::unordered_set<const Tensor *> selected;
    for (const auto &p : trainable) {
      CHECK(p->requires_grad());
      selected.insert(p.get());
    }
    for (const auto &[name, p] : params_to_optimize) {
      CHECK_EQ(p->requires_grad(), selected.contains(p.get())) << name;
    }
    std::erase_if(params_to_optimize, [&](const auto &pair) {
      return !selected.contains(pair.second.get());
    });
    CHECK_EQ(params_to_optimize.size(), trainable.size());
    std::cout << "LORA_OPTIMIZER " << trainable.size() << " "
              << nn::lora::CountTrainableParameters(model) << " "
              << grad_accum_steps << std::endl;
  }
  std::shared_ptr<Optimizer> optimizer;
  if (FLAGS_zero_stage >= 1) {
    auto model_chunks =
        pp_world_size > 1
            ? *dynamic_cast<PipelineParallel *>(model.get())->mutable_chunks()
            : std::vector<std::shared_ptr<nn::Module>>{model};
    optimizer = std::make_shared<DistributedOptimizer>(
        optimizer_creator, params_to_optimize, model_chunks, ddp_world_size,
        ddp_rank);
  } else {
    optimizer = optimizer_creator(params_to_optimize);
  }
  auto device_impl = core::GetDeviceGuardImpl(device.type());
  std::vector<double> step_duration_ms;
  step_duration_ms.reserve(FLAGS_num_iteration);
  const double tokens_per_step =
      static_cast<double>(FLAGS_global_batch_size) * FLAGS_sequence_length;

  LOG(INFO) << "Rank " << rank.GlobalRank()
            << ": start tiny Mixtral training on " << device.ToString();
  for (uint32_t step = 0; step < FLAGS_num_iteration; ++step) {
#ifdef PROFILE_MODE
    Profiler::Instance().SetTag("Step_" + std::to_string(step));
#endif
    device_impl->ResetMemPoolHighWatermarks(device);
    device_impl->SynchronizeDevice(device);
    const auto step_start_time = std::chrono::steady_clock::now();

    float lossf = 0.0f;
    if (pp_world_size > 1) {
      if (train_iter == train_loader.end()) {
        train_iter = train_loader.begin();
      }
      auto [x_cpu, y_cpu] = *train_iter;
      ++train_iter;
      auto x = std::make_shared<Tensor>(x_cpu->To(device));
      auto y = std::make_shared<Tensor>(y_cpu->To(device));
      lossf = model->TrainStep({x}, {y}, optimizer, loss_fn, dtype);
    } else {
      optimizer->ZeroGrad();
      for (uint32_t micro_step = 0; micro_step < grad_accum_steps;
           ++micro_step) {
        AutocastGuard autocast_guard(device.type(), dtype);
        if (train_iter == train_loader.end()) {
          train_iter = train_loader.begin();
        }
        auto [x_cpu, y_cpu] = *train_iter;
        ++train_iter;
        auto x = std::make_shared<Tensor>(x_cpu->To(device));
        auto y = std::make_shared<Tensor>(y_cpu->To(device));
        auto logits = (*model)({x})[0];
        auto loss =
            (*loss_fn)({logits, y})[0] / static_cast<float>(grad_accum_steps);
        autocast_guard.Disable();
        loss->Backward();
        // Defer the loss D2H copy until after backward; reading it earlier
        // would synchronize the device between forward and backward.
        auto loss_cpu = loss->To(Device());
        lossf += static_cast<const float *>(loss_cpu.DataPtr())[0];
      }
      nn::parallel::FinalizeModelGrads({model});
      optimizer->Step();
    }

    if (ddp_world_size > 1) {
      auto loss_tensor = std::make_shared<Tensor>(
          &lossf, std::vector<int64_t>{}, DataType::kFLOAT32, device);
      const auto *dp_group =
          ProcessGroupFactory::Instance(device.type())
              ->Get(GetDataParallelProcessGroupName(rank.GlobalRank()));
      comm::AllReduce(loss_tensor, comm::ReduceOpType::kAvg, dp_group);
      lossf =
          static_cast<const float *>(loss_tensor->To(Device()).DataPtr())[0];
    }

    device_impl->SynchronizeDevice(device);
    const auto step_end_time = std::chrono::steady_clock::now();
    const double duration_ms = std::chrono::duration<double, std::milli>(
                                   step_end_time - step_start_time)
                                   .count();
    step_duration_ms.push_back(duration_ms);

    if (rank.IsLastRank() && FLAGS_log_interval > 0 &&
        ((step + 1) % FLAGS_log_interval == 0 ||
         step + 1 == FLAGS_num_iteration)) {
      size_t used_mb = 0;
      size_t reserved_mb = 0;
      std::tie(used_mb, reserved_mb) = device_impl->GetMemPoolPeakMB(device);
      std::cout << std::format(
                       "step {:4d}/{} | train loss {:.6f} | norm -1.0000 | lr "
                       "{:.2e} | ({:.2f} ms | {:.0f} tok/s | "
                       "peak used: {:5d} MB | peak reserved: {:5d} MB)",
                       step + 1, FLAGS_num_iteration, lossf,
                       FLAGS_learning_rate, duration_ms,
                       tokens_per_step / (duration_ms / 1e3), used_mb,
                       reserved_mb)
                << std::endl;
    }
  }

  if (lora && FLAGS_lora_verify_frozen) {
    size_t count = 0;
    size_t bytes = 0;
    for (const auto &[name, p] : model->NamedParameters()) {
      if (p->requires_grad()) continue;
      CHECK(frozen.contains(name)) << name;
      const auto &before = frozen.at(name);
      auto after = p->To(Device());
      core::GetDeviceGuardImpl(p->GetDevice().type())
          ->SynchronizeDevice(p->GetDevice());
      CHECK(after.IsContiguous() && before->Dims() == after.Dims() &&
            before->Dtype() == after.Dtype())
          << name;
      if (before->SizeInBytes() > 0) {
        CHECK_EQ(std::memcmp(before->DataPtr(), after.DataPtr(),
                             before->SizeInBytes()),
                 0)
            << name;
      }
      bytes += before->SizeInBytes();
      ++count;
    }
    CHECK_EQ(count, frozen.size());
    std::cout << "LORA_FROZEN " << count << " " << bytes << std::endl;
  }
  if (lora && !FLAGS_lora_save_path.empty()) {
    nn::lora::SaveLoRAWeights(model, FLAGS_lora_save_path);
  }

  if (rank.IsLastRank() && FLAGS_print_timing && !step_duration_ms.empty()) {
    double duration_sum_ms = 0.0;
    for (size_t idx = step_duration_ms.size() > 1 ? 1 : 0;
         idx < step_duration_ms.size(); ++idx) {
      duration_sum_ms += step_duration_ms[idx];
    }
    const size_t averaged_steps = step_duration_ms.size() > 1
                                      ? step_duration_ms.size() - 1
                                      : step_duration_ms.size();
    std::cout << std::format("final {} iters avg: {:.3f}ms", averaged_steps,
                             duration_sum_ms / averaged_steps)
              << std::endl;
  }

#ifdef PROFILE_MODE
  if (rank.IsLastRank()) {
    Profiler::Instance().Report("mixtral.report",
                                Profiler::SortBy::kDeviceTimePercentage);
    Profiler::Instance().PrintRecords("mixtral.records.log");
  }
#endif
}

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage("Train a Mixtral model with InfiniTrain.\nUsage: " +
                          std::string(argv[0]) +
                          " --input_bin=<training.bin> [options]\n"
                          "Model options: --help\nAll options: --helpfull");
  // Register provider metadata and implementations before gflags validates
  // --device. The device runtime initializes lazily on first DeviceGuard use.
#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR
  INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR();
#endif
  example::ParseModelFlags(&argc, &argv, "example/mixtral/");
  google::InitGoogleLogging(argv[0]);

  CHECK_GT(FLAGS_nthread_per_process, 0);
  CHECK_EQ(FLAGS_tensor_parallel, 1)
      << "The Mixtral EP launcher currently requires --tensor_parallel=1";
  CHECK_EQ(FLAGS_expert_tensor_parallel, 1)
      << "The Mixtral EP launcher currently requires "
         "--expert_tensor_parallel=1";
  CHECK_GT(FLAGS_pipeline_parallel, 0);
  CHECK_GT(FLAGS_virtual_pipeline_parallel, 0);
  CHECK_GT(FLAGS_expert_parallel, 0);

  nn::parallel::ModelParallelConfig model_parallel_config;
  model_parallel_config.pipeline_dtype = ParseDtype(FLAGS_pipeline_dtype);
  model_parallel_config.tensor_model_parallel_size = FLAGS_tensor_parallel;
  model_parallel_config.pipeline_model_parallel_size = FLAGS_pipeline_parallel;
  model_parallel_config.virtual_pipeline_model_parallel_size =
      FLAGS_virtual_pipeline_parallel;
  model_parallel_config.expert_model_parallel_size = FLAGS_expert_parallel;
  model_parallel_config.expert_tensor_parallel_size =
      FLAGS_expert_tensor_parallel;

  nn::parallel::global::InitAllEnv(FLAGS_nthread_per_process,
                                   model_parallel_config);

  LOG(INFO) << nn::parallel::global::ProcessGroupOverview(
      nn::parallel::global::GetDenseRankGenerator(),
      nn::parallel::global::GetExpertRankGenerator());
  // Use one worker thread for each logical rank owned by this process.
  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      nn::parallel::Rank rank(nn::parallel::global::GetGlobalProcRank(), idx,
                              nn::parallel::global::GetNprocPerNode(),
                              FLAGS_nthread_per_process);
      threads.emplace_back(Train, rank);
    }

    for (auto &thread : threads) {
      thread.join();
    }
  } else {
    nn::parallel::Rank rank(
        nn::parallel::global::GetGlobalProcRank(), /*thread_rank=*/0,
        nn::parallel::global::GetNprocPerNode(), /*thread_size=*/1);
    Train(rank);
  }

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
  // Capture the policy before shutting down gflags. Match the other external
  // backend examples: MACA can fail during process-wide static destruction.
  const bool skip_static_destruction =
      INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS &&
      Device::ParseType(FLAGS_device).value() ==
          Device::DeviceType::kPrivateUse1;
#endif

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();

#ifdef INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_WORKAROUNDS
  if (skip_static_destruction) {
    // Train() has returned and all workers have joined, so rank-local tensors
    // and optimizers have already been destroyed. Flush before bypassing the
    // remaining global/SDK teardown; _Exit does not flush C++ streams.
    std::cout.flush();
    std::cerr.flush();
    feedback::StrideFeedback::DumpReportIfEnabled();
    std::_Exit(0);
  }
#endif

  return 0;
}
