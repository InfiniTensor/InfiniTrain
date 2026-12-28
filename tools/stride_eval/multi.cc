// Isolated, host-only test transport. Data travels as dense, rank-major
// FP32 buffers between separate processes in a fresh working directory.
// No framework communication, tensor or autograd function is replaced.
#include <algorithm>
#include <chrono>
#include <compare>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/context_parallel.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/nn/parallel/cp/cp_common.h"

namespace infini_train::core {
class Stream;
}  // namespace infini_train::core

namespace infini_train {
namespace {
namespace par = nn::parallel;
namespace env = par::global;
namespace fs = std::filesystem;
using Op = par::comm::ReduceOpType;
using core::CclComm;
using core::Stream;
using Array = std::vector<float>;
using Shape = std::vector<int64_t>;
using Ptr = std::shared_ptr<Tensor>;
constexpr auto kFloat = DataType::kFLOAT32;

void Require(bool ok, const char *reason) {
  if (!ok) {
    throw std::runtime_error(reason);
  }
}

struct ChannelId final : core::CclUniqueId {
  int code = 0;
  std::size_t Size() const override { return sizeof(code); }
  const void *Data() const override { return &code; }
  void Load(const void *src, std::size_t size) override {
    Require(size == Size(), "invalid test channel id");
    std::memcpy(&code, src, Size());
  }
};

struct Channel final : CclComm {
  int size = 0;
  int rank = 0;
  std::string tag;
  mutable int step = 0;
  mutable std::vector<int> sent;
  mutable std::vector<int> received;
};

const Channel &Group(const CclComm *comm, DataType dtype) {
  Require(dtype == kFloat, "transport only supports float");
  return dynamic_cast<const Channel &>(*comm);
}

void Write(const std::string &filename, const void *data, std::size_t count) {
  Require(!fs::exists(filename), "overlapping sequence number");
  auto tmp = filename + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char *>(data), count * sizeof(float));
  out.close();
  Require(out.good(), "write failed");
  fs::rename(tmp, filename);
}

Array Read(const std::string &filename, std::size_t count) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!fs::exists(filename)) {
    if (std::chrono::steady_clock::now() > deadline) {
      throw std::runtime_error("peer timeout " + filename);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  Require(fs::file_size(filename) == sizeof(float) * count, "count mismatch");
  Array result(count);
  std::ifstream in(filename, std::ios::binary);
  in.read(reinterpret_cast<char *>(result.data()), sizeof(float) * count);
  Require(in.good(), "incomplete transfer");
  return result;
}

std::vector<Array> Exchange(const Channel &ch, const std::string &op,
                            const void *input, std::size_t n) {
  auto base = ch.tag + "_" + std::to_string(ch.step++) + "_" + op + "_";
  Write(base + std::to_string(ch.rank), input, n);
  std::vector<Array> data;
  for (int i = 0; i < ch.size; ++i) {
    data.push_back(Read(base + std::to_string(i), n));
  }
  return data;
}

void Sum(const std::vector<Array> &data, void *dst, std::size_t n,
         std::size_t offset, Op op) {
  Require(op == Op::kSum, "only SUM is used");
  auto *output = static_cast<float *>(dst);
  std::fill_n(output, n, 0.f);
  for (const auto &row : data) {
    for (std::size_t i = 0; i < n; ++i) output[i] += row.at(offset + i);
  }
}

class FileCollectives final : public core::CclImpl {
 public:
  Device::DeviceType Type() const override { return Device::DeviceType::kCPU; }
  void GroupStart() const override {}
  void GroupEnd() const override {}
  void GetAsyncError(const CclComm *, core::CclStatus *status) const override {
    *status = core::CclStatus::kSuccess;
  }
  void GetUniqueId(core::CclUniqueId **id) const override {
    auto channel = std::make_unique<ChannelId>();
    channel->code = env::GetGlobalProcRank() * 1000 + next_++;
    *id = channel.release();
  }
  void CommInitRank(CclComm **comm, int n, const core::CclUniqueId &id,
                    int rank) const override {
    auto holder = std::make_unique<Channel>();
    holder->rank = rank;
    holder->size = n;
    holder->sent.resize(n);
    holder->received.resize(n);
    holder->tag =
        "ch" + std::to_string(dynamic_cast<const ChannelId &>(id).code);
    *comm = holder.release();
  }
  void AllGather(const void *src, void *dst, std::size_t n, DataType type,
                 const CclComm *comm, Stream *) const override {
    auto list = Exchange(Group(comm, type), "gather", src, n);
    auto *output = static_cast<float *>(dst);
    for (const auto &row : list)
      output = std::copy(row.begin(), row.end(), output);
  }
  void AllReduce(const void *src, void *dst, std::size_t n, DataType type,
                 Op op, const CclComm *comm, Stream *) const override {
    Sum(Exchange(Group(comm, type), "allreduce", src, n), dst, n, 0, op);
  }
  void Reduce(const void *src, void *dst, std::size_t n, DataType type, Op op,
              int root, const CclComm *comm, Stream *) const override {
    const auto &g = Group(comm, type);
    auto data = Exchange(g, "reduce" + std::to_string(root), src, n);
    if (root == g.rank) Sum(data, dst, n, 0, op);
  }
  void ReduceScatter(const void *src, void *dst, std::size_t n, DataType type,
                     Op op, const CclComm *comm, Stream *) const override {
    const auto &g = Group(comm, type);
    Sum(Exchange(g, "scatter", src, n * g.size), dst, n, g.rank * n, op);
  }
  void AlltoAll(const void *src, void *dst, std::size_t n, DataType type,
                const CclComm *comm, Stream *) const override {
    const auto &g = Group(comm, type);
    auto data = Exchange(g, "alltoall", src, n * g.size);
    auto *out = static_cast<float *>(dst);
    for (int i = 0; i < g.size; ++i)
      std::copy_n(data[i].data() + n * g.rank, n, out + n * i);
  }
  void Send(const void *src, std::size_t n, DataType type, int peer,
            const CclComm *comm, Stream *) const override {
    const auto &g = Group(comm, type);
    Write(Name(g, g.rank, peer, g.sent.at(peer)++), src, n);
  }
  void Recv(void *dst, std::size_t n, DataType type, int peer,
            const CclComm *comm, Stream *) const override {
    const auto &g = Group(comm, type);
    auto row = Read(Name(g, peer, g.rank, g.received.at(peer)++), n);
    std::copy_n(row.data(), n, static_cast<float *>(dst));
  }

 private:
  static std::string Name(const Channel &g, int src, int dst, int num) {
    return g.tag + "_p2p_" + std::to_string(src) + "_" + std::to_string(dst) +
           "_" + std::to_string(num);
  }
  mutable int next_ = 0;
};

INFINI_TRAIN_REGISTER_CCL_IMPL(Device::DeviceType::kCPU, FileCollectives)

Ptr Values(const Shape &dims, int salt, float divisor = 1) {
  auto result = std::make_shared<Tensor>(dims, kFloat);
  auto *data = static_cast<float *>(result->DataPtr());
  for (std::size_t i = 0; i < result->NumElements(); ++i) {
    auto v = static_cast<int>(
        (i * (salt * 2 + 3) + (i / 3) * (salt + 9) + salt * 5) % 23);
    data[i] = static_cast<float>(v - 11) / divisor;
  }
  return result;
}
void Emit(const std::string &key, const Ptr &tensor) {
  Require(tensor != nullptr, "missing tensor");
  std::cout << key << " " << tensor->Dims().size();
  for (auto d : tensor->Dims()) std::cout << " " << d;
  const auto *data = static_cast<const float *>(tensor->DataPtr());
  for (std::size_t i = 0; i < tensor->NumElements(); ++i)
    std::cout << " " << data[tensor->LogicalOffset(i)];
  std::cout << std::endl;
}

// Deliberately use an offset and holes between neighboring elements.
Ptr Input(Shape dims, int salt, float divisor, bool strided) {
  if (!strided) return Values(dims, salt, divisor);
  dims.back() = 2 * dims.back() + 1;
  return Values(dims, salt, divisor)->Slice(-1, 1, dims.back(), 2)->Detach();
}

void Sp(int n, int rank, const std::string &mode, bool strided) {
  const bool sequence = mode != "tp";
  constexpr int b = 3, t = 4, i = 5, h = 3, o = 7;
  auto x =
      Input({b, sequence ? t : t * n, i}, sequence ? 1 + rank : 1, 8, strided)
          ->RequiresGrad();
  par::ColumnParallelLinear col(i, h * n, true, false, false, false, sequence,
                                mode == "disable");
  par::RowParallelLinear row(h * n, o, true, true, true, false, sequence);
  auto w1 = col.parameter("weight");
  auto w2 = row.parameter("weight");
  auto b1 = col.parameter("bias");
  auto b2 = row.parameter("bias");
  w1->CopyFrom(Values({h, i}, 9 + rank, 16));
  b1->CopyFrom(Values({h}, 20 + rank, 8));
  w2->CopyFrom(Values({o, h}, 31 + rank, 16));
  b2->CopyFrom(Values({o}, 41, 8));
  auto z = col.Forward({x}).at(0);
  Emit("col", z);
  // Keep a nonlinear operation between column and row so that the row
  // derivative is sensitive to the actual gathered data on every rank.
  auto y = row.Forward({z->Mul(z)}).at(0);
  Emit("row", y);
  auto dy = Input(y->Dims(), sequence ? 52 + rank : 52, 8, strided);
  y->Backward(dy);
  Emit("dx", x->grad());
  Emit("dw1", w1->grad());
  Emit("db1", b1->grad());
  Emit("dw2", w2->grad());
  Emit("db2", b2->grad());
}

void Cp(int n, int rank, const std::string &mode,
        const par::ProcessGroup *group, bool strided) {
  constexpr int b = 2, t = 4, d = 4;
  int h = 2 * n;
  if (mode == "gather" || mode == "exchange") {
    auto x = Input({b, h, t, d}, 1 + rank, 8, strided)->RequiresGrad();
    Ptr y;
    if (mode == "gather") {
      y = par::detail::GatherFromCPRegionFunc(x);
    } else {
      y = par::detail::AllToAllSeqToHeadCPRegionFunc(x, group);
    }
    Emit("out", y);
    auto dy = Input(y->Dims(), 40 + rank, 8, strided);
    y->Backward(dy);
    Emit("dx", x->grad());
    return;
  }
  auto q = Input({b, h, t, d}, 1 + rank, 16, strided)->RequiresGrad();
  auto k = Input({b, n, t, d}, 11 + rank, 16, strided)->RequiresGrad();
  auto v = Input({b, n, t, d}, 21 + rank, 16, strided)->RequiresGrad();
  auto mask = par::MakeCausalMaskAlongCPRegionFunc(t, q->GetDevice());
  auto y = par::AttnForwardFuncWithCP(q, k, v, mask);
  Emit("out", y);
  y->Backward(Input(y->Dims(), 31 + rank, 8, strided));
  Emit("dq", q->grad());
  Emit("dk", k->grad());
  Emit("dv", v->grad());
}

int Run(int argc, char **argv) {
  Require(argc == 5, "usage: test N MODE LAYOUT STRIDED");
  const int size = std::stoi(argv[1]);
  const std::string mode = argv[2];
  const std::string layout = argv[3];
  const bool strided = std::stoi(argv[4]) != 0;
  const bool cp = layout != "sp";
  par::ModelParallelConfig cfg;
  if (cp) {
    cfg.context_parallel.size = size;
    cfg.context_parallel.attention_layout = layout;
    using Comm = par::ContextParallelCommType;
    cfg.context_parallel.comm_type = Comm::kAllGather;
    if (mode == "a2a") cfg.context_parallel.comm_type = Comm::kA2A;
    if (mode == "ring") cfg.context_parallel.comm_type = Comm::kP2P;
    if (mode == "hier") {
      Require(size == 4, "hierarchical test requires four ranks");
      cfg.context_parallel.comm_type = Comm::kA2AP2P;
      cfg.context_parallel.hierarchical_sizes = "2,2";
    }
  } else {
    cfg.tensor_model_parallel_size = size;
    cfg.sequence_parallel = mode != "tp";
    cfg.tp_comm_overlap = mode != "plain" && mode != "tp";
    cfg.tp_comm_overlap_ag = mode != "bulk" && mode != "rs";
    cfg.tp_comm_overlap_rs = mode != "bulk" && mode != "ag";
    cfg.tp_comm_overlap_rs_dgrad =
        (mode == "split" || mode == "disable" || mode == "rs");
    cfg.tp_comm_bulk_wgrad = mode != "rs" && mode != "ag";
    cfg.tp_comm_bulk_dgrad = mode != "rs" && mode != "ag";
  }
  env::InitAllEnv(1, cfg);
  const int rank = env::GetGlobalProcRank();
  Require(env::GetWorldSize() == size, "unexpected world size");
  std::cout << std::setprecision(9);
  auto *factory = par::ProcessGroupFactory::Instance(Device::DeviceType::kCPU);
  if (cp) {
    par::cp_rank = rank;
    auto *group =
        factory->GetOrCreate(par::GetContextParallelProcessGroupName(rank),
                             par::GetContextParallelGroupRanks(rank));
    if (mode == "hier") {
      for (int level = 0; level < 2; ++level) {
        factory->GetOrCreate(
            par::GetHierarchicalContextParallelProcessGroupName(rank, level),
            par::GetHierarchicalContextParallelGroupRanks(rank, level));
      }
    }
    Cp(size, rank, mode, group, strided);
  } else {
    par::tp_rank = rank;
    factory->GetOrCreate(par::GetTensorParallelProcessGroupName(rank),
                         par::GetTensorParallelGroupRanks(rank));
    Sp(size, rank, mode, strided);
  }
  auto barrier = Values({1}, 2);
  factory->GetDefaultProcessGroup()->AllReduce(barrier);
  Require(static_cast<float *>(barrier->DataPtr())[0] == -size,
          "final barrier mismatch");
  return 0;
}
}  // namespace
}  // namespace infini_train

int main(int argc, char **argv) {
  try {
    return infini_train::Run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
