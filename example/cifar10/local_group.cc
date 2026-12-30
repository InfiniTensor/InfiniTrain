#include "example/cifar10/local_group.h"

#include <stdlib.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

#include "infini_train/include/core/runtime/device_guard.h"
#ifdef USE_NCCL
#include <nccl.h>
#endif
#ifdef USE_CUDA
#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#endif
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"
namespace cifar10 {
using namespace infini_train;
namespace {
void Transfer(int fd, void *data, size_t bytes, bool send) {
  auto *p = static_cast<char *>(data);
  while (bytes) {
    ssize_t n = send ? ::write(fd, p, bytes) : ::read(fd, p, bytes);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("local collective lost its peer");
    p += n;
    bytes -= n;
  }
}
#ifdef USE_CUDA
cudaStream_t GroupStream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}
#endif
}  // namespace
LocalGroup::LocalGroup(int world, Device::DeviceType backend)
    : device_(backend, 0), world_(world) {
  if (world == 1) {
    if (device_.IsCUDA()) ConfigureDevice();
    return;
  }
#ifndef USE_NCCL
  if (device_.IsCUDA())
    throw std::invalid_argument("two CUDA ranks require USE_NCCL");
#endif
  if (world != 2)
    throw std::invalid_argument("local world size must be 1 or 2");
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
    throw std::system_error(errno, std::generic_category(), "socketpair");
  child_ = fork();
  if (child_ < 0) {
    close(fds[0]);
    close(fds[1]);
    throw std::system_error(errno, std::generic_category(), "fork");
  }
  rank_ = child_ == 0 ? 1 : 0;
  fd_ = fds[rank_];
  close(fds[1 - rank_]);
  signal(SIGPIPE, SIG_IGN);
#ifdef USE_NCCL
  if (device_.IsCUDA()) {
    device_ = Device(backend, rank_);
    try {
      ConfigureDevice();
      ncclUniqueId id{};
      if (rank_ == 0) NCCL_CHECK(ncclGetUniqueId(&id));
      Transfer(fd_, &id, sizeof(id), rank_ == 0);
      NCCL_CHECK(ncclCommInitRank(&comm_, world_, id, rank_));
    } catch (...) {
      Finish(1);
      ReleaseWorkspace();
      throw;
    }
  }
#endif
}
void LocalGroup::ConfigureDevice() {
#ifdef USE_CUDA
  auto *impl = core::GetDeviceGuardImpl(device_.type());
  impl->SetDevice(device_);
  constexpr int64_t kWorkspaceBytes = 32 * 1024 * 1024;
  blas_workspace_ = std::make_shared<Tensor>(
      std::vector<int64_t>{kWorkspaceBytes}, DataType::kUINT8, device_);
  auto *handle =
      static_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device_));
  CUBLAS_CHECK(cublasSetWorkspace(handle->cublas_handle(),
                                  blas_workspace_->DataPtr(), kWorkspaceBytes));
#endif
}
LocalGroup::~LocalGroup() {
  // An exceptional exit before Finish must also abort NCCL, close the peer
  // socket and reap the child. The error branch does not initiate collectives.
  Finish(1);
  ReleaseWorkspace();
}
void LocalGroup::ReleaseWorkspace() noexcept {
#ifdef USE_CUDA
  if (blas_workspace_) {
    core::DeviceGuard guard(device_);
    const auto stream = GroupStream(device_);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto *handle = static_cast<core::cuda::CudaBlasHandle *>(
        core::GetDeviceGuardImpl(device_.type())->GetBlasHandle(device_));
    // cublasSetStream restores the default workspace pool even for the
    // same stream. cublasSetWorkspace(nullptr, 0) would disable that pool.
    CUBLAS_CHECK(cublasSetStream(handle->cublas_handle(), stream));
    blas_workspace_.reset();
  }
#endif
}
const Device &LocalGroup::GetDevice() const { return device_; }
void LocalGroup::Synchronize() const {
  if (device_.IsCUDA()) {
    auto *impl = core::GetDeviceGuardImpl(device_.type());
    impl->SynchronizeStream(impl->GetStream(device_));
  }
}
size_t LocalGroup::PeakDeviceMiB() const {
  return device_.IsCUDA() ? core::GetDeviceGuardImpl(device_.type())
                                ->GetMemPoolPeakMB(device_)
                                .first
                          : 0;
}
int LocalGroup::Rank() const { return rank_; }
int LocalGroup::World() const { return world_; }
void LocalGroup::BroadcastBuffers(nn::Module &model) const {
  if (world_ == 1) return;
  std::map<std::string, std::shared_ptr<Tensor>> sorted;
  for (auto &[key, t] : model.StateDict())
    if (!t->requires_grad()) sorted.emplace(key, t);
  std::vector<std::shared_ptr<Tensor>> buffers;
  for (const auto &[_, t] : sorted) buffers.push_back(t);
  BroadcastTensors(buffers);
}
void LocalGroup::BroadcastTensors(
    const std::vector<std::shared_ptr<Tensor>> &buffers) const {
  if (world_ == 1 || buffers.empty()) return;
#ifdef USE_NCCL
  if (comm_) {
    auto stream = GroupStream(device_);
    NCCL_CHECK(ncclGroupStart());
    for (const auto &t : buffers)
      NCCL_CHECK(ncclBroadcast(t->DataPtr(), t->DataPtr(), t->SizeInBytes(),
                               ncclUint8, 0, comm_, stream));
    NCCL_CHECK(ncclGroupEnd());
    return;
  }
#endif
  for (const auto &t : buffers)
    Transfer(fd_, t->DataPtr(), t->SizeInBytes(), rank_ == 0);
}
void LocalGroup::PrepareReduceOp(int local_count, int total_count) {
  if (world_ == 1) return;
#ifdef USE_NCCL
  if (comm_) {
    auto key = std::make_pair(local_count, total_count);
    if (!red_ops_.contains(key)) {
      float coefficient = float(local_count) / total_count;
      ncclRedOp_t op;
      NCCL_CHECK(ncclRedOpCreatePreMulSum(&op, &coefficient, ncclFloat,
                                          ncclScalarHostImmediate, comm_));
      red_ops_.emplace(key, static_cast<int>(op));
    }
  }
#endif
}
#ifdef USE_CUDA
std::vector<int64_t> LocalGroup::GatherPeerTuning(
    std::vector<int64_t> data) const {
  if (world_ == 1) return {};
  size_t count = data.size();
  Transfer(fd_, &count, sizeof(count), rank_ == 1);
  if (rank_ == 0) data.resize(count);
  Transfer(fd_, data.data(), count * sizeof(int64_t), rank_ == 1);
  if (rank_ == 1) data.clear();
  return data;
}
void LocalGroup::ReduceFlatBuffer(void *ptr, size_t numel, int local_count,
                                  int total_count, cudaStream_t stream) const {
  if (world_ == 1 || numel == 0) return;
#ifdef USE_NCCL
  if (comm_) {
    auto key = std::make_pair(local_count, total_count);
    auto it = red_ops_.find(key);
    ncclRedOp_t op;
    if (it != red_ops_.end()) {
      op = static_cast<ncclRedOp_t>(it->second);
    } else {
      float coefficient = float(local_count) / total_count;
      NCCL_CHECK(ncclRedOpCreatePreMulSum(&op, &coefficient, ncclFloat,
                                          ncclScalarHostImmediate, comm_));
      red_ops_.emplace(key, static_cast<int>(op));
    }
    NCCL_CHECK(ncclAllReduce(ptr, ptr, numel, ncclFloat, op, comm_, stream));
    return;
  }
#endif
  throw std::runtime_error("ReduceFlatBuffer requires USE_NCCL");
}
#endif
void LocalGroup::ReduceGradients(
    const std::vector<std::shared_ptr<Tensor>> &params, int local,
    int total) const {
  if (world_ == 1) return;
#ifdef USE_NCCL
  if (comm_) {
    auto stream = GroupStream(device_);
    auto key = std::make_pair(local, total);
    auto it = red_ops_.find(key);
    ncclRedOp_t reduction;
    if (it != red_ops_.end()) {
      reduction = static_cast<ncclRedOp_t>(it->second);
    } else {
      float coefficient = float(local) / total;
      NCCL_CHECK(ncclRedOpCreatePreMulSum(&reduction, &coefficient, ncclFloat,
                                          ncclScalarHostImmediate, comm_));
      red_ops_.emplace(key, static_cast<int>(reduction));
    }
    for (const auto &p : params)
      if (!p->grad()) {
        if (local) throw std::runtime_error("missing parameter gradient");
        auto zero = std::make_shared<Tensor>(p->Dims(), p->Dtype(), device_);
        zero->Fill(0.f);
        p->set_grad(zero);
      }
    NCCL_CHECK(ncclGroupStart());
    for (const auto &p : params) {
      auto grad = p->grad();
      NCCL_CHECK(ncclAllReduce(grad->DataPtr(), grad->DataPtr(),
                               grad->NumElements(), ncclFloat, reduction, comm_,
                               stream));
    }
    NCCL_CHECK(ncclGroupEnd());
    return;
  }
#endif
  std::vector<float> other;
  for (const auto &p : params) {
    auto grad = p->grad();
    if (!grad) {
      if (local) throw std::runtime_error("missing parameter gradient");
      grad = std::make_shared<Tensor>(p->Dims(), p->Dtype());
      grad->Fill(0.f);
      p->set_grad(grad);
    }
    auto *g = static_cast<float *>(grad->DataPtr());
    size_t size = grad->NumElements(), bytes = grad->SizeInBytes();
    if (rank_ == 1) {
      Transfer(fd_, g, bytes, true);
      Transfer(fd_, g, bytes, false);
    } else {
      other.resize(size);
      Transfer(fd_, other.data(), bytes, false);
      const float a = float(local) / total, b = float(total - local) / total;
      for (size_t i = 0; i < size; ++i) g[i] = a * g[i] + b * other[i];
      Transfer(fd_, g, bytes, true);
    }
  }
}
double LocalGroup::Sum(double v) const {
  if (world_ == 1) return v;
  double peer = 0;
  if (rank_ == 0) {
    Transfer(fd_, &peer, sizeof(peer), false);
    v += peer;
    Transfer(fd_, &v, sizeof(v), true);
  } else {
    Transfer(fd_, &v, sizeof(v), true);
    Transfer(fd_, &v, sizeof(v), false);
  }
  return v;
}
int LocalGroup::Finish(int result) {
#ifdef USE_NCCL
  if (comm_) {
    if (result == 0) {
      Synchronize();
      for (const auto &[k, op] : red_ops_) {
        NCCL_CHECK(ncclRedOpDestroy(static_cast<ncclRedOp_t>(op), comm_));
      }
      red_ops_.clear();
      NCCL_CHECK(ncclCommDestroy(comm_));
    } else {
      red_ops_.clear();
      ncclCommAbort(comm_);
    }
    comm_ = nullptr;
  }
#endif
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
  if (child_ > 0) {
    const auto child = std::exchange(child_, -1);
    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
      if (errno != EINTR) return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return 1;
  }
  return result;
}
}  // namespace cifar10
