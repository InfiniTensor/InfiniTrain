#pragma once

#include <stddef.h>

#include <cstdint>

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/device.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::core {
class CclComm;
class CclUniqueId;
class Stream;
enum class CclStatus : int32_t;
}  // namespace infini_train::core

namespace infini_train::nn::parallel::comm {
enum class ReduceOpType : int8_t;
}  // namespace infini_train::nn::parallel::comm

namespace infini_train::core::cuda {

class NcclImpl final : public CclImpl {
 public:
  Device::DeviceType Type() const override;

  void GroupStart() const override;

  void GroupEnd() const override;

  void GetAsyncError(const CclComm *comm,
                     CclStatus *async_error) const override;

  void GetUniqueId(CclUniqueId **unique_id) const override;

  void CommInitAll(CclComm **comms, int ndev,
                   const int *devlist) const override;

  void CommInitRank(CclComm **comm, int nranks, const CclUniqueId &unique_id,
                    int rank) const override;

  void CommDestroy(CclComm *comm) const override;

  void AllReduce(const void *sendbuff, void *recvbuff, size_t count,
                 DataType dtype, nn::parallel::comm::ReduceOpType reduce_op,
                 const CclComm *comm, Stream *stream) const override;

  void Broadcast(const void *sendbuff, void *recvbuff, size_t count,
                 DataType dtype, int root, const CclComm *comm,
                 Stream *stream) const override;

  void Reduce(const void *sendbuff, void *recvbuff, size_t count,
              DataType dtype, nn::parallel::comm::ReduceOpType reduce_op,
              int root, const CclComm *comm, Stream *stream) const override;

  void AllGather(const void *sendbuff, void *recvbuff, size_t count,
                 DataType dtype, const CclComm *comm,
                 Stream *stream) const override;

  void ReduceScatter(const void *sendbuff, void *recvbuff, size_t recv_count,
                     DataType dtype, nn::parallel::comm::ReduceOpType reduce_op,
                     const CclComm *comm, Stream *stream) const override;

  void AlltoAll(const void *sendbuff, void *recvbuff, size_t count,
                DataType dtype, const CclComm *comm,
                Stream *stream) const override;

  void Send(const void *buff, size_t count, DataType dtype, int peer,
            const CclComm *comm, Stream *stream) const override;

  void Recv(void *buff, size_t count, DataType dtype, int peer,
            const CclComm *comm, Stream *stream) const override;
};

}  // namespace infini_train::core::cuda
