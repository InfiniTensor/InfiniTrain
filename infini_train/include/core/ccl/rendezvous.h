#pragma once

#include <stdint.h>
#include <sys/socket.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <limits>

#include <poll.h>

namespace infini_train::core::rendezvous {
inline constexpr uint32_t kMagic = 0x49545244;
inline constexpr uint32_t kMaxKeySize = 4096;
inline constexpr uint32_t kMaxValueSize = 1024 * 1024;

enum class Operation : uint32_t {
  kPut = 1,
  kGet = 2,
};

struct Header {
  uint32_t magic;
  uint32_t operation;
  uint32_t key_size;
  uint32_t value_size;
};

struct Response {
  uint32_t status;
  uint32_t value_size;
};

using Deadline = std::chrono::steady_clock::time_point;

inline bool WaitReady(int fd, short events, Deadline deadline) {
  while (true) {
    const auto remaining = deadline - std::chrono::steady_clock::now();
    if (remaining.count() <= 0) return false;

    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(remaining)
            .count();
    const auto timeout = static_cast<int>(
        std::min<long long>(remaining_ms, std::numeric_limits<int>::max()));
    pollfd poll_fd{fd, events, 0};
    const int ready = poll(&poll_fd, 1, timeout);
    if (ready == 0) return false;
    if (ready < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    return (poll_fd.revents & (events | POLLERR | POLLHUP | POLLNVAL)) != 0;
  }
}

inline bool ReadAllUntil(int fd, void *buffer, size_t size, Deadline deadline) {
  if (size == 0) return true;
  auto *bytes = static_cast<char *>(buffer);
  while (size > 0) {
    if (!WaitReady(fd, POLLIN, deadline)) return false;
    const ssize_t count = recv(fd, bytes, size, 0);
    if (count < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      return false;
    }
    if (count == 0) return false;
    bytes += count;
    size -= static_cast<size_t>(count);
  }
  return true;
}

inline bool WriteAllUntil(int fd, const void *buffer, size_t size,
                          Deadline deadline) {
  if (size == 0) return true;
  const auto *bytes = static_cast<const char *>(buffer);
  while (size > 0) {
    if (!WaitReady(fd, POLLOUT, deadline)) return false;
    const ssize_t count = send(fd, bytes, size, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (count < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      return false;
    }
    if (count == 0) return false;
    bytes += count;
    size -= static_cast<size_t>(count);
  }
  return true;
}

inline Deadline DeadlineFromNow(std::chrono::milliseconds duration) {
  return std::chrono::steady_clock::now() + duration;
}
}  // namespace infini_train::core::rendezvous
