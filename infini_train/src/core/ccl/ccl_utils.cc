#include "infini_train/include/core/ccl/ccl_utils.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <compare>
#include <cstdlib>
#include <limits>
#include <ostream>
#include <string_view>
#include <thread>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/ccl/rendezvous.h"

#include <netdb.h>
#include <poll.h>

namespace infini_train::core {
namespace {
int GetEnvInt(const char *name, int fallback) {
  const char *value = std::getenv(name);
  if (value == nullptr) return fallback;
  char *end = nullptr;
  errno = 0;
  const long parsed = std::strtol(value, &end, 10);
  CHECK(errno == 0 && end != value && *end == '\0' && parsed > 0 &&
        parsed <= std::numeric_limits<int>::max())
      << name << " must be a positive integer, got: " << value;
  return static_cast<int>(parsed);
}

int ConnectRendezvous() {
  const char *host = std::getenv("MASTER_ADDR");
  const char *port = std::getenv("MASTER_PORT");
  CHECK(host != nullptr && port != nullptr)
      << "MASTER_ADDR and MASTER_PORT are required for multi-node rendezvous";
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *addresses = nullptr;
  CHECK_EQ(getaddrinfo(host, port, &hints, &addresses), 0)
      << "Failed to resolve rendezvous endpoint " << host << ':' << port;
  const int timeout = GetEnvInt("INFINI_RDZV_TIMEOUT_SEC", 120);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
  int fd = -1;
  while (std::chrono::steady_clock::now() < deadline && fd < 0) {
    for (addrinfo *address = addresses; address != nullptr;
         address = address->ai_next) {
      const int candidate = socket(address->ai_family, address->ai_socktype,
                                   address->ai_protocol);
      if (candidate < 0) continue;
      const int flags = fcntl(candidate, F_GETFL, 0);
      if (flags < 0 || fcntl(candidate, F_SETFL, flags | O_NONBLOCK) < 0) {
        close(candidate);
        continue;
      }
      if (connect(candidate, address->ai_addr, address->ai_addrlen) == 0) {
        if (fcntl(candidate, F_SETFL, flags) < 0) {
          close(candidate);
          continue;
        }
        fd = candidate;
        break;
      }
      if (errno == EINPROGRESS) {
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
        if (remaining.count() > 0) {
          pollfd poll_fd{candidate, POLLOUT, 0};
          const auto poll_timeout = std::min<long long>(
              remaining.count(), std::numeric_limits<int>::max());
          if (poll(&poll_fd, 1, static_cast<int>(poll_timeout)) == 1) {
            int error = 0;
            socklen_t error_size = sizeof(error);
            if (getsockopt(candidate, SOL_SOCKET, SO_ERROR, &error,
                           &error_size) == 0 &&
                error == 0) {
              if (fcntl(candidate, F_SETFL, flags) < 0) {
                close(candidate);
                continue;
              }
              fd = candidate;
              break;
            }
          }
        }
      }
      close(candidate);
    }
    if (fd < 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  freeaddrinfo(addresses);
  CHECK_GE(fd, 0) << "Timed out connecting to rendezvous " << host << ':'
                  << port;
  return fd;
}

std::string RendezvousEndpoint() {
  const char *host = std::getenv("MASTER_ADDR");
  const char *port = std::getenv("MASTER_PORT");
  CHECK(host != nullptr && port != nullptr)
      << "MASTER_ADDR and MASTER_PORT are required for multi-node rendezvous";
  return std::string(host) + ':' + port;
}

std::string RendezvousRequest(rendezvous::Operation operation,
                              const std::string &key, std::string_view value) {
  CHECK_LE(key.size(), rendezvous::kMaxKeySize)
      << "Rendezvous key is too large: " << key.size() << " > "
      << rendezvous::kMaxKeySize;
  CHECK_LE(value.size(), rendezvous::kMaxValueSize)
      << "Rendezvous value is too large: " << value.size() << " > "
      << rendezvous::kMaxValueSize;

  const int timeout = GetEnvInt("INFINI_RDZV_TIMEOUT_SEC", 120);
  const auto deadline =
      rendezvous::DeadlineFromNow(std::chrono::seconds(timeout + 1));
  const int fd = ConnectRendezvous();
  const rendezvous::Header header{htonl(rendezvous::kMagic),
                                  htonl(static_cast<uint32_t>(operation)),
                                  htonl(static_cast<uint32_t>(key.size())),
                                  htonl(static_cast<uint32_t>(value.size()))};
  const auto endpoint = RendezvousEndpoint();
  const auto elapsed = [start = std::chrono::steady_clock::now()] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start)
        .count();
  };
  CHECK(rendezvous::WriteAllUntil(fd, &header, sizeof(header), deadline) &&
        rendezvous::WriteAllUntil(fd, key.data(), key.size(), deadline) &&
        (value.empty() ||
         rendezvous::WriteAllUntil(fd, value.data(), value.size(), deadline)))
      << "Failed to send rendezvous request for key " << key << " to "
      << endpoint << " after " << elapsed() << " ms";
  rendezvous::Response response{};
  CHECK(rendezvous::ReadAllUntil(fd, &response, sizeof(response), deadline))
      << "Timed out reading rendezvous response for key " << key << " from "
      << endpoint << " after " << elapsed() << " ms";
  CHECK_EQ(ntohl(response.status), 0)
      << "Rendezvous request failed for key " << key << " at " << endpoint;
  const uint32_t value_size = ntohl(response.value_size);
  CHECK_LE(value_size, rendezvous::kMaxValueSize)
      << "Rendezvous response value is too large for key " << key << ": "
      << value_size;
  std::string result(value_size, '\0');
  CHECK(result.empty() ||
        rendezvous::ReadAllUntil(fd, result.data(), result.size(), deadline))
      << "Timed out reading rendezvous value for key " << key << " from "
      << endpoint << " after " << elapsed() << " ms";
  close(fd);
  return result;
}

std::string RendezvousKey(const std::string &pg_name) {
  const char *run_id = std::getenv("INFINI_RUN_ID");
  CHECK(run_id != nullptr) << "INFINI_RUN_ID is required";
  return std::string(run_id) + "/ccl/" + pg_name;
}

}  // namespace

void WriteUniqueId(const CclUniqueId &unique_id, const std::string &pg_name) {
  RendezvousRequest(
      rendezvous::Operation::kPut, RendezvousKey(pg_name),
      std::string_view(static_cast<const char *>(unique_id.Data()),
                       unique_id.Size()));
}

void ReadUniqueId(CclUniqueId *unique_id, const std::string &pg_name) {
  CHECK_NOTNULL(unique_id);
  const std::string bytes = RendezvousRequest(rendezvous::Operation::kGet,
                                              RendezvousKey(pg_name), {});
  CHECK_EQ(bytes.size(), unique_id->Size());
  unique_id->Load(bytes.data(), bytes.size());
}
}  // namespace infini_train::core
