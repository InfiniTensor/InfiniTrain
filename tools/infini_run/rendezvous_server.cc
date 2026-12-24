#include "rendezvous_server.h"

#include <arpa/inet.h>
#include <fcntl.h>  // IWYU pragma: keep
#include <netinet/in.h>
#include <stdint.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <ostream>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/ccl/rendezvous.h"

#include <netdb.h>

namespace infini_train::core {
namespace {

int AcceptClient(int listen_fd) {
#if defined(__linux__) && defined(SOCK_CLOEXEC)
  return accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
#else
  const int client = accept(listen_fd, nullptr, nullptr);
  if (client >= 0) fcntl(client, F_SETFD, FD_CLOEXEC);
  return client;
#endif
}

}  // namespace

class RendezvousServer::Impl {
 public:
  Impl(const std::string &host, int port, int timeout) : timeout_(timeout) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *addresses = nullptr;
    const std::string port_text = std::to_string(port);
    CHECK_EQ(getaddrinfo(host.c_str(), port_text.c_str(), &hints, &addresses),
             0)
        << "Failed to resolve rendezvous bind address " << host;
    for (addrinfo *address = addresses; address != nullptr;
         address = address->ai_next) {
      fd_ = socket(address->ai_family, address->ai_socktype | SOCK_CLOEXEC,
                   address->ai_protocol);
      if (fd_ < 0) continue;
      int reuse = 1;
      CHECK_EQ(setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)),
               0)
          << "Failed to enable SO_REUSEADDR for rendezvous endpoint " << host
          << ':' << port;
      if (bind(fd_, address->ai_addr, address->ai_addrlen) == 0) break;
      const int bind_error = errno;
      close(fd_);
      fd_ = -1;
      errno = bind_error;
    }
    freeaddrinfo(addresses);
    CHECK_GE(fd_, 0) << "Failed to bind rendezvous endpoint " << host << ':'
                     << port << ": " << strerror(errno);
    CHECK_EQ(listen(fd_, 64), 0)
        << "Failed to listen on rendezvous endpoint " << host << ':' << port;

    sockaddr_storage bound_address{};
    socklen_t bound_address_size = sizeof(bound_address);
    CHECK_EQ(getsockname(fd_, reinterpret_cast<sockaddr *>(&bound_address),
                         &bound_address_size),
             0);
    if (bound_address.ss_family == AF_INET) {
      port_ = ntohs(reinterpret_cast<sockaddr_in *>(&bound_address)->sin_port);
    } else {
      port_ =
          ntohs(reinterpret_cast<sockaddr_in6 *>(&bound_address)->sin6_port);
    }
    accept_thread_ = std::thread([this] { Serve(); });
  }

  ~Impl() {
    {
      // Publish shutdown under the same mutex used by the GET wait predicate.
      // This closes the window where a worker could observe stopping=false,
      // release the mutex, and enter wait after notify_all() has already run.
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_.store(true);
    }
    if (shutdown(fd_, SHUT_RDWR) < 0 && errno != ENOTCONN && errno != EINVAL) {
      PLOG(ERROR) << "Failed to shutdown rendezvous listen socket " << fd_;
    }
    {
      std::lock_guard<std::mutex> lock(lifecycle_mutex_);
      for (int client : clients_) {
        if (shutdown(client, SHUT_RDWR) < 0 && errno != ENOTCONN &&
            errno != EINVAL) {
          PLOG(ERROR) << "Failed to shutdown rendezvous client " << client;
        }
      }
    }
    condition_.notify_all();
    if (accept_thread_.joinable()) accept_thread_.join();

    std::vector<std::thread> workers;
    {
      std::lock_guard<std::mutex> lock(lifecycle_mutex_);
      workers.reserve(workers_.size());
      for (auto &worker : workers_) {
        workers.emplace_back(std::move(worker));
      }
      workers_.clear();
      active_workers_.clear();
    }
    for (auto &worker : workers) {
      if (worker.joinable()) worker.join();
    }
    close(fd_);
  }

  int port() const { return port_; }

 private:
  void RegisterWorker() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    active_workers_.insert(std::this_thread::get_id());
  }

  void ReleaseClient(int client) {
    {
      std::lock_guard<std::mutex> lock(lifecycle_mutex_);
      clients_.erase(client);
      active_workers_.erase(std::this_thread::get_id());
    }
    lifecycle_cv_.notify_all();
    close(client);
  }

  void Serve() {
    while (!stopping_.load()) {
      const int client = AcceptClient(fd_);
      if (client < 0) {
        if (errno == EINTR || errno == ECONNABORTED) continue;
        if (!stopping_.load()) {
          PLOG(ERROR) << "Failed to accept rendezvous client";
        }
        break;
      }
      {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (stopping_.load()) {
          close(client);
          break;
        }
        clients_.insert(client);
      }
      try {
        workers_.emplace_back(&Impl::Handle, this, client);
      } catch (const std::system_error &error) {
        LOG(ERROR) << "Failed to start rendezvous worker: " << error.what();
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        clients_.erase(client);
        close(client);
        break;
      }
    }
  }

  void Handle(int client) {
    RegisterWorker();
    try {
      ProcessClient(client);
    } catch (const std::exception &error) {
      LOG(ERROR) << "Rendezvous client " << client
                 << " failed: " << error.what();
    }
    ReleaseClient(client);
  }

  void ProcessClient(int client) {
    const auto deadline =
        rendezvous::DeadlineFromNow(std::chrono::seconds(timeout_ + 1));
    rendezvous::Header wire{};
    if (!rendezvous::ReadAllUntil(client, &wire, sizeof(wire), deadline))
      return;

    const auto operation =
        static_cast<rendezvous::Operation>(ntohl(wire.operation));
    const uint32_t key_size = ntohl(wire.key_size);
    const uint32_t value_size = ntohl(wire.value_size);
    if (ntohl(wire.magic) != rendezvous::kMagic || key_size == 0 ||
        key_size > rendezvous::kMaxKeySize ||
        value_size > rendezvous::kMaxValueSize) {
      LOG(WARNING) << "Rejected invalid rendezvous header from client "
                   << client;
      return;
    }

    std::string key(key_size, '\0');
    std::string value(value_size, '\0');
    if (!rendezvous::ReadAllUntil(client, key.data(), key.size(), deadline) ||
        (!value.empty() && !rendezvous::ReadAllUntil(client, value.data(),
                                                     value.size(), deadline))) {
      return;
    }

    uint32_t status = 0;
    if (operation == rendezvous::Operation::kPut) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        values_[key] = std::move(value);
      }
      condition_.notify_all();
    } else if (operation == rendezvous::Operation::kGet) {
      std::unique_lock<std::mutex> lock(mutex_);
      const bool available = condition_.wait_for(
          lock, std::chrono::seconds(timeout_),
          [&] { return stopping_.load() || values_.contains(key); });
      if (stopping_.load()) return;
      if (!available) {
        status = 1;
      } else {
        value = values_.at(key);
      }
    } else {
      status = 2;
    }

    const rendezvous::Response response{
        htonl(status), htonl(static_cast<uint32_t>(value.size()))};
    if (!rendezvous::WriteAllUntil(client, &response, sizeof(response),
                                   deadline)) {
      LOG(ERROR) << "Failed to write rendezvous response for key " << key
                 << " to client " << client;
      return;
    }
    if (status == 0 && operation == rendezvous::Operation::kGet) {
      if (!rendezvous::WriteAllUntil(client, value.data(), value.size(),
                                     deadline)) {
        LOG(ERROR) << "Failed to write rendezvous value for key " << key
                   << " to client " << client;
      }
    }
  }

  int fd_ = -1;
  int timeout_;
  int port_ = -1;
  std::thread accept_thread_;
  std::vector<std::thread> workers_;
  std::unordered_set<std::thread::id> active_workers_;
  std::unordered_set<int> clients_;
  std::mutex lifecycle_mutex_;
  std::condition_variable lifecycle_cv_;
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;
  std::condition_variable condition_;
  std::map<std::string, std::string> values_;
};

RendezvousServer::RendezvousServer(const std::string &host, int port,
                                   int timeout)
    : impl_(std::make_unique<Impl>(host, port, timeout)) {}

RendezvousServer::~RendezvousServer() = default;

int RendezvousServer::port() const { return impl_->port(); }
}  // namespace infini_train::core
