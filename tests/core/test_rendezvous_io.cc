#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/ccl/rendezvous.h"

namespace {
std::chrono::steady_clock::time_point Soon() {
  return std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
}
}  // namespace

TEST(RendezvousIoTest, ReadTimesOut) {
  std::array<int, 2> fds{};
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()), 0);
  char value = 0;
  EXPECT_FALSE(infini_train::core::rendezvous::ReadAllUntil(
      fds[0], &value, sizeof(value), Soon()));
  close(fds[0]);
  close(fds[1]);
}

TEST(RendezvousIoTest, WriteTimesOutWhenPeerIsNotReading) {
  std::array<int, 2> fds{};
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()), 0);
  std::vector<char> value(4 * 1024 * 1024);
  EXPECT_FALSE(infini_train::core::rendezvous::WriteAllUntil(
      fds[0], value.data(), value.size(), Soon()));
  close(fds[0]);
  close(fds[1]);
}

TEST(RendezvousIoTest, TransfersPartialWrites) {
  std::array<int, 2> fds{};
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()), 0);
  const std::string expected = "rendezvous";
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  ASSERT_TRUE(infini_train::core::rendezvous::WriteAllUntil(
      fds[0], expected.data(), expected.size(), deadline));
  std::string actual(expected.size(), '\0');
  ASSERT_TRUE(infini_train::core::rendezvous::ReadAllUntil(
      fds[1], actual.data(), actual.size(), deadline));
  EXPECT_EQ(actual, expected);
  close(fds[0]);
  close(fds[1]);
}
