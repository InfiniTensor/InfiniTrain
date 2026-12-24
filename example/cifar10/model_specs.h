#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace infini_train::example::cifar10 {

// Canonical CIFAR-10 model stage specifications kept in sync with
// example/cifar10/model_specs.json (verified by test_vision_validation.py).
inline constexpr int64_t kNumClasses = 10;
inline constexpr int64_t kInputChannels = 3;

struct ResNetStageSpec {
  std::string_view name;
  int64_t out_channels;
  int64_t blocks;
  int64_t stride;
};

inline constexpr int64_t kResNet18StemChannels = 64;
inline constexpr std::array<ResNetStageSpec, 4> kResNet18Stages{{
    {"layer1", 64, 2, 1},
    {"layer2", 128, 2, 2},
    {"layer3", 256, 2, 2},
    {"layer4", 512, 2, 2},
}};

struct MobileNetV2StageSpec {
  int64_t expansion;
  int64_t out_channels;
  int64_t blocks;
  int64_t stride;
};

inline constexpr int64_t kMobileNetV2StemChannels = 32;
inline constexpr int64_t kMobileNetV2LastChannels = 1280;
inline constexpr std::array<MobileNetV2StageSpec, 7> kMobileNetV2Stages{{
    {1, 16, 1, 1},
    {6, 24, 2, 2},
    {6, 32, 3, 2},
    {6, 64, 4, 2},
    {6, 96, 3, 1},
    {6, 160, 3, 2},
    {6, 320, 1, 1},
}};

}  // namespace infini_train::example::cifar10
