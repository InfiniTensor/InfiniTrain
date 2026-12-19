#pragma once

#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace cifar10 {

// Serialize the full std::mt19937 state (624 words + position), not just the
// seed: CIFAR-10 augmentation consumes the generator between checkpoints.
std::string SerializeRNG(const std::mt19937 &rng);
void DeserializeRNG(const std::string &text, std::mt19937 *rng);

void SaveRNGState(const std::filesystem::path &dir, const std::mt19937 &rng);
// Loaders return false when the file is absent; callers must handle that
// explicitly instead of silently resuming with the initial RNG.
bool LoadRNGState(const std::filesystem::path &dir, std::mt19937 *rng);

// Sampler state (PyTorch DataLoader resume semantics): every checkpoint,
// including mid-epoch ones, stores the shuffled sample order alongside the
// RNG state after that shuffle. A resume restores the order instead of
// shuffling again, so no extra RNG draws are consumed.
void SaveShuffleIndices(const std::filesystem::path &dir,
                        const std::vector<int> &indices);
bool LoadShuffleIndices(const std::filesystem::path &dir,
                        std::vector<int> *indices);

// Mirrors checkpoint_manager.cc's ResolveCheckpointDirectory: the RNG and idx
// files live in the same iter_XXXXXXX directory as the framework checkpoint.
std::filesystem::path ResolveCheckpointDirectory(
    const std::filesystem::path &root);

}  // namespace cifar10
