#include "example/common/tokenizer.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "example/common/utils.h"

namespace infini_train {

constexpr uint32_t kGpt2Eot = 50256;
constexpr uint32_t kLLaMA3Eot = 128001;
constexpr uint32_t kQwen3Eot = 151645;
constexpr uint64_t kRandomU32Multiplier = 0x2545F4914F6CDD1Dull;
constexpr float kF32Divisor = 16777216.0f;  // 2^24
constexpr uint64_t kRngState = 1337;

using Version = Tokenizer::Version;

const std::unordered_map<uint32_t, uint32_t> kEotMap = {
    {20240328, kGpt2Eot},    // GPT-2
    {20240801, kLLaMA3Eot},  // LLaMA-3
    {20240916, kQwen3Eot},   // Qwen3
};

const std::unordered_map<uint32_t, std::vector<uint32_t>> kPromptMap = {
    // e.g. "The meaning of life is"
    // ref: https://tiktokenizer.vercel.app/
    {20240328, std::vector<uint32_t>{464, 3616, 286, 1204, 318}},  // GPT-2
    {20240801, std::vector<uint32_t>{791, 7438, 315, 2324, 374}},  // LLaMA-3
    {20240916, std::vector<uint32_t>{785, 7290, 315, 2272, 374}},  // Qwen3
};

unsigned int RandomU32(uint64_t &state) {
  state ^= state >> 12;
  state ^= state << 25;
  state ^= state >> 27;
  return (state * kRandomU32Multiplier) >> 32;
}

float RandomF32(uint64_t &state) {  // random float32 in [0,1)
  return (RandomU32(state) >> 8) / kF32Divisor;
}

int SampleMult(float *probabilities, int n, float coin) {
  // sample index from probabilities (they must sum to 1!)
  // coin is a random number in [0, 1), usually from RandomF32()
  float cdf = 0.0f;
  for (int i = 0; i < n; ++i) {
    cdf += probabilities[i];
    if (coin < cdf) {
      return i;
    }
  }
  return n - 1;  // in case of rounding errors
}

Tokenizer::Tokenizer(const std::string &filepath) {
  if (!std::filesystem::exists(filepath)) {
    LOG(FATAL) << "File not found: " << filepath;
  }

  std::ifstream ifs(filepath, std::ios::binary);
  const auto header = ReadSeveralBytesFromIfstream(1024, &ifs);

  magic_number_ = BytesToType<uint32_t>(header, 0);
  const uint32_t version_num = BytesToType<uint32_t>(header, 4);
  vocab_size_ = BytesToType<uint32_t>(header, 8);
  if (kEotMap.find(magic_number_) == kEotMap.end()) {
    LOG(FATAL) << "Unsupported tokenizer magic: " << magic_number_;
  }

  Version version = static_cast<Version>(version_num);
  if (version == Version::kV1) {
    eot_token_ = kEotMap.at(magic_number_);
  } else if (version == Version::kV2 || version == Version::kV3) {
    const uint32_t eot_token_2 = BytesToType<uint32_t>(header, 12);
    eot_token_ = eot_token_2;
  } else {
    LOG(FATAL) << "Unsupported tokenizer version: " << version_num;
    return;
  }

  token_table_.resize(vocab_size_);
  for (uint32_t i = 0; i < vocab_size_; ++i) {
    size_t length = 0;
    if (version == Version::kV3) {
      uint8_t length_bytes[2];
      ifs.read(reinterpret_cast<char *>(length_bytes), sizeof(length_bytes));
      length = static_cast<size_t>(length_bytes[0]) |
               (static_cast<size_t>(length_bytes[1]) << 8U);
    } else {
      uint8_t length_v2 = 0;
      ifs.read(reinterpret_cast<char *>(&length_v2), sizeof(length_v2));
      length = length_v2;
    }

    std::vector<char> buffer(length);
    ifs.read(buffer.data(), length);

    token_table_[i] = std::string(buffer.data(), length);
  }
}

std::string Tokenizer::Decode(uint32_t token_id) const {
  if (token_id >= vocab_size_) {
    return "[INVALID_TOKEN]";
  }
  return token_table_[token_id];
}

uint32_t Tokenizer::GetEndToken() const { return eot_token_; }

void Tokenizer::GenerateText(infini_train::nn::Module &model,
                             uint32_t batch_size, uint32_t sequence_length,
                             uint32_t text_length, Device device) const {
  std::vector<int64_t> dims;
  dims.assign({batch_size, sequence_length});
  // x_tensor (FLAGS_batch_size, FLAGS_sequence_length) eq:(4, 64)
  infini_train::Tensor x_tensor = infini_train::Tensor(dims, DataType::kINT64);
  int64_t *x_buff = static_cast<int64_t *>(x_tensor.DataPtr());
  for (int i = 0; i < batch_size * sequence_length; ++i) {
    x_buff[i] = eot_token_;
  }

  // Give some contexts: "The meaning of life is "
  auto prompt = kPromptMap.at(magic_number_);
  auto prompt_len = prompt.size();
  for (int i = 0; i < prompt_len; ++i) {
    x_buff[i] = prompt[i];
  }
  std::cout << "The meaning of life is";

  auto x = std::make_shared<infini_train::Tensor>(x_tensor.To(device));
  uint64_t rng_state = kRngState;
  LOG(INFO) << "start generate text:";

  auto cpu_device = Device();
  for (int t = prompt_len; t < text_length; ++t) {
    x = std::make_shared<infini_train::Tensor>(
        x->To(device));  // CPU->calc device
    // TODO(jym): use no_grad forward later
    auto logits = model.Forward({x})[0];
    // Sample only the next position in the first sequence. The sampler
    // reads FP32 probabilities even when the model emits BF16 logits.
    auto row = logits->Slice(0, 0, 1, 1)->Slice(1, t - 1, t, 1);
    if (row->Dtype() != DataType::kFLOAT32) {
      row = std::make_shared<Tensor>(row->To(DataType::kFLOAT32));
    }
    auto probabilities = nn::function::Softmax(row, -1);
    auto logits_cpu = probabilities->To(cpu_device);
    CHECK(logits_cpu.Dtype() == DataType::kFLOAT32);
    auto vocab_size = logits->Dims()[2];
    auto *probs = static_cast<float *>(logits_cpu.DataPtr());
    float coin = RandomF32(rng_state);
    int next_token = SampleMult(probs, vocab_size, coin);

    x = std::make_shared<infini_train::Tensor>(
        x->To(cpu_device));  // calc device->CPU
    auto data_temp = static_cast<int64_t *>(x->DataPtr());
    data_temp[t] = next_token;
    std::cout << Decode(next_token);
  }
  std::cout << std::endl;
}
}  // namespace infini_train
