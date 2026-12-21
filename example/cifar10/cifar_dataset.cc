#include "example/cifar10/cifar_dataset.h"

#include <array>
#include <fstream>
#include <stdexcept>
#include <string>

#include "infini_train/include/datatype.h"
namespace infini_train::cifar10 {
CifarDataset::CifarDataset(const std::filesystem::path& root, bool training,
                           uint32_t seed)
    : training_(training), seed_(seed) {
  for (int batch = 1; batch <= (training ? 5 : 1); ++batch) {
    auto path =
        root / (training ? "data_batch_" + std::to_string(batch) + ".bin"
                         : "test_batch.bin");
    const size_t bytes = 10000 * kRecord;
    if (std::filesystem::file_size(path) != bytes)
      throw std::runtime_error("Unexpected CIFAR file size: " + path.string());
    auto offset = records_.size();
    records_.resize(offset + bytes);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(records_.data() + offset), bytes))
      throw std::runtime_error("Cannot read " + path.string());
    for (size_t i = offset; i < records_.size(); i += kRecord)
      if (records_[i] >= 10) throw std::runtime_error("Invalid CIFAR label");
  }
}
size_t CifarDataset::Size() const { return records_.size() / kRecord; }
void CifarDataset::SetEpoch(uint32_t epoch) { epoch_ = epoch; }
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CifarDataset::operator[](size_t index) const {
  return Sample(index, training_ ? TrainingCrop(seed_, epoch_, index) : Crop{});
}
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CifarDataset::Sample(size_t index, Crop crop) const {
  if (index >= Size()) throw std::out_of_range("CIFAR index");
  if (crop.top < 0 || crop.top > 8 || crop.left < 0 || crop.left > 8)
    throw std::invalid_argument("CIFAR crop offset outside [0,8]");
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{3, 32, 32},
                                    DataType::kFLOAT32);
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64);
  const auto* row = records_.data() + index * kRecord;
  *static_cast<int64_t*>(y->DataPtr()) = row[0];
  constexpr std::array<float, 3> mean{0.4914f, 0.4822f, 0.4465f},
      stddev{0.2470f, 0.2435f, 0.2616f};
  auto* out = static_cast<float*>(x->DataPtr());
  for (int c = 0; c < 3; ++c)
    for (int h = 0; h < 32; ++h)
      for (int w = 0; w < 32; ++w) {
        int yy = h + crop.top - 4,
            xx = (crop.flip ? 31 - w : w) + crop.left - 4;
        float pixel = (xx >= 0 && xx < 32 && yy >= 0 && yy < 32)
                          ? row[1 + c * 1024 + yy * 32 + xx]
                          : 0;
        out[c * 1024 + h * 32 + w] = (pixel / 255.0f - mean[c]) / stddev[c];
      }
  return {x, y};
}

}  // namespace infini_train::cifar10
