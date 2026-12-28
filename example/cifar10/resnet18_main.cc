#include <cstdint>
#include <memory>

#include "infini_train/include/device.h"

#include "example/cifar10/resnet.h"
#include "example/cifar10/vision_runner.h"
namespace infini_train::nn {
class Module;
}  // namespace infini_train::nn

int main(int argc, char **argv) {
  return infini_train::vision::RunVisionTrainingCLI(
      argc, argv, "ResNet-18", "example/cifar10/",
      [](int64_t num_classes, bool cifar_stem, float /*width_mult*/,
         float /*dropout*/, infini_train::Device device,
         uint64_t seed) -> std::shared_ptr<infini_train::nn::Module> {
        return infini_train::vision::ResNet18(num_classes, cifar_stem, device,
                                              seed);
      });
}
