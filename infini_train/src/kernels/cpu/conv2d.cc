#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <vector>

#include "Eigen/Core"
#include "glog/logging.h"

#include "infini_train/include/common/conv2d_options.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/conv2d_geometry.h"

namespace infini_train::kernels::cpu {
namespace {

using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

bool UseEigenConv2d(Conv2dOptions options) {
  const auto *setting = std::getenv("INFINI_TRAIN_CPU_CONV2D_EIGEN");
  return options.groups == 1 && setting != nullptr && setting[0] == '1' &&
         setting[1] == '\0';
}

template <typename Fn>
void VisitColumns(const conv2d::Geometry &shape, int64_t height, int64_t width,
                  Fn visit) {
  for (int64_t row = 0; row < height; ++row) {
    for (int64_t column = 0; column < width; ++column) {
      const auto position = row * width + column;
      conv2d::VisitProducts(shape, 0, 0, row, column,
                            [&](int64_t input_index, int64_t kernel_index) {
                              visit(position, input_index, kernel_index);
                            });
    }
  }
}

void PackColumns(const conv2d::Geometry &shape, int64_t height, int64_t width,
                 const float *input, Matrix &columns) {
  columns.setZero();
  VisitColumns(
      shape, height, width,
      [&](int64_t position, int64_t input_index, int64_t kernel_index) {
        columns(kernel_index, position) = input[input_index];
      });
}

template <typename OutputFn, typename ProductFn>
void VisitWindows(const std::vector<int64_t> &x, const std::vector<int64_t> &w,
                  const std::vector<int64_t> &y, Conv2dOptions options,
                  OutputFn output, ProductFn product) {
  const auto shape = conv2d::MakeGeometry(x, w, options);
  const auto out_height = y[2];
  const auto out_width = y[3];
  for (int64_t n = 0; n < x[0]; ++n) {
    for (int64_t oc = 0; oc < w[0]; ++oc) {
      for (int64_t oh = 0; oh < out_height; ++oh) {
        for (int64_t ow = 0; ow < out_width; ++ow) {
          const auto y_index =
              ((n * w[0] + oc) * out_height + oh) * out_width + ow;
          output(y_index, oc);
          conv2d::VisitProducts(
              shape, n * x[1], oc, oh, ow,
              [&](int64_t xi, int64_t wi) { product(y_index, xi, wi); });
        }
      }
    }
  }
}

std::shared_ptr<Tensor> Zeros(const std::vector<int64_t> &dims) {
  auto tensor = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  tensor->Fill(0.0f);
  return tensor;
}

}  // namespace

// Dispatcher deduces its argument types by value.
std::shared_ptr<Tensor> Conv2dForward(std::shared_ptr<Tensor> input,
                                      std::shared_ptr<Tensor> weight,
                                      std::shared_ptr<Tensor> bias,
                                      Conv2dOptions options) {
  const auto &x = input->Dims();
  const auto &w = weight->Dims();
  auto result = std::make_shared<Tensor>(conv2d::OutputDims(x, w, options),
                                         DataType::kFLOAT32);
  const auto *x_data = static_cast<const float *>(input->DataPtr());
  const auto *w_data = static_cast<const float *>(weight->DataPtr());
  const auto *b_data =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *y_data = static_cast<float *>(result->DataPtr());

  if (UseEigenConv2d(options) && x[0] > 0) {
    const auto &y = result->Dims();
    const auto shape = conv2d::MakeGeometry(x, w, options);
    const auto positions = y[2] * y[3];
    const auto input_size = x[1] * x[2] * x[3];
    const auto kernel_size = w[1] * w[2] * w[3];
    const Eigen::Map<const Matrix> weights(w_data, w[0], kernel_size);
    Matrix columns(kernel_size, positions);
    for (int64_t n = 0; n < x[0]; ++n) {
      PackColumns(shape, y[2], y[3], x_data + n * input_size, columns);
      Eigen::Map<Matrix> output(y_data + n * w[0] * positions, w[0], positions);
      output.noalias() = weights * columns;
      if (b_data != nullptr) {
        output.colwise() += Eigen::Map<const Eigen::VectorXf>(b_data, w[0]);
      }
    }
    return result;
  }

  VisitWindows(
      x, w, result->Dims(), options,
      [&](int64_t y, int64_t oc) { y_data[y] = b_data ? b_data[oc] : 0.0f; },
      [&](int64_t y, int64_t xi, int64_t wi) {
        y_data[y] += x_data[xi] * w_data[wi];
      });
  return result;
}

std::vector<std::shared_ptr<Tensor>> Conv2dBackward(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> weight,
    std::shared_ptr<Tensor> grad_output, std::vector<bool> needed,
    Conv2dOptions options) {
  const auto &x = input->Dims();
  const auto &w = weight->Dims();
  CHECK(grad_output->Dims() == conv2d::OutputDims(x, w, options));

  std::vector<std::shared_ptr<Tensor>> grads(needed.size());
  if (needed[0]) {
    grads[0] = Zeros(x);
  }
  if (needed[1]) {
    grads[1] = Zeros(w);
  }
  if (needed.size() == 3 && needed[2]) {
    grads[2] = Zeros({w[0]});
  }

  const auto *x_data = static_cast<const float *>(input->DataPtr());
  const auto *w_data = static_cast<const float *>(weight->DataPtr());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  auto *dx = grads[0] ? static_cast<float *>(grads[0]->DataPtr()) : nullptr;
  auto *dw = grads[1] ? static_cast<float *>(grads[1]->DataPtr()) : nullptr;
  auto *db = grads.size() == 3 && grads[2]
                 ? static_cast<float *>(grads[2]->DataPtr())
                 : nullptr;
  if (UseEigenConv2d(options) && x[0] > 0) {
    const auto &y = grad_output->Dims();
    const auto shape = conv2d::MakeGeometry(x, w, options);
    const auto positions = y[2] * y[3];
    const auto input_size = x[1] * x[2] * x[3];
    const auto kernel_size = w[1] * w[2] * w[3];
    const Eigen::Map<const Matrix> weights(w_data, w[0], kernel_size);
    Matrix columns;
    if (dx != nullptr || dw != nullptr) {
      columns.resize(kernel_size, positions);
    }
    for (int64_t n = 0; n < x[0]; ++n) {
      const Eigen::Map<const Matrix> gradient(dy + n * w[0] * positions, w[0],
                                              positions);
      if (dw != nullptr) {
        PackColumns(shape, y[2], y[3], x_data + n * input_size, columns);
        Eigen::Map<Matrix>(dw, w[0], kernel_size).noalias() +=
            gradient * columns.transpose();
      }
      if (dx != nullptr) {
        columns.noalias() = weights.transpose() * gradient;
        auto *image_grad = dx + n * input_size;
        VisitColumns(
            shape, y[2], y[3],
            [&](int64_t position, int64_t input_index, int64_t kernel_index) {
              image_grad[input_index] += columns(kernel_index, position);
            });
      }
      if (db != nullptr) {
        Eigen::Map<Eigen::VectorXf>(db, w[0]) += gradient.rowwise().sum();
      }
    }
    return grads;
  }

  VisitWindows(
      x, w, grad_output->Dims(), options,
      [&](int64_t y, int64_t oc) {
        if (db != nullptr) {
          db[oc] += dy[y];
        }
      },
      [&](int64_t y, int64_t xi, int64_t wi) {
        if (dx != nullptr) {
          dx[xi] += dy[y] * w_data[wi];
        }
        if (dw != nullptr) {
          dw[wi] += dy[y] * x_data[xi];
        }
      });
  return grads;
}

}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Conv2dForward,
                infini_train::kernels::cpu::Conv2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, Conv2dBackward,
                infini_train::kernels::cpu::Conv2dBackward)
