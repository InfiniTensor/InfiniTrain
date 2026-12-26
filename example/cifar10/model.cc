#include "example/cifar10/model.h"

#include <stddef.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

namespace cifar10 {
namespace {
using namespace infini_train;
using namespace infini_train::nn;
using Layers = std::vector<std::shared_ptr<Module>>;
using Ts = std::vector<std::shared_ptr<Tensor>>;
auto Conv(int in, int out, int k, int s = 1, int groups = 1) {
  return std::make_shared<Conv2d>(in, out, k, s, k / 2, groups, false);
}
auto BN(int c) { return std::make_shared<BatchNorm2d>(c); }
auto Seq(Layers layers) {
  return std::make_shared<Sequential>(std::move(layers));
}

bool CanFusePair(const std::shared_ptr<Module> &bn,
                 const std::shared_ptr<Module> &act) {
  return !bn->HasHooks() && !act->HasHooks();
}

class BasicBlock final : public CloneableModule<BasicBlock> {
 public:
  BasicBlock(int in, int out, int stride) : CloneableModule("BasicBlock") {
    c1_ = Conv(in, out, 3, stride);
    bn1_ = BN(out);
    relu1_ = std::make_shared<ReLU>();
    c2_ = Conv(out, out, 3);
    bn2_ = BN(out);
    modules_["body"] = Seq({c1_, bn1_, relu1_, c2_, bn2_});
    if (in != out || stride != 1) {
      projection_ = Conv(in, out, 1, stride);
      projection_bn_ = BN(out);
      modules_["skip"] = Seq({projection_, projection_bn_});
    }
    relu2_ = std::make_shared<ReLU>();
    modules_["relu"] = relu2_;
  }
  Ts Forward(const Ts &x) override {
    std::shared_ptr<Tensor> main;
    if (!modules_.at("body")->HasHooks() && CanFusePair(bn1_, relu1_)) {
      auto h = (*c1_)(x)[0];
      h = FusedBatchNorm2dReLU(h, bn1_, false);
      h = (*c2_)({h})[0];
      if (!modules_.contains("skip") && CanFusePair(bn2_, relu2_))
        return {FusedBatchNorm2dAdd(h, bn2_, x[0], true)};
      main = (*bn2_)({h})[0];
    } else {
      main = (*modules_.at("body"))(x)[0];
    }
    // Finish the main branch before the projection, just as in Sequential.
    // Fuse only the last normalization, addition and ReLU on the shortcut.
    if (projection_ && !modules_.at("skip")->HasHooks() &&
        CanFusePair(projection_bn_, relu2_)) {
      auto skip = (*projection_)(x)[0];
      return {FusedBatchNorm2dAdd(skip, projection_bn_, main, true)};
    }
    auto residual = projection_ ? (*modules_.at("skip"))(x)[0] : x[0];
    if (!relu2_->HasHooks()) {
      return {FusedAddReLU(main, residual)};
    }
    return (*relu2_)({main->Add(residual)});
  }

 private:
  std::shared_ptr<Conv2d> c1_, c2_, projection_;
  std::shared_ptr<BatchNorm2d> bn1_, bn2_, projection_bn_;
  std::shared_ptr<ReLU> relu1_, relu2_;
};

class InvertedResidual final : public CloneableModule<InvertedResidual> {
 public:
  InvertedResidual(int in, int out, int expansion, int stride)
      : CloneableModule("InvertedResidual"),
        residual_(stride == 1 && in == out),
        has_expand_(expansion != 1) {
    const int mid = in * expansion;
    Layers body;
    if (has_expand_) {
      exp_c_ = Conv(in, mid, 1);
      exp_bn_ = BN(mid);
      exp_act_ = std::make_shared<ReLU>(true);
      body = {exp_c_, exp_bn_, exp_act_};
    }
    dw_c_ = Conv(mid, mid, 3, stride, mid);
    dw_bn_ = BN(mid);
    dw_act_ = std::make_shared<ReLU>(true);
    proj_c_ = Conv(mid, out, 1);
    proj_bn_ = BN(out);
    body.insert(body.end(), {dw_c_, dw_bn_, dw_act_, proj_c_, proj_bn_});
    modules_["body"] = Seq(std::move(body));
  }
  // The expansion-free first block has no residual. Consume the stem
  // normalization in its depthwise convolution when no hook needs the
  // intermediate activation or the boundary of the block.
  bool CanUseStem() const {
    return !has_expand_ && !residual_ && !HasHooks() && !dw_c_->HasHooks() &&
           !modules_.at("body")->HasHooks() && CanFusePair(dw_bn_, dw_act_);
  }
  std::shared_ptr<Tensor> WithStem(const std::shared_ptr<Tensor> &input,
                                   const std::shared_ptr<BatchNorm2d> &bn) {
    auto h = dw_c_->ForwardAfterBatchNormReLU6(input, bn, dw_bn_);
    return (*proj_bn_)((*proj_c_)({h}))[0];
  }
  Ts Forward(const Ts &x) override {
    std::shared_ptr<Tensor> y;
    const bool fuse_ok = !modules_.at("body")->HasHooks() &&
                         (!has_expand_ || CanFusePair(exp_bn_, exp_act_)) &&
                         CanFusePair(dw_bn_, dw_act_);
    if (fuse_ok) {
      auto h = x[0];
      if (has_expand_) {
        h = (*exp_c_)({h})[0];
        h = dw_c_->ForwardAfterBatchNormReLU6(h, exp_bn_, dw_bn_);
      } else {
        h = (*dw_c_)({h})[0];
        h = FusedBatchNorm2dReLU(h, dw_bn_, true);
      }
      h = (*proj_c_)({h})[0];
      if (residual_) return {FusedBatchNorm2dAdd(h, proj_bn_, x[0], false)};
      y = (*proj_bn_)({h})[0];
    } else {
      y = (*modules_.at("body"))(x)[0];
    }
    return {residual_ ? y->Add(x[0]) : y};
  }

 private:
  bool residual_;
  bool has_expand_;
  std::shared_ptr<Conv2d> exp_c_, dw_c_, proj_c_;
  std::shared_ptr<BatchNorm2d> exp_bn_, dw_bn_, proj_bn_;
  std::shared_ptr<ReLU> exp_act_, dw_act_;
};

class Classifier final : public CloneableModule<Classifier> {
 public:
  explicit Classifier(const std::string &name) : CloneableModule(name) {
    Layers layers;
    int in;
    if (name == "resnet18") {
      in = 64;
      stem_c_ = Conv(3, in, 3);
      stem_bn_ = BN(in);
      stem_act_ = std::make_shared<ReLU>();
      stem_cap_ = false;
      layers = {stem_c_, stem_bn_, stem_act_};
      for (int c : {64, 128, 256, 512}) {
        auto b0 = std::make_shared<BasicBlock>(in, c, in == c ? 1 : 2);
        auto b1 = std::make_shared<BasicBlock>(c, c, 1);
        layers.push_back(b0);
        layers.push_back(b1);
        blocks_.push_back(b0);
        blocks_.push_back(b1);
        in = c;
      }
    } else if (name == "mobilenetv2") {
      in = 32;
      stem_c_ = Conv(3, in, 3);
      stem_bn_ = BN(in);
      stem_act_ = std::make_shared<ReLU>(true);
      stem_cap_ = true;
      layers = {stem_c_, stem_bn_, stem_act_};
      constexpr int stages[][4] = {{1, 16, 1, 1}, {6, 24, 2, 1}, {6, 32, 3, 2},
                                   {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2},
                                   {6, 320, 1, 1}};
      for (auto &[expansion, c, repeats, stride] : stages)
        for (int i = 0; i < repeats; ++i) {
          auto blk = std::make_shared<InvertedResidual>(in, c, expansion,
                                                        i == 0 ? stride : 1);
          if (blocks_.empty() && expansion == 1) first_ = blk;
          layers.push_back(blk);
          blocks_.push_back(blk);
          in = c;
        }
      head_c_ = Conv(in, 1280, 1);
      head_bn_ = BN(1280);
      head_act_ = std::make_shared<ReLU>(true);
      layers.insert(layers.end(), {head_c_, head_bn_, head_act_});
      in = 1280;
    } else
      throw std::invalid_argument("unknown model: " + name);
    modules_["features"] = Seq(std::move(layers));
    modules_["pool"] = std::make_shared<AdaptiveAvgPool2d>();
    modules_["fc"] = std::make_shared<Linear>(in, 10, true, Device());
  }
  Ts Forward(const Ts &x) override {
    const bool fuse_ok = !modules_.at("features")->HasHooks() &&
                         CanFusePair(stem_bn_, stem_act_) &&
                         (!head_bn_ || CanFusePair(head_bn_, head_act_));
    std::shared_ptr<Tensor> features;
    if (fuse_ok) {
      auto h = (*stem_c_)(x)[0];
      const bool fused = first_ && h->is_nhwc() && first_->CanUseStem();
      h = fused ? first_->WithStem(h, stem_bn_)
                : FusedBatchNorm2dReLU(h, stem_bn_, stem_cap_);
      for (size_t i = fused ? 1 : 0; i < blocks_.size(); ++i)
        h = (*blocks_[i])({h})[0];
      if (head_c_) {
        h = (*head_c_)({h})[0];
        h = FusedBatchNorm2dReLU(h, head_bn_, true);
      }
      features = h;
    } else {
      features = (*modules_.at("features"))(x)[0];
    }
    auto pooled = (*modules_.at("pool"))({features})[0];
    return (*modules_.at("fc"))({pooled->Flatten(1)});
  }

 private:
  std::shared_ptr<Conv2d> stem_c_, head_c_;
  std::shared_ptr<BatchNorm2d> stem_bn_, head_bn_;
  std::shared_ptr<ReLU> stem_act_, head_act_;
  std::shared_ptr<InvertedResidual> first_;
  bool stem_cap_ = false;
  std::vector<std::shared_ptr<Module>> blocks_;
};
}  // namespace

std::shared_ptr<infini_train::nn::Module> MakeModel(const std::string &name,
                                                    uint32_t seed) {
  auto model = std::make_shared<Classifier>(name);
  std::mt19937 generator(seed);
  for (auto &[key, t] : model->NamedParameters()) {
    const auto &s = t->Dims();
    if (s.size() == 1 && key != "fc.bias")
      continue;  // BN affine starts at 1 / 0.
    if (key == "fc.bias") {
      t->Fill(0.f);
      continue;
    }
    float deviation =
        s.size() == 4 ? std::sqrt(2.f / float(s[0] * s[2] * s[3])) : 0.01f;
    std::normal_distribution<float> normal(0, deviation);
    auto *p = static_cast<float *>(t->DataPtr());
    for (size_t i = 0; i < t->NumElements(); ++i) p[i] = normal(generator);
  }
  return model;
}
}  // namespace cifar10
