# 参考资料与 AI 辅助开发声明（REFERENCE.md）

本文档列出本小组（大脚踩踩踩 · 西安电子科技大学 · 成员：张梓璇、葛瑞杉、牛一旭）在 2026 秋季启元人工智能大赛训练系统赛道 `T2-2-1`（InfiniTrain View / Stride / Transpose 功能开发）中参考的全部公开资料、开源项目源码及 AI 辅助工具使用情况。

## 1. 官方竞赛仓库与文档

1. **InfiniTrain 官方主仓库**（开发基线 Commit `c90338ceb2dc528816bf78c422f1f5483f2be1ae`，`v0.7.0`）  
   URL: https://github.com/InfiniTensor/InfiniTrain
2. **InfiniTrain-Backends 非 CUDA 后端参考仓库**（只读基线 Commit `4ef053dcca757df2d114081357a6b3a839032aa4`）  
   URL: https://github.com/InfiniTensor/InfiniTrain-Backends  
   MACA 构建与接口指南: https://github.com/InfiniTensor/InfiniTrain-Backends/blob/master/backends/maca/README.md
3. **2026 秋季启元人工智能大赛官方赛事页面与赛题说明**  
   - 官网: https://www.infinitensor.com/  
   - 赛氪赛事公告: https://m.saikr.com/vse/autumn2026  
   - 中期报告提交通知: https://www.modelscope.cn/posts/441211  
   - 专项赛题说明（飞书文档）: https://gxtctab8no8.feishu.cn/wiki/X2XNwCOZui21Hzk2au4cqw2nnsb

## 2. 框架设计与布局语义参考资料

4. **PyTorch Tensor Views 官方语义规范**  
   URL: https://docs.pytorch.org/docs/stable/tensor_view.html
5. **PyTorch Tensor 基础与步幅说明**  
   URL: https://docs.pytorch.org/docs/stable/tensors.html
6. **PyTorch `torch.as_strided` 规范**  
   URL: https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html
7. **PyTorch C10 核心实现参考（`TensorImpl` 与 `StorageImpl` 设计理念）**  
   - https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h  
   - https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h  
   *(注：仅参考其“Storage 与逻辑 View 元数据解耦、步幅与偏移不变量、共享存储版本计数器”等通用框架设计原则，全部 C++/CUDA 代码均结合 InfiniTrain 原生 `TensorBuffer` 与 `Dispatcher` 独立编写，未拷贝 PyTorch 源码。)*
8. **cuBLAS / HPCC `hcblas` Strided Batched GEMM 接口规范**  
   参考标准 `cublasGemmStridedBatchedEx` / `cublasGemmEx` 列主序与行主序等价映射规律（转置标记、Leading Dimension 与 Batch Stride 合法性条件）。

## 3. 真实开发过程与 AI 辅助开发披露

为保证开发过程完全透明，如实说明本小组人工主导环节与 AI 编程助手（Antigravity Agent）的协作分工：

- **参赛团队人工主导与审核把控**：
  - 全部阶段目标规划、关键架构决策与边界拍板（包括 `ISS-001` 保持 `InfiniTrain-Backends` 100% 只读、`ISS-002` 严守双口径不改名造假、严格区分 Mars X203 HPCC 与原生沐曦 C550 MACA 平台数据、分阶段准入与止损审核）；
  - 逐阶段审查核心设计文档、源码 Diff、安全不变量与性能消融实验设计；
  - 复核中期报告全部图表、原始日志一致性，以及最终 PR 提交与诚信署名确认。
- **AI 编程助手辅助环节**：
  - 官方源码调用链检索、热点归因统计脚本编写与 `hcTracer` 日志解析；
  - 依据已审核设计方案辅助编写 C++/CUDA 算子样板代码、单元测试与 PyTorch 对照脚本；
  - 辅助生成性能可视化图表与 Markdown/HTML 排版初稿。
- **核验原则**：所有 AI 辅助生成的代码、测试用例与脚本均已在真实目标环境中完成编译、CPU/GPU 全量测试、PyTorch 数值/梯度对照及端到端模型训练实测验证，任何未通过实测的假设均已明确标注为待验证项。
