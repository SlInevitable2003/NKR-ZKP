# 架构与演进约束

## 依赖方向

项目分为四个层次：

```text
应用程序
  -> 协议公共 API
       -> 协议后端适配层
            -> 公共算子层
                 -> 第三方运行时/工具链
```

依赖只能向下。公共算子不得包含 Groth16 或 PLONK 类型，一个协议也不得包含另一个协议的后端。

## 公共算子

`operators/cuda` 和 `operators/hip` 包含从 LightZK 导入的 BN254 域、曲线、NTT、MSM 及设备运行时原语。Groth16 和 PLONK 都链接这些目标，不再各自保存一份副本。

CUDA 和 HIP 共用接口约定和测试向量，但不共用内核源码。二者在启动策略、归约方式、内存 API 和性能调优方面差异较大，使用宏强行统一源码反而会增加维护难度。面向 DCU 的 HIP 路径不得依赖硬件进位链、warp shuffle 或 cooperative groups；当前以朴素大整数、普通 kernel 和共享内存归约作为兼容性基线。

MSM 默认使用有符号窗口（Booth 重编码）：`BucketContext` 与 `MSMContext` 的
`signed_windows` 参数默认为 `true`，窗口幅值作为排序键，符号位写入索引的最高位；
传 `false` 可恢复无符号窗口。CUDA 与 HIP 的桶内累加 kernel 都用二维 grid 的
`blockIdx.y` 展开低窗口，把按 low window 循环启动的多个 kernel 合并为一次启动。
CUDA 与 HIP 的 `MSMContext` 接口保持一致；`MSMContext::msm()` 不隐式执行桶预处理，
调用方需先调用 `BucketContext::process()`。HIP 的桶任务通过原子操作动态领取，领取
结果经共享内存在块内广播，不依赖 warp shuffle。
`LargeMSMContext` 目前仍只支持无符号窗口，配对使用时需向 `BucketContext` 显式传
`false`（`largemsm-test` 即如此构造）。

以下操作属于公共算子层：

- BN254 基域和扩域运算；
- G1/G2 表示及群运算；
- NTT/iNTT 及陪集变体；
- G1/G2 MSM；
- 设备内存分配、流、错误处理和性能分析钩子；
- 通用递归 scan、前缀积、逐点求逆、多项式求值和综合除法。

R1CS、QAP、置换乘积、商多项式方程、Transcript 和证明容器不属于算子层。

## 共享主机侧工具

`common/` 存放协议无关的主机侧工具。目前包括 `BinaryArchive`（`common/include/binary_archive.hpp`）和性能计时工具（`common/include/profile.hpp`）。前者是带魔数、版本号和字节长度前缀的最小二进制归档，Groth16 与 PLONK 的产物 I/O 都复用它；后者位于 `nkr` 命名空间，由两个协议共用，具体计时标签仍以 `groth16.*` 和 `plonk.*` 区分。

## 协议目录结构

Groth16 和 PLONK 有意采用相同的目录及命名风格：

```text
protocols/<protocol>/
  app/                         gen/setup/prove/verify 的 .cpp 入口
  common/include/<protocol>/   协议公共 API 与类型
  common/include/<arith>/      R1CS 或 Plonkish 电路构建器
  common/src/
  backends/cpu/
  backends/cuda/
  backends/hip/
  tests/
```

其中 `<arith>` 在 Groth16 中是 `r1cs`，在 PLONK 中是 `plonkish`。`app/` 只直接包含四个轻量的命令行入口，不再设置 `app/include`、`app/src` 或 `app/backends`；可以复用的代码必须下沉到 `common` 或对应的 `backends`。协议类型分别放在 `nkr::groth16` 和 `nkr::plonk` 子命名空间，避免两套 `Circuit`、`Proof` 和协议函数发生冲突。电路构建器不属于协议 API：Groth16 使用 `LightZK` 中的 R1CS 构建器，PLONK 使用独立的 `Plonkish` 算术化构建器。`common/` 负责协议类型、公共 API、校验、产物 I/O、验证和后端选择。各后端目录负责平台适配与协议专属的融合内核。公共头文件只能使用主机侧类型。

源码根目录下不保留空的占位目录。新层级应在第一份实际源码或头文件加入时创建；迁移代码后，也应一并删除已经失去内容的旧层级。`tools/checks/check-layout.sh` 会检查 `common`、`operators` 和 `protocols` 下的空目录，避免本地重构残留被误认为稳定接口。

Groth16 和 PLONK 的证明后端都采用 `prepare/prove` 生命周期：prepare 承载与单次 witness 无关的布局初始化、预计算和密钥上传，prove 只承载在线证明数据流。PLONK 的内部仍按轮次组织，在公共层控制 Transcript 顺序的同时让多项式常驻设备内存。

## PLONK 范围

PLONK 已实现独立的三线算术化 Manager、SHA3-256 Transcript、CPU Setup/Prove/Verify、CUDA Prove、DCU/HIP Prove 和产物 I/O；CUDA/HIP Setup 有意复用 CPU Setup。已删除的 Rust 代码基于另一条 BLS12 系列曲线，实现的是带查找功能的四线系统，因此不会作为新实现的基础。当前实现范围为：

- BN254/ALT_BN128；
- KZG 承诺；
- 经典三线算术门；
- 置换大乘积；
- 以 CPU 实现作为参考，通过公共算子维护 CUDA 和 DCU/HIP 适配层。

Transcript、挑战顺序、证明字段和多项式次数遵循 `docs/plonk_protocol_low_level.pdf`。Transcript 采用 SHA3-256，并使用“追加消息、挑战后以摘要重置状态”的强 Fiat–Shamir 结构；证明产物继续使用共享 `BinaryArchive`。

## 构建模型

CPU 支持始终存在。Groth16 和 PLONK 使用独立的 CMake 构建树，默认分别是 `build/groth16` 和 `build/plonk`；Makefile 分别以 `NKR_ZKP_PROTOCOL=GROTH16` 和 `NKR_ZKP_PROTOCOL=PLONK` 配置它们，因此不会生成另一个协议的构建规则、可执行文件或运行产物。每个 CMake 构建目录通过 `NKR_ZKP_ACCELERATOR` 在 `NONE`、`CUDA` 和 `HIP` 中最多选择一种。这样既可避免混用不兼容的编译器驱动与运行时，又能在构建中保留 CPU 和已选加速器之间的运行时后端选择。

内置的 LightZK 依赖快照位于 `third_party/lightzk/depends`。libff 的 x86-64 汇编仅在匹配的主机上启用，其他 CPU 架构使用可移植实现。

## 迁移与评审规则

1. 每次抽取公共算子后，都必须保持 Groth16 CPU 构建可用。
2. CUDA/HIP 算子迁移既要用与协议无关的测试向量验证，也要通过现有 Groth16 端到端流程验证。
3. 开始加速器实现前，先建立确定性的 PLONK CPU 测试向量。
4. 协议语义变更与机械性的 CUDA 到 HIP 迁移应分别提交。
5. 协议产物统一使用共享的 `BinaryArchive` 二进制格式，元素按原始内存布局读写；如需跨平台可移植的规范化编码，应作为一次对共享序列化层的整体升级，而不是某个协议单独引入另一种格式。
6. 生成的构建目录、内核产物和基准测试输出不得提交到 Git。
