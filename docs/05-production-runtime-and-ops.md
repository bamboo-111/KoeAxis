# 05 当前生产运行规格与服务器约束

> 本章浓缩自 [`docs/archive/227`](archive/227-cloud-asr-adoption-plan.md)、[`261`](archive/261-chain-cloud-asr-cpu.md)、[`270`](archive/270-server-cloud-cpu-release-plan.md)、[`312`](archive/312-server-mfa-linux-check.md)、[`316`](archive/316-server-p8b-linux-resource-pack.md)、[`317`](archive/317-cpu-speaker-hop04.md) 中现行有效的运行、部署与质量口径。在阶段 2–4 完成模块收编前，任何重构不得破坏以下既定行为。

## 1. 12 阶段生产链与云端 ASR 规格

- **固定阶段序**（[`modules/temporary/real_chain_runner/runner.py`](../modules/temporary/real_chain_runner/runner.py)）：
  `prepare` → `transcribe` → `correct` → `align` → `speaker` → `split` → `translate` → `mimo`（`audio_review`）→ `proofread_realign` → `quality` → `normalize` → `export`。
- **云端 ASR 主模式**（[`modules/temporary/real_cloud_asr/operations.py`](../modules/temporary/real_cloud_asr/operations.py)）：
  - 主模型：`filetrans`（`qwen-audio-3.1-asr-flash-filetrans`）或 `flash`（`qwen-audio-3.1-asr-flash`），生产默认采用 `block` 模式（最长 300 秒 disjoint 块，词中点映射回分段）；
  - **不可随意变更的重试约束**：配置校验强制 `concurrency=1`、`post_retry_limit=0`（避免重复提交计费/任务），仅允许对 `GET` 查询轮询按 `get_retry_limit` 与 `get_retry_backoff_seconds` 做有限退避重试；
  - **凭据与上传范围**：密钥只从环境变量 `QIANWEN_API_KEY` 读取，上传严格限制在网关 `/api/v1` 及签发临时 OSS；使用基于音频哈希和全参数的本地响应缓存避免重复计费；
  - **回退语义**：`fallback` 支持 `local`（备用旧本地 ASR，整阶段粒度回退并显式记录原因）或 `none`（云端服务器模式失败即失败）。
- **LLM 与内容策略默认值**（[`docs/archive/317`](archive/317-cpu-speaker-hop04.md)）：
  - 翻译提示词默认采用 **`v2`**（WebUI 默认 `v2`，保留 `v1` 可选；本地 GPU/CPU 配置同步默认 `v2`）；
  - 音频校对（`audio_review`）保留 MiMo 音频输入通路。

## 2. Linux 低配服务器（4 核 / 3.8 GB）运行与内存约束

- **目标服务器画像**：Linux（Debian 13 / vps1），4 vCPU（Skylake-SP），实际可用内存约 **3.8 GB**（需扣除机器上已有常驻服务余量；且香港出口无法直连 Gemini，需经可达代理端点）。
- **已合入生产代码的内存与性能治理机制**（在模块重构中必须保留）：
  1. **线程与分配器环境**：限制 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`NUMEXPR_NUM_THREADS` 为 4；镜像设置 `MALLOC_ARENA_MAX=2`；
  2. **重模型子进程隔离**（[`stage_process.py`](../modules/temporary/real_chain_runner/stage_process.py)、[`stage_worker.py`](../modules/temporary/real_chain_runner/stage_worker.py)）：CPU 模式下将 `prepare`、对齐模型与 `speaker` 隔离到短寿命子进程运行（退出即归还 OS 内存，设 `KOEAXIS_STAGE_ISOLATION=0` 可回退进程内；`finish` 的 `proofread_realign` 代理隔离亦已接线）；
  3. **ForcedAligner 0.6B BF16 存储**（[`real_align_recovery/recover.py`](../modules/temporary/real_align_recovery/recover.py)）：匹配已校验模型指纹时常驻 BF16 参数并在访问时临时升为 float32 计算（`KOEAXIS_ALIGN_BF16_STORAGE=1` 默认，输出逐字节一致；`=2` 开启嵌入按行取值；`=3` 逐参数流式读取因速度与峰值不稳定**不建议默认启用**；`=0` 回退完整 FP32）；
  4. **CPU 说话人滑窗 `hop=0.4`**：CPU 配置 [`config.episode54.cloud.cpu.json`](../modules/temporary/real_chain_runner/config.episode54.cloud.cpu.json) 与服务器使用 [`experiments/references/speaker/enrollment-cpu-hop0.4.json`](../experiments/references/speaker/enrollment-cpu-hop0.4.json)（说话人阶段耗时约减半）；GPU 配置保留 `hop=0.2`；
  5. **MFA 3.4.0 Linux 边界**：只在对齐恢复调用，`mfa_exe` 必须位于含 `bin/` 的独立 conda/micromamba 环境中（代码会注入 `<env>/bin` 到 PATH），且须安装日语分词包 `spacy`、`sudachipy`、`sudachidict-core`。

## 3. 阶段 4A 官方运维层与服务器状态边界

- **已收编为 `modules/official/` 正式运维模块（阶段 4A，`tools/server/` 退化为极薄 STD-20 转发壳）**：
  - [`modules/official/service_jobs/`](../modules/official/service_jobs)（`entry.web_api`、`service.jobs`，标准库 HTTP 服务与单作业队列，支持 `host_runner` 直连宿主）；
  - [`modules/official/workflow_job/`](../modules/official/workflow_job)（`workflow.job`、`control.retry`、`launch.py` 与 `config.server.cloud.cpu.json`，作业级重试 + `--seed-cloud-cache` 与 `non_retryable` 截断）；
  - [`modules/official/storage_retention/`](../modules/official/storage_retention)（`storage.retention`，仅服务器启用 `KOEAXIS_AUDIO_TTL_HOURS=24` 清理终态过期音频，保留 SRT/ASS/JSON/日志）；
  - [`modules/official/distribution/`](../modules/official/distribution)（`distribution`，基于 `catalog-real-chain-runner-312.json` 与 `catalog-ops.json` 的无例外、零旧仓官方闭包打包与 Linux profile 派生）；
  - [`modules/official/observe/`](../modules/official/observe)（`observe`，`/proc` 内存采样与进度快照）以及已切至 `python -B -m modules.official.*` 的 [`deploy/server/`](../deploy/server) 模板。
- **未闭环检查点**：`SERVER-P8B-001`（[`docs/archive/316`](archive/316-server-p8b-linux-resource-pack.md)）仍为阻塞状态，尚未连接 Linux 服务器采集实际逐文件哈希以生成经过完整实机验证的 Linux `resource_pack`。

## 4. 冻结质量门与汇报口径

- **冻结门控**：使用 `verification_gold54` 与冻结 `gate.json`（SHA-256 `84196d3672a51596224c95eaf6989a8b7fff539f405d1949c452d31137eed0d3`），阈值严禁下调。
- **口径分离**：历史第 54 期云端/CPU 运行中，12 阶段工程闭环与导出后质量检查均受限于冻结第 2 项（dev/test 金标命中未超基线）而呈现未通过/WARN；**任何工程改造、内存优化或部署验收均不得宣称“质量门已通过”**。
