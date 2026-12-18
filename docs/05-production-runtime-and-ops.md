# 05 现行生产运行规格与服务器约束

> 本文归纳现行 12 阶段生产链规格、4GB 低配 Linux 服务器内存治理机制、官方运维层与质量门汇报口径。历史调优过程归档于 [`docs/archive/`](archive/README.md)（如 `227`、`261`、`270`、`312`、`316`、`317`）。

## 1. 12 阶段生产链、ASR 与纯 Gemini-native 规格

- **固定阶段序**（[`modules/official/workflow_pipeline/operations.py`](../modules/official/workflow_pipeline/operations.py)）：
  `prepare` → `transcribe` → `correct` → `align` → `speaker` → `split` → `translate` → `audio_review`（历史产物目录沿用 `mimo-proofread`）→ `proofread_realign` → `quality` → `normalize` → `export`。
- **云端 ASR 主模式与双 ASR 协同**（[`modules/official/provider_asr_cloud/operations.py`](../modules/official/provider_asr_cloud/operations.py)）：
  - 主模型：Qwen Cloud `filetrans`（`qwen-audio-3.1-asr-flash-filetrans`）或 `flash`，默认 `block` 模式（最长 300 秒 disjoint 块，含尾部截断恢复保护）；可选叠加 ElevenLabs `scribe_v3` 副轨用于读音差异仲裁与重叠线索；
  - **不可随意变更的重试约束**：强制 `concurrency=1`、`post_retry_limit=0`（避免重复提交计费），仅允许对 `GET` 轮询做有限退避重试；
  - **凭据与缓存**：`QIANWEN_API_KEY` / `ELEVENLABS_API_KEY` 仅从受控环境变量读取；使用基于音频哈希与全参数的本地响应缓存避免重复计费；
  - **回退语义**：`fallback` 支持 `local`（备用本地 ASR，整阶段粒度回退）或 `none`（云端模式失败即失败）。
- **纯 Gemini-native LLM 路由与推理策略**（[`modules/official/provider_text_llm/`](../modules/official/provider_text_llm)、[`modules/official/provider_audio_llm/`](../modules/official/provider_audio_llm)）：
  - `stage.split`、`stage.translate` 与 `stage.audio_review` 均使用纯 Gemini-native（已彻底移除旧 `MiMo` 与 `openai` SDK 通路），默认模型 `gemini-4-hydrogen-xhigh`，推理强度默认 `split=medium`、`translate=medium`、`audio_review=high`，翻译提示词默认 `v2`；
  - 支持 AI Studio 主路由 + 中转自动故障切换多槽位并发池、原生 `responseSchema`（含 HTTP 400 回退记忆）、`SmoothPacer(0.15s)`、`audio_review` 紧凑 MP3 切片与前缀缓存对齐。

## 2. Linux 低配服务器（4 核 / 3.8 GB）运行与内存约束

- **目标服务器画像**：Linux（Debian 13 / 4 vCPU / 实际可用内存约 **3.8 GB**），出口需按实际网络可达性配置 AI Studio 或中转路由。
- **生产内存与性能治理机制**（重构不得破坏）：
  1. **线程与分配器环境**：限制 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`NUMEXPR_NUM_THREADS` 为 4；容器设置 `MALLOC_ARENA_MAX=2`；
  2. **重模型子进程隔离**（[`modules/official/resource_runtime/stage_process.py`](../modules/official/resource_runtime/stage_process.py)、[`stage_worker.py`](../modules/official/resource_runtime/stage_worker.py)）：CPU 模式下将 `prepare`、对齐模型、`speaker` 与 `proofread_realign` 隔离在短寿命子进程中执行，退出即归还 OS 内存（`KOEAXIS_STAGE_ISOLATION=0` 可回退进程内）；
  3. **ForcedAligner 0.6B 零量化 BF16 存储与批处理**（[`modules/official/stage_align/cpu_loader.py`](../modules/official/stage_align/cpu_loader.py)、[`aligner.py`](../modules/official/stage_align/aligner.py)）：匹配模型指纹时常驻 BF16 参数并在计算时临时升为 float32（`KOEAXIS_ALIGN_BF16_STORAGE=1` 默认，输出零量化损失；支持跨平台 1-ULP 校验、权重 SHA-256 缓存与批处理 DP 解码）；
  4. **CPU 说话人优化与声纹复核**（[`modules/official/stage_speaker/voiceprint.py`](../modules/official/stage_speaker/voiceprint.py)、[`modules/official/stage_export/cue_review.py`](../modules/official/stage_export/cue_review.py)）：服务器采用 `hop=0.4`（配合 [`enrollment-cpu-hop0.4.json`](../experiments/references/speaker/enrollment-cpu-hop0.4.json)）、静音帧跳过推理与导出阶段 CPU 逐句三窗复核；
  5. **MFA 3.4.0 Linux 边界**（[`modules/official/provider_mfa/`](../modules/official/provider_mfa)）：仅在对齐恢复调用，`mfa_exe` 需位于含 `bin/` 的独立 conda/micromamba 环境中并安装 `spacy`、`sudachipy`、`sudachidict-core`。

## 3. 官方运维层、依赖真源与发布打包

- **官方运维模块（`modules/official/`，`tools/server/*.py` 仅作极薄转发壳）**：
  - [`modules/official/service_jobs/`](../modules/official/service_jobs)（`entry.web_api`、`service.jobs`）：标准库 HTTP/TLS 服务与单作业队列，定位为**熟人小团队共享工作台**（登录成员共享任务看板与下载，仅 `admin` 管理邀请码与 LLM 路由凭据），提供双语/单语 SRT/ASS 与自包含外部校对包 `review_bundle.zip` 下载；
  - [`modules/official/workflow_job/`](../modules/official/workflow_job)（`workflow.job`、`control.retry`、`launch.py`、`config.server.cloud.cpu.json`）：作业级重试、断点续跑（`--resume-from`）与 `--seed-cloud-cache`；
  - [`modules/official/storage_retention/`](../modules/official/storage_retention)：服务器按 `KOEAXIS_AUDIO_TTL_HOURS=24` 清理终态过期音频，保留字幕与报告；
  - [`modules/official/observe/`](../modules/official/observe)：`/proc` 内存采样与进度快照；
  - [`modules/official/distribution/`](../modules/official/distribution)：基于 `host/`、`modules/official/` 与注册清单的无例外发布闭包打包；日常 `--check` 校验路径闭包、零 `temporary`/`legacy` 泄漏与语法解析，打包 `--stage` / `--archive` 时现场计算实时 SHA-256 写入 `manifest.json`（如需额外校验静态 Catalog 逐文件哈希，传 `--strict-hash`）。
- **容器与依赖真源**：[`deploy/server/requirements-server.txt`](../deploy/server/requirements-server.txt) 为 Linux 服务端 Python 依赖唯一真源，[`deploy/server/Dockerfile`](../deploy/server/Dockerfile) 直接通过 `pip install -r` 复用，避免依赖漂移。
- **实机 Linux 闭环检查点（`SERVER-P8B-001`）**：已于 2026-12-18 在 `vps1`（Debian 13 / Python 3.12.16）完成只读实机校验：`resource-pack-312-linux.json` 全部 **23 个发行版 / 4,308 个文件**逐文件 SHA-256 与 `Host 0.2.0` 24 模块正式绑定全部通过，`requirements-server.txt` 37/37 锁定依赖零偏差（详见 [`docs/08-eval-log.md`](08-eval-log.md)）。

## 4. 冻结质量门与汇报口径

- **冻结门控**：使用冻结 `gate.json`（SHA-256 `84196d3672a51596224c95eaf6989a8b7fff539f405d1949c452d31137eed0d3`），阈值严禁下调。
- **口径分离**：工程上“12 阶段跑通 / 性能提速 / 发布审计通过”与质量门“是否通过”必须分列报告，严禁以工程可运行冒充质量放行。
