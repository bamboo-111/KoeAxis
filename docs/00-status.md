# 00 当前状态与导航（单页）

> 本文为 KoeAxis 现行工作入口。原有 316 份过程文档已全部原字节归档至 [`docs/archive/`](archive/README.md)，仅作历史追溯与证据审计，不再维护。

## 1. 现行文档导航

| 文档 | 用途 |
|---|---|
| [`docs/00-status.md`](00-status.md) | 当前状态、进度总表、基线事实与红线（本页） |
| [`docs/01-vision-and-principles.md`](01-vision-and-principles.md) | 顶层目标、架构边界与不变原则 |
| [`docs/02-module-standard.md`](02-module-standard.md) | 模块准入、接口唯一通路、无游离脚本与热更新标准 |
| [`docs/03-architecture-and-host.md`](03-architecture-and-host.md) | 当前宿主、双轨现状与三个底层结构断层分析 |
| [`docs/04-roadmap-plan-b.md`](04-roadmap-plan-b.md) | 路线 B 回归全模块化路线图（阶段 0～5） |
| [`docs/05-production-runtime-and-ops.md`](05-production-runtime-and-ops.md) | 当前生产运行链规格、4GB 服务器约束与过渡运维层 |
| [`docs/06-archived-experiments-and-tests.md`](06-archived-experiments-and-tests.md) | 已淘汰测试功能、一次性实验结论归档与保留测试清单 |
| [`docs/07-workflow-and-conventions.md`](07-workflow-and-conventions.md) | 编码换行、验证工具、只读红线与协作规范 |
| [`docs/archive/`](archive/README.md) | 历史文档只读归档目录（原 `docs/00`–`docs/317`） |

## 2. 路线 B 总体进度

项目已明确选择**路线 B（回归全模块化蓝图）**：不再以旁路补丁继续叠加混乱，而是分阶段修复宿主与管理层卡点、合拢 `b01`–`b26` 与 `real_chain_*` 双轨、剥离旧仓依赖并收编过渡脚本。

| 阶段 | 范围 | 状态 | 说明 |
|---|---|---|---|
| **阶段 0** | 文档归档重写、清理一次性探测/证据测试、冻结游离增量 | **已完成** | 已归档 316 份旧文档、清理 91 个探测/证据文件、重写 8 份现行文档及入口 |
| **阶段 1** | 宿主 0.2.x 多版本接口契约与 `modules/management/` 最小晋升基座 | **已完成（已提交 `ea19d1e`）** | 升级 `HOST_VERSION = "0.2.0"`，建立 `modules/management/` 与 `modules/official/`，78 文件干净提交 |
| **阶段 2** | 消除 `real_cloud_asr` 旁路、接入配置管理与统一资源所有权 | **已完成（已提交 `669c29a`）** | 87 文件已提交；清除 `_cloud_module()` SHA-256 `exec` 旁路，启用 `provider.asr.cloud`/`config.manager`/`credentials`/`resource.models`/`resource.execution` |
| **阶段 3** | 合拢 `b01`–`b26` 与 `real_chain_*` 双轨，分批剥离旧仓 66 文件并晋升 | **已完成（第一域 `67b14c4`、第二域 `c079110`、第三域 A `3811da0`、第三域 B `51f69af`）** | 24 个主链路生产实现全部内化至 `modules/official/` 并完成晋升，3 套主链路 Catalog 全部达成 `24 official + 0 temporary` |
| **阶段 4** | 收编 `tools/server/`（WebUI、`run_job`、`purge_audio`、`build_release` 等）、落地零例外发布闭包并退役清理历史双轨包 | **阶段 4A 已提交 `b0e8576`（63 文件）；阶段 4B 已完成并验证（待审阅提交）** | 已落地 7 个正式运维模块（`7 official + 0 temporary`）与零例外发布闭包；阶段 4B 按 STD-19 登记 [`phase4b-retirement-ledger.json`](../ledger/module-specs/phase4b-retirement-ledger.json) 并清理 44 个旧过渡包、48 个旧登记目录、58 份旧规范与 69 个已退役测试 |
| **阶段 5** | 受控版本化热更新闭环实测（STD-21 ～ STD-23） | **已完成并验证（待审阅提交）** | 新增官方 [`hot_update.py`](../modules/official/service_jobs/hot_update.py) 与 [`tests/test_phase5_hot_update.py`](../tests/test_phase5_hot_update.py)，实测任务边界切换、旧任务不漂移、句柄拦截卸载、STD-22 四级策略与非破坏回退 |

## 3. 当前代码基线（核对事实）

- **Git 基线**：`main` 当前已先后提交 `d3b2a01` 服务器收口、`6e092c0` 阶段 0、`ea19d1e` 阶段 1、`669c29a` 阶段 2、`67b14c4` 阶段 3 第一域、`c079110` 第二域、`3811da0` 第三域 A、`51f69af` 第三域 B、`b0e8576` 阶段 4A、`a36a6ac` 阶段 5、`ef4bd6f` 阶段 4B、`7ee9e33` 默认模型切换、`4930d9b` 优化 1+2、`521fcec` 优化 3+4、`dc62cc9` 纯 Gemini-native 收敛与旧仓移除、`9ecd2db` 示例端点脱敏与可移植视图守卫；本轮合入 Gemini 原生 `responseSchema`/平滑发包/多槽位池/前缀缓存对齐、阶段与批次双层断点续跑、WebUI 浏览器预抽音轨/成片终审重导出/独立子进程声纹注册，以及 `.github/workflows/ci.yml` 离线 CI 门禁。
- **自包含运行环境（已完全脱离并删除旧仓库 legacy `qwen3-asr` repository）**：
  - Python 3.12 虚拟环境 `.venv312/`、说话人权重 `.model-cache/speaker/`、MFA 运行环境 `tools/{mfa-env,mfa-root,micromamba}/`、样本与参考媒体 `samples/` 均已迁移至 repository root（已加入 `.gitignore`），原 legacy `qwen3-asr` repository 已完整删除；
  - `experiments/references/configs/episode54.cloud.local.json` 与 `experiments/references/togeradi-memory/{asr-context-togeradi.txt,program-memory-togeradi.json}` 已随本仓自包含配置就位，所有正式模块均可在无旧仓环境下独立运行。
- **宿主底座**：[`host/runtime.py`](../host/runtime.py)（`HOST_VERSION = "0.2.0"`）与 [`host/contracts.py`](../host/contracts.py) 在阶段 1–3 能力基础上保持稳定，`ResourceHandles` 提供 `"stage_worker"` 与 `"execution_lock"` 托管资源。
- **准入现状**：
  - 主链路（[`module-registry/real_chain_runner/`](../module-registry/real_chain_runner) 全系列 3 份 profile/catalog：默认、`-312`、`-312-linux`）：**`24 official + 0 temporary`**，`admission="official"`，`legacy_sources=0`；[`stage.export`](../modules/official/stage_export/operations.py) 改用内化标准库模块 [`reference_diagnostic.py`](../modules/official/stage_export/reference_diagnostic.py)，主链路契约位于 [`plan-real-chain-runner.json`](../module-registry/real_chain_runner/plan-real-chain-runner.json)；
  - 官方运维与热更新层（[`module-registry/ops/catalog-ops.json`](../module-registry/ops/catalog-ops.json)，已登记至 [`module-registry/plans.json`](../module-registry/plans.json) 与 [`plans-release-312.json`](../module-registry/real_chain_runner/plans-release-312.json)）：**7 个正式实现（`7 official + 0 temporary`，`admission="official"`）**：`entry.web_api`、`service.jobs`、`observe`、`storage.retention`、`control.retry`、`workflow.job` 与 `distribution`；
  - 全仓 [`module-registry/`](../module-registry) 收口为 **4 个目录 / 6 份有效 `catalog*.json`**（`b00`、`management`、`ops`、`real_chain_runner` 3 份），[`module-registry/plans.json`](../module-registry/plans.json) 保持 **3 项**有效计划，哈希校验漂移为 `0`。
- **架构清理与纯 Gemini-native 收敛摘要**：
  - **纯 Gemini-native 收敛**：[`modules/official/`](../modules/official)（`provider_text_llm`、`provider_audio_llm`、`stage_split`、`stage_translate`、`stage_audio_review`、`config_runtime`、`workflow_pipeline`、`workflow_job`）及 [`deploy/server/`](../deploy/server)、[`tools/server/push_secrets.sh`](../tools/server/push_secrets.sh) 已移除 `MiMo` 音频审核回退、`MIMO_*`/`REAL_MIMO_ONLINE`/`KOEAXIS_AUDIO_REVIEW_PROVIDER`、`openai` Python SDK 调用及 `gemini-3.8-flash*` 历史分支，仅保留必要的下游兼容产物路径；
  - **退役与清理**：已将 7 个退役过渡包 `modules/temporary/real_*`、`module-registry/real_cloud_asr`、`experiments/specifications/{real-llm-stages,real-mimo}.json`、`tools/{real,inventory_legacy.py}` 及 26 份过时/锁定历史提交的测试备份至本地未跟踪目录 `backups/legacy-archive-20261128/` 后从仓库移除；同步清理 `module-registry/real_chain_runner/resources/json-repair-0.58.3/` 下 16 个已跟踪 `.pyc` 文件并更新 `RECORD` / `resource-pack-312*.json` 校验哈希；
  - `modules/temporary/` 现仅保留 `b00`；`experiments/` 仅保留 `references/` 与 `specifications/{b00-minimal,management-v020}.json`；`runs/experiments/` 仅保留 `B00-MIN-001..005`、`SIMPLIFY-PROBE-001`、`PROMPT-EVAL-v2-host`、`CHAIN-CLOUD-ASR-001`、`EVAL-HYDROGEN-XHIGH-001`、`EVAL-HYDROGEN-EFFORT-001`、`EVAL-OPT12-*`、`EVAL-OPT34-001`；`tests/` 保留 **23 个**现行回归测试模块（**160 项**测试，全部已迁移至 `modules.official.*`）。
- **生产运行链**：12 阶段固定链经官方 [`workflow_job/launch.py`](../modules/official/workflow_job/launch.py) 绑定 `catalog-real-chain-runner-312.json`（`24 official + 0 temporary`）；云端 ASR 为主模式（`filetrans` block），`stage.split`、`stage.translate` 与 `stage.audio_review` 均使用纯 Gemini-native（默认模型 `gemini-4-hydrogen-xhigh`，推理强度默认 `split=medium`、`translate=medium`、`audio_review=high`），支持原生 `responseSchema`（含 HTTP 400 自动回退记忆）、`SmoothPacer(0.15s)` 平滑调度、多槽位加权并发池与 `audio_review` `systemInstruction` 前缀缓存对齐，并已合入基于 `input_signature` + 产物 SHA-256 的阶段级/批次级断点续跑与 `retry`/`--resume-from` 恢复。
- **部署状态**：`vps1` 已部署并验收纯 Gemini-native 官方发布版（`koeaxis-webui.service` 运行 WebUI 与 HTTPS 反代，内置零依赖邀请码制注册登录与团队协作工作台、侧边栏多视图 Studio 架构、按真实任务/子阶段进度测算 ETA、开集 `others` 库外说话人与出席成员筛选、浏览器 16kHz WAV 预抽、成片审校微调重导出与独立子进程声纹注册）。
- **质量门槛**：冻结质量门（SHA-256 `84196d3672a51596224c95eaf6989a8b7fff539f405d1949c452d31137eed0d3`）保持不放水，云端重试语义（`post_retry_limit=0`、`concurrency=1`）保持不变。

## 4. 红线与未决项

- **硬红线**：
  1. 用户本地未提交的 4 个规格文件 [`ledger/module-specs/modules/stage.audio_review.md`](../ledger/module-specs/modules/stage.audio_review.md)、[`stage.correct.md`](../ledger/module-specs/modules/stage.correct.md)、[`stage.text_review.md`](../ledger/module-specs/modules/stage.text_review.md)、[`stage.translate.md`](../ledger/module-specs/modules/stage.translate.md) 严禁修改、暂存或删除；
  2. 未经用户明确授权，不运行真实网络/大模型/GPU/MFA，不自动提交或推送远端代码。
- **未决事项（沿用既有登记，不自行推定）**：在线 LLM 允许误差（D01）、两处路径字段差异协议（D02）、文本能力命名与旧默认绑定（D04）、管理豁免封闭清单最终 ID 集合、正式晋升审批权限与自动化策略。
