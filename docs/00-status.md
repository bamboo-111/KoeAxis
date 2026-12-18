# 00 当前状态与导航（单页）

> 本文为 KoeAxis 现行工作入口。原有 316 份过程文档已归档至 [`docs/archive/`](archive/README.md)（历史追溯只读），近期逐期实验与评测流水账见 [`docs/08-eval-log.md`](08-eval-log.md)。

## 1. 现行文档导航

| 文档 | 用途 |
|---|---|
| [`docs/00-status.md`](00-status.md) | 当前状态、进度总表、基线事实与红线（本页） |
| [`docs/01-vision-and-principles.md`](01-vision-and-principles.md) | 顶层目标、架构边界与不变原则 |
| [`docs/02-module-standard.md`](02-module-standard.md) | 模块准入、接口唯一通路、无游离脚本与热更新标准 |
| [`docs/03-architecture-and-host.md`](03-architecture-and-host.md) | 宿主、双轨收口与底层结构分析 |
| [`docs/04-roadmap-plan-b.md`](04-roadmap-plan-b.md) | 路线 B 回归全模块化路线图（阶段 0～5） |
| [`docs/05-production-runtime-and-ops.md`](05-production-runtime-and-ops.md) | 现行生产运行链规格、4GB 服务器约束与部署运维 |
| [`docs/06-archived-experiments-and-tests.md`](06-archived-experiments-and-tests.md) | 已淘汰测试功能、一次性实验结论归档与保留测试清单 |
| [`docs/07-workflow-and-conventions.md`](07-workflow-and-conventions.md) | 编码换行、验证工具、只读红线与协作规范 |
| [`docs/08-eval-log.md`](08-eval-log.md) | 2026-12 以来逐期实验、外校评测与工程修复日志 |

## 2. 路线 B 总体进度（阶段 0～5 已全部合入 `main`）

| 阶段 | 范围 | 状态 | 说明 |
|---|---|---|---|
| **阶段 0** | 文档归档重写、清理一次性探测测试、冻结游离增量 | **已完成** | 归档历史文档、精简现行文档体系 |
| **阶段 1** | 宿主 0.2.x 多版本接口契约与 `modules/management/` 最小晋升基座 | **已完成** | `HOST_VERSION = "0.2.0"`，建立 `modules/management/` 与 `modules/official/` |
| **阶段 2** | 消除 `real_cloud_asr` 旁路、接入配置管理与统一资源所有权 | **已完成** | 启用 `provider.asr.cloud` / `config.manager` / `credentials` / `resource.*` |
| **阶段 3** | 合拢双轨、剥离旧仓 66 文件并全域晋升 | **已完成** | 24 个主链路生产实现全部晋升至 `modules/official/`（`24 official + 0 temporary`，`legacy_sources = 0`） |
| **阶段 4** | 收编 `tools/server/`、落地零例外发布闭包并退役清理旧过渡包 | **已完成** | 落地 7 个官方运维模块（`7 official + 0 temporary`）并清理历史双轨包 |
| **阶段 5** | 受控版本化热更新闭环实测（STD-21 ～ STD-23） | **已完成** | [`hot_update.py`](../modules/official/service_jobs/hot_update.py) 与 [`test_phase5_hot_update.py`](../tests/test_phase5_hot_update.py) 实测通过 |

## 3. 当前代码基线（2026-12-18 核对）

- **自包含运行环境**：已完全脱离并删除原 legacy `qwen3-asr` repository。`.venv312/`、`.model-cache/speaker/`、`tools/{mfa-env,mfa-root,micromamba}/`、`samples/` 均已迁入 repository root（已 `.gitignore`），测试统一使用 `.venv312` Python 3.12（`-B`）。
- **宿主与 Catalog 校验减负**：
  - [`host/__init__.py`](../host/__init__.py)、[`host/runtime.py`](../host/runtime.py) 与 [`release_builder.py`](../modules/official/distribution/release_builder.py) 默认采用**路径闭包 + 无符号链接 + 纯官方准入**检查，日常修改源码无需机械同步 4 份 Catalog 的逐文件 SHA-256；
  - 仅在显式开启 `KOEAXIS_STRICT_CATALOG_HASH=1` 或 `build_release.py --strict-hash` 时启用静态 Catalog 逐文件哈希锁；执行 `--stage` / `--archive` 发布打包时仍对 `modules/official/` 与 `host/` 现场计算实时 SHA-256 写入 `manifest.json` 并在归档时防篡改。
- **模块分层与测试现状**：
  - `modules/official/` 共 26 个官方包（主链路 24 实现 + 运维层 7 实现），`modules/official/common/` 已清零对上层业务包的反向导入并由 AST 边界测试守护；
  - `tests/` 共 **27 个**现行回归测试模块（已将原 3,080 行混合回归测试拆分为 `test_guard_and_program_regressions.py`、`test_export_and_review_bundle.py` 与 `test_llm_routing_and_server_perf.py`），[`pyproject.toml`](../pyproject.toml) `ruff` 静态检查、便携离线测试与发布审计全部接入 [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)。
- **生产运行链**：
  - 12 阶段固定链经官方 [`workflow_job/launch.py`](../modules/official/workflow_job/launch.py) 执行，支持双 ASR 协同（Qwen Cloud `filetrans` 主轨 + 可选 ElevenLabs `scribe_v3` 副轨）、声纹 v2 与逐句 CPU 三窗复核、纯 Gemini-native（默认 `gemini-4-hydrogen-xhigh`，支持 AI Studio 主路由 + 中转故障切换并发池）、自动词表、音乐与循环幻觉守卫、零量化服务端提速（Batch 1–4）及基于 `input_signature` + 产物 SHA-256 的阶段/批次级断点续跑。
- **WebUI 与外部精校包**：
  - 定位为**熟人小团队共享工作台**（登录成员共享查看与操作任务；仅 `admin` 可管理邀请码与 LLM 路由凭据）。任务完成后可下载双语/中文/日文 SRT/ASS 及自包含零提示外部校对包 `review_bundle.zip`（`koeaxis-review-evidence/v2`）。
  - 业务分工原则：12 阶段生产主链以高置信度确定性处理与稳健底稿/精准疑点证据为主，复杂语义与极端重叠长尾优先交由 `review_bundle` 外部精校承担，避免主链过度堆砌脆弱启发式规则。
- **节目预设与质量门槛**：
  - WebUI “无”不继承环境预设；`togeradi-v1` 规则位于 [`program_content_v1.json`](../modules/official/resources_llm/program_content_v1.json)。
  - 冻结质量门（SHA-256 `84196d3672a51596224c95eaf6989a8b7fff539f405d1949c452d31137eed0d3`）与云端 ASR 冻结重试语义（`post_retry_limit=0`、`concurrency=1`）保持不变。

## 4. 红线与未决项

- **硬红线**：
  1. 用户本地未提交的 4 个规格文件 [`ledger/module-specs/modules/stage.audio_review.md`](../ledger/module-specs/modules/stage.audio_review.md)、[`stage.correct.md`](../ledger/module-specs/modules/stage.correct.md)、[`stage.text_review.md`](../ledger/module-specs/modules/stage.text_review.md)、[`stage.translate.md`](../ledger/module-specs/modules/stage.translate.md) 严禁修改、暂存或删除；
  2. 未经用户明确授权，不运行真实网络/大模型/GPU/MFA，不自动提交或推送远端代码。
- **未决事项（沿用既有登记，不自行推定）**：在线 LLM 允许误差（D01）、两处路径字段差异协议（D02）、文本能力命名与旧默认绑定（D04）、管理豁免封闭清单最终 ID 集合、正式晋升审批权限与自动化策略。（注：`SERVER-P8B-001` 已于 2026-12-18 在 `vps1` 实机完成 23 发行版 / 4,308 文件逐文件哈希与 24 模块正式绑定校验闭环，详见 [`docs/08-eval-log.md`](08-eval-log.md)。）
