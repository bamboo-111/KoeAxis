# 04 路线 B 回归全模块化路线图（阶段 0～5）

> 路线 B 的核心思路：不删掉既有生产运行成果，也不继续在旁路打补丁；而是按顺序拆除宿主、管理、配置、资源与旧仓依赖卡点，逐域把“临时运行链”收编并晋升为正式模块化系统。

## 阶段总览与推进约束

- **顺序不可跳跃**：必须先解除宿主单版本限制并建立管理晋升基座（阶段 1），再打通跨模块调用与配置/资源通道（阶段 2），之后才可合拢双轨与剥离旧仓（阶段 3），最后收编运维脚本（阶段 4）与实测热更新（阶段 5）。
- **增量隔离**：每阶段以独立有界工单推进，阶段退出必须经过定向离线验证与 `catalog` 哈希核对；未获用户明确授权，不执行真实在线大模型或整期跑批。

---

## 阶段 0：文档重构、无用测试清理与基线止血（本轮）

- **目标**：消除 300+ 历史过程文档造成的阅读混乱，移除已结束使命的一次性探测脚本与早期证据校验测试，冻结 `tools/server/` 游离增量。
- **范围**：
  - 全量归档原 `docs/`（316 个文件）至 `docs/archive/`（保留原字节）；
  - 删除 91 个一次性 ONNX 探测、内存剖面回放、AASUB 预筛及早期 P0/P1 静态核验脚本与测试（结论保留在 `docs/06`）；
  - 重写精简为 `docs/00`–`docs/07` 共 8 份现行核心文档，同步更新 `README.md` 与 `AGENTS.md`。
- **退出门槛**：所有保留核心测试无报错，`real_chain_runner` 聚合 catalog 哈希全部通过，四个用户未提交 `stage.*.md` 与旧仓未动。
- **禁止越界**：不修改任何 `host/` 或业务运行时逻辑，不删除 `b00`–`b26` 业务包及 `runs/experiments/` 历史证据，不自动 `git commit`。

## 阶段 1：宿主 0.2.x 底座升级与 `modules/management/` 建立（已完成，已提交 `ea19d1e`）

- **目标**：修复阻碍模块化复用的两个宿主底层限制，搭建唯一可晋升的管理闭环。
- **已落地内容**：
  - [`host/runtime.py`](../host/runtime.py)（`0.2.0`）与 [`host/contracts.py`](../host/contracts.py)：
    1. 将单 `self.interface_version` 校验升级为**按模块/操作声明精确接口版本**（支持跨包组合及 `calls` 的 `@version` 校验）；
    2. 开放 `CallEnvelope.config_view` 透传与子调用默认继承/显式覆盖，兼容 `0.1.0-b00` 旧契约拒绝；
    3. 落地四态 `ADMISSION_STATES`、四级 `UPDATE_LEVELS`、STD-17 封闭管理豁免清单 `MANAGEMENT_EXEMPT_IMPLEMENTATIONS`、正式组合闭包纯洁性校验、基于 `_active_run_calls` 的单任务 `end_run` 与引用检查卸载 `unload_binding`；
  - 已建立 [`modules/management/`](../modules/management)（`mgmt-module-registry`、`mgmt-assembly`、`mgmt-storage-artifacts`）与 [`modules/official/`](../modules/official) 目录，登记 [`management-v020.json`](../experiments/specifications/management-v020.json)，并完成全仓 62 份 catalog 的 `host/*.py` 哈希机械重绑。
- **已核验结果**：[`tests/test_host_020.py`](../tests/test_host_020.py)（3 项）、[`tests/test_management_admission.py`](../tests/test_management_admission.py)（1 项完整晋升/切换/卸载/退役端到端）及全部 15 个核心保留模块离线回归通过，`b00-minimal` `83/83`、`management-v020` 入口冒烟通过（注：`test_host_015` 仍受限于仓库已有 16 个已跟踪 `json-repair` `.pyc` 与 `.venv312` 缺顶层 `json_repair` 既有状况）。
- **禁止越界**：未修改业务阶段算法、提示词或旧仓代码；未执行阶段 1 自动 `git commit`。

## 阶段 2：跨模块调用归口、配置管理接入与资源所有权统一（已完成，已提交 `669c29a`）

- **目标**：消灭当前生产链中绕过宿主的隐式通道与散乱环境变量依赖。
- **已落地内容**：
  - **云端 ASR 归口**：彻底删除 [`real_chain_runner/media.py`](../modules/temporary/real_chain_runner/media.py) 的 `_cloud_module()` / `_run_cloud()` 硬编码 SHA-256 `exec` 旁路及 `operations.py` 动态加载 `media.py`；在 [`real_cloud_asr/operations.py`](../modules/temporary/real_cloud_asr/operations.py) 实现受宿主 `DeclaredEnvironment` 与 `secret_environment` 约束的 `provider.asr.cloud/transcribe_bound`，由 `stage.transcribe` 经 `api.call` 调用并保留本地回退及 `post_retry_limit=0`/`concurrency=1` 冻结重试语义；
  - **配置与凭据接管**：新增 [`config_bridge.py`](../modules/temporary/real_chain_runner/config_bridge.py)（`credentials/resolve_refs` + `config.manager/resolve_view` + `config_entry`），开放 runner profile 的 `ConfigView` 类型，由 `workflow.pipeline` 解析并在 12 阶段透传不可变 `config_view`，接入 `stage.align`、`stage.split`、`stage.translate`、`stage.audio_review`、`stage.proofread_realign`（保留独立单测兼容回退）；
  - **统一资源所有权**：在 [`host/runtime.py`](../host/runtime.py) `ResourceHandles` 注册 `"stage_worker"` 与 `"execution_lock"` 资源种类，新增 [`resource_bridge.py`](../modules/temporary/real_chain_runner/resource_bridge.py)（`resource.models`、`resource.execution`、`ManagedModelProxy`、`managed_execution_lock`），打通 `stage.prepare`/`stage.speaker`/`stage.align`/`stage.proofread_realign` 与 `api.resource_stage()` 异常退出自动兜底回收；
  - **Profile/Catalog 重建**：更新 `real_cloud_asr` 与 `real_chain_runner`（默认 / `-312` / `-312-linux`，扩展至 19 个实现），同步全仓 62 份 Catalog 哈希，并通过 `tools/server/build_release.py` 发布审计。
- **已核验结果**：[`tests/test_phase2_integration.py`](../tests/test_phase2_integration.py)（5 项核心验收）、Suite A（11 模块，含 `test_cloud_asr`、`test_real_chain_host312` 12 阶段整合、`test_server_legacy_root`、`test_server_decouple`、`test_build_release`、`test_opt54_integration`、`test_opt54_performance`、`test_cpu_align_device`、`test_server_p2d_stream`）与 Suite B（14 个核心模块）共 **25/25 全部通过**，`b00-minimal` 与 `management-v020` 端到端冒烟通过；另 [`test_simplify_llm_content.py`](../tests/test_simplify_llm_content.py) 的 4 项运行时对照通过（静态 AST 基线断言受 `9dba954` 历史冻结限制，将在阶段 3 重构淘汰）。
- **提交记录**：87 个文件已干净提交至 `main`（`669c29a`），未修改云端重试策略/质量门与旧仓代码。

## 阶段 3：合拢双轨世界并剥离旧仓 66 个文件，逐域晋升至 `modules/official/`（全部四批已完成并提交）

- **目标**：终结 `b01`–`b26` 与 `real_chain_*` 双轨分裂，切断对 `E:/project/qwen3-asr` 的运行时捕获与 `sys.path` 依赖（`legacy_sources` 归零），并在阶段 4 淘汰历史过渡包。
- **分批推进顺序（逐域剥离、逐域晋升）**：
  1. **第一域（`67b14c4`，54 文件）**：内化 `common/`、`stage_correct/`、`quality/`、`stage_normalize/`、`stage_export/`，使 `contracts-real-chain-runner*.json` `legacy_sources` 由 `66` 归零；
  2. **第二域（`c079110`，65 文件）**：内化 `resources_llm/`、`provider_text_llm/`、`provider_audio_llm/`、`stage_split/`、`stage_translate/`、`stage_audio_review/`（`12 official + 12 temporary`）；
  3. **第三域 A（`3811da0`，55 文件）**：内化 `config_runtime/`、`provider_asr_cloud/`、`stage_prepare/`、`stage_transcribe/`、`stage_speaker/`（`18 official + 6 temporary`）；
  4. **第三域 B（`51f69af`，101 文件）**：内化 `stage_align/`、`provider_mfa/`、`stage_proofread_realign/`、`resource_runtime/`、`workflow_pipeline/` 并接入 `host/runtime.py`，使 3 套主链路 Catalog 全部达成 `24 official + 0 temporary`、`catalog["admission"] == "official"`、`legacy_sources = 0`。

## 阶段 4：收编过渡运维与 WebUI 脚本（落地 STD-20，阶段 4A 已完成并提交 `b0e8576`）

- **目标**：消除 `tools/server/` 第二套脚本体系与发布例外，只保留极薄转发入口与纯净官方闭包。
- **阶段 4A 已落地（已提交 `b0e8576`，63 文件）**：
  - [`modules/official/stage_export/reference_diagnostic.py`](../modules/official/stage_export/reference_diagnostic.py) 消除 `stage.export` 对 `modules/temporary/verification_gold54/evaluate.py` 的最后引用；新增 [`plan-real-chain-runner.json`](../module-registry/real_chain_runner/plan-real-chain-runner.json) 脱离 `experiments/`；
  - 新增 5 个官方包覆盖 7 个正式运维模块（[`module-registry/ops/catalog-ops.json`](../module-registry/ops/catalog-ops.json)：**`7 official + 0 temporary`**，已登记 [`module-registry/plans.json`](../module-registry/plans.json) 与 [`plans-release-312.json`](../module-registry/real_chain_runner/plans-release-312.json)）：
    - `entry.web_api` / `service.jobs` → [`modules/official/service_jobs/`](../modules/official/service_jobs)（保留纯标准库 WebUI、支持 `host_runner` 直连宿主并默认调用官方 `launch.py`）；
    - `workflow.job` / `control.retry` → [`modules/official/workflow_job/`](../modules/official/workflow_job)（内化 `run_job.py`、`launch.py` 与 `config.server.cloud.cpu.json`）；
    - `storage.retention` → [`modules/official/storage_retention/`](../modules/official/storage_retention)（内化 `purge_audio.py`）；
    - `observe` → [`modules/official/observe/`](../modules/official/observe)（内化 `mem_sampler.py` 与 `progress_snapshot.py`）；
    - `distribution` → [`modules/official/distribution/`](../modules/official/distribution)（内化 `release_builder.py`、`linux_profile.py`、`build_ops_catalog.py`，清零 `WORKSPACE_EXCEPTIONS` 与 `LEGACY_EXCEPTIONS`，移除 `optimizer/` 扫描与旧仓强依赖）；
  - 8 个 `tools/server/` 运行脚本收编为 STD-20 极薄转发壳，`deploy/server/` 模板切换至 `python -B -m modules.official.*`；全仓 **63 份** Catalog 漂移 `0`、`release_builder --check` 无需 `--legacy-root` 返回 `0`、**45 个测试模块** + **3 项宿主冒烟**全部通过。
- **阶段 4B（STD-19 退役清理，已完成并验证，待审阅提交）**：已先生成可追溯退役台账 [`phase4b-retirement-ledger.json`](../ledger/module-specs/phase4b-retirement-ledger.json)（记录 `56` 份退役 Catalog 与 `65` 个已退役 `module_id`），随后清理 44 个历史 `modules/temporary/` 过渡包（保留 8 个兼容包：`b00` + 7 个 `real_*`）、48 个旧 [`module-registry/`](../module-registry) 目录（`63`→`7` 份 Catalog，`plans.json` 收口为 3 项）、58 份退役 `experiments/specifications/*.json`（保留 4 份）及 69 个已退役测试（`116`→`47` 个），并更新 [`test_host_014.py`](../tests/test_host_014.py)、[`render_module_views.py`](../tools/render_module_views.py) 与 [`test_module_views.py`](../tests/test_module_views.py)。

## 阶段 5：受控版本化热更新闭环验证（落地 STD-21 ～ STD-23，已完成并验证，待审阅提交）

- **目标**：在常驻宿主 WebUI/作业服务场景下，完整验证版本化热更新与回退边界。
- **已落地内容**：
  - 新增 [`modules/official/service_jobs/hot_update.py`](../modules/official/service_jobs/hot_update.py)（`HotUpdateCoordinator` + `make_host_runner`），集成 `Host 0.2.0`、`modules/management/`（`module.registry` / `assembly`）与 `service.jobs.App`，并重建 [`module-registry/ops/catalog-ops.json`](../module-registry/ops/catalog-ops.json) 纳入 `hot_update.py` 摘要；
  - 新增 [`tests/test_phase5_hot_update.py`](../tests/test_phase5_hot_update.py)（5 项验证），覆盖：
    1. **真实并发任务边界切换与防漂移（STD-21）**：任务 A（`prompt.translate` `v1`）执行中途启用组合 V2（`prompt.translate` `v2`）时，新任务 B 自动绑定 V2，而任务 A 子调用与完成全程保持 V1 不漂移；
    2. **调用/运行与资源句柄引用拦截卸载**：任务 A 活动调用期、未闭环运行期或仍持有 `execution_lock`/`stage_worker` 句柄期间，`finish_task` 与 `unload_combination` 均被拒绝；彻底释放与结单后成功卸载并清理实例；
    3. **四级更新策略强校验（STD-22）**：验证 `version_coexist`、`drain_then_switch`、`replace_worker` 与 `restart_required` 的允许/拦截/排空语义；
    4. **常驻 `service.jobs.App(host_runner=...)` 端到端闭环与非破坏性回退（STD-23）**：经真实 `App` 作业流验证 V1 → V2 → 卸载 V1 → 不可变回退至 V1 后，后续作业 C 切回 V1，既有作业 A/B 的 `subtitles.srt` 与元数据原字节留存；
    5. **纯净发布闭包保持**：`release_builder --check` 零例外、零旧仓导入、`HotUpdateCoordinator` AST 纯净且已登记至正式 `catalog-ops.json`。
- **退出门槛**：[`tests/test_phase5_hot_update.py`](../tests/test_phase5_hot_update.py)（5 项）及现行全部 **43 个保留测试模块**、**3 项宿主冒烟**、**7 份活跃 Catalog** 零漂移校验与零例外发布审计全部通过（本轮未自动提交）。
