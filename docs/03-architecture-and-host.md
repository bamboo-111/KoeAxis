# 03 当前宿主与运行链架构现状及断层分析

> 本章基于当前真实源码核对撰写，解释项目为何会从原规划演变成“两套平行世界”，并标定路线 B 必须拆除的三个底层技术卡点。

## 1. 宿主层现状（`host/` 0.2.0）

当前宿主位于 [`host/`](../host)（`__init__.py`、`__main__.py`、`contracts.py`、`runtime.py`），核心契约与执行机制如下：
- **契约与信封（`host/contracts.py`, `0.1.0-b00`）**：定义了强校验的 JSON schema（`Validator`）、`ADMISSION_STATES`/`UPDATE_LEVELS`、不可变错误包装（`ModuleError`、`returned()`）及资源/副作用记录类型（`artifact()`、`effect()`、`ref()`）。
- **宿主运行时（`host/runtime.py`, `0.2.0`）**：
  - **多版本接口与组合**：支持按模块/操作声明精确 `interface_version` 与 `calls` 的 `@version` 校验。
  - **配置通道与任务绑定防漂移**：`envelope()` 开放 `config_view` 透传且子调用默认继承；`new_task(run_id, binding_id)` 阻止已有运行漂移到新绑定；`invoke()` 检查 `parent` 继承与调用权限声明（`UNDECLARED_DEPENDENCY` / `CAPABILITY_DENIED`）。
  - **三层准入与安全卸载**：校验 `management`（限定 `MANAGEMENT_EXEMPT_IMPLEMENTATIONS`）、`temporary`、`official`、`retired` 路径与正式组合闭包纯洁性；跟踪 `_active_run_calls` 支持在管理帧内释放已空闲任务并安全卸载无引用绑定。
  - **环境变量与凭据隔离**：`DeclaredEnvironment` 拒绝未声明读取与枚举，`SecretObservations` 对错误与 trace 中的敏感值做单向摘要脱敏。
  - **捕获字节闭包与资源作用域**：`capture_legacy_sources()` + `LegacyClosure` 按 SHA-256 只读捕获旧仓源文件并限制临时导入边界；`ResourceHandles` 管理 `legacy_closure`、[`stage_worker`](../modules/official/resource_runtime/stage_process.py) 与 `execution_lock`，提供 `resource_create`、`resource_borrow`、`resource_cancel`、`resource_release` 与 `resource_stage` 作用域（异常退出时由 `end_scope("stage")` 自动兜底终止子进程与释放锁）。

宿主的最小边界守得很好——它没有内置任何 `prepare`/`transcribe`/`translate` 等业务调度逻辑，12 阶段控制权留在流程模块 [`modules/official/workflow_pipeline/operations.py`](../modules/official/workflow_pipeline/operations.py)（原 [`modules/temporary/real_chain_runner/runner.py`](../modules/temporary/real_chain_runner/runner.py) 保留作历史兼容引用至阶段 4）。

## 2. 导致分叉的三个底层结构断层（阶段 1～3 全域收口进度）

虽然理念正确，但此前的代码存在三个关键卡点，直接导致后期工作长出“双轨平行世界”：

### 断层一：原单 `interface_version` 校验锁死跨包组合（宿主侧已解除）
- **原问题**：[`host/runtime.py`](../host/runtime.py) 曾强制 `target["interface_version"] != self.interface_version` 拒绝调用，导致 `b01`–`b26` 各包无法组合，真实链被迫另建巨型聚合 profile（`0.1.0-real-chain-runner`）重新包装 14 个模块。
- **阶段 1～3 进展**：宿主 `0.2.0` 已改为按 `operation_interface_version(module, op)` 校验；阶段 2 于 `real_chain_runner` 拆分纳入 `credentials`、`config.manager`、`provider.asr.cloud`、`resource.models`、`resource.execution`（共 19 个实现）；阶段 3 第一域（`67b14c4`）、第二域（`c079110`）、第三域 A（`3811da0`）及第三域 B（本轮工作区）已将全部 **24 个生产实现晋升为 `modules/official/` 正式模块（`24 official + 0 temporary`）**，历史过渡包的最终删除与收编将在阶段 4 统一收尾。

### 断层二：原空 `config_view` 与缺失管理/晋升层（配置/凭据/资源与全域正式晋升已落地）
- **原问题**：[`host/runtime.py`](../host/runtime.py) `envelope()` 曾固定填 `EMPTY_CONFIG`，且未建 `modules/management/` 与 `modules/official/`，导致 `b01`/`b02`/`b02s2` 配置能力接不上生产链，真实链只能由 [`launch.py`](../modules/temporary/real_chain_runner/launch.py) 手写配置并直读 `os.environ`。
- **阶段 1～3 进展**：[`modules/management/`](../modules/management) 与 [`modules/official/`](../modules/official) 已于阶段 1 就绪；阶段 2 通过 `credentials`/`config.manager` 与资源托管通路，经宿主 `ConfigView` 与 `resource_stage()` 统一注入配置、凭据引用及子进程/文件锁生命周期；阶段 3 全四批（第一域、第二域、第三域 A、第三域 B）已落地 **24 个 `official` 正式实现**（打包闭包纳入 **145** 个 `modules/official/` 源码与版本化静态资产文件）。

### 断层三：`legacy_sources` 与 `modules/official/` 旧仓静态导入已双双归零
- **阶段 2～3 已拆除的全部绑定**：
  - [`modules/temporary/real_chain_runner/media.py`](../modules/temporary/real_chain_runner/media.py) 中硬编码 SHA-256 `exec` 的 `_cloud_module()` / `_run_cloud()` 与 `operations.py` 动态加载 `media.py` 均已删除；
  - 阶段 3 第一域（已提交 `67b14c4`）内化 4 个确定性/质量模块，使 [`module-registry/real_chain_runner/contracts-real-chain-runner-312.json`](../module-registry/real_chain_runner/contracts-real-chain-runner-312.json) 等全系列契约中的 `legacy_sources` 由 **66 归零**；
  - 阶段 3 第二域（已提交 `c079110`）内化 LLM/提示词/词表/节目上下文 8 个模块并移除 `_suspend_ordinary_legacy_imports()`；
  - 阶段 3 第三域 A（已提交 `3811da0`）内化 `credentials`/`config.manager`、`provider.asr.cloud`、`stage.prepare`/`stage.transcribe`/`stage.speaker` 等 6 个模块；
  - 阶段 3 第三域 B（本轮工作区）完成 `stage.align`、`provider.mfa`、`stage.proofread_realign`、`resource.models`/`resource.execution`（[`modules/official/resource_runtime/`](../modules/official/resource_runtime)）与 `workflow.pipeline`（[`modules/official/workflow_pipeline/`](../modules/official/workflow_pipeline)）全部内化与晋升；全部 `modules/official/**/*.py` 对 `qwen_asr`/`optimizer`/`modules.temporary` 的静态导入数为 **0**，`isolated_work` 仅执行只读路径边界断言而不注入 `qwen_asr` `sys.path`。
- **阶段 4A–5 已完成的发布收编与受控热更新闭环**：
  - [`modules/official/stage_export/operations.py`](../modules/official/stage_export/operations.py) 已移除对 `modules/temporary/verification_gold54/evaluate.py` 的动态加载，改用内化 [`reference_diagnostic.py`](../modules/official/stage_export/reference_diagnostic.py)；主链路计划指向 [`module-registry/real_chain_runner/plan-real-chain-runner.json`](../module-registry/real_chain_runner/plan-real-chain-runner.json)；
  - [`modules/official/distribution/release_builder.py`](../modules/official/distribution/release_builder.py) 已清零 `WORKSPACE_EXCEPTIONS`（`0`）与 `LEGACY_EXCEPTIONS`（`0`），删除 `optimizer/` 扫描与旧仓强依赖，发布包完全基于 `modules/official/` 依赖闭包构建（零 `modules/temporary/`、零 `experiments/`、零 `legacy/`、零 `tools/server/`）；
  - [`modules/official/service_jobs/hot_update.py`](../modules/official/service_jobs/hot_update.py)（`HotUpdateCoordinator` + `make_host_runner`）在阶段 5 桥接 `Host 0.2.0`、`modules/management/`（`module.registry` / `assembly`）与 `service.jobs.App`，落地 STD-21 任务边界锁定防漂移、STD-22 四级更新策略拦截与排空，以及 STD-23 不可变回退绑定（不破坏既有落盘产物）。

## 3. 双轨资产盘点与回收映射

阶段 3～4A 已将 24 个主链路核心模块与 7 个运维模块全部晋升至 `modules/official/`（共计 `31` 个正式实现）；阶段 4B 已按 STD-19 生成 [`phase4b-retirement-ledger.json`](../ledger/module-specs/phase4b-retirement-ledger.json) 并清理 44 个历史 `modules/temporary/` 过渡包，仅保留 8 个兼容目录（`b00` 自检基线 + 7 个供现行回归测试使用的 `real_*` 目录）：

| 资产域 | 历史迁移包资产（阶段 4B 清理情况） | 当前正式实现（已全部晋升 `official`） | 路线 B 状态 |
|---|---|---|---|
| 宿主与管理基座 | `b00`（保留作自检基线） | `host/`（0.2.0）+ `modules/management/`（已完成基座） | 阶段 5 已完成任务边界切换、句柄拦截卸载与回退验证 |
| 配置与凭据 | `b01`、`b02`、`b02s2` | **`modules/official/config_runtime/`（已提交 `3811da0`，`official`）** | 阶段 4B 已退役清理旧包（STD-19 台账留档） |
| 流程与控制与资源 | `b21g`、`e2e_*`、`seam_*`、`h07`、`resource_models`（已清理）；`real_chain_runner`（测试兼容保留） | **`modules/official/{resource_runtime,workflow_pipeline}/`（已提交 `51f69af`，`official`）** | 已按 12 阶段正式契约收敛 |
| 确定性纯处理与质量 | `b04`–`b08`、`b10`、`b20`、`verification_gold54`（已清理）；`real_chain_{correct,finish}`（兼容保留） | **`modules/official/{stage_correct,quality,stage_normalize,stage_export}`（已提交 `67b14c4`，`official`）** | 已内化 `reference_diagnostic.py`，阶段 4B 已清理旧包 |
| LLM / 提示词 / 资源 | `b03`、`b09`、`b11`、`b12`、`b19`、`real_llm_recovery`（已清理）；`real_{llm_stages,mimo}`（兼容保留） | **`modules/official/{resources_llm,provider_text_llm,provider_audio_llm,stage_split,stage_translate,stage_audio_review}`（已提交 `c079110`，`official`）** | 阶段 4B 已清理旧包及多余注册目录 |
| 媒体 / ASR / 对齐 / 说话人 | `b13`–`b18`、`b1x`（已清理）；`real_{align_recovery,cloud_asr}`（兼容保留） | **`modules/official/{provider_asr_cloud,stage_prepare,stage_transcribe,stage_speaker,stage_align,provider_mfa,stage_proofread_realign}`（`3811da0`/`51f69af`，`official`）** | 阶段 4B 已清理旧包 |
| Web / 作业 / 运维打包 | `b22`–`b26` | **`modules/official/{service_jobs,workflow_job,storage_retention,observe,distribution}`（`b0e8576` + 阶段 5 `official`）** | 阶段 4B 已清理旧包，`tools/server/` 退化为极薄转发壳 |
