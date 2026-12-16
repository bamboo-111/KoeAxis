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

- **Git 基线**：`main` 在 `9ecd2db` 之后已合入双层断点续跑、浏览器预抽音轨、独立子进程声纹注册、离线 CI、重叠字幕恢复、外部校对包及 AI Studio 主路由与中转故障切换。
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
- **WebUI**：任务完成后可下载双语、中文或日文 SRT/ASS 及供外部校对的 `review_bundle.zip`。已移除网页人工审校、逐句试听、改稿与重导出。下载优先读取生产文件，不修改字幕和质量报告。此处描述仓库版本，不代表服务器已更新。
- **节目预设**：WebUI 的“无”不继承进程或模板的 `content_context`，默认不载入节目词表；命令行可设置 `config.content_context` 或 `OPT54_CONTENT_CONTEXT`。`togeradi-v1` 的[节目规则和文本提示](../modules/official/resources_llm/program_content_v1.json)适用于别名交接、断句、口播邮箱对齐、台呼齐声和校对包。易误听的姓名、演出名等只提供候选；原文和译文写法不一致时提示音频复核，不按候选直接改字。显式指定的 ASR 背景、声纹库和自选词表是独立输入。
- **记忆与恢复**：新节目记忆文件用顶层 `program_context` 绑定预设；两份已登记的旧版记忆按 JSON 内容识别，匹配后仅启用保留规则，未标注且未登记的自定义记忆仍按显式输入处理。编辑旧记忆时须补上归属。预设数据、术语和已选词表内容计入断点签名，旧断点需重新执行。外部校对包使用本次导出的 ASS 和词表快照。
- **质量门槛**：冻结质量门（SHA-256 `84196d3672a51596224c95eaf6989a8b7fff539f405d1949c452d31137eed0d3`）保持不放水，云端重试语义（`post_retry_limit=0`、`concurrency=1`）保持不变。

- **节目隔离回归（2026-12-15，本地）**：对照本次规则迁移前工作树（非 Git HEAD），使用 `togeradi-v1` 回放第 54、59、60 期。规则断句分别为 769/965/901，ASS 735/919/864 行（重叠 36/8/19），时间轴、样式、疑点队列和质量门未退化（各 9 PASS、3 WARN、0 FAIL）。第 54 期六份字幕逐字节一致，人工参考分组编辑数仍为 595/7216。仅复用旧译文绕过新提示时，第 59、60 期分别有 9、5 处专名失去旧记忆的替换；随后用真实模型翻译含上下文的 9 个片段共 61 条，对 14 个目标做音频复核，全部返回通过原保护检查的预期写法。将片段文本回填临时副本后重跑归一化和导出，第 60 期日文不变，第 59 期日文多一个空格、两条 SRT 时间码相差 1 ms；中文有措辞和引号差异。未重跑全期 ASR、声纹或强制对齐，不代表全量译文等价。15 个测试模块 147 通过、3 项旧仓对照跳过；发布检查及 6 份 Catalog 校验通过。

- **第 54 期整期验证（2026-12-15，本地）**：以 `EVAL-GOLD54-LATEST-002` 为历史对照，`EVAL-GOLD54-PRESET-001` 和 `-002` 均仅复用双 ASR 缓存（主 1、副 6，云 ASR 请求 0），重跑 12 阶段。人工 ASS 仅用于事后评分。首轮暴露姓名与敬称断开、重复邮箱跨 `@` 截断、复合修改被拒和 2 条重对齐降级。修复后，副 ASR 的带时标称呼只用于恢复塌缩的词界，姓名仍由音频复核；漏词与词表修正须分别有证据。`-002` 正确区分「夕莉さんは？」和「朱李」，保留两次完整地址。63 条音频复核完成，重对齐 20/20、无降级；质量门从首轮 8 PASS / 4 WARN / 0 FAIL 恢复为 9 / 3 / 0，仍有短应答时间偏移、粗略对齐及中间阶段短句警告。断点策略更新为 `task-program-v3`。
- **比较范围**：按历史对照、`-001`、`-002` 顺序，最终 ASS 主层日文分组编辑数为 595/7219、537/7219、535/7146；仅取三次共同覆盖且不截断分组的 485 行（7146 字），为 594、536、535。主层按时长的说话人准确率 93.36% → 93.40% → 93.73%，重叠层 36 → 31 → 37，待确认说话人 76 → 81 → 80，均无不足 500 ms 的成片字幕。声纹帧分数一致，但模型候选与断句有变化，不代表重叠台词逐条等价或中文翻译全面改善。固定旧复核输入回放 54/59/60，六份字幕和疑点队列各自与上一轮固定回放一致；规则断句 768/965/901，第 54 期合并同说话人孤立短姓名。15 个模块 151 项通过、3 项旧仓对照跳过；发布及 Catalog 检查通过。

- **说话人低置信度（2026-12-15，本地）**：第 54 期 `PRESET-002` 主层 697 条中有 80 条待确认，74 条是夕莉与理名分差小。实际词级跨度不足 850 ms 的有 46 条，帧内最常领先的人占比低于 90% 的有 56 条，二者交集 25 条、并集 77 条；第 59/60 期并集分别为 87/93、102/107。0.75 秒声纹窗易跨换人边界，短应答的证据尤其少。54 期可与单人参考匹配的 67 条中原归属正确 47 条，导出分差低于 0.025 的仅 16/30 正确；缩短声纹窗或直接信任模型同意都存在反例。保留原始分差及 0.05 门槛，仅当词级、显示两个区间的时长加权声纹均支持原人选且达到门槛，并满足时长、词数、无重叠等保护时解除 ASS 注记。
- **固定输入导出**：第 54 期以 `PRESET-002`、59/60 期以上轮固定复核输入为基线，待确认 80 → 74、93 → 87、107 → 100。三种 ASS 只有这 19 处注记变化，说话人、内容、时间、样式、重叠均未变，三种 SRT 字节一致，各 9 PASS / 3 WARN / 0 FAIL。第 54 期解除的 6 条均符合人工参考，按时长/按句准确率仍为 93.73% / 87.29%；另两期没有同等级参考。
- **重叠识别稳定性**：6 个固定 45 秒窗口，4 组各重复两次（48 次在线请求）。原配置、固定种子、精简提示及词表、中等推理强度的最终读音精确重复率分别为 62.5% / 60.0% / 44.4% / 58.3%，近似重复率 81.2% / 66.7% / 74.1% / 83.3%。中等推理输出更少，近似匹配中说话人仅 8/10 一致，原配置为 13/13；未改推理参数或提示内容。两次整期有 17/38 个窗口仅全局编号不同，现改用窗口内编号并回映父字幕。`task-program-v4`：正式续跑重建输入时保留指定中间记录，缺少完整修正清单不采信第二阶段完成记录；按音频、实际提示、模型设置和响应结构签名复用重叠窗口，并重新过滤。
- **续跑验证**：离线模拟 `-001 → -002` 跨输入回放复用 20/38，其中 17 个窗口编号漂移；不是新任务自动跨任务复用。用 `-002` 存档经工作流断点和正式音频入口回放，旧无签名窗口先用存档响应重建，第二次复用 38/38，63 条已完成复核无重做，44 条过滤候选和修正清单与存档一致。未再整期在线推理，不能据此认为独立请求已确定。15 个测试模块 154 项通过、3 项旧仓对照跳过；发布检查和 6 份 Catalog 校验通过。

- **短应答声纹复核实验（2026-12-15，只读）**：新增 `tools/verify/probe_cue_speakers.py --work <完成任务的 work> --enrollment <原注册文件>`。原声重裁取代滑窗均分，仅在显示时长 0.5–3 秒、无重叠、稳定启用两人、主层待确认时检查。显示区间及整体前后平移 40 ms 的三次结果都支持另一人且分差 ≥0.05、最高分 ≥0.27 才列出。第 54/59/60 期固定导出复算 58/83/87 条，得到 5/11/12 个冲突候选（`runs/experiments/EVAL-CUE-VOICE-001`），原文件哈希未变。第 54 期重复调用结果相同；5 条中 3 条匹配人工参考、2 条无充分对照，模拟采用后时长/按句准确率 93.73%/87.29% → 93.96%/87.59%。同一音频的不同断句不算独立样本，另两期未证实；原人选与重算一致也有反例，故不改生产归属或解除标记。另做本期长句建模及双模型融合，未稳定胜过原模型逐句复算。
- **重叠波动归因**：只用此前 48 份响应回放，四组最终未近似匹配的 27 条中，21 条在另一轮原始返回的 ±2 秒内没有相似读音，2 条偏移 0.8–2 秒，4 条在过滤后不匹配。原配置与中等推理只保留共同候选，近似重复率从 81.2% 到 90.9%，但两轮输出 14/18 → 10/12，第一轮与参考读音精确匹配数由 5 降到 4；合并全部候选也未稳定改善。不增加双请求或放松过滤。相关测试 50 通过、1 项旧仓对照跳过。

- **生产接入（2026-12-16，本地，`task-program-v5`）**：导出时用任务原权重在 CPU 上逐句复核，复用上面的三次取音和门槛；仅改仍待确认、原分差大于零、无重叠且启用名单未被另行限制的双人时段。保留待确认、原始分差和区间证据，记录 `work/reports/cue_speaker_review.json`，模型不可用时整批保留原判。三期固定输入经导出入口各回放两次，54/59/60 期分别改判 5/11/12 条；三种 ASS 仅这些主层样式变化，三种 SRT 字节一致，校对包内 ASS 与正式导出一致，各 9 PASS / 3 WARN / 0 FAIL。54 期按时长 93.73% → 93.96%，按参考句 87.29% → 87.59%；另两期无同等级参考。`runs/experiments/EVAL-CUE-VOICE-002` 保存双语 ASS 的 LF 副本及报告（含原导出与副本各自摘要），未覆盖历史成片。
- **重叠补识别**：正式任务 `config.overlap_rescan_limit` 默认 3、允许整数 0–4（0 关闭）。首轮成功且目标附近无有效候选，句内两人分别有明确声纹优势、存在声纹接近区间且副 ASR 有连续额外读音时，按分数串行检查不相交的 ≤11 秒片段。每片段最多采纳一条，须置信度 ≥0.90、命中目标且通过原过滤；首轮优先，失败停止补识别。独立 `overlap_rescan_report.json` 按请求签名续跑。三期存档选段 3/3/2，合计分别 19.069/17.384/9.591 秒；54 期以存档首轮与模拟空补识别响应验证续跑复用 38+3 个窗口、原 44 个候选不变。未在线验证短片段的实际召回或误报，归档字幕不含新补识别。15 模块 158 项通过、3 项旧仓对照跳过，发布及 6 份 Catalog 校验通过。
- **第 54 期在线补识别（2026-12-16，`EVAL-GOLD54-RESCAN-001`）**：回放 38 份首轮响应，仅 3 个局部窗（19.069 秒）真实联网，3 成功、0 失败。6 条返回首次被拦截的原因：置信度不足 3、与主轨重复 2、归一化读音过短 1。新增 0，首轮 44 条、导出副层 37 条不变。「全身タイツで」有另一人的复述被去重，但同样有副 ASR 重复的「オーバーオール」缺少另一人复述的人工依据；「いいね」0.94 还命中纯应答表，按返回时窗推断的说话人与参考相反。另用 48 份既存响应离线检查，未据此放宽过滤。
- **同包独立外部校对**：`codex -p hiyo exec`（`gpt-6.3-astra`，high）仅给校对包，未给人工参考。28 个原文件未改；24 份 WAV 有 Base64 读取记录，无法独立确认直接听音。59 条变更与日志逐字段相符，697 主层、37 副层、时间码、5 条逐句声纹改判不变。相同 485 行 / 7146 字主层日文编辑数 535→518；判人按时长 93.9604%→94.0345%，按句 579→577 / 661（293 改齐声少计一项，636 由理名改夕莉与参考冲突）。保留独立校对稿与对照报告，不替换生产稿、不继承其质量门。
- **第 54 期纯音频制轴盲测（2026-12-16，`EVAL-GOLD54-ASTRA-001`）**：`hiyo` Responses 原生 `input_audio`，`gpt-6.3-astra` high，28/28 窗仅输入 WAV 与任务要求，无旧稿、词表、ASR、人工参考或后续强制对齐。1065 条日文，175 条不足 500ms，窗口内匿名判人。共同正确的 115 组起止绝对误差中位数：KoeAxis 显示前 21/20ms，成片 20/260ms，Astra 50/40ms；重放确认成片尾点主要受显示延长影响。136 条重叠参考句按时间与相似文本一对一命中，生产/外校/独立为 53/54/88；全层共同 461 行 6819 字 CER 为 7.45%/7.01%/13.55%，与之前主层分母不同。仅对照，未变更生产策略。
- **Astra 提示词返工（2026-12-16，`EVAL-GOLD54-ASTRA-002`）**：同 28 个 WAV、同模型及拼接规则，改为同人合句、略去空填充音、保留实质插话并禁止拉长凑时长。重新推理 28/28，1065→862 条，<500ms 175→110，独立短应答类 134→81。重叠命中 88→89 / 136（共同 74），全片起止均 ±200ms 的匹配 F1 40.09%→46.85%。四版共同 443 行 / 6470 字 CER 第一版→第二版 13.91%→11.36%，生产/外校 7.73%/7.26%。超过 30 字的行 6→16，仍有窗口接缝重复，未替换生产稿。
- **外部精简校对试验（2026-12-16，`EVAL-GOLD54-EXTERNAL-001`）**：与 `RESCAN-001` 同一 ZIP，包内 24 段原声分 3 批原生音频盲转写，`codex -p hiyo` high 一轮只返回正文差异，离线锁定轴、图层、样式与待确认。外校模型阶段约 126s / 42726 tokens，前次 CLI 约 599s / 显示 84214 tokens（非账单比较）。实改 52 条、另列 8 项。相同 485 行 / 7146 字，生产→前次外校→精简外校日文主层编辑 535→518→510，全层 547→517→522；重叠参考句命中 53→54→53 / 136。保留生产版判人，未接入工作流或替换包内规范。脚本与提示见实验目录。
- **外校长窗补漏（2026-12-16，`EVAL-GOLD54-EXTERNAL-002`）**：从工程证据选 6×20s，54 期原生音频盲听后 Codex 只审 70 条局部字幕；59/60 仅离线选段。保留精简版 734 条原字节，新增夕莉「いいねえ」1 条、另列 9 项。人工「うわ いいねー」起止差 +30/−120ms，但整句相似度 0.50，严格重叠命中仍 53/136（窗内 11/30），双行时段 F1 18.50%→20.61%。原 482 的另一听法符合参考，未覆盖副轨。增量 135.608s / 26762 tokens，含精简外校合计 261.578s / 69488 tokens。仅独立实验，不默认启用；见实验目录的离线回放说明。
- **Codex 自主外校（2026-12-16，`EVAL-GOLD54-EXTERNAL-003`）**：用[自主提示](codex-autonomous-review.md)替换解压副本的旧提示，原生产稿和完整原声交给 Agent 自行取音、写脚本、重排和验证。734→782 条，重叠参考命中 53→75/136，要求实名一致 49→67/136；全片时间、文字、实名同时命中 387→430/661。主轨判人按时长 93.96%→92.52%，四版共同主层 6085 字 CER 6.38%→6.72%。用时 1386s，扣除报告缓存输入后 260439 tokens（含按需听音，非账单）。独立成片，不接入生产或替换默认 ZIP。
- **工程渲染修复与自主精校包 v2 落地（2026-12-16，`EVAL-ENGINEERING-FIX-001` / `EVAL-GOLD54-EXTERNAL-004`）**：① 修复声纹库旧 `640×480` 画布头与 1080p 字号（75/80）失配缺陷，升级 `experiments/references/speaker/enrollment-*.json` 至 `无名字幕组通用样式(2026.11.10).ass`（`1920×1080` + `思源黑体 Heavy 80`），并在 `speaker_export.py` 增加低画布/大字号自动升级防呆与 Layer 1 重叠副轨垂直 `MarginV` 分离（双语 190 / 单语 105）；保留 `stage_normalize` 原设计显示延长（`350/200/300ms`）。第 54 期回放 CER（7.49% / 535 错）、判人（93.96% / 579）、重叠（53/136）与原基线逐项一致，FFmpeg/libass 实测触边帧 `1647/2941 → 15/2941`（-99.1%），双轨从叠字（48px）恢复为清晰分层（94–97px，间距 11–13px）。② 升级 `review_bundle.zip` 至 `koeaxis-review-evidence/v2`（内置自主精校 `PROMPT.md` 并同步 `docs/codex-review-prompt.md`，新增 `overlap_hotspots` 10–20s 热点长窗、`speaker_anchors` 音色锚点与 `cue_speaker_review` 复核记录；第 54 期含 12 个热点窗共 170.1s、10 段锚点、5 条复核改判）。③ 新版 v2 校对包实测 `codex -p hiyo`（`gpt-6.3-astra high`）自主精校：耗时 `1220.5s`（较 `003` 降 12%），听音 `43/43` 次全部 200 OK（覆盖 `1003.8s`），100% 保留 1080p 原样式且 FFmpeg 实测 **`0/2969` 触边**、双轨分层净距 `21–30px`；重叠命中 **`82/136`**（实名一致 **`74/136`**，双行时段 F1 **`35.80%`**），全片时间+文本+实名三项同时命中 **`433/661`**，主轨时长判人 **`92.86%`**（较 `003` 回升 +0.34%），悬空引号与 `<500ms` 均为 `0`。④ 修复 `tests/test_ass_source.py` 并同步全部 6 份 Catalog。
- **第 61 期实战反馈与 5 项通用工程缺陷修复（2026-12-16，`EVAL-EP61-PROD-001` / `EVAL-EP61-EXTERNAL-001` / `EVAL-ENGINEERING-FIX-002`）**：基于第 61 期（`33m13s`）全链与自主精校暴露的可泛化问题，落地 5 项通用工程防线：① `normalize.py` 对称短语气词合并与最多 3 跳邻句借时长/移位，消除 `<500ms` 闪现句（Ep61 `2 → 0`）；② `stage_export/operations.py` 拦截非出席成员通过 `local` 产生的 `<2s` 单句声纹假阳性并回落至出席主持（Ep61 误判夕莉 `1 → 0`）；③ `speaker_export.py` 导出层自动合并同句双份重复邮箱（Ep61/Ep54 均 `2 → 0`，不影响冻结 `normalize_export_content` 守恒门禁）并按 `0.95 × PlayResX` 安全宽仅对超长行做局部 `{\fsNN}` 微缩（FFmpeg 抽帧触边 Ep61 `16 → 0`、Ep54 `15 → 0`）；④ `normalize.py` 清理无邻句配对的真孤立单边悬空引号（Ep54 `5/3 → 4/2`）；⑤ `mimo_candidates.py` 与 `review_bundle.py` 自动捕获 1–3 假名音节机械连读 ≥6 次的 ASR 循环幻觉（Ep61 12 连「テン」自动入队）。双期离线重放冻结质量门均 `0 FAIL`，Ep54 黄金参考零退化（全片三项命中 `387 → 389`）。

## 4. 红线与未决项

- **硬红线**：
  1. 用户本地未提交的 4 个规格文件 [`ledger/module-specs/modules/stage.audio_review.md`](../ledger/module-specs/modules/stage.audio_review.md)、[`stage.correct.md`](../ledger/module-specs/modules/stage.correct.md)、[`stage.text_review.md`](../ledger/module-specs/modules/stage.text_review.md)、[`stage.translate.md`](../ledger/module-specs/modules/stage.translate.md) 严禁修改、暂存或删除；
  2. 未经用户明确授权，不运行真实网络/大模型/GPU/MFA，不自动提交或推送远端代码。
- **未决事项（沿用既有登记，不自行推定）**：在线 LLM 允许误差（D01）、两处路径字段差异协议（D02）、文本能力命名与旧默认绑定（D04）、管理豁免封闭清单最终 ID 集合、正式晋升审批权限与自动化策略。
