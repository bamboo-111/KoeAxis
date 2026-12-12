# 06 已淘汰测试功能与历史实验结论归档

> 依据阶段 0 整理原则：**不再保留一次性探测脚本、预筛代码及早期静态证据校验测试，改为在本章完整沉淀其核验结论与档案出处**；所有原始记录仍可在 `docs/archive/` 与 `runs/experiments/` 中追溯。

## 1. 本轮已移除的代码与测试清单（共 91 个文件）

### 1.1 ONNX 推理后端可行性探测（已移除 13 个脚本 + 7 个测试）
- **移除文件**：[`tools/server/onnx/`](../tools/server) 全目录（13 个探测/导出/回放脚本）及 `tests/test_server_onnx_{probe,align_split,p6c_compare,p6c_replay,speaker_full,text_mask,text_quant}.py`。
- **关键实验结论**（详见 [`docs/archive/298`](archive/298-server-p6a-onnx-feasibility.md)、[`300`](archive/300-server-p6b-aligner-onnx.md)、[`304`](archive/304-server-p6c-aligner-onnx-e2e.md)）：
  - **ForcedAligner 0.6B（149 段 / 4896 词 / 9792 起止边界离线对照）**：
    - 整图传统导出因 `aten::pad_sequence` 失败，改用图外分块 + 4D causal mask 拆分为音频/文本子图分别跑 ORT 后，在预计算特征上跑通 149 段；
    - **文本 fp32 + 音频 fp32**：ORT 推理 235.30 s（进程峰值 3556.58 MiB），9640/9792 边界落在 0 格（80ms 格），仍有 **131 个词边界偏差 >100 ms**（最大 1750 ms），且速度与内存相对 P2D BF16 Torch（178.53 s / 3728.17 MiB）均无优势；
    - **文本动态 int8 + 音频 fp32**：ORT 推理 122.32 s（峰值 2294.41 MiB），但 **404 个词边界偏差 >100 ms**（最大 10560 ms，涉及 89 段），精度不合格；
    - **文本 fp16**：当前 ORT CPU session 初始化失败（`LayerNorm Cast` dtype 不匹配）。
  - **ReDimNet 说话人**：`redimnet-core-fp32.onnx` 在 12 窗上与 Torch 余弦相似度 ≥0.9999，但仍依赖 PyTorch 音频前端，未消除 torch 依赖。
  - **最终裁定**：**暂不切换 ONNX 后端**，对齐继续走 torch BF16 常驻参数路线；ReDimNet ONNX 降为低优先级。

### 1.2 一次性服务器内存剖面与回放实验（已移除 16 个脚本 + 5 个测试）
- **移除文件**：`tools/server/{mem_baseline_probe,mem_profile_win,mem_stage_report,p2d_buffer_probe,p2d_replay_experiment,p2d_stream_experiment,p2f_speaker_replay,p2h_finish_replay,p2h_profile,p2i_activation_probe,p2i_finish_replay,p2i_residency,p2i_stream_experiment,p7a_linux_replay,profile_align_replay,profile_speaker_replay}.py` 及 `tests/{test_mem_baseline_probe,test_mem_profile_win,test_mem_stage_report,test_server_p2c_profile,test_server_p7a_linux_replay}.py`。
- **关键实验结论**（详见 [`docs/archive/273`](archive/273-server-p0-memory-profile.md)、[`292`](archive/292-server-p2d-aligner-bf16-storage.md)、[`296`](archive/296-server-p2f-stage-subprocess.md)、[`306`](archive/306-server-p2h-align-peak-reduction.md)、[`308`](archive/308-server-p2i-align-residual-streaming.md)）：
  - P0 基线测得 CPU-007 主进程采样 RSS 峰值 **6,288,732,160 字节（5.857 GiB）**，超 4 GB 预算；
  - P2D（BF16 常驻 + 按需升 fp32）使 149 段 align 独立重放树采样峰值由 5712.33 MiB 降至 3728.17 MiB，输出 `aligned_segments.json` 与基线零差异；
  - P2F/P2G（重模型及重对齐子进程隔离）消除了阶段结束后的常驻 torch 内存滞留（`split` 中位工作集从 1368.77 MiB 降至 142.68 MiB）；
  - P2H（嵌入按行索引再升 fp32，`=2`）避免 152064×1024 嵌入矩阵（594 MiB）整表展开，align 重放树采样峰值从 3779.68 MiB 降至 3113.36 MiB，输出逐字节一致；
  - P2I（逐参数流式读取，`=3`）在独立回放中峰值反弹至 3720.39 MiB 且耗时翻倍（474.69 s），**决定不默认启用**。
  - 上述有效机制均已并入生产源码，对应**生产代码单元测试全部保留**（见第 2 节）。

### 1.3 AASUB 两项离线机制预筛实验（已移除 14 个文件）
- **移除文件**：`modules/temporary/aasub_prescreen/`（8 个文件）、`module-registry/aasub_prescreen/`（5 个文件）、`tests/test_aasub_prescreen.py`。
- **关键实验结论**（证据目录保留在 `runs/experiments/AASUB-PRESCREEN-001`）：
  - **三路保守投票**（Qwen + Whisper turbo + Parakeet）：dev 召回 318→311（-7），test 311→307（-4），CER 同向恶化（dev 20.12%→21.39%，test 17.00%→18.78%）；
  - **固定 token 学习式分行**（BudouX + `breaks.json` 权重）：仅 BudouX S2 F1 降至 0.5991/0.6243；加入学习权重后 F1（0.6191/0.6361）与原规则 R0 持平但未超越；
  - **最终裁定**：两项均未达到推进门槛，不修改生产链。

### 1.4 早期 P0/P1 旧仓证据静态核验脚本与测试（已移除 20 个工具 + 16 个测试）
- **移除文件**：`tools/{validate_*_evidence,validate_review,audit_episode54,compare_episode54_replay,replay_episode54_asr}.py` 及对应的 `tests/test_*_evidence.py`、`test_b_evidence.py`、`test_b_middle.py`、`test_episode54_audit.py`、`test_asr_replay_tools.py`（注：`tests/test_recovery_evidence.py` 原来即不存在）。
- **结论归档**：这批脚本用于 P0/P1 初始化阶段校验旧仓文本片段哈希、54 期历史基线 B 及 18 个合同文档证据链；其核验结果早已固化在 `ledger/` 与 [`docs/archive/08`](archive/08-verification.md)–[`33`](archive/33-organization-closeout.md) 中，不再作为日常运行测试维护。

### 1.5 阶段 4B：历史双轨临时包与对应过渡测试批量退役（STD-19）
- **移除资产**（可追溯台账见 [`ledger/module-specs/phase4b-retirement-ledger.json`](../ledger/module-specs/phase4b-retirement-ledger.json)）：
  - `modules/temporary/` 44 个历史过渡包（`b01`–`b26`、`e2e_*`、`seam_*`、`h07`、`resource_models`、`verification_gold54`、`real_llm_recovery`；保留 8 个兼容目录：`b00` 自检基线及供现行回归测试使用的 `real_align_recovery`、`real_chain_correct`、`real_chain_finish`、`real_chain_runner`、`real_cloud_asr`、`real_llm_stages`、`real_mimo`）；
  - `module-registry/` 48 个旧注册目录（56 份退役 Catalog，有效 Catalog 收口为 7 份，`module-registry/plans.json` 收口为 3 项）；
  - `experiments/specifications/` 58 份历史实验计划（仅保留 `b00-minimal.json`、`management-v020.json`、`real-llm-stages.json`、`real-mimo.json`）；
  - `tests/` 69 个已退役迁移/一次性对比/旧结构锁定测试（`test_b01_s1.py`–`test_b26_s1.py`、`test_e2e_*.py`、`test_seam_*.py`、`test_h07.py`、`test_resource_models_h1.py`、`test_gold54_evaluation.py`、`test_real_{align_recovery,chain_align,chain_bind,chain_correct,chain_finish,chain_llm,chain_mimo_full,llm_recovery,llm_stages,mimo}.py`、`test_opt54_{content,evaluation_granularity,memory,performance,timing}.py`、`test_simplify_{config,finish,llm_content,resource_scope}.py`）。

### 1.6 在线转录平台（ElevenLabs Scribe）10 分钟基准评估与后道联合实验（临时产物已清理）
- **实验范围与清理**：基于 `gold54`（第 54 期）前 10 分钟（`0–599.6s`，`3413` 基准字、265 条人工金标），评测零热词 Scribe 输出及通过 `--seed-cloud-cache` 注入 KoeAxis 12 阶段后道（`requests=0, cache_hits=3`）的效果；实验临时产物 `samples/eval-clips/` 与 `runs/experiments/EVAL-SCRIBE-10M-001/` 已在结论沉淀后删除。
- **四方同口径对比**：
  - **裸 Scribe 原始**（118 段）：全流 CER **11.22%**（`383` 编辑），非重叠安全句 CER **11.74%**（完全命中 `38/120 = 31.7%`），起止中位绝对误差 `80 ms / 80 ms`；说话人聚类漏掉第 3 位成员「朱李」（26.26 s 混入夕莉），全有效时长准确率 `85.18%`，已标注纯度 `90.11%`；
  - **Scribe + KoeAxis 12 阶段后道**（265 条，`split` 241 条）：全流 CER **11.19%**（`382` 编辑），安全句 CER **9.57%**（完全命中 `98/176 = 55.7%`），`split` 起止中位误差收紧至 `18 ms / 30 ms`；经 ReDimNet 声纹找回全部 3 位成员（朱李 `27.05 s`），全有效时长说话人准确率 `85.37%`，已标注纯度升至 **98.27%**；
  - **Qwen3-ASR + KoeAxis 全链路（旧 ITN，`EVAL-OPT12-EXP2-TAIL`）**：全流 CER **10.75%**（`367` 编辑），安全句 CER **9.16%**（完全命中 `96/177`），已标注说话人纯度 **98.54%**；
  - **Qwen3-ASR + KoeAxis 全链路（补充 [`togeradi-v2.json`](../experiments/references/togeradi-memory/togeradi-v2.json) 读音邮箱/问候语 ITN 后）**：全流 CER 降至 **9.87%**（`337` 编辑），安全句 CER 降至 **8.00%**（完全命中 `99/177`），假阳性告警 `2 → 0`。
- **成本与最终裁定**：
  - **不切换 Scribe**：百炼 `qwen-audio-3.1-asr-flash-filetrans` 按秒后付费约 **¥0.792/小时**（第 54 期 ≈ ¥0.35/期，热词免费），而 Scribe 常规/高阶 API 约 **\$0.20–\$0.40/小时**（加 Keyterm 热词再加 **+\$0.05–\$0.08/小时**，单期成本高约 **2.5～4.5 倍** 且受月度 Credits 损耗影响），且 Scribe 无法替代本地声纹、对齐与后端 Gemini 切句/翻译/听音复核，过完后道后的准确率也低于 Qwen + 新 ITN。
  - **并入主线的零成本改进**：（1）在 [`togeradi-v2.json`](../experiments/references/togeradi-memory/togeradi-v2.json) 补充读音邮箱 ITN（`email-phonetic-source`）、呼号空格兼容及问候语规则并修复相邻完整邮箱误掩码边界；（2）在 `stage.audio_review`（[`mimo_guards.py`](../modules/official/stage_audio_review/mimo_guards.py) / [`mimo_application.py`](../modules/official/stage_audio_review/mimo_application.py) / [`mimo_proofread.py`](../modules/official/stage_audio_review/mimo_proofread.py)）对无外部 ASS 参考的高置信听音修订新增**假名读音等价（`kana-reading-equivalent`）**与**节目术语表局部锚定（`glossary-term-grounded`）**安全放行条件。

---

## 2. 当前保留的核心测试矩阵（按职责分组，共 47 个 `test_*.py`，其中 43 个核心离线回归模块）

| 类别 | 保留测试文件 | 用途 |
|---|---|---|
| **宿主与管理基座** | `test_host_014.py`、`test_host_015.py`、`test_host_020.py`、`test_management_admission.py` | 宿主计划登记、多版本接口、不可变绑定、晋升/退役门控与环境脱敏 |
| **生产运行链与阶段域（阶段 2–3）** | `test_phase2_integration.py`、`test_phase3_domain1.py`、`test_phase3_domain2.py`、`test_phase3_domain3a.py`、`test_phase3_domain3b.py`、`test_cloud_asr.py`、`test_real_chain_runner.py`、`test_real_chain_root_contract.py`、`test_real_chain_performance.py`、`test_real_chain_host312.py`、`test_real_chain_launch312.py`、`test_opt54_integration.py`、`test_cpu_launch.py`、`test_cpu_runner.py`、`test_cpu_finish.py`、`test_cpu_align_device.py`、`test_align_recovery_cloud.py`、`test_ass_source.py`、`test_cache_usage.py`、`test_empty_segment_downstream.py`、`test_export_empty_segment.py`、`test_proofread_realign_repair.py`、`test_usage_raw.py`、`test_usage_raw_performance.py` | 24 个 `modules/official/` 生产实现与 12 阶段主链路集成、契约与性能回归 |
| **服务器生产隔离与解耦** | `test_server_decouple.py`、`test_server_legacy_root.py`、`test_server_p2f_isolation.py`、`test_server_p2g_finish_isolation.py`、`test_server_p2d_stream.py`*、`test_server_p2h_embedding.py`*、`test_server_p2i_stream.py`* | `KOEAXIS_LEGACY_ROOT` 隔离、子进程协议回收、`recover` BF16 与按行嵌入（带 `*` 需 `torch`） |
| **正式运维、发布与热更新（阶段 4–5）** | `test_phase4_ops.py`、`test_phase5_hot_update.py`、`test_build_release.py`、`test_webui.py`、`test_run_job.py`、`test_purge_audio.py`、`test_progress_snapshot.py`、`test_mem_sampler.py`、`test_push_secrets.py` | 纯净发布闭包审计、WebUI/作业服务、TTL 清理、采样器、STD-20 转发壳与 STD-21～23 热更新闭环 |
| **模块化精简与视图** | `test_module_views.py`、`test_simplify_state.py`、`test_inventory_tools.py` | 离线分层图生成（兼容 STD-19 退役台账）、结构精简回归与静态台账扫描 |

> 另：根目录保留未纳管实验快照工具 `tools/real/` 与 `experiments/model-compare/`（不属于正式分发包，未在 Phase 4B 中自动删除）。
