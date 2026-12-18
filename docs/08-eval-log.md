# 08 阶段性实验与实战评估日志

> 本文承接原 `docs/00-status.md` 中的逐期实验与线上回归评估记录，保持 `00-status.md` 作为精炼单页导航。仅记录已完成并核验的事实，不替代冻结质量门结论。

## 2026-12-18：SERVER-P8B-001 实机 Linux 闭环、跨节目泛化基线与 P0 缺陷修复

- **`SERVER-P8B-001` 实机 Linux 校验闭环（`vps1` Debian 13 / Python 3.12.16）**：
  - 在目标 Linux 服务器（`vps1`，`/opt/koeaxis/mamba/envs/chain/bin/python`）纯只读实测校验 [`resource-pack-312-linux.json`](../module-registry/real_chain_runner/resource-pack-312-linux.json)（本地与线上逐字节一致，SHA-256 `3834cae39f19bf9a...`）：全部 **23 个发行版、4,308 个文件**逐文件哈希通过 `verify_resource_pack()`；
  - `contracts-real-chain-runner-312-linux.json`（`ae04f972fc0c8bf7...`）与 `plan-entry-312-linux.json`（`60d0ab073b074ec9...`）本地与线上逐字节一致，`Host 0.2.0` 在 Linux 实机成功装载全部 **24 个 `official` 模块绑定**；
  - [`deploy/server/requirements-server.txt`](../deploy/server/requirements-server.txt) 全部 **37/37** 项锁定依赖与实机零偏差，`torch 2.11.0+cpu`、`torchaudio 2.11.0+cpu`、`qwen-asr 0.0.6`、`elevenlabs 2.82.0`、`json-repair 0.58.3` 隔离包、`MFA 3.4.0` 与 `ffmpeg 9.0.2` 均实测就绪。
- **跨节目无预设泛化实测暴露并修复 P0 缺陷**：
  - 首次在 12 阶段生产链上以 `content_context=""` + `KOEAXIS_GLOSSARY=none` + 空 `memory` 触发自动词表路径时，暴露出 [`workflow_pipeline/operations.py`](../modules/official/workflow_pipeline/operations.py) 第 896 行无条件 `_copy(tr_out.parent / "auto_glossary.csv", work / "auto_glossary.csv")` 与 `stage.translate` 已落盘镜像冲突导致必现 `ArtifactExists` 崩溃；已补齐 `and not (work / "auto_glossary.csv").is_file()` 保护及回归单测。
- **跨节目泛化基线（零 `togeradi-v1` 预设、零手工词表、开放集 `KOEAXIS_ALLOW_OTHERS=1`、单轨 Qwen Cloud `filetrans`）**：
  - **样本 A — 电视外景综艺《市町村てくてく散歩》第 186 回「柏市」（`14.0 min`，`EVAL-GENERAL-TEKUTEKU-186`）**：全链耗时 `319.6s`，质量门 **`9 PASS / 3 WARN / 0 FAIL`**；自动词表提取 7 条专名（含 `市町村テクテク散歩`、`TTC吉田記念テニス研修センター`、`朱李`、`夕莉`、`平野由里`）；ASS 共 309 句（Layer 0 302 / Layer 1 7，`<500ms` 仅 1 条 `490ms`），说话人分布 `5.朱李(130)` / `2.夕莉(60)` / `others(118)`，未出席成员 **0 误判**；对比 220 条双语参考 SRT，覆盖率 **219/220（99.5%）**、日文全流 CER **15.38%**、起止中位绝对误差 `270ms / 310ms`。
  - **样本 C — 展馆实拍《特别企划展》潜入报告（`5.3 min`，`EVAL-GENERAL-EXHIBITION-002`，续跑复用前 6 阶段）**：质量门 **`9 PASS / 3 WARN / 0 FAIL`**；自动词表提取 6 条专名（含 `アニメ東京ステーション`、`ガールズバンドクライ`、`ニナ`）；ASS 共 167 句（Layer 0 154 / Layer 1 13，`<500ms` 仅 1 条 `440ms`），说话人分布 `1.理名(61)` / `2.夕莉(53)` / `5.朱李(35)` / `others(17)`，未出席成员 **0 误判**；对比 139 条人工精校对话 ASS，覆盖率 **139/139（100.0%）**、日文全流 CER **19.28%**、起止中位绝对误差 `230ms / 200ms`。
- **跨节目 Codex 自主外校补测与 `review_bundle` 边界歧义修复（`codex -p hiyo exec`，`gpt-6.3-astra high`）**：
  - **模板边界歧义暴露与修复**：首次对样本 A 跑自包含包（`EVAL-GENERAL-TEKUTEKU-CODEX-001`，`411.7s`）时，Codex 因 `AGENTS.md` 第 4 条“不要访问目录外无关本地配置”而自我审查跳过 `listen.py`（听音 `0` 段），退化为纯文本盲改导致 CER 反弹（`15.38% → 15.49%`，`545 → 549`）。随后在 [`docs/codex-review-prompt.md`](codex-review-prompt.md) 与 [`review_bundle_templates.py`](../modules/official/stage_export/review_bundle_templates.py) 明示调用目录内 `listen.py` 自动读取音频配置属于受允许的标准听音路径，重跑 `EVAL-GENERAL-TEKUTEKU-CODEX-002`（`1177.3s`，真听音 `13` 段，含 FFmpeg 抽帧验屏无触边）后，CER 降至 **`14.81%`**（编辑数 `545 → 525`，净修 `20` 处实错，`<500ms: 1 → 0`，`待确认: 96 → 0`，主轨冲突 `0`）。
  - **样本 C 真听音外校（`EVAL-GENERAL-EXHIBITION-CODEX-001`）**：耗时 `1810.3s`，真听音 `13` 段，日文全流 CER **`19.28% → 18.47%`**（编辑数 `285 → 273`，净修 `12` 处实错，修正 `トゲナシトゲアリ`、`全国へそ曲がりどもツアー（仮）`、`ニナになりきりフォトスポット` 等），`<500ms: 1 → 0`，`待确认: 59 → 0`，说话人准确率保持 `87/116 (75.0%)` 零退化，交付文件满足 UTF-8 BOM + CRLF 且原稿只读完好。

## 2026-12-17：自动词表、音乐守卫、零量化提速与工程治理

- **自动词表与音乐/尾句防线（`4b265231`）**：新增 `resources_llm/glossary.py` 自动词表提取与快照回退、歌曲片段检测与开放集说话人声纹误判抑制、开放集热点窗口与尾部截断恢复（`stage_prepare/segmenter.py`、`provider_asr_cloud/operations.py`）以及服务端路由并发覆写与 `cpu_loader` 哈希缓存扩展目录。
- **服务端零量化全链提速（`1f314b7d`，Batch 1–4）**：合并同音异字免重对齐、`mimo_audio` 紧凑 MP3 切片、静音帧跳过声纹推理、`stage_align` 跨平台 1-ULP 校验与批处理 DP 解码、VAD/说话人/质量检查优化及 `cpu_loader` 权重 SHA-256 缓存。
- **工程减负与门禁加固（工作区）**：
  - `.github/workflows/ci.yml` 移除硬编码真实 IP/域名/本机用户名，补全离线回归门禁（覆盖完整 `test_audio_review_and_overlap`、`test_cloud_asr`、`test_opt_next3`、`test_real_chain_host312` 及拆分后的 3 份核心回归套件）；
  - `host/__init__.py`、`host/runtime.py`、`release_builder.py` 将静态 Catalog 逐文件 SHA-256 校验降级为可选严格开关（`KOEAXIS_STRICT_CATALOG_HASH=1` / `--strict-hash`），默认保留路径防穿越、无软链、纯官方闭包与发版实时 `manifest.json` 哈希校验，解除日常改代码的 Catalog 哈希同步税；
  - 清理零引用的 `tools/server/webui/static/` 与 `tools/server/web/` 僵尸副本，统一 `deploy/server/Dockerfile` 与 `requirements-server.txt` 单一依赖真源；
  - 解除 `modules/official/common/` 对 `stage_split` 和 `config_runtime` 的反向跨包依赖，并增加 AST 分层依赖守卫测试；
  - 将 `stage_export/review_bundle.py`（1,405 行）拆分为 `review_bundle_templates.py`、`review_bundle_evidence.py` 与 `review_bundle.py`；将 `stage_audio_review/` 与 `provider_audio_llm/` 下的 9 个 `mimo_*.py` 源码文件统一重命名为语义清晰模块（并将 `mimo_proofread.py` 拆分为 `proofread.py` + `overlap_recovery.py`，将 `mimo_guards.py` 拆分为 `guards.py` + `guard_signals.py`），保留磁盘产物路径与历史断点兼容；
  - 消除 `stage_export/speaker_export.py` 与 `common/speaker_assign.py` 的 528 行重复副本（`1,041 → 513` 行），统一 `has_asr_repetition_loop()` 至 `common/text_utils.py`，并完成 B1–B5 过度启发式规则瘦身（齐声应援与广播邮箱重锚按 `ProgramRules` 隔离至节目配置、悬空短语强合收紧至 600ms 且不硬删右侧译文、闪现句取消 3 跳连锁推移、音频复核局部音近白名单三合一瘦身）；
  - 第二轮深度治理：WebUI 新增孤儿 `uploads/` 自动回收、声纹构建失败 `finally` 清理及大文件 64KB 分块流式下载；修正 `tools/server/provision_linux.sh` 依赖路径；为 `stage_prepare/audio.py` `ffmpeg` 补齐 `-nostdin` 与 `timeout=600`；解除全仓唯一包级循环依赖 `resource_runtime ↔ stage_align` 并加入零环 AST 边界守卫；新建 `common/llm_telemetry.py` 抽离文本/音频双份 `telemetry.py` 共享底层函数；拆分 `service_jobs/index.html`（HTML/CSS/JS）与 `provider_asr_cloud/operations.py`（`window_modes.py`），统一 `docs/codex-review-prompt.md` 与打包模板单点真源并补全 `deploy/server/env.example`。

## 2026-12-16：自包含校对包、第 61 期防线与第 54 期外校实测

- **自包含零提示校对包与开放集/歌词/循环防线（`23411cd3`）**：升级 `review_bundle.py` 生成自包含零额外提示的 `AGENTS.md` / `evidence.json` 校对包，补强缺失翻译入队、实体一致性汇总、开放集说话人及歌词/重复循环守卫。
- **第 61 期实战反馈与 5 项通用工程缺陷修复（`1708b000`，`EVAL-EP61-PROD-001` / `EVAL-EP61-EXTERNAL-001` / `EVAL-ENGINEERING-FIX-002`）**：基于第 61 期（`33m13s`）全链与自主精校暴露的可泛化问题，落地 5 项防线：① `normalize.py` 对称短语气词合并与最多 3 跳邻句借时长/移位，消除 `<500ms` 闪现句（Ep61 `2 → 0`）；② `stage_export/operations.py` 拦截非出席成员通过 `local` 产生的 `<2s` 单句声纹假阳性并回落至出席主持（Ep61 误判夕莉 `1 → 0`）；③ `speaker_export.py` 自动合并同句双份重复邮箱（Ep61/Ep54 均 `2 → 0`）并按 `0.95 × PlayResX` 安全宽局部微缩超长行（FFmpeg 抽帧触边 Ep61 `16 → 0`、Ep54 `15 → 0`）；④ `normalize.py` 清理无邻句配对的真孤立单边悬空引号（Ep54 `5/3 → 4/2`）；⑤ `mimo_candidates.py` 与 `review_bundle.py` 自动捕获 1–3 假名音节机械连读 ≥6 次的 ASR 循环幻觉（Ep61 12 连「テン」自动入队）。双期离线重放冻结质量门均 `0 FAIL`，Ep54 黄金参考零退化（全片三项命中 `387 → 389`）。
- **工程渲染修复与自主精校包 v2 落地（`b669df86`，`EVAL-ENGINEERING-FIX-001` / `EVAL-GOLD54-EXTERNAL-004`）**：① 修复声纹库旧 `640×480` 画布头与 1080p 字号失配，升级 `experiments/references/speaker/enrollment-*.json` 至 `1920×1080` + `思源黑体 Heavy 80`，在 `speaker_export.py` 增加低画布自动升级防呆与 Layer 1 重叠副轨垂直 `MarginV` 分离（双语 190 / 单语 105）；FFmpeg/libass 实测触边帧 `1647/2941 → 15/2941`（-99.1%）。② 升级 `review_bundle.zip` 至 `koeaxis-review-evidence/v2`（内置自主精校说明、`overlap_hotspots` 热点长窗、`speaker_anchors` 音色锚点与 `cue_speaker_review`）。③ 第 54 期 v2 校对包实测自主精校：耗时 `1220.5s`、听音 `43/43`、FFmpeg 实测 `0/2969` 触边、重叠命中 `82/136`（实名一致 `74/136`，双行时段 F1 `35.80%`）、全片时间+文本+实名三项同时命中 `433/661`、主轨时长判人 `92.86%`。
- **生产接入逐句声纹复核与重叠补识别（`task-program-v5`，`EVAL-CUE-VOICE-002` / `EVAL-GOLD54-RESCAN-001`）**：导出时 CPU 逐句三窗复核仅改待确认双人时段，54/59/60 期分别改判 5/11/12 条，54 期按时长 `93.73% → 93.96%`、按参考句 `87.29% → 87.59%`。在线补识别 3 个局部窗（`19.069s`）3 成功 0 失败，6 条候选均被既有严格过滤拦截，新增 0，不据此放宽过滤。
- **第 54 期外校与纯音频盲测对照（`EVAL-GOLD54-ASTRA-001/002`、`EVAL-GOLD54-EXTERNAL-001/002/003`）**：验证了精简外校、长窗补漏与自主外校的精度/耗时权衡，结论支持“稳健主链 + 强证据外部精校包”的双层分工，不将高成本外校直接并入默认生产链。

## 2026-12-15：节目隔离回归、第 54 期整期验证与重叠稳定性

- **节目隔离回归**：使用 `togeradi-v1` 回放第 54、59、60 期，规则断句 `769/965/901`，ASS `735/919/864` 行（重叠 `36/8/19`），时间轴、样式、疑点队列和质量门未退化（各 `9 PASS / 3 WARN / 0 FAIL`）。
- **第 54 期整期验证（`EVAL-GOLD54-PRESET-001/002`，`task-program-v3`）**：仅复用双 ASR 缓存重跑 12 阶段，修复姓名与敬称断开、重复邮箱跨 `@` 截断与复合修改被拒问题；最终 ASS 主层共同覆盖 485 行（7146 字）编辑数 `594 → 536 → 535`，主层按时长说话人准确率 `93.36% → 93.40% → 93.73%`，重对齐 `20/20` 无降级。
- **说话人低置信度与短应答声纹复核（`EVAL-CUE-VOICE-001`）**：保留 0.05 原始分差门槛，仅在词级与显示双区间时长加权均支持原人选且满足保护条件时解除 ASS 注记（54/59/60 期分别解除 6/6/7 处，54 期 6/6 符合参考）；另新增只读探针 `tools/verify/probe_cue_speakers.py`。
- **重叠识别稳定性与续跑签名（`task-program-v4`）**：6 个 45 秒窗 4 组重复测试表明不增加双请求或放松过滤；改为窗口内编号并按音频、提示、模型与响应结构签名复用重叠窗口，离线回放验证 `38/38` 复用与 `63` 条已完成复核零重做。
