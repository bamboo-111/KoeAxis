# KoeAxis

纯官方模块化日语音频转写、对齐、说话人识别、Gemini 原生 LLM 校对翻译与字幕导出运行时（路线 B 阶段 0–5 全量收口版本）。

## 核心特性

- **最小化可信宿主 (`host/`)**：`HOST_VERSION = "0.2.0"` 负责声明式契约校验、SHA-256 源码捕获、Rust 风格作用域资源句柄 (`stage_worker` / `execution_lock`)、受控版本化热更新协调器 (`HotUpdateCoordinator`) 与零旁路调用路由。
- **24 个正式主链路模块 + 7 个正式运维模块 (`modules/official/`)**：
  - 12 阶段固定生产链全部晋升为 `admission = "official"`（`24 official + 0 temporary`，零旧仓/外部动态旁路）；
  - 官方运维与热更新层提供标准库 WebUI 服务、作业队列、作业级重试、音频 TTL 清理、零例外发布构建与 `/proc` 观测能力。
- **纯 Gemini-native LLM 与音频校对管线**：
  - 文本与音频二阶段校对统一采用 `gemini-4-hydrogen-xhigh` 原生 `generateContent` 协议，支持分阶段默认推理强度（`split=medium`、`translate=medium`、`audio_review=high`）及环境变量覆盖；
  - 合入原生 `responseSchema` 结构化输出约束（含反代 `HTTP 400` 自动回退记忆）、`SmoothPacer(0.15s)` 平滑调度、多槽位加权并发池（`GeminiSlotPool`）、`audio_review` `systemInstruction` 前缀缓存对齐，以及可疑句漏斗过滤、数值改写守卫、邻近句批量音频合并与云端 ASR/声纹预取重叠执行；
  - 支持基于 `input_signature` 与产物 SHA-256 校验的阶段级与批次级真·断点续跑（`retry` / `--resume-from`）。
- **WebUI 最后一公里闭环**：内置零依赖邀请码制注册登录与小团队共享工作台（`webui.token` 首次引导管理员、一键邀请码、提交/审校归属）、浏览器端预抽 `16kHz` 单声道 WAV（保留原视频宽高元数据）、完成后展开 AI 修改/守卫拦截复核与原声片段试听并毫秒级重导出 SRT/ASS，以及独立短子进程一键生成校验声纹库。

## 目录结构

- `host/` — 最小宿主内核、契约与资源生命周期控制
- `modules/official/` — 24 个主链路模块 + 7 个运维与发布模块
- `modules/management/` — 注册表、装配与制品存储管理模块
- `modules/temporary/b00/` — 宿主最小基础设施闭环回归测试包
- `module-registry/` — 契约 Profile、内容寻址 Catalog、Plan 登记与隔离 `json-repair`
- `experiments/specifications/` & `experiments/references/` — B00/管理规范与公共提示词/术语/声纹模板
- `deploy/server/` & `tools/` — 容器与 systemd 示例模板、发布审计器、运维薄转发入口
- `tests/` — 27 套回归测试（纯离线假替身与确定性宿主校验）
- `pyproject.toml` & `.github/workflows/ci.yml` — GitHub Actions 离线门禁（LF 行尾、`ruff` 静态检查、`build_release --check`、B00 冒烟与 22 套可移植单测）
- `docs/` — 现行架构、模块准入、运行规格、开发规范与评估日志（共 9 份，`docs/00-status.md` 为入口）

## 快速检查与测试

使用 Python 3.12 环境在仓库根目录执行（Windows 请设置 `PYTHONUTF8=1`）：

```bash
# 1. B00 最小基础设施宿主闭环验证
python -B -m host --plan experiments/specifications/b00-minimal.json --output runs/verify-b00

# 2. 零例外发布闭环审计
python -B tools/server/build_release.py --check

# 3. 运行全量单元测试（无网络、无大模型权重依赖）
python -B -m unittest discover -s tests -p "test_*.py" -v
```
