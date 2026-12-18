# 07 开发、验证与协作规范

> 本章整合保留项目长期有效的编码标准、红线保护、工单检查与测试清理纪律。

## 1. 编码与换行规范（Windows 环境必守）

- **统一 UTF-8 与 LF**：
  - 仓库在 [`.gitattributes`](../.gitattributes) 中采用 `* -text`（默认按原字节存放），并显式登记 `host/**`、`docs/*.md`、模块源码、测试及现行文档为 `text eol=lf`；历史归档 `docs/archive/**` 与旧 CRLF 证据文件登记为 `-text` 保持原字节。
  - 在 Windows 运行 Python 一律设置环境变量 `PYTHONUTF8=1`；读写文件显式传入 `encoding='utf-8'`。
  - 写源码/文档/JSON 时统一使用 `newline='\n'`，`json.dump` 后补 `\n`；修改后在计算 SHA-256 或提交前务必确认行尾为 LF（不因“修换行”批量改写已提交的历史文件）。
- **命令行与脚本习惯**：
  - 不在 PowerShell/Bash 里拼多行内联 Python heredoc；复杂逻辑先写入会话 scratch 目录脚本文件再运行。

## 2. 红线保护文件（不可越界）

1. **自包含运行环境**：原 legacy `qwen3-asr` repository 已完全迁移并移除；本仓自带 `.venv312/`、`.model-cache/speaker/`、`tools/{mfa-env,mfa-root,micromamba}/` 与 `samples/`（均已 `.gitignore`），统一使用 `.venv312` Python 3.12（`-B`）。
2. **用户未提交规格文件不动**：`ledger/module-specs/modules/stage.{audio_review,correct,text_review,translate}.md` 为用户本地保留变更，任何工单不得修改、暂存或回退它们。
3. **不随意删改历史证据与未授权共享文件**：`runs/experiments/` 证据目录原样保留（新增本地实验目录由 `.gitignore` 忽略，已追踪基线证据保持受控）；`module-registry/plans.json`、`.gitattributes`、`docs/00-status.md` 等共享文件在多任务并行时串行合并。
4. **提交纪律**：未经用户明确授权不执行 `git commit` 或 `git push`；严禁 `git add -A`，提交时必须逐文件核对暂存清单。

## 3. 验证、静态检查、Catalog 与副产物清理

- **静态检查与工单预检**：
  - 根目录 [`pyproject.toml`](../pyproject.toml) 定义了接入 CI 的高信噪比 `ruff` 静态检查门禁（`ruff check host modules/official modules/management tests tools/server tools/verify`）；
  - 派工工单（格式沿用 [`docs/archive/76-work-ticket-template.md`](archive/76-work-ticket-template.md)）发出前运行 `python tools/verify/preflight_ticket.py <ticket>` 确认自洽；
  - 局部/包级验证使用定向测试或 `python tools/verify/verify_pkg.py --prefix <PREFIX> --plans ... --tests ...`，未经说明不在常规局部改动后盲跑全量 `unittest discover` 或真实大模型整期重跑。
- **Catalog 校验与发布打包**：
  - 日常开发默认采用路径闭包 + 无符号链接 + 纯官方准入检查（`tools/server/build_release.py --check`），修改源码无需机械同步 4 份 Catalog 的逐文件 SHA-256；
  - 仅在显式开启 `KOEAXIS_STRICT_CATALOG_HASH=1` 或 `build_release.py --strict-hash` 时启用静态逐文件哈希锁（如需同步静态 Catalog 哈希，可运行 `release_builder.sync_catalogs()`）；执行 `--stage` / `--archive` 时仍现场计算全部 `host/` 与 `modules/official/` 的实时 SHA-256 写入 `manifest.json`。
- **`unit-host-*` 副产物清理**：宿主测试会在 `runs/` 下生成 `unit-host-*` 临时目录；每次测试验证结束后必须清理本轮新产生的 `unit-host-*` 目录（跳过其他仍在运行会话的目录），严禁将其当作正式证据或提交入库。

## 4. 跨会话与任务变更原则

- 详细历史协作约定见 [`docs/archive/40-cross-session-collaboration.md`](archive/40-cross-session-collaboration.md)；核心原则保持不变：
  - 授权来自用户本人消息（转发进工单时须写明用户原话与出处）；
  - 范围或前提失效时取消重派，不依靠排队消息覆盖；
  - 汇报必须严格区分**自报**与**已复核**、**静态审查**与**真实运行**、**工程跑通**与**质量门结论**。
