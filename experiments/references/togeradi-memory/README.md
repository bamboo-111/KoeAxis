# 节目记忆 v2 来源与接线

`togeradi-v2.json` 基于只读 `E:/project/qwen3-asr/samples/program-memory-togeradi.json`，其 SHA256 为 `ab3c29e1edd36c11ae31c5c040be0bb8e4dc207021d631168ff3c7f8d8bf36ab`。除说明和 `protect_cross_cue_addresses` 开关外，仅 `email-source` 和 `email-translation` 的 pattern 增加地址前后边界；其他规则和 flags 与来源结构相同。旧资源不修改，历史配置可继续选择旧资源。

资源声明由 finish normalize 绑定层识别；直接调用旧引擎加载该 JSON 只获得单 cue 正则边界，不自动获得跨 cue 保护。保护机制是通用地址形态，不包含节目名、目标地址、期号或人工答案。详情及限制见 `docs/180-opt54-memory-address.md`。

本次补充规则（2026-12-03）：`togeradi-v2.json` 新增读音形式邮箱 ITN（`email-phonetic-source`）、含空格电台呼号归一化（`inter fm` -> `InterFM`）及固定问候语规范化（`こんばんトゲ`、`おつトゲさま`）。
