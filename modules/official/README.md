# 正式实现目录（`modules/official/`）

本目录仅存放已通过 [`docs/02-module-standard.md`](../../docs/02-module-standard.md)（STD-18）晋升门禁的正式模块实现：

1. 任何实现必须先在 `modules/temporary/` 完成开发与验证，再由 `modules/management/registry` 的 `promote_implementation` 校验行为覆盖完整、阻塞项清零、验证摘要与当前内容完全一致后，生成正式准入记录并落入本目录；
2. 严禁通过手动移动或复制文件绕过晋升流程；
3. 任何 `official` 组合的实际依赖闭包严禁包含 `temporary` 实现，且不允许在原地覆写已晋升版本以继承旧验证结论。
