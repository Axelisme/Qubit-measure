---
status: draft
---

# 模擬器獨立發佈

## 方向

模擬器預計拆成獨立 package。拆分後只能由 `zcu_tools` 依賴它，不能反向依賴。使用者 2026-11-15 確認這個方向，也接受目前先保留為封閉子模組。這項工作尚未排程。

目前的 import 邊界見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)。[封閉子模組的討論](../../discussions/2026-11-15-simulator-closed-submodule.md)說明哪些依賴已拆開，以及為何不必現在決定發佈邊界。

## 尚未決定

- 獨立 package 的名稱、發佈方式與版本規則。
- 模型及環境工廠所在的 `zcu_tools.simulators` 要隨模擬器拆出、留在原處，還是獨立發佈。
- `zcu_tools.simulate.fluxonium` 等目前由分析或 GUI 共用的預測工具，是否一起拆出。

開始拆分前，由使用者裁定這些邊界。
