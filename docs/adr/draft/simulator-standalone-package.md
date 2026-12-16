---
status: draft
---

# 模擬器獨立發佈

## 方向

模擬器預計拆成獨立 package。拆分後由 `zcu_tools` 依賴模擬器 package，模擬器 package 不反向依賴 `zcu_tools`。使用者 2026-11-15 確認這個方向，也接受目前先保留為封閉子模組。這項工作尚未排程。

目前的 import 邊界見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)。[2026-11-15 的封閉子模組討論](../../discussions/2026-11-15-simulator-closed-submodule.md)記這個方向及當時移除的依賴。例如 `simulate` 不靠框架定位快取，見 [Numba 快取規則](../../../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)。

## 尚未決定

- 獨立 package 的名稱、發佈方式與版本規則。
- [模型及環境工廠 `zcu_tools.simulators`](../../../lib/zcu_tools/simulators/README.md#framework-boundary)要隨模擬器拆出、留在原處，還是獨立發佈。
- `simulate` 與量測框架共用的部分是否全數拆出。這包括 [Fluxonium 的預測引擎](../../../lib/zcu_tools/simulate/fluxonium/README.md#predictionpy--fluxoniumprediction-engine)及[參數與 predictor 介面](../../../lib/zcu_tools/simulate/fluxonium/README.md#predictpy--fluxoniumparams-與-fluxoniumpredictor)。

開始拆分前，由使用者裁定上述三項。
