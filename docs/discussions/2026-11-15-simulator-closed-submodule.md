---
date: 2026-11-15
status: active
superseded_by: null
related:
  - ../adr/0096-simulation-validation.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0080-datafile-generic-container.md
  - 2026-11-15-simulator-test-measurement-layering.md
  - 2026-11-14-lab-dependency-boundary.md
  - 2026-11-17-simulate-closure-expand-order.md
basis:
  repo_commit: c927e635e8a35a4b30081539793bcc6f2061d5a6
  historical_repo_commit: 29ffa7956ce8c5808dc1ba65bb4153d46e1ef3db
  external_sources: none
---

# 模擬器封閉成子模塊

## 結論

2026-11-15，使用者把獨立發佈定為方向，當時先做封閉的 `zcu_tools.simulate` 子模塊。它不 import 其他 `zcu_tools` package，前端與環境共用的型別歸它；具體裝置模型由使用方經介面聲明，裝置的組合也由使用方負責。[ADR-0072 的封閉邊界](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)記哪些依賴可跨過這道邊界。

## 為什麼量真實 FTF 不必 import FTF

[當時的測試與量測分層討論](2026-11-15-simulator-test-measurement-layering.md)要讓通用工具能計時使用方的 [FTF 裝置模型](../../lib/zcu_tools/simulators/ftf/physics/README.md)，不直接依賴它的 package。量測維持原模型，不用縮小版。使用者選擇把真實模型聲明注入通用工具，讓工具只知道聲明介面。當時 `ModelSource(initial_density, build, expansion=None, …)` 已接收模型提供的純函式 `build: Callable[[FluxLevel], SecularModel]`，`FTFSource`、`SingleFluxoniumSource` 已在使用方包裝，不必改成工具自己 import FTF。歷史分層比較見本段開頭；後續分層整理的入口是 [ADR-0096](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)的〈模擬器的測試與量測分層，不做 e2e〉。

以 11-15 當日最後的 main commit `29ffa7956` 核對，`simulate` 向外只有兩個來源：八處 import `zcu_tools.core.simulation` 的前端與環境共用取數型別（如 `CancellationQuery`、`SamplingIdentity`、`ChannelSignals`、`RoundSignals`），內含停止查詢與不可變數值資料；及 `_numba_cache.py` 向 `zcu_tools.utils.cache` 取 `user_cache_root`。反之 `simulators` 對 core.simulation、program.v2、resources.simulation_schema、device、experiment.readout_plan 分別有 18、10、8、5、4 處 import；20 個檔案依賴 program、device、experiment 或 resources。因此不能把負責裝置組合的 `simulators` 一併視為封閉的數值套件。

## 什麼留在模擬器

使用者在「`SingleFluxoniumModel` 留作元件」和「隨裝置模型移到使用方」之間選前者。它只收物理參數，不綁裝置佈局或接線，和具體的 FTF 組合不是同一層。子模塊範圍的另兩個備選原文，本文沒有記；原始討論工作檔未入庫。固定場景不用 import lab 的理由另見 [Lab 依賴討論](2026-11-14-lab-dependency-boundary.md)。封閉檢查沿用 [ADR-0080 的 datafile 獨立性](../adr/0080-datafile-generic-container.md#獨立性)的 contract 形式。

發佈名稱、版本、模型環境和 prediction 工具是否一起拆出，當時仍留在[獨立 package 草稿](../adr/draft/simulator-standalone-package.md#尚未決定)，不是這次搬遷的範圍。

## 後記（2026-11-17）

在 `c927e635e` 核對到 `simulate-closed` 已在 integration 生效，共用型別原樣移到 `simulate.boundary`，與當時 main 原檔逐 byte 相同。該 commit 尚未合入 main；[封閉搬遷順序](2026-11-17-simulate-closure-expand-order.md)說明為什麼先改 import 才搬定義。
