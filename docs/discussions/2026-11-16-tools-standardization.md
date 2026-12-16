---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0068-remote-transport.md
  - ../../tools/README.md
basis:
  repo: cb6acb0c94b1a6b4f314cc9ae1e18df014d9b500
  external: none
---

# Tools 標準化：補工具缺口，不搬目錄、不加硬閘

## 結論

2026-11-16，designer 依使用者授權代裁，留待使用者追問。當時先補品質工具的 help、argv、錯誤處理與 docstring，在 gate 加只報告的 `docstring N`，也把 CLI 規則寫入 README。不搬目錄，不加硬閘。Pareto 的拆分與超長檔案處置交給當時已核可的模擬器分層工作，不算在本次落地。

開發工具和使用者入口的分界見 [ADR-0068〈分層與連線〉](../adr/0068-remote-transport.md#分層與連線)；工具類別、`argv` 和 `-h` 契約見 [tools README](../../tools/README.md)。交付前何時跑 gate 見 [CLAUDE.md〈完成前驗證〉](../../CLAUDE.md#5-完成前驗證)。

## 先例與立場

使用者在 11 月 12 日要求有助開發的工具入庫，11 月 14 日要求入庫工具兼顧好用、好讀與通用。以 benchmark 為例，工具可以只服務模擬器，不必跨領域，但不能綁死單一家族或場景。此次也沒放寬 tools 不假定 lab 欄位名、實驗名或 cfg 形狀的邊界。

## 為什麼補缺口，不先搬工具

當時 Ruff 的 D100–D103 在 9 支工具合計命中 50 筆，相關定義最後更動於 9 月 24 或 25 日，早於 10 月 4 日入庫的黑箱條文。條文之後新增的工具沒命中，不能拿舊債證明新規則失效。兩個 Pareto 檔逾 1000 行，主檔曾從 975 增至 1016 行；沒有跨線當次的 ratchet 回執，不能斷言 ratchet 沒跑或失效。Ruff、Pyright、行數與 suppression 檢查本來就涵蓋 tools；當時 ratchet 的 Radon 不掃 tools，import-linter 的 root packages 也沒包含 tools，不能由此說沒有自動檢查。

CLI 有可重現的缺口。`run_heavy -h` 以非零結束，五支沒有 argparse 的 check 收到 `-h` 仍做檢查，其中 `check_pytest_collection` 還會做完整 collection。只有結束碼 0、沒印 usage 不算提供 help。`check_script_awaits` 對不存在的 `--root` 回報零違規，也違背 Fast Fail。README 稱 gate 是日常入口，當時 CLAUDE.md 的完成前驗證卻沒提它；有 caller 的工具也會缺 README 指令，不能把缺文件歸因於沒有 CI 或 caller。

| 考慮過的做法 | 當時的取捨 |
| --- | --- |
| 先記債，不修工具 | 只替 scenarios 補內聚理由並登待辦，改得最少，但 9 支工具的缺口仍在；只為 scenarios 加內聚理由也不能替主檔逃過可拆責任的判斷。 |
| 補介面和文件 | 採用。必要修補之外，只採原追加方案的部分項目，如選項 help、命令與結束碼表、docstring、gate 耗時說明和 `test_doc_relations.py` 的 capability marker。抽 Pareto 結果型別與重組 Pareto 報表不併入。 |
| 只把模擬器工具與資料搬到 `tools/simulator/` | 估計要動約 20 檔，另有約 150 行 import／命令改寫與 600 行文件搬移，還會改測試位置和文件連結，但工具缺口還在。 |
| 分成 quality 與 simulator，各寫 README、共用 receipt、統一 root 選項 | 估計約 55 檔、至少兩個 task；改動命令及路徑契約不值得當這次修補的前置。 |

## 為什麼只報告，不加硬閘

先修現有缺口和寫正向規則；有規則入庫後仍失敗的證據，再提高強度。當時 gate 用 isolated Ruff 統計 tools 的 D100–D103，不改結束碼，也不在比較模式加硬步驟。程式內的規則清單仍是設定；若日後加硬閘，要在 README 說明，不假定 ratchet 的設定 REVIEW 會查到這份清單。

- 不在 gate 立即強制 docstring。50 筆是舊債；清到零後，若黑箱規則入庫後新增的檔案又命中，才有升級依據。也不全樹啟用 D 規則；tools 以外另有 12,844 筆，尚未查明哪些是條文之後的違反。
- 不在 ratchet 把 Radon 擴到 tools。當時沒有對應的失敗類別，分數仍只供閱讀參考。
- 本次才寫下 CLI 收 argv、`-h` 印 usage 並以 0 結束的規則，不立即加自動檢查。若之後新增或改動的 CLI 再失靈，當時的升級方案是枚舉 `tools/*.py` 中有 main 的工具，不用固定名單；缺 argv 就失敗，同一進程呼叫 `main(["-h"])` 檢查 stdout 有 usage，接受回傳 0 或 `SystemExit(0)`。無選項的 check 也不例外。
- 不用 AST 白名單禁止 tools import 測試本體或 `conftest`：沒有工具 import 測試本體的案例，而且保留依賴的前提已被分層方案取代。也不為沒有相應失敗實例的 `check_test_structure` 和 `analyze_routing_telemetry` 加原案約 140 行測試。

## 哪些工作另有歸屬

核可的[模擬器的測試與量測分層](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)取代了原審查保留並記錄 tools 與 tests 依賴的建議。原案也比較過白名單、搬測試支援模組到 tools 或 lib，以及把整組 Pareto 移到 tests。核可方案移除雙向 import，不只改 tools 指向 tests 的邊；兩端透過[凍結數值輸入與參考解交接](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)，此次不另外搬 oracle。

分層工作先從 `family_pareto.py` 抽出有 owner 的結果型別，剩餘確有內聚才寫行數理由；`family_pareto_scenarios.py` 則交給場景 producer 的拆分。這沿用使用者 2026-10-29 的[行數裁決](../code-quality.md#審查裁決)：改一項功能應能只改一個內聚模組，不為降行數硬拆。`check_file_size.py` 不讀 `tolerated(file-size)`，所以註解不是機械豁免，超標數、內聚理由和實際拆出的責任要分開核對。`benchmark_simulator_workloads.py` 與 `family_pareto_settings.py` 的合成 board 值不同，不是複製。沒有合併，因為會破壞 benchmark 版本比較與 Pareto 摘要的可比性；已排退休的 `benchmark_simulator*` 不在本次補標準。

ADR-0068 原先「tools 只放 repo 品質檢查」是 MCP 組合根選址時的附帶說法，不是使用者對 tools 範圍的裁決。使用者已接受 benchmark 和[離線 probe snapshot](2026-11-16-probe-snapshots.md)放在 tools，因此修正 ADR 與 README 的定位句，不搬目錄。CLAUDE.md 的完成前驗證改成跑 `tools/gate.py --base <ref>`，沿用先 import sorting 和 formatter 再檢查，也讓候選的硬閘若日後採用有日常入口。

## 依據

標準化於 main `cb6acb0c9` 落地。2026-11-14 至 11-16 的審查、質疑與裁決工作檔未入庫。
