---
date: 2026-11-21
status: superseded
superseded_by:
  - 2026-11-21-simulator-core-time.md
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - 2026-11-15-simulator-test-measurement-layering.md
basis:
  repo_commit: 666eb48ac584d73141e232610cc67485b7e1eef3
  external_sources: none
---

# 實驗 Run 牆鐘工具（判定指標已更正）

## 結論

2026-11-21，使用者同意把量測工具入庫，只量、不當測試或 gate，kernel 比較仍只量 `Engine.evolve`。Designer 起初把三分鐘的指標記作整個 Run 牆鐘，照此設計首版。使用者同日澄清，他說的是模擬器本體的速度。後來的定案仍跑完整 Run，但從中另讀[編譯、演化、讀出與 raw materialize 的核心耗時](2026-11-21-simulator-core-time.md)作判定，Run 牆鐘只留作診斷。

## 為何做一支入庫工具

成對工具只計 `Engine.evolve`；它不含編譯、讀出和 Controller 交付結果的等待，不能用來估整段等待。11-20 的非排他離線診斷在 FTF heralded conditional-phase 跑四組：512／1536 reps 各跑一個和兩個 CZ gate，每組掃 5798.8／5801.2 MHz、四個 spectator／projection 組合，共八個座標。每組 Run 階段合計約 168–211 秒，其中 `Engine.evolve` 合計約 47–53 秒。當時用一個 worker、`time_scale=0`、不暖機，每組各開新快取。這是定位差值，不是正式比較；報告未入庫，本文沒有記該診斷的精確 checkout，首版工具的基準則是 `666eb48ac`。

只留 scratch 腳本會讓每次新增實驗或調整模擬器都得重組輸入，難以同樣方式重測。Designer 代裁使用 offscreen Qt 的 `Controller(view=None)`，沿用原 Open、Form 與 Run，透過 lab assembly 取得元件與實驗註冊，透過公開 board builder 組裝。工具自持 FTF 設定、board profile 和校準 point；直接讀可變 lab FTF 設定或 caller project，會讓輸入隨它們變動。另開不用 Qt 的接縫只有一處會用，還須重新證明有走到真正的 Run 路徑。

當時沒有手寫 cfg 或複製實驗核心 pulse，因為首版量測把表單和 Run 的成本也算進去。更正指標後，這不再是理由。後續比較指出凍結或重播會多出資料格式、維護和擴充成本，使用者最後仍選擇[由原 Run 讀核心計時](2026-11-21-simulator-core-time.md)。首版只證明一個 adapter 從 Open 跑到報表，沒有全量覆蓋、覆寫或 family 選擇。校準輸入取自 11-20 FTF CZ 模擬校準，工作檔未入庫。

[Tools README〈實驗 Run 牆鐘〉](../../tools/README.md#實驗-run-牆鐘)列現行用法；組裝分工與完整 Run 的限定例外分別見 [ADR-0072〈使用者空間的依賴原則〉](../adr/0072-module-boundaries.md)及 [ADR-0078〈模擬器的測試與量測分層，不做 e2e〉](../adr/0078-evolution-module-boundary.md)。
