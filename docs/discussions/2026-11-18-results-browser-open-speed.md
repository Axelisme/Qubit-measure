---
date: 2026-11-18
status: active
superseded_by: null
related:
  - ../adr/0066-operation-lifecycle.md
  - ../adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視
  - ../../lib/zcu_tools/gui/app/measure/services/results_index.py
  - ../../lib/zcu_tools/gui/app/measure/services/results_index_owner.py
basis:
  repo_commit: 9a09218c725426f435da63a2707c9a4add9bf84d
  verification_base: 1ae2449966675122bc7a6b896247b691e248e7dd
  external_sources: none
---

# Results Browser 開窗與背景索引

## 結論

使用者 2026-11-18 裁定去除重複掃描工作並改在背景建立索引，不略過 `legacy-Axel.bak`，cfg 搜尋也不延後。這項工作另案處理，由當時的 agent 和 designer 負責。首次開窗先顯示視窗，再逐個 Database entry 交付可搜尋、可開啟的結果；關窗只隱藏，同一 app 程序重開沿用本次索引。

Designer 同日代裁由 app 管背景掃描，不把它註冊為 operation。使用者 2026-11-19 追認這個關窗邊界。現行[唯讀視窗與背景索引規則](../adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)區分重開視窗、RPC 查詢和按 Open。

## 為什麼改背景索引

按使用者 2026-11-18 的工作區報告，實驗室首次開窗兩次都約 32 秒。同步索引 23 個 entry、5,948 筆 run 約 31 秒，畫面與縮圖約 1.4 秒。讀 metadata 與 cfg 約 15.8 秒，約 5.5 萬次路徑解析花 11.0 秒。`legacy-Axel.bak` 的 1,661 筆 run 約 8.2 秒，但不能只因名稱略過，也不能把 cfg 搜尋挪到之後。

只去掉重工仍會阻塞 Qt owner thread；持久快取另需跨次啟動的失效規則。背景方案一次開啟 native container 讀兩份文件，沿用 datafile 驗證；某份失敗不遮住另一份。掃描重用文字路徑前綴，不沿用舊的檔案系統檢查結果。連結與 junction 仍走範圍檢查，檢查到開檔間的競態仍在。

App owner 借用 executor 和 owner scheduler 交付每個 entry，沿用 [ADR-0066〈Shutdown 與 device 資源〉](../adr/0066-operation-lifecycle.md#shutdown-與-device-資源)的 owner delivery、合作取消與 drain。另一案由 OperationRunner 的 handle 接既有取消和關窗確認。唯讀掃描就會單獨觸發「Operations in progress」，但沒有成果待保存。由 app 收尾已有 file watcher 先例；取消要在各 run 之間檢查，否則單一 entry 可能超過 5 秒 drain。當時不改 Open admission、縮圖解碼或 RPC wire。

## 離線驗收與未驗部分

首輪在同 CPU slot 各跑三次，使用 23 個合成 entry、5,948 筆 run、5,850 個 HDF5。未插樁的掃描中位數從 8.516 秒降到 4.069 秒，唯讀投影相同。另插樁讀取 cfg dataset 與解碼 JSON，5,850 次分別共 0.648 秒、0.616 秒，未從總時間扣除。這輪的 placeholder PNG 不用於開窗驗收。

正式配對以 main `1ae244996` 為基線，同一合成工作區、同一 CPU slot 各三次。23 個 entry、5,948 筆 run 中，98 筆沒有 HDF5，1,661 筆在 legacy entry。無 UI 掃描中位數由 17.865 降至 8.186 秒，為基線 45.82%；開窗到首次 Paint 由 16.519 秒降至 0.040 秒。Designer 代裁以無 UI 完整掃描判 50% 門檻，以 offscreen Qt 的首次 Paint 判 2 秒門檻，不把它當實體螢幕延遲。開窗當次掃描、畫面渲染與縮圖同跑，掃描耗時為基線的 53.64%，只記錄。

以下兩個測試驗行為，不重現效能數字。取消接縫用[大 entry 的讀取阻塞案例](../../tests/gui/app/measure/services/test_results_index_shutdown.py)檢查不再掃後續 run，不按秒數斷言。[合成元件情境](../../tests/gui/app/measure/ui/test_results_browser_progress.py)核對頁面逐批進展及主窗關閉。

合成工作區無法代表實驗室的檔案系統速度、HDF5 內容或圖檔大小。實驗室前後對照由使用者安排。原始工作檔未入庫。
