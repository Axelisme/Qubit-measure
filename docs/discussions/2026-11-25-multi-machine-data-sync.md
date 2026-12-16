---
date: 2026-11-25
status: superseded
superseded_by: 2026-11-27-native-rclone-labdata.md
related: []
basis:
  repo: 97a062904dcb156ef8daba6228a55adf9e6b8fa3
  external: null
---

# 多台電腦使用同構資料樹

## 結論

使用者 2026-11-25 選雲端根與彙整機沿用相同的 `<prefix>/{result,Database}`，每個來源是一個 project root。原先考慮固定按主機名、再按使用者或 repo 名分層；使用者改選任意相對 prefix，可含使用者、主機或環境，也可省掉一層。量測端仍可用 checkout 裡的資料；當時 push 只讀該 checkout，寫到設定的目的地，外來資料的分析留在彙整機。新工具取代逐 entry 複製的 `scripts/transfer_results.py` 與 `scripts/transfer_database.py`。使用者把時程提前到週一前，因為報告除模擬外會用真資料；本機資料根可用預設 `QubitData`，但不必在 home；使用者要該主機用 `../QubitData`。

後來保留同構樹，改由 checkout 連到實體 LabData，推拉都可明確選同一 prefix，`push` 不再限設定時的來源。先有[逐檔基準的雙向方案](2026-11-25-bidirectional-labdata-sync.md)，後由[11 月 27 日的 rclone 原生命令方案](2026-11-27-native-rclone-labdata.md)取代當時的傳輸設計。操作請看[資料同步指南](../data-sync.md)。

## 為什麼不在彙整機平鋪

使用者說彙整機只做分析和模擬，真量測從遠端拿，本機 checkout 的 Database 也不採正式布局；人與電腦間可安排不同的 entry 名。當時雲端要依來源分層，而兩支舊工具各選一個雲端父目錄，只傳其下的 entry 資料夾，會漏舊 Labber 日期樹、非 entry 資料夾及 `Database/` 根下的檔。若本機仍平鋪，兩端要轉換路徑，破壞簡單同步。

同構方案沿用 launcher 可分開指定程式 checkout 和資料根的能力，不必改 GUI。代價是同一個 GUI 不會列出所有來源；Notebook 要綁 entry 或選檔。雲端分層、本機平鋪加 manifest 能讓一個 GUI 列出所有標準 entry，但每次下載、改名和上傳都要維護來源對照。禁上傳也擋不了本地 Save：它以目前資料根與 Run 的 entry 名決定位置，不看 Load 檔的位置，因此會寫本地副本，也可能改到 ledger。

- 雲端共用平鋪時，不同 entry 名可避免路徑碰撞，卻擋不住非擁有者寫回；`copy --update` 比整檔，不合併各自追加的 ledger。按 `<根>/<entry>/{result,Database}` 打包能一次看同一 entry 的檔案，卻會改舊布局，把 Result 改名和 Database 位置綁在一起。
- 唯讀 mount 仍需連網讀 HDF5；Syncthing 要維護方向和常駐程序；沿用舊 CLI 每來源要設定兩次，也漏根下檔案。
- 固定 repo 名會撞同名 clone，改名又會換路徑；穩定主機 ID 可保住改名前的身分，但要維護登記、別名和交接。當時改由使用者選 prefix，不增來源清冊。

## 當時接受的邊界

Prefix 不是權限控制，兩 checkout 選同一路徑仍可能覆寫。換 prefix 要留舊路徑和帳號以供交接，舊資料不搬。當時靠時間的 `--update` 受時鐘偏差影響；本地分析檔較新時 pull 會保留，但同名雲端檔變得更新後仍可覆寫。不承諾多寫者一致性，也不代管權限及配額。後續具名 push 可明確回傳外來資料，舊版單一 prefix 的 `push`／`pull --force` 改用 `copy --ignore-times`，不因同名檔的大小和時間相同而略過，也不刪目的端獨有檔案。這不是現行的 `bisync --force`。

現行 [ADR-0063 的 Save 目的地規則](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)區分 Database 路徑與 entry 身分。來源用各自的 project root 分開，只複製既有路徑，不新增格式或改舊 Labber 檔；原調查與比較未入庫。
