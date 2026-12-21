**讀者：** framework-dev。維護 Measure 的歷史成果索引、瀏覽器與載入分析的接縫。

# Measure 歷史成果

## Results index

[`scan_results`](services/results_index.py) 可用明填的單段 entry 名稱限制範圍。掃描只讀 `Database/<entry>/runs/`，不開 `result` 或 ledger。歷史身分、角色和開始時間取 `data.h5` metadata；沒有可讀 metadata 也列出圖與 analysis，缺欄留空，不套用目前的 RunMetadata schema。Cfg JSON 直接讀，不查 catalog 或驗實驗 schema；cfg／analysis 搜尋涵蓋未出現在 roles 的 tone 名稱。

`datafile.read_docs` 同一次開檔讀 metadata 和 cfg，壞一份不遮住另一份。檔案錯誤留在 `ResultRun.issues`；無法列舉的項目記入 `ResultsIndex.issues`，不捏造 run。進度計入空目錄和有診斷的 entry，不計普通檔或不存在的指定名稱。

瀏覽器用 `Controller.watch_results_index` 訂閱逐 Database entry 的背景交付；RPC 用 `Controller.query_results` 取得一次新掃描，不取瀏覽器的部分快照。背景索引不取 handle 或硬體 lease。關閉 Controller 時停止並 drain 掃描；合作取消在每個 run 之間檢查，不中斷已開始的檔案 I/O。

`ResultsIndex` 固定已解析的 Database 實體根。讀文件、圖、縮圖 stat 或取得 Open 路徑前重驗根與 run 邊界。只接受索引的 run key 與確切成員，不跟隨越界 symlink。根改指或不再是目錄時拒用舊索引，不自動改綁。`checked_data_path` 只查精確路徑，不讀檔或做 Load admission。索引不建檔、不加鎖、不改作用中 entry。

[`build_comparison`](services/results_comparison.py) 將保存的 summary JSON 投影為逐 run 比較。身分四欄後按釘選和 JSON 順序合併葉節點路徑；物件 list 以索引列出，parameters 不進表。讀檔交回 `ResultsIndex`，不重新分析或換算單位。瀏覽和 Load 的接縫見 [Qt Results browser](#results-browser)，架構理由見 [ADR-0092〈Results browser 唯讀檢視〉](../../../../../docs/adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)。

## Results browser

瀏覽器是獨立視窗，先顯示，再用 [Results index](#results-index) 的逐 entry 交付更新搜尋、篩選及狀態列。隱藏再開保留索引和已交付內容。正常 shutdown 先取消並 drain 掃描，再卸下畫面訂閱。不可索引項目在篩選器旁的 Cannot index tooltip 顯示 entry、路徑和原因，不擋健康結果。Identity 的 `entry` 是 Database 資料夾名，不是歷史 entry；原始歷史身分看 Metadata。Identity 的 `point` 留空值；樹與 Comparison 欄首把同一空值顯示為 `Global / unknown`，不假設是 Global。為何先開窗、不從 ledger 補值，以及何時才查 catalog，見 [ADR-0092〈Results browser 唯讀檢視〉](../../../../../docs/adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)。

導覽樹在每個 entry 下可依 experiment → point → run 或 point → experiment → run 分組，兩種順序共用焦點歷史，名稱相同也不跨 entry 合併。群組顯示每 run 一張代表圖；進 run 後可垂直捲動所有 saved PNG，沒有圖的 run 仍可選。點群組圖進該 run 並選圖；在 run 內點圖會改選並開 lightbox。覆蓋層攔住底下的點擊；圖等比置中。Caption 顯示 short Run ID 和檔名；Esc 或點圖外關閉，隱藏瀏覽器也關閉。[`ResultsGallery`](ui/results_gallery.py) 先重驗索引路徑，再比對檔案身分、大小與時間。失敗顯示檔名和錯誤，不能點圖。

圖的快顯選單可複製路徑／影像或釘選 run；樹上的 run 可釘選或開到分析 tab。Comparison 以 run 為欄，分兩區列出已存 summary 葉與 PNG，缺圖用 `—`。點圖格後先重驗該 run 和確切 PNG。成功開同一 lightbox，不需切換 Gallery；失敗回報錯誤，不刷新原 grid。Details 樹縮短深層／長值的預覽，Copy JSON 保留完整選段；日期篩選用 UTC。

Load into analysis tab 才查 catalog。它將索引核對的原生路徑交給標準 Load，成功切到歷史 tab 並帶到前景，失敗留在瀏覽器右側。兩個畫面保留 `analysis_source_issue` 診斷位置，不混入採集摘要；現行 [`LoadService`](services/load.py) 的成功回覆不填此欄。不觸發新量測或 Analyze。Database 根不再指向原來源時，Open 不送 Load，提示重啟 Measure。
