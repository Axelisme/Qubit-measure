# Flux-dependence analysis

**讀者：** framework-dev、operator、agent。開啟本機能譜分析 GUI，或從腳本使用同一套 predictor 匯出。

## Quick start

在 repo 根目錄啟動本機 GUI。它不開啟控制 socket。

```bash
python -m apps.fluxdep
```

不必開 entry。在 Spectra 載入 HDF5，依[分析步驟](#譜集合與分析步驟)對齊、採點與搜尋。在 Fit → Search 填 **Predictor:**，按 **Export** [寫出結果](#entry-and-export)。

腳本可用同一個匯出器，不必啟動 GUI 或使用 MCP，見 [ADR-0075](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。將選定的路徑、GHz 的 fit 參數及所有譜依目前的排列順序傳入：

```python
from pathlib import Path

from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit
from zcu_tools.resources.fluxdep_session_file import load_fluxdep_session

work = load_fluxdep_session("work.h5")
if work.fit is None:
    raise ValueError("Search and save a fit before exporting")
receipt = export_fluxdep_fit(Path("Q1.json"), work.fit.params, work.spectrums)
```

## Learn

### 譜集合與分析步驟

Fluxdep 用一個可反覆處理的譜集合接續 [Notebook 的能譜分析流程](../../../../../notebook_md/analysis/fluxdep_fit.md)。它是獨立於 Measure 的可選工具，不使用量測 session、平行 Run tabs、SoC、live device、reps 或 sweep。GUI 只在預先計算的資料庫中搜尋，不執行 Notebook 的 SciPy `fit_spectrum`。

| 階段 | 操作與產物 |
| --- | --- |
| J1 資料可用性 | 在 Spectra 載入並預覽 OneTone 或 TwoTone HDF5。 |
| J2 對齊 | 在 Spectra → Align 拖線，或在 **Half:**、**Integer:** 輸入儀器原生值後按 Enter。拖曳中兩格跟著預覽，放開才提交。Enter 允許線靠得很近，但兩線不能重合；不合法的輸入保留在紅框內。也可在 **Alignment source:** 選一張獨立的已對齊譜。沒有對齊結果時，第一次打開就發布初始對齊。拖曳放開、Enter、Swap Lines、Auto Align 或 Undo 改線時，立即發布並將來源切回 **None**。勾選 **Flux jump before this spectrum** 立即標記這張譜和目前順序的前一張之間有 flux jump，不改對齊、來源、選區或 fit，也不占 Undo。首張譜沒有前一張，因此停用勾選框；重排或移除譜後，新的首張保留原勾選值，但該值沒有作用。標記會寫入分析工作檔。 |
| J3 採樣 | 在 Spectra → Sample，OneTone 第一次打開就發布預設門檻的峰。拖曳 Threshold 時只預覽，放開時提交；鍵盤改值或 Undo 則立即提交；TwoTone 第一次開啟和每次改點的提交都在背景偵測，算完就發布。不必先對齊。 |
| J6 剔除 | 在 Fit → Filter 打開跨譜 Selector。對有點且還沒有遮罩的譜先發布全選。Min distance 用百分比顯示。拖曳 0–10% 的滑桿時只預覽，放開才提交。可在數字框輸入更大的值，按 Enter 或離開欄位即提交。放開筆刷、整譜選取或擦除、Undo 都立即提交。每張有點的譜完成 Filter 後才解鎖搜尋輸入與 Search 按鈕。 |
| J4 躍遷假設與搜尋 | 在 Fit → Search 指定資料庫、參數範圍及 transitions，以採樣及篩選的點搜尋 EJ／EC／EL。 |
| J5 驗收 | 在 Fit → Show 看結果疊圖，配合 Search 頁的診斷圖判讀。工具驗證通過不等於物理校準正確。 |

步驟間直接傳資料。可在同一集合累積多張譜、覆做上游步驟、[保存分析工作](#分析工作檔)，並[匯出搜尋結果](#entry-and-export)。

用 Spectra 頁的 **Spectrum** 選單切譜。每張譜顯示順序、名稱、Type、階段及已發布的點數，也會列出被 Filter 排除的點數。有 flux jump 的譜前顯示分隔線。切頁、切譜和改顯示保留 Undo，不會讓 fit 過期。

**Edit…** 開啟[編輯視窗](ui/README.md#編輯譜)。選取清單列只切換視窗內的預覽，不切換主畫面的譜。拖曳或按 ↑ ↓ 調整順序。調過的順序取代載入順序，供 flux jump 分段、Load 的備用 Device 和首次 Save／Export 的預設檔名使用。

編輯視窗的五種動作立即生效，都算未存的變更。調順序、改 Device 或勾選 flux jump 不讓 fit 過期。改 Type 或移除譜會讓 fit 過期。改 Type 清掉點、採點頁狀態與 Align 的 Undo，保留已發布的對齊、跟隨關係與 Filter 選區。主畫面回到結果預覽，不會自動採點。舊 Type 的 Auto Align 結果不能再改對齊。

新載入的譜以來源檔案的絕對 realpath 為身分。不同 run 的 `data.h5` 可以並存，同一路徑重複載入會報錯，經過符號連結也一樣。要重新載入，先在 **Edit…** 按 **Remove**。**Spectrum** 與 J2、Load 的 **Alignment source:** 都顯示「上層目錄/檔名」，滑鼠停在選項上可看完整身分。J3 結果預覽與 J5 過期原因也用顯示名。程式指定譜及錯誤訊息用身分，不用顯示名。

**Alignment source:** 只列已對齊、沒有來源的其他譜。不篩儀器、單位或線距；直接使用來源的數字，不換算。來源改線時，跟隨的譜一起更新。來源改選另一張譜時，跟隨的譜改指同一張，關係不形成鏈。選 **None** 或移除來源時，跟隨的譜保留當下的線。

Spectra／Fit、Align／Sample 與 Filter／Search／Show 切換時沿用已開啟的頁面。隱藏的頁面不接收快捷鍵，也不送出新預覽。點或對齊在 Filter 隱藏時改變，回來才更新一次。Show 也只在可見時重畫，返回時若結果、來源或已套用的顯示設定沒變，就沿用上一張圖。換譜時重建 Align 和 Sample，還原各自在記憶體的視野與設定。

### TwoTone 採點

第一次打開沒有採點結果的譜時，J3 在背景偵測。預設選取整張譜，筆刷模式是 Erase。拖曳立即預覽擦除效果，放開才提交。改偵測參數、改選區或 Undo 後，J3 用提交的參數和選區在背景計算，完成後發布合併點。新提交取代進行中的計算。只調筆刷寬度或模式時，J3 保存工具設定，不重算、不讓 fit 過期。

TwoTone 計算中，Sample 顯示 computing，不能切到 Fit 分頁、切換階段、換譜、開始搜尋或匯出。計算成功發布或失敗後，這些操作恢復。若計算失敗，或 Align、Sample、Filter 無法寫入 State，對應的階段按鈕顯示 unpublished，滑鼠停在按鈕上可看原因。下游繼續使用上一次發布的結果。再次成功發布後，階段列清除錯誤。

譜圖上方的工具列可拖動。右側的 Detection 面板可移到其他邊或浮成獨立視窗。面板有 Signal、Source 1、Source 2、Display 四頁。第一次打開顯示 Display 和 |z| 背景。Signal 和 Display 共用 Mag、|z|、S 的背景選擇；按 V 切換。Source 1 和 Source 2 各自顯示背景與合併前的候選點。Display 顯示合併後的點。來源直方圖可拖曳門檻與灰階上下界。灰階是獨立的顯示設定，不隨門檻或突出度變動。Signal、兩個來源與合併各有 Reset，來源 Reset 也恢復對應背景的預設灰階。底部顯示取點狀態，並提供 Erased area 和 Origin。回到 J3 時保留參數、選區、工具、Undo、分頁、灰階和視野。按 Keys（F1）可查看目前的按鍵與滑鼠手勢。其他控制項見 [Fluxdep UI](ui/README.md#twotone-採點工具)；直接呼叫偵測器的方法見[腳本 J3](../../../analysis/fluxdep/README.md#twotone-自動採點)。

### 領域邊界：不碰 experiment.v2

用 **Add spectrum…** 開啟 Load。**File…** 選單檔。**Folder…** 選資料夾，再用 ◀ ▶ 逐檔預覽。預設略過非掃 flux 的實驗，含舊名 `OneTone/flux` 與 `TwoTone/flux` 在內的 one-tone 與 two-tone 掃 flux 譜都會停下。Native 檔依實驗名預選 **Type**；其他檔沿用上次按 OK 時的 Type。起始目錄沿用上次 Load，首次使用程序工作目錄，不從 entry 推導。

Fluxdep 不 import `experiment.v2`。共用的[原始譜對話框](../analysis_project/README.md#選擇原始光譜)負責開檔、預覽、選變數與軸。`ui.load_dialog.LoadSpectrumDialog` 加入 Type 和 **Alignment source:**。有來源時預覽畫出它的兩條線，載入的譜立即對齊並跟隨。選 **None** 則載入未對齊的譜。載入後一律打開 Align，讓操作者目視檢查兩條線。打開已對齊的譜不重新發布，也不啟動採點。Labber 由 `analysis.fluxdep.native.project_labber_spectrum` 投影，單位保存為 `native`。若 Labber 預覽軸向對調，按 **Axis: X=Flux, Y=Frequency** 切換為 **Axis: X=Frequency, Y=Flux**，不覆蓋 native 的選擇。

Native 與 Labber 的預覽和載入都用 [`drop_nan_traces`](../../../analysis/fluxdep/README.md#j1-read-and-project-the-spectrum) 保留量測完整的 trace。無法載入時，對話框顯示原因並停用 **OK**。Labber 換軸後用新選定的儀器軸重新判斷。

Native 與 Labber 都可在 **Device** 欄輸入任意非空名稱，前後空白會去除。選單按目前的譜順序列出集合中的儀器名稱，再加檔案 snapshot 裡有有限數值的儀器，不重複。每次換檔預選 lab 從該檔讀到的掃描儀器名；沒記錄就用目前最後一張譜的儀器名，集合為空時用 `unnamed_device`。Load 不對照 component 的儀器名稱或單位。

`LoadService` 用 `experiment.native_persistence.device_snapshot_from_container` 從同一個 `Container` 讀 snapshot，不需完整的 `RunMetadata`。`device.snapshot_numeric_values` 保存所有有限的數值型儀器，略過布林、文字和其他非數值項。數值項的單位欄無效時，錯誤會指名儀器。未記錄的 snapshot 保留 `None`，已記錄但沒有數值的 snapshot 保留空 mapping。

### 分析工作檔

用 **Save…** 保存 v3。第一次 Save 用第一張譜的來源檔名加 `_fluxdep.hdf5`，不含來源副檔名。來源是 `data.h5` 時改用它所在的目錄名；沒有譜時留空。之後以最近一次成功 Open 或 Save 的檔案為預設。要覆寫須確認，寫入失敗會保留原檔。

用 **Open…** 開啟 GUI 或 Notebook 保存的 [spectrums v3](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md)。驗證通過後才取代整份分析。不再讀原始譜檔；來源路徑只用於識別。尚未對齊的譜仍可存已發布的原生點。J2 跟隨譜保留檔內的線、帶號 period 與來源關係，直到來源再次提交對齊才同步。已採點但零點，和從未採點，開回來仍是不同狀態。

有未存的分析變更時，Open 和關窗都先問 **Save**、**Don't save** 或 **Cancel**。只有 Open 或 Save 成功才更新預設路徑、清除未存狀態。Don't save 不寫檔，Cancel 留在目前的工作。切頁、顯示和筆刷設定本身不算變更；首次開頁若發布了原本缺少的採點或選區，則算未存。

開頁沿用已發布的 picker 與 Filter 選區；新的編輯才更新結果。Undo、縮放和筆刷回到初值。部分原始格點無法畫出時，畫面會標出限制。譜預覽仍可查看已存點，未編輯的峰和選區不會在重存時消失。

`services.session.SessionService` 轉換 GUI 的分析狀態，HDF5 由 `resources.fluxdep_session_file` 處理。Open 不在讀檔時升級舊檔。v2 或未標版的工作檔須先[離線預覽及升級](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md#離線升級)。

### 搜尋、版本與繪圖

J4 的 Transitions 預設只填 Direct。資料庫與篩選後的點就緒時，`sample_f` 和 `r_f` 留空也能按 Search。加入 Mirror 時須填 `sample_f`，加入 Red 或 Blue sideband 時須填 `r_f`。

Save 保存最近有效的 J4 表單設定，不用先 Search，也不清掉已有的 fit。Open 保留資料庫路徑、bounds、transitions 和需要的頻率。搜尋界限還原時不捨入，改其他欄位也不改界限。即使資料庫不在這台電腦，仍可開檔與查看 fit；按 Search 時才檢查該路徑。

`gui.app.fluxdep.database.read_fluxdep_database_info` 讀 search HDF5 的 ranges、參數表與 energies 維度。它不讀 energy values，也不建 search cache。這是 app 專用的 metadata reader，不是通用 datafile 容器，見 [ADR-0080](../../../../../docs/adr/0080-datafile-generic-container.md)。

[`FluxDepState`](state.py) 分開保存對齊與原生採點。重做對齊只更新原始譜的 flux 軸，不改採點。重做採點或對齊都不改 `SpectrumEntry.region_mask`；移除光譜才丟掉它。Filter 與 Search 用當下的對齊換算點的 flux。v3 保存每張譜的原生點，也保存上一次發布的 Search 實際收到的 flux／GHz 點雲。任一張有點的譜未對齊時，Filter 階段、搜尋輸入與 Search 按鈕都鎖住。

同一視窗內，重新發布對齊、採點或篩選會讓現有 fit 顯示過期原因。Show 仍用當次搜尋的點與背景。`Controller.set_search_settings` 更新可保存的表單，不改現有 fit；按 Search 通過參數檢查後，`Controller.set_fit_params` 才替換搜尋輸入並清除上次 fit。`analysis.fluxdep.search.ParamBounds` 為 `EJ`、`EC`、`EL` 各提供一組 GHz 上下限。

Open 還原 EJ／EC／EL 和品質摘要，不還原過期標籤或逐點診斷。Show 疊加模型與目前的譜和選點，不把目前的點標成原搜尋的歸屬或殘差。重新 Search 才會產生新的診斷圖。

`controller.Controller.search` 的 [`FluxDepSearchOwner`](search.py) 管理同時只跑一個搜尋、版本依賴與終局。Hide 或 detach 不取消搜尋。重新 activate 時，畫面讀取 owner snapshot。

`services.viz.render_fit_result` 為 Show 頁接好模型曲線的輸入。模型曲線只在 Show 頁顯示；Filter 打開就進入選區編輯，不顯示唯讀圖。`fit_backgrounds`、`derive_fit_auto_limits`、`format_stale_reasons` 也是 state 轉接。背景與模型線共用 [`plotting.fluxdep.fit`](../../../plotting/fluxdep/README.md) 的 `plot_spectrum_backgrounds` 和 `plot_model_lines`，不依賴 lab 的 live 圖工具。能譜計算由 `analysis.fluxdep.models.fit_model_energies` 負責。[搜尋 kernel](../../../analysis/fluxdep/README.md) 只回數值。`plotting.fluxdep.make_search_diagnostic_figure` 產生原生 Agg Figure，GUI 透過與 Measure 共用的 `gui.plotting` 呈現。診斷圖失敗另報警告，搜尋結果仍可用和匯出。

### Entry and export

**Predictor:** 欄位起初留空。按 **Browse…** 時，空白欄位從程序工作目錄開始，並用第一張譜的來源檔名預填，例如 `coil_predictor.json`。來源是 `data.h5` 時取它所在的目錄名。已有路徑則沿用欄裡的位置與檔名。Predictor 和 Entry 都接受 `~`，Browse 也以展開後的位置為起點。從 Predictor 的 Browse 選到既有檔或連結時先確認；直接填路徑不另外詢問。Dispersive 可直接選取寫出的路徑。要在 Measure 使用時，將 predictor 寫進該 entry 的 `predictors/`。

**Entry:** 和 **Qubit:** 都可留空，只寫 predictor。要更新 global，選擇既有 entry 目錄本身，再選 fluxonium。只有有效的 `qubit` alias 會預選；如果只填一欄，Export 停用並說明原因。Entry 不合法時在欄旁顯示錯誤。Entry 第一次 Browse 也從程序工作目錄開始。三個欄位只在本次 GUI 內保留，Open 另一份工作不會清除，也不會寫進工作檔。

有 predictor 路徑、有 fit、至少一張譜已對齊，且寫回欄位有效或皆空時即可匯出。搜尋輸入鎖住或 fit 過期不影響 Export；搜尋中或 J3 正在計算時不能匯出。EJ／EC／EL 取現有的 fit，flux frame 取當前 J2 的對齊線、快照與 flux jump，不看 J6 的點或遮罩。譜按目前的 Spectrum 順序分段。未對齊的譜也可切段，但不參與推導。

Export 顯示 predictor offset、各儀器的 signed period 和單位、譜數及推導警告。寫回時另顯示元件、每個 period 的新舊值和 planner 警告。匯出重讀 global，拒絕已刪除或改了 kind 的元件。寫回只更新已宣告的 EJ／EC／EL 與 periods，不改 offset、不寫 ledger。所有驗證先於寫入。兩檔分開寫；global 成功後若 predictor I/O 失敗，訊息提醒 global 已更新，修正後可再 Export。參見 [Predictor v2](../../../../../docs/storage-format-history/predictor-v2.md) 與 [ADR-0082](../../../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)。

### Architecture and owners

[`app.py`](app.py) 的 `FluxDepGuiBehavior(lab, simulation_root)` 組裝 Controller 與 MainWindow。組合根 [`apps.fluxdep`](../../../../../apps/fluxdep.py) 傳入 repo 的 `Database/simulation` 作為預設搜尋資料庫目錄，不接收 entry 選項。[`lab.FluxDepGuiLab`](lab.py) 提供元件註冊、匯出 planner、`fluxdep_experiment_types` 和 `recorded_flux_device`。名稱對照決定 Load 的 Skip 名單與 Type 預選；讀法提供 Device 預選。Framework 不 import lab。`scripts/app/run_fluxdep_gui.py` 只委派 `main(argv)`，見 [ADR-0064](../../../../../docs/adr/0064-process-startup.md)。

[`MainWindow`](ui/main_window.py) 把使用者操作交給 [`Controller`](controller.py)。[Services](services/) 是同步、Qt-free 且可獨立呼叫的 state 轉接，不發 bus 事件。純運算共用 `analysis.fluxdep` 與 `analysis.spectrum`。Controller 持有此 app 的 State、services 和 event bus，協調 State 更新後再送事件。[`event_bus.py`](event_bus.py) 定義本 app 的 payload，經 `gui.event_bus.BaseEventBus` 訂閱各 `BasePayload` 子型別。不共用 Measure 的 state、版本或背景工作。

所有 State 寫入都在 Qt 主執行緒。Worker 只經 owner loop 交付計算結果。TwoTone preview completion 只更新呈現，不改 Session 或譜中已提交的採點。定線、選點及結果預覽的[互動 widget](ui/interactive/)各有 canvas。

[`interactive.FluxDepInteractiveOwner`](interactive.py) 為每張譜保留 Align、OneTone 與 TwoTone context，整個集合共用一個 Filter context。這些頁只在缺結果時發布初值。編輯提交後，owner 經 Controller 寫入 State。Align、Filter 和 TwoTone 比對已發布的值，沒有改變就不重新發布。Align 改線時以獨立對齊發布。改選來源即使線相同也發布，重選目前的來源不發布。State 一次提交對齊和跟隨關係，讓每張受影響譜的版本前進。來源從外部改線時，跟隨譜的 Align session 接收新值並清空 Undo。兩個採點頁把原生點和頁面狀態一起寫入 `SpectrumEntry.onetone_state` 或 `SpectrumEntry.twotone_state`。切頁不關閉 Session。改 Type 捨棄該譜的 Align 與 Sample Session 和 TwoTone 偵測快取，避免沿用舊 Type 的 Undo 與計算結果。

`publication_status.py` 定義階段的發布狀態，並替 owner 記錄同步寫入失敗的原因。畫面從 `FluxDepInteractiveOwner.page_status` 讀狀態。

Filter 繪圖與筆刷讀取當下的點、對齊和原始格點，不快取點雲。若外部寫入與 Session 分歧，下次 J6 提交以 Session 為準。移除光譜會丟掉該譜的 context 和顯示設定。若 Filter session 有該譜的遮罩，一併丟掉遮罩並清掉 Filter 的 Undo，避免還原同名譜的舊遮罩。MainWindow 首次進入 Fit 頁才建立 [AnalyzePanelWidget](ui/analyze_panel.py)。Open 或關窗會釋放保留的 editor。移除譜會釋放該譜的 editor 與持有它底圖的 Filter editor。替換 J3 或 J6 editor 只解除預覽回呼，不等待背景工作。

### 關窗

關窗先處理未存變更。J3 正等待發布採點時不能存，可選 Cancel 回去等待，也可選 Don't save 繼續關窗。確認關窗後，程式才停用編輯、停止接收新的背景工作，並要求進行中的搜尋取消。狀態列顯示正在等待。J3 採點與預覽、J6 Filter 預覽和資料庫搜尋合計最多等 5 秒。沒有背景工作，或全部工作在期限內結束，視窗直接關閉。

逾時會保留視窗與圖，並提示「再等一下」或「強制關閉」。再等一次有新的 5 秒期限。強制關閉會捨棄尚未交付的結果，釋放畫面與 owner 並寫完 log。若仍有工作，程式不等它跑完，直接用 Qt 事件迴圈的退出碼結束。見 [ADR-0066](../../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。

### 中性模組的依賴

依 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)，`zcu_tools.gui.app.fluxdep.core` 是單一模組，由 `.importlinter` 的 `fluxdep-core-no-gui` 檢查。它不 import Qt binding、GUI state、session、widgets、remote、GUI plotting、GUI 錯誤型別 `gui.expected_error`，或同 app 的其他模組，包括 controller 與 UI。它使用 `analysis.fluxdep` 推導 frame，交給 `resources.predictor_file` 驗證及存檔。

## Reference

### `FitExportReceipt`

[`export_fluxdep_fit`](#export_fluxdep_fit) 完成寫入後回傳收據：

| 欄位 | 意義 |
| --- | --- |
| `savepath` | 寫入的 predictor 路徑（`Path`）。 |
| `params` | `(EJ, EC, EL)`，單位 GHz。 |
| `frame` | 零輸出 offset 及各儀器的 signed period 與單位。 |
| `spectrums` | 用於推導的各譜身分，沿用傳入順序。 |
| `component` | 寫回的元件名稱，沒有寫回目標時為 `None`。 |
| `period_changes` | 儀器對應 `(舊值或 None, 新值)`；沒有寫回時為空。 |
| `warnings` | Frame 推導與選填 planner 的警告。 |

### `export_fluxdep_fit`

`gui.app.fluxdep.core.export_fluxdep_fit(predictor_path, params, spectrums, *, target=None, planner=None)` 寫入 [v2 predictor](#entry-and-export) 並回傳 `FitExportReceipt`。路徑的上層須存在。傳入 GHz 的三個能量參數與按預期分段順序排列的完整 `Mapping[str, FluxdepSpectrum]`。傳 `ExportTarget` 時必須同時提供 planner。函式先驗證，再各自提交 global 與 predictor。

### `Controller.export_params`

`Controller.export_params(predictor_path: str, target: ExportTarget | None = None) -> FitExportReceipt` 檢查 fit、對齊與背景計算的狀態，從目前的工作投影完整譜集合，再呼叫共用匯出器。沒有 fit 或對齊譜，或背景工作未完成時以 `FailedPreconditionError` 回報。

### `spectrum_result_from_entry`

`gui.app.fluxdep.state.spectrum_result_from_entry(entry: SpectrumEntry) -> SpectrumResult` 供結果疊圖使用。它由 half 與 signed period 產生 affine mapping，從原生點重算 flux，其他譜和點的陣列不複製。已記錄的空 snapshot 保留，未記錄的 snapshot 省略。
