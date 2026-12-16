# Flux-dependence analysis

**讀者：** framework-dev、operator、agent。開啟本機能譜分析 GUI，或從腳本使用同一套匯出與 component flux context。

## Quick start

在 repo 根目錄啟動本機 GUI。它不開啟控制 socket。

```bash
python -m apps.fluxdep
```

用 **Project…** [選擇既有 entry 與元件](../analysis_project/README.md#fluxonium-元件與分析目標)。也可以在啟動時使用[共用 CLI 選項](../analysis_project/README.md#cli-options)。在 Spectra 載入 HDF5，依[分析步驟](#譜集合與分析步驟)對齊、採點與搜尋。用 **Export params…** [寫入擬合結果](#entry-and-export)。

腳本不啟動 GUI，也不經 MCP，見 [ADR-0075](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。用[分析工具](../../../analysis/fluxdep/README.md)取得對齊後的 `SpectrumResult` 和 GHz 的擬合參數。從 `zcu_tools.gui.app.fluxdep.core` 匯入 [`export_fluxdep_fit`](#export_fluxdep_fit)，傳入既有 `ResultEntry` 與 lab 的 [`ExportPlanner`](#exportplanner) 和 [`ComponentFluxProvider`](#componentfluxprovider)：

```python
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.gui.app.fluxdep.core import (
    ComponentFluxProvider,
    ExportPlanner,
    FitExportReceipt,
    export_fluxdep_fit,
)
from zcu_tools.resources.entry import ResultEntry


def write_fit(
    entry: ResultEntry,
    component: str,
    params: tuple[float, float, float],
    spectrum_name: str,
    aligned: SpectrumResult,
    *,
    planner: ExportPlanner,
    provider: ComponentFluxProvider,
) -> FitExportReceipt:
    return export_fluxdep_fit(
        entry, component, params, spectrum_name, aligned,
        planner=planner, flux_context_provider=provider,
    )
```

## Learn

### 譜集合與分析步驟

Fluxdep 用一個可反覆處理的譜集合接續 [Notebook 的能譜分析流程](../../../../../notebook_md/analysis/fluxdep_fit.md)。它是獨立於 Measure 的可選工具，不使用量測 session、平行 Run tabs、SoC、live device、reps 或 sweep。GUI 只在預先計算的資料庫中搜尋，不執行 Notebook 的 SciPy `fit_spectrum`。

| 階段 | 操作與產物 |
| --- | --- |
| J1 資料可用性 | 在 Spectra 載入並預覽 OneTone 或 TwoTone HDF5。 |
| J2 對齊 | 在 Spectra → Align 拖線，或在 **Half:**、**Integer:** 輸入儀器原生值後按 Enter。拖曳中兩格跟著預覽，放開才提交。Enter 允許線靠得很近，但兩線不能重合；不合法的輸入保留在紅框內。也可在 **Alignment source:** 選一張獨立的已對齊譜。沒有對齊結果時，第一次打開就發布初始對齊。拖曳放開、Enter、Swap Lines、Auto Align 或 Undo 改線時，立即發布並將來源切回 **None**。勾選 **Flux jump before this spectrum** 立即標記這張譜和載入順序的前一張之間有 flux jump，不改對齊、來源、選區或 fit，也不占 Undo。首張譜沒有前一張，因此停用勾選框；移除首張後，新的首張保留原勾選值，但該值沒有作用。標記會寫入分析工作檔。 |
| J3 採樣 | 在 Spectra → Sample，OneTone 第一次打開就發布預設門檻的峰。拖曳 Threshold 時只預覽，放開時提交；鍵盤改值或 Undo 則立即提交；TwoTone 第一次開啟和每次改點的提交都在背景偵測，算完就發布。不必先對齊。 |
| J6 剔除 | 在 Fit → Filter 打開跨譜 Selector。對有點且還沒有遮罩的譜先發布全選。拖曳 Min distance 時只預覽，放開時提交。鍵盤改值、放開筆刷、整譜選取或擦除、Undo 都立即提交。每張有點的譜完成 Filter 後才解鎖搜尋輸入與 Search 按鈕。 |
| J4 躍遷假設與搜尋 | 在 Fit → Search 指定資料庫、參數範圍及 transitions，以採樣及篩選的點搜尋 EJ／EC／EL。 |
| J5 驗收 | 在 Fit → Show 看結果疊圖，配合 Search 頁的診斷圖判讀。工具驗證通過不等於物理校準正確。 |

步驟間直接傳資料。可在同一集合累積多張譜、覆做上游步驟、[保存分析工作](#分析工作檔)，並[匯出搜尋結果](#entry-and-export)。

用 Spectra 頁頂列的 **Spectrum** 下拉選單（objectName `fluxdep.spectrum.select`）切譜，旁邊的 **Remove** 移除選中的譜。選項顯示譜的顯示名、種類、階段與已發布的點數。選項也會列出被 Filter 排除的點數。切譜保留互動狀態與 Undo。切頁、切譜和改顯示不發布，也不讓已有的 fit 過期。

新載入的譜以來源檔案的絕對 realpath 為身分。不同 run 的 `data.h5` 可以並存，同一路徑重複載入會報錯，經過符號連結也一樣。要重新載入，先按 **Remove**。**Spectrum** 與 J2、Load 的 **Alignment source:** 都顯示「上層目錄/檔名」，滑鼠停在選項上可看完整身分。J3 結果預覽與 J5 過期原因也用顯示名。程式指定譜及錯誤訊息用身分，不用顯示名。

**Alignment source:** 只列已對齊、沒有來源的其他譜。不篩儀器、單位或線距；直接使用來源的數字，不換算。來源改線時，跟隨的譜一起更新。來源改選另一張譜時，跟隨的譜改指同一張，關係不形成鏈。選 **None** 或移除來源時，跟隨的譜保留當下的線。

### TwoTone 採點

第一次打開沒有採點結果的譜時，J3 在背景偵測。預設選取整張譜，筆刷模式是 Erase。拖曳立即預覽擦除效果，放開才提交。改偵測參數、改選區或 Undo 後，J3 用提交的參數和選區在背景計算，完成後發布合併點。新提交取代進行中的計算。只調筆刷寬度或模式時，J3 保存工具設定，不重算、不讓 fit 過期。

TwoTone 計算中，Sample 顯示 computing，不能切到 Fit 分頁、切換階段、換譜、開始搜尋或匯出。計算成功發布或失敗後，這些操作恢復。若計算失敗，或 Align、Sample、Filter 無法寫入 State，對應的階段按鈕顯示 unpublished，滑鼠停在按鈕上可看原因。下游繼續使用上一次發布的結果。再次成功發布後，階段列清除錯誤。

譜圖上方的工具列可拖動。右側的 Detection 面板可移到其他邊或浮成獨立視窗。面板有 Signal、Source 1、Source 2、Display 四頁。第一次打開顯示 Display 和 |z| 背景。Signal 和 Display 共用 Mag、|z|、S 的背景選擇；按 V 切換。Source 1 和 Source 2 各自顯示背景與合併前的候選點。Display 顯示合併後的點。來源直方圖可拖曳門檻與灰階上下界。灰階是獨立的顯示設定，不隨門檻或突出度變動。Signal、兩個來源與合併各有 Reset，來源 Reset 也恢復對應背景的預設灰階。底部顯示取點狀態，並提供 Erased area 和 Origin。回到 J3 時保留參數、選區、工具、Undo、分頁、灰階和視野。按 Keys（F1）可查看目前的按鍵與滑鼠手勢。其他控制項見 [Fluxdep UI](ui/README.md#twotone-採點工具)；直接呼叫偵測器的方法見[腳本 J3](../../../analysis/fluxdep/README.md#twotone-自動採點)。

### 領域邊界：不碰 experiment.v2

用 **Add spectrum…** 開啟 Load。**File…** 選單檔。**Folder…** 選資料夾，再用 ◀ ▶ 逐檔預覽。預設略過非掃 flux 的實驗，含舊名 `OneTone/flux` 與 `TwoTone/flux` 在內的 one-tone 與 two-tone 掃 flux 譜都會停下。Native 檔依實驗名預選 **Type**；其他檔沿用上次按 OK 時的 Type。起始目錄沿用上次 Load，首次使用程序工作目錄，不從 entry 推導。

Fluxdep 不 import `experiment.v2`。共用的[原始譜對話框](../analysis_project/README.md#選擇原始光譜)負責開檔、預覽、選變數與軸。`ui.load_dialog.LoadSpectrumDialog` 加入 Type 和 **Alignment source:**。有來源時預覽畫出它的兩條線，載入的譜立即對齊並跟隨。選 **None** 則載入未對齊的譜。載入後一律打開 Align，讓操作者目視檢查兩條線。打開已對齊的譜不重新發布，也不啟動採點。Labber 由 `analysis.fluxdep.native.project_labber_spectrum` 投影，單位保存為 `native`。若 Labber 預覽軸向對調，按 **Axis: X=Flux, Y=Frequency** 切換為 **Axis: X=Frequency, Y=Flux**，不覆蓋 native 的選擇。

Native 與 Labber 的預覽和載入都用 [`drop_nan_traces`](../../../analysis/fluxdep/README.md#j1-read-and-project-the-spectrum) 保留量測完整的 trace。無法載入時，對話框顯示原因並停用 **OK**。Labber 換軸後用新選定的儀器軸重新判斷。

Native 與 Labber 都可在 **Device** 欄輸入任意非空名稱，前後空白會去除。選單依載入順序列出集合中的儀器名稱，不重複。初值是最後一張譜的儀器名，集合為空時是 `unnamed_device`。Load 不需先開 Project，不對照 component 的儀器名稱或單位。

`LoadService` 用 `experiment.native_persistence.device_snapshot_from_container` 從同一個 `Container` 讀 snapshot，不需完整的 `RunMetadata`。`device.snapshot_numeric_values` 保存所有有限的數值型儀器，略過布林、文字和其他非數值項。數值項的單位欄無效時，錯誤會指名儀器。未記錄的 snapshot 保留 `None`，已記錄但沒有數值的 snapshot 保留空 mapping。

### 分析工作檔

用 **Save…** 保存 v3，不必先開 Project。第一次 Save 不填檔名。之後以最近一次成功 Open 或 Save 的檔案為預設。要覆寫須確認，寫入失敗會保留原檔。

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

匯出以[明確選定的分析目標](../analysis_project/README.md#fluxonium-元件與分析目標)為準，不呼叫 Database Save。匯出使用已有的 fit 與對齊資料，不須重跑搜尋。有 fit 且至少一張譜已對齊，就可進入 Search 頁按 **Export params…**。即使沒有點，或有點的譜未對齊、格點無法用於 Filter、缺少遮罩，仍可匯出；搜尋輸入與 Search 按鈕維持鎖住。搜尋或 J3 採點正在計算時不能匯出。GUI 的 [`FitService.export_params_receipt`](#fitserviceexport_params_receipt) 把 state 轉成 [`export_fluxdep_fit`](#export_fluxdep_fit) 共用的輸入。腳本已有 `ResultEntry`、元件名稱和對齊譜時，不必建 `AnalysisTarget` 或 GUI 的 `AlignmentPublication`。

本 app 分開寫 component 的校準及這批資料的 predictor。資料可能有 flux jump，這批資料的對齊不等於目前的 component offset。Standalone app 的 P1 只處理選定儀器的 period。量測 fluxdep writeback 才另提預設勾選的 offset，並扣除其他儀器在 Run snapshot 的貢獻，見 [ADR-0082](../../../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)。GUI 狀態以 [`FitExportReceipt`](#fitexportreceipt) 的 `flux_writeback` 呈現 P1，另一欄 `predictor_writeback` 只描述 predictor。

`apps.fluxdep` 注入 [`zcu_lab.fluxdep_export.plan_fluxdep_export`](../../../../../zcu_lab/fluxdep_export.py)。有 `flux_dev` 時，planner 只把 `flux.period.<flux_dev>` 更新成擬合 period 的大小。它保留原方向，首次使用正方向。單儀器、多儀器、空 period mapping 或 offset 為 `null` 時，均保留原 offset 與其他 periods。操作者須確認 `flux_dev` 就是本批資料的被掃儀器。Planner 不從 snapshot 推測儀器，不補值，拒絕無效名稱或擬合點。沒設 `flux_dev` 時略過 P1，但仍寫能量與 ledger。Predictor 依自己的條件寫入；略過 predictor 或 `frame=None` 不阻止單位相符的 P1。

### Architecture and owners

[`app.py`](app.py) 的 `FluxDepGuiBehavior` 組裝 Controller 與 MainWindow，先透過 [`lab.FluxDepGuiLab`](lab.py) 呼叫 registrar，再從 `AnalysisSelection` 開啟目標。`FluxDepGuiLab` 也提供 planner、flux context provider 和 `fluxdep_experiment_types`。Controller 將 provider 交給 FitService 的參數匯出。對齊和載入不做匯出單位預檢。`MainWindow` 把實驗名對照交給 Load 對話框；同一份對照決定 Skip 的接受名單與 Type 預選。Framework 不 import lab。程序的組合根是 [`apps.fluxdep`](../../../../../apps/fluxdep.py)，`scripts/app/run_fluxdep_gui.py` 只委派 `main(argv)`，見 [ADR-0064](../../../../../docs/adr/0064-process-startup.md)。

[`MainWindow`](ui/main_window.py) 把使用者操作交給 [`Controller`](controller.py)。[Services](services/) 是同步、Qt-free 且可獨立呼叫的 state 轉接，不發 bus 事件。純運算共用 `analysis.fluxdep` 與 `analysis.spectrum`。Controller 持有此 app 的 State、services 和 event bus，協調 State 更新後再送事件。[`event_bus.py`](event_bus.py) 定義本 app 的 payload，經 `gui.event_bus.BaseEventBus` 訂閱各 `BasePayload` 子型別。不共用 Measure 的 state、版本或背景工作。

所有 State 寫入都在 Qt 主執行緒。Worker 只經 owner loop 交付計算結果。TwoTone preview completion 只更新呈現，不改 Session 或譜中已提交的採點。定線、選點及結果預覽的[互動 widget](ui/interactive/)各有 canvas。

[`interactive.FluxDepInteractiveOwner`](interactive.py) 為每張譜保留 Align、OneTone 與 TwoTone context，整個集合共用一個 Filter context。這些頁只在缺結果時發布初值。編輯提交後，owner 經 Controller 寫入 State。Align、Filter 和 TwoTone 比對已發布的值，沒有改變就不重新發布。Align 改線時以獨立對齊發布。改選來源即使線相同也發布，重選目前的來源不發布。State 一次提交對齊和跟隨關係，讓每張受影響譜的版本前進。來源從外部改線時，跟隨譜的 Align session 接收新值並清空 Undo。兩個採點頁把原生點和頁面狀態一起寫入 `SpectrumEntry.onetone_state` 或 `SpectrumEntry.twotone_state`。切頁或外部發布不會關閉 Session。TwoTone 偵測快取留到譜移除。

`publication_status.py` 定義階段的發布狀態，並替 owner 記錄同步寫入失敗的原因。畫面從 `FluxDepInteractiveOwner.page_status` 讀狀態。

Filter 繪圖與筆刷讀取當下的點、對齊和原始格點，不快取點雲。若外部寫入與 Session 分歧，下次 J6 提交以 Session 為準。移除光譜會丟掉該譜的 context 和顯示設定。若 Filter session 有該譜的遮罩，一併丟掉遮罩並清掉 Filter 的 Undo，避免還原同名譜的舊遮罩。MainWindow 首次進入 Fit 頁才建立 [AnalyzePanelWidget](ui/analyze_panel.py)。替換 J3 或 J6 editor 只解除預覽回呼，不等待背景工作。

### 關窗

關窗先處理未存變更。J3 正等待發布採點時不能存，可選 Cancel 回去等待，也可選 Don't save 繼續關窗。確認關窗後，程式才停用編輯、停止接收新的背景工作，並要求進行中的搜尋取消。狀態列顯示正在等待。J3 採點與預覽、J6 Filter 預覽和資料庫搜尋合計最多等 5 秒。沒有背景工作，或全部工作在期限內結束，視窗直接關閉。

逾時會保留視窗與圖，並提示「再等一下」或「強制關閉」。再等一次有新的 5 秒期限。強制關閉會捨棄尚未交付的結果，釋放畫面與 owner 並寫完 log。若仍有工作，程式不等它跑完，直接用 Qt 事件迴圈的退出碼結束。見 [ADR-0066〈Fluxdep 關窗〉](../../../../../docs/adr/0066-operation-lifecycle.md#fluxdep-關窗)。

### 中性模組的依賴

依 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)，`zcu_tools.gui.app.fluxdep.core` 是單一模組，由 `.importlinter` 的 `fluxdep-core-no-gui` 檢查。它不 import Qt binding、GUI state、session、widgets、remote、GUI plotting、GUI 錯誤型別 `gui.expected_error`，或同 app 的其他模組，包括 controller 與 UI。它可以 import [`zcu_tools.gui.app.analysis_project.core`](../analysis_project/README.md#中性模組的依賴) 來驗證合法目標。

## Reference

下列八個匯出定義於 `zcu_tools.gui.app.fluxdep.core`。GUI 與腳本都從此處匯入，不從舊位置匯入。

### `ComponentFluxProvider`

`ComponentFluxProvider = Callable[[ComponentSchema], ComponentFluxContext]`。由 lab 實作這個 callable，解讀 detached global 元件 schema，提供[參數匯出](#entry-and-export)所需的儀器與 flux frame。框架不解讀 lab 的 flux 欄位，也不讀 live device。

### `component_flux_context`

`component_flux_context(entry: ResultEntry, component: str, provider: ComponentFluxProvider | None) -> ComponentFluxContext` 從 entry 的 global 參數讀元件，交給 provider 取得[儀器與校準資訊](#entry-and-export)。它不依 kind 篩元件。元件不存在時先拋出 `ValueError`，不呼叫 provider。沒注入 provider 或 provider 以 `ValueError` 拒絕時，錯誤含元件與 kind。`frame=None` 表示 offset 未校準，不補零值 frame。

### `ExportPlanner`

`ExportPlanner = Callable[[ComponentSchema, SpectrumResult], ComponentExportPlan]`。輸入是 detached global 元件與對齊後的譜。Planner 不寫檔，不依賴 fit 結果，也不猜儀器名稱或當時的儀器值。無效的校準拋出 `ValueError`。Lab 的[校準決策](#entry-and-export)由此注入。

### `ComponentExportPlan`

`ComponentExportPlan(fields: Mapping[str, float], flux_writeback: FluxWritebackReceipt)` 描述 [P1](#entry-and-export) 提議。`fields` 是 component-relative dotted paths 到 native scalar 的 mapping，不含匯出器負責的 EJ／EC／EL。`flux_writeback` 說明 component 校準是否略過。

### `FluxWritebackReceipt`

`FluxWritebackReceipt(status: Literal["written", "skipped"], device: str | None, reason: str | None)` 是[一次獨立寫回的結果](#entry-and-export)。`written` 要求非空儀器名稱且 `reason=None`。`skipped` 可記已知的目標儀器，並須有非空理由及下一個操作提示。無 `partial`。不合法的組合拋出 `ValueError`。

### `FitExportReceipt`

[`export_fluxdep_fit`](#export_fluxdep_fit) 完成[匯出](#entry-and-export)後回傳 `FitExportReceipt`：

| 欄位 | 意義 |
| --- | --- |
| `savepath` | 寫入的 predictor 路徑字串；略過時為 `None`。 |
| `params` | `(EJ, EC, EL)`，單位 GHz。 |
| `alignment_from` | 對齊來源譜的身分：載入時使用來源 realpath，Open 時保留 v3 的 `source`。 |
| `component` | global 元件名稱。 |
| `analysis_id` | 新增的 ledger entry ID。 |
| `flux_writeback`、`predictor_writeback` | 兩份各自為 `FluxWritebackReceipt` 的結果，前者為 component 校準，後者為資料集 predictor。 |

### `require_export_unit`

`require_export_unit(entry: ResultEntry, component: str, spectrum: SpectrumResult, *, planner: ExportPlanner, flux_context_provider: ComponentFluxProvider | None) -> None` 用對齊後的譜[預檢 P1](#entry-and-export)。缺元件或非 fluxonium 時在呼叫 planner 前拋出 `ValueError`。Planner 回報 `skipped` 時不用 provider，正常返回。回報 `written` 時，缺 provider 就拋出 `ValueError`；有 provider 時用 planner 收據的 `device` 查 `context.units`，缺 key 視為 `native`。它不以譜的 `device` 或 `context.default_device` 代替收據上的儀器，也不解析 component 欄位或 `plan.fields`。

單位必須精確相同，`native` 只等於 `native`。`analysis.flux.require_matching_device_unit` 不換算，不相符時拋出指名儀器與兩個單位的 `ValueError`。檢查不擬合、不寫檔。腳本可在匯出前單獨呼叫。GUI 對齊不執行這項預檢，參數匯出仍在寫檔前檢查。

### `export_fluxdep_fit`

`export_fluxdep_fit(entry: ResultEntry, component: str, params: tuple[float, float, float], alignment_from: str, aligned: SpectrumResult, *, planner: ExportPlanner, flux_context_provider: ComponentFluxProvider | None) -> FitExportReceipt` 寫入[能譜搜尋結果](#entry-and-export)。`params` 是 GHz 的 `(EJ, EC, EL)`。`alignment_from` 是對齊來源譜的身分，會記入 ledger 與收據。`aligned` 提供 offset、period、device、unit 和選填 device snapshot。

缺元件或非 fluxonium 時，在規劃前拋出 `ValueError`。有效元件先呼叫 planner，再取 flux context。即使 planner 回報 `skipped`，缺 provider 仍拋出 `ValueError`，不寫檔。Planner／provider 拒絕、使用到的 scalar 無效或單位失配，也在寫檔前報錯。成功時按下列順序寫入：

1. 條件允許時寫 `entry.predictors_path / f"{component}.json"`，即 `predictors/<component>.json`。
2. 更新 global 中同 kind 已宣告的 EJ／EC／EL 與 planner 提議的校準欄位。
3. 追加 analysis ledger。

I/O 或 schema 失敗不提供跨檔 rollback 或重試。已完成的寫入保留，不回傳收據。

<details>
<summary>Predictor 寫入條件與零輸出 offset</summary>

`resources.predictor_file` 擁有 `zcu.predictor` v2。Fluxdep 的 `params` 只有 EJ／EC／EL，未知 `source.run_id` 寫 `null`。`flux.period` 第一台是譜明示的被掃儀器，取 `abs(aligned["period"])` 和掃描軸單位；不套用 P1 對被掃儀器的方向規則。其他儀器保留 component frame 的 signed periods 與單位。

以被掃儀器的 half 與正的 fitted period 反解零輸出 offset：`0.5 - half / fitted_period - Σ(other_value / other_period)`。這不是採點 checkpoint 的單儀器 offset，後者已含採集時其他儀器的貢獻。被掃儀器只用 half，不重加它的 snapshot 值，也不檢查其 snapshot 單位。只檢查反解使用的其他 snapshot scalars，缺席貢獻為零，無效值報錯並指名儀器。缺單位視為 `native`，共用的 `analysis.flux.require_matching_device_unit` 比對字串、不換算。

`frame=None`、來源儀器不在 frame、或多儀器而缺整份 snapshot 時，略過 predictor，不檢查未用的 scalars。沒記錄 snapshot 時，只有同名的單儀器 component 可以寫 predictor。略過不刪、不覆寫現有 predictor，不能把舊檔當成本次產物。收據的 `savepath` 為 `None`，`predictor_writeback` 為 `skipped`；能量、適用的 P1 period 和 ledger 仍可寫入。

</details>

### `FitService.export_params_receipt`

`gui.app.fluxdep.services.fit.FitService.export_params_receipt(self) -> FitExportReceipt` 是[匯出](#entry-and-export)的 GUI 接縫。它在 owner thread 檢查 fit、對齊譜、目標與 planner 是否齊備。搜尋後改過選區或其他上游輸入，不阻止手動匯出。缺少必要資料時以 `FailedPreconditionError` 回報原因，寫入錯誤則由共用匯出器回報。在寫入前選第一張已對齊的譜，包含零點的來源。它將 `target.resource`、`target.component`、fit 參數、來源譜的身分及轉換後的譜交給共用匯出器。

### `spectrum_result_from_entry`

`gui.app.fluxdep.state.spectrum_result_from_entry(entry: SpectrumEntry) -> SpectrumResult` 供參數匯出及疊圖使用。它由 half 與 signed period 產生 affine mapping，從原生點重算 flux，其他譜和點的陣列不複製。已記錄的空 snapshot 保留，未記錄的 snapshot 省略。
