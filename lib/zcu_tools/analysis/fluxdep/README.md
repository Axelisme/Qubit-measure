**讀者：** lab-author、framework-dev、agent。依工作選擇 fluxonium 頻譜分析入口，核對座標與資料交接。

# `zcu_tools.analysis.fluxdep`

| 工作 | 續讀範圍 |
| --- | --- |
| 從頻譜擬合到匯出 | 按[腳本指南](guide.md)完成 J1–J6，確認結果後再決定是否匯出。 |
| 改 TwoTone 偵測或選區 | 讀 [TwoTone](twotone/README.md) 對應的訊號與選區規則。 |
| 改資料庫搜尋、計分或微調 | 讀[搜尋](search.md)的輸入、分數與倍數解限制。 |
| 改跨譜推導或 component period | 讀[座標推導](flux_frame.md)的分段、方向與寫回規則。 |

採點回傳成對的原生裝置值和 GHz 頻率。保留每個點所屬的譜，按該譜的校準換算 flux。不同譜的相同座標不代表同一個點。

## Spectrum projection

| 檔案讀出型別 | 入口 |
| --- | --- |
| Native `Container` | [`project_native_spectrum`](native.py) 要求明填 complex 2D variable 與裝置軸。兩個 `dims` 名稱必須不同，各自對應同名、等長、非空的實數一維座標。座標本身須以該維度索引。頻率只收 Hz、kHz、MHz 或 GHz。 |
| `LabberData` | [`project_labber_spectrum`](native.py) 預設原譜是頻率在外、裝置在內；僅舊檔交換兩軸時用 `transpose=True`，不接受 stacked logs 當成單張譜。 |

兩者都回傳 device-major `NativeSpectrum`，頻率 MHz；Native 保留裝置單位，Labber 用 `native`。它們不讀檔、不猜軸。[`analysis.spectrum`](../spectrum.py) 定義共用 `SpectrumData`；其 `format_rawdata` 將 Hz 轉 GHz，遞減軸會連訊號同時反轉。

## Alignment and point pickers

| 工作 | 入口與界線 |
| --- | --- |
| 對齊 half／integer | [`line_state.analyze_flux_pick`](line_state.py) 給兩線距離兩倍的正週期，拒絕非有限或重合線；拖曳的最小距離不限制結果。Notebook 用 [`TwoLinePicker`](line_picker.py) 管手勢和圖。 |
| 自動對齊兩條線 | [`alignment.align_spectrum`](alignment.py) 對齊一張複數譜，[`align_flux`](alignment.py) 對齊共用同一組對稱點的多張圖。兩者在初值兩側各 5% 掃描範圍內搜尋，對不齊的線是 None 並附原因。規則見[Auto Align 的訊號與判斷](#auto-align-的訊號與判斷)。 |
| 判斷一個對稱點 | [`line_state.find_common_mirror_position`](line_state.py) 對每個位置分別算各圖的鏡射差再等權平均。缺任一側的資料、最小值不明顯或落在搜尋邊緣時回傳 None。 |
| OneTone 拾點 | [`onetone`](onetone.py) 沿最大 dispersion 的取樣頻率找點；接受空選區，不代做 flux 校準。`processing.onetone_background` 只改底圖 dip depth，不改 mirror loss。 |
| TwoTone 選區 | [遮罩與重算](twotone/README.md#遮罩與重算) |
| 跨譜篩選 | [`cross_selection`](cross_selection.py) 遮罩跟著原始 grid，不因校準或點更新而移動。筆刷用校準後的 flux/GHz 半徑，筆刷和填滿操作只改傳入名稱的譜。相同座標不合併點的身分。 |

### Auto Align 的訊號與判斷

**規則。** One-tone 與 Two-tone 單張譜的 Auto Align 與 mirror loss 由 **Align on** 選擇比較的訊號，各入口用同一套名稱與預設：

- `Complex IQ`（預設）直接比較對稱點兩側的複數 IQ，不扣背景、不平滑、不正規化。適合大部分資料。
- `Magnitude` 不看相位，用於相位在掃描中漂移的資料。One-tone 比較 IQ 振幅，Two-tone 比較扣掉每列中位數後的 IQ 振幅。

Align on 和顯示設定分開，兩者互不影響。程式不自動換訊號。對不齊的線留在原位並顯示原因，對得齊的線照常移動，除非會和另一條重合；裝置值只有一個或不等距時兩條線都對不齊。Coupler 的多張機率圖沒有 IQ，不提供這個選項。

**依據。** 使用者 2026-12-23 裁定，長期有效，取代 2026-12-21「一律用複數 IQ」的裁定。合成資料中，Two-tone 相位漂移 0.5 rad 時 Complex IQ 對不到 half，Magnitude 可以；沒有漂移而雜訊較大時 Complex IQ 對到的次數較多。

## Per-spectrum calibration

[`SpectrumResult`](models.py) 用 `offset + device_value / period` 投影該譜的點，period 帶符號且非零。J2 的正週期只是該譜的 alignment 結果。Device snapshot 的其他純量不是這個映射的加項。`spectrum_device_value_at_flux` 用該映射求目標 flux 對應的原生值。不要把這個逐譜校準與[多 device Component flux frame](../README.md#多-device-flux-座標)混用。

## Checkpoints

[`resources.fluxdep_session_file`](../../resources/fluxdep_session_file.py) 讀寫 [spectrums v3 工作檔](../../../../docs/storage-format-history/fluxdep-spectrums-v3.md)。重開不會讀原始譜或補做缺少的分析。Save 除非傳 `replace=True` 否則拒絕覆寫；工作檔不是量測正本。

## Transition and model inputs

[`TransitionDict`、`energy2linearform` 與 `energy2transition`](models.py) 共用躍遷定義。Levels 由 0 起算，pairs 是 (i, j)。能譜陣列按 (flux, level) 排列，能量和頻率均為 GHz。非空 sideband 要有讀出頻率 `r_f`，非空 mirror 要有取樣頻率 `sample_f`；mirror sideband 要兩者。動態多光子 key 的 n 從 2 到可用能階數減一，未知類別或超出 level 範圍由 [`search_models`](search_models.py) 拒絕。躍遷頻率形式為 `|a B + C|`，`a` 是 `(EJ, EC, EL)` 的共同尺度，能階差 `B` 隨它同倍縮放；固定頻率項 `C` 不縮放。因此搜尋可變更尺度而不用重新對角化。要畫疊線，`fit_model_energies` 先求所需能階的能量，再由 renderer 使用同一躍遷定義。

## 前端與檔案邊界

[Fluxdep GUI](../../gui/app/fluxdep/README.md) 管理 picker、確認與下游結果失效時機。[Notebook fluxdep](../../notebook/analysis/fluxdep/README.md) 提供獨立的互動入口與 least-squares 微調。[ADR-0072〈分析 app 的輸出與寫回〉](../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回) 劃分 core 匯出、前端與數值模組；[ADR-0075〈L3 跨實驗整合分析〉](../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析) 說明腳本為何直接呼叫分析庫。數值結果不代表操作者已接受 fit。
