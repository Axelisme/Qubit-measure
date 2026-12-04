---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/gui/session/ui/README.md#arb-波形預覽
  - ../adr/0067-gui-application.md#gui-callback-lifetime
basis:
  repo_commit: 83b5f4049a8c75d8bf16364ae15bd5c1eb9d0cf5
  external_sources:
    - Matplotlib 3.11.0
    - PyQt6 6.11.0
---

# Arb 波形預覽不持有 QtAgg canvas

## 結論

2026-12-04，使用者對 Arb 預覽改成 Agg 產生圖像、Qt 顯示圖像並處理游標的提議回覆「可以」。這是 [Arb dialog 的局部決策](../../lib/zcu_tools/gui/session/ui/README.md#arb-波形預覽)。Dialog 依 [ADR-0067](../adr/0067-gui-application.md#gui-callback-lifetime) 在結束前退休 debounce，重開時不重新排入舊工作。

## 問題

在 `83b5f4049` 的一輪離線 GUI 測試中，`test_A2_deep_render_error_surfaces_after_debounce` 的 `_PreviewCanvas.clear()` 排入了 QtAgg idle draw。pytest-qt 處理事件時，同一個 canvas 通過 backend 的刪除檢查，也進入了 `draw()`。Agg 回來後，Qt backend 呼叫 `update()`，發現 C++ canvas 已刪除並印出 traceback。測試仍通過。該案例沒有插入 GC，也沒有替換 QtAgg 的 callback。

## 考慮過的選項與比較

- 把預覽改成同步 Agg。Arb 只需在 waveform 變動時重畫曲線；拖曳只改游標與讀值。Qt 不再排 Matplotlib 的 idle draw，也不持有 Figure 或 canvas。採用。
- 保留 QtAgg，只在 dialog 結束時停應用程式的 debounce。這能取消下一次公式渲染，不能阻止已進入 backend 的 `draw()` 之後呼叫 `update()`。保留 debounce 清理，不保留 QtAgg。

## 被否決的選項與理由

- 在 Matplotlib backend 多加刪除檢查，或忽略 traceback。自然案例已通過原有檢查。多一道檢查仍把這段生命週期交給兩套物件，忽略 traceback 則只改診斷輸出。
- 把作法擴成通用 Qt 圖片框架或替換其他 QtAgg 圖。已有消費者需要原生 Figure 互動；本次沒有它們的自然失敗歸因。

## 留下的問題

探針只確認 C++ canvas 在檢查之後、`update()` 之前失效，沒有捕捉到銷毀入口。不能由這筆案例推定 GC 或 Qt parent 是原因，也不能歸因所有歷史 QtAgg traceback。Native Save RPC 初始化逾時是獨立問題，本次沒有修改。

## 依據

上述診斷的原始探針與 log 未入庫。自然案例使用 offscreen Qt 與原始 backend traceback，並以 canvas 身分串連建立、排程和進入 `draw()` 的紀錄。人工 GC 對照只確認探針能辨認該 traceback，不用來推定自然案例的銷毀來源。

## 未落地候選的尺寸回饋

使用者看過第一個候選後指出：「我看到了一个问题， 就是目前你这个方案它的图案大小不会随着就 dialog 大小变化」。該候選將固定比例的 Agg 圖片等比置中。當高度不變時，拉寬只增加左右留白。

在候選 `0eec2924e213142b91374bd77feb280afd07cc4e`、tree `61f84866fdcaba8c22b4783793342cfbaf008f9d` 做了一輪 offscreen Qt／Agg 離線量測。Dialog 維持 620 px 高，寬度由 980 增至 1300 px。預覽區寬度由 934 增至 1254 px，圖框寬度維持 495 px。

### 後記

後續候選仍以 Agg 交付獨立圖像，但按預覽區的實際寬、高重新排版，再依裝置像素比輸出。只拉寬或只拉高時，圖框沿對應方向增加。拉伸舊圖會使字形變形，沒有採用。尺寸變動合併後只重畫最後有效的預覽，保留同一游標時間，不重啟公式驗證。關窗退休待處理的尺寸更新。這不改變原先移除 QtAgg 的理由或診斷範圍。
