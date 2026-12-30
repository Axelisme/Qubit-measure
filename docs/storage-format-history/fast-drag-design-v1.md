# FAST-DRAG 設計檔 v1

**讀者：** operator、lab-author、framework-dev、agent。辨識 FAST-DRAG 設計檔、查欄位與讀寫規則。

## 位置與用途

設計檔是 `result/<entry>/analysis/fast_drag_designs/<名稱>.json` 下的 UTF-8 JSON。它保存設計用的輸入與最後採用的係數，供 GUI 與 notebook 重新載入。設計檔不是可播放的 arb 波形資產，也不登錄或修改 pulse。

`ResultEntry.fast_drag_designs_path` 只回傳目錄路徑，不建立目錄。明確儲存時，writer 建立缺少的父目錄，並拒絕覆寫現有檔案。預設名稱是 `fast_drag_<時長 2 位小數>ns_<載頻 3 位小數>MHz`。小數點寫成 `p`，例如 `fast_drag_80p13ns_4772p093MHz`。檔名或資產名稱重複時，從 `_2`、`_3` 起選第一個未使用的名稱。

## 欄位

```json
{
  "format": "zcu.fast_drag_design",
  "version": 1,
  "duration_ns": 80.13,
  "design_carrier_mhz": 4772.093,
  "avoid": [
    {"freq_mhz": 4751.2, "half_width_mhz": 0.3, "weight": 2.5, "photons": 1}
  ],
  "i_weights": [0.75, -0.25, 0.1],
  "beta_ns": -1.125,
  "source": {"created_at": "2026-12-02T15:22:10+08:00"}
}
```

- `duration_ns` 是波形時長，必須大於零。`design_carrier_mhz` 不得小於零。載頻為零時，`freq_mhz` 代表相對偏移，可以是負數。
- `avoid` 依原順序保存避開線，可以是空陣列。`half_width_mhz` 與無因次相對 `weight` 不得小於零。`photons` 只能是整數 1 或 2。
- `i_weights` 依諧波順序保存一至七個無因次 I 權重，從基頻開始。`beta_ns` 是 Q 的帶符號微分係數，單位 ns。所有數字都必須有限。載入時還原這些係數；重新設計時再一起求 I 權重與 β。設計警示不入檔，JSON 欄位與版本不變。
- `source.created_at` 由 caller 提供，使用含 `Z` 或 `±HH:MM` 時區的延伸 ISO 8601 時間。讀寫保留原文，不補時間。

欄位全部必填，不接受額外欄位。Reader 只接受整數 `version: 1`，遇到未知版本或欄位錯誤會指名欄位，不改檔。v1 是第一版，沒有舊檔需要遷移。讀寫入口見 [resources codec](../../lib/zcu_tools/resources/fast_drag_design_file.py)。
