---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - 2026-11-21-experiment-run-wall-time.md
  - 2026-11-21-wall-time-run-failed.md
basis:
  repo_commit: fce233b5ce8d593d73897869bd9fcb1da550952a
  external_sources: none
---

# 牆鐘報表不從中斷 journal 推算 Run 下限

## 結論

Designer 2026-11-21 代裁：只有派送前 `start.json`、沒有結果的列記為 `incomplete`，Run 秒數和下限都留空。連派送前紀錄都沒有則是 `not_run`。兩者都不算已判定；重建只需 `--report-only --output`，移除 `--ended-at`。工具自己確知依期限逾時的 `timeout` 列，仍保留實測的 Run 下限；相同版本和輸入續跑時可留用這種已判定列。

## 派送前的時間不能證明 Run 開始或結束

在 `fce233b5c` 以合成 journal 重建一次。只寫了派送前的 `start.json`，傳入晚 5 秒的批次截止時刻，舊工具就填 `wall_s_lower_bound=5.0`、回 exit 3。這五秒是人為設定，不是實測；沒有 discovery，也沒有派送。原審查工作檔未入庫。

寫完 `start.json` 到派送前就中斷，差值可能都是工具時間。Run 到終態後、結果落盤前才中斷，差值又可能比 Run 長。即使確知截止時刻，也不能當 Run 下限。按[原工具的 Run 計時範圍](2026-11-21-experiment-run-wall-time.md)，當時選擇只保留狀態，和[失敗列不補秒數](2026-11-21-wall-time-run-failed.md)的做法一致。把差值改名另開一欄，報表也沒有判定需要；批次截止時刻已有外層 runner 收據，不必再記。另寫派送與終態 journal 則增加每列寫入與重建規則，只為得到一個不進原「Run >180 s」清單、續跑後還會被換掉的數字。

當時沒有重寫舊報表；被誤標為下限的中斷列原本就未進已判定數或超標清單。中斷列要取得 Run 耗時，須另行重跑。[核心耗時的後續裁決](2026-11-21-simulator-core-time.md)說明為什麼已寫出的核心 telemetry 可以支持另一種實測下限，不是由 journal 時間推估。[工具專題〈實驗 Run 牆鐘〉](../../tools/simulation-run.md#實驗-run-牆鐘)列現行重建與續跑方式。
