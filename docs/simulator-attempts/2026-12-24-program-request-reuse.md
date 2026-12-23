---
date: 2026-12-24
status: adopted
commit: 09d8ae3542a8a1902781b217ca7232302b0741ed
modules:
  - lib/zcu_tools/program/v2/simulation
discussion: none
superseded_by: null
---

# 同一 Program 重複取數時共用解譯結果

**讀者：** framework-dev、agent。查閱 Program 解譯成本的來源、重用條件與實測。

## 核心思路

模擬取數前要把編譯後的 Program 解譯成數值 request。以前每次取數都重做，即使同一支 Program 只是多輪重複。FTF 長度掃描的 31 支 Program 各取數 30 次，解譯占暖跑核心秒的 59%。

現在 Program 留著最近一次的解譯結果和當時的輸入副本。輸入全部相同就沿用，只換取樣身分。有效條件與丟棄時機見[同一 Program 的重複取數](../../lib/zcu_tools/program/v2/simulation/README.md#同一-program-的重複取數)，歸屬見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。

## 實測

在本機 Intel Core Ultra 7 258V 比較 `f0f43a80b` → `09d8ae354`，排他執行，綁 CPU 0–3，單 worker，漂移關閉。兩版交錯各開新程序，機器碼快取都已在磁碟上。每個程序量首跑和暖跑，暖跑取程序內的中位數。別的程式平均占用超過 1 顆 CPU 的一對作廢補跑。

表列各對變化的中位數，括號是兩版的中位秒數。

| 場景 | 首跑牆鐘 | 首跑核心秒 | 暖跑牆鐘 | 暖跑核心秒 |
| --- | ---: | ---: | ---: | ---: |
| `chain/ro_optimize/length` | −28%（10.33 → 7.39） | −35%（8.23 → 5.31） | −38%（7.54 → 4.65） | −53%（5.60 → 2.60） |
| `singleshot/amp_rabi` | −4.8%（0.525 → 0.500） | −4.2%（0.379 → 0.364） | −13%（0.153 → 0.134） | −20%（0.092 → 0.074） |
| `mux/onetone` | +2.2%（11.82 → 12.01） | +2.5%（5.71 → 5.81） | +0.9%（6.93 → 7.01） | +3.1%（1.41 → 1.46） |

- `chain/ro_optimize/length`：離線 FTF，31 個長度 × 30 rounds × 1,000 reps，seed 123，每程序 2 次暖跑。原訂 5 對，第 2 對和補跑的一對都受干擾而作廢，採用 4 對。4 對的暖跑牆鐘變化在 −40% 到 −36% 之間，核心秒在 −55% 到 −52% 之間。
- `singleshot/amp_rabi`：離線 FTF，11 個 gain，一次 Run 取數 10 次，3 對，每程序 10 次暖跑。
- `mux/onetone`：離線 Six，六腔 × 101 點 × 10 rounds × 1,000 reps，3 對，每程序 2 次暖跑。每支 Program 只取數一次，無從重用，多付每次約 0.2 ms 的輸入副本。

長度掃描取得一次 request 的中位時間從 3.3 降到 0.26 ms。每格核心秒暖跑 0.181 → 0.084，達到[每格 0.1 秒的目標](../adr/0096-simulation-validation.md#模擬器速度目標)；首跑 0.266 → 0.171，未達標。

三個場景每一對的首跑與暖跑，Result 都逐位元相同。`singleshot/amp_rabi` 另開三個迴路的損耗漂移並固定時鐘，跑三次 Run，兩版的 Result 與 90 筆損耗歷程也相同。

記憶體：長度掃描在同一程序連跑 21 次，最後 10 次 RSS 為 727.9–728.8 MiB，起伏 0.13%。成對計時的峰值 RSS，各場景的變化中位數都在 1% 內。`two_qubit/constructive_phase` 完整 51 × 101 格是一支 5,151 點的 Program，解譯結果占 2.6 MiB，輸入副本占 0.13 MiB，兩版峰值 RSS 為 4,232 和 4,231 MiB，Result 逐位元相同。這個場景只取數一次，新版那次 Run 又受到干擾，所以不比較耗時。

## 為何採用

長度掃描暖跑超過「牆鐘與核心秒各減少至少 10%」的門檻，其他場景的退化都在 5% 以內。使用者 2026-12-23 裁定範圍、有效條件與這些門檻。

只認編譯身分、不比對輸入會更便宜，但作者在兩次取數之間直接改 envelope 或宣告時，會靜默沿用舊內容，所以沒有採用。

## 留下的線索

- 長度掃描暖跑剩下的約 2.6 核心秒中，建立 ADC 觀察器約占 28%。這個比例來自另一次有干擾的 Run：扣掉建快取鍵的時間後，0.80／2.93 秒。
- 每支 Program 只取數一次的掃描不會受益。跨 Program 重用要另外證明有效條件，尚未評估。
