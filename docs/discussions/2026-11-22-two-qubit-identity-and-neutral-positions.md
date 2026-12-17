---
date: 2026-11-22
status: superseded
superseded_by: ../adr/0069-experiment-core-and-frontends.md#同一位置不跨層翻譯
related:
  - 2026-11-20-two-qubit-recipes.md
  - 2026-11-20-experiment-naming-and-display.md
  - 2026-11-22-two-qubit-mux-binding-checks.md
basis:
  repo:
    before_task: 47fbcf5e8024372cf2655faf28e4325877b0c389
    existing_neutral_roles: dd774f93f6caa61c64f2859c45a07a936cb9906d
---

# Two-qubit 的身分、定位與中性位置名

## 結論

2026-11-20，使用者選定把實際元件身分、取數位置和圖例標籤分開。隔天，使用者要求去掉沒有物理理由的元件種類限制，並追認 designer 沿用 `qubit1/qubit2` 的代裁。身分拆分和中性化一起做，12 個 cfg 各升一次 major。後來 Notebook 不再推論內建角色，位置名沒變；現行的 [身分綁定與 Notebook 輸入](../adr/0069-experiment-core-and-frontends.md#綁定身分留在-adapter)和[位置命名](../adr/0069-experiment-core-and-frontends.md#同一位置不跨層翻譯)見 ADR-0069。

## 身分為何不進 core

舊 cfg 的 `roles` 同時存元件名稱與兩個 tone index。分類只需 index；寫回才需要知道元件是誰。圖例從 cfg 取名稱又把顯示和寫回身分綁在一起。舊表單只接受兩顆 fluxonium 和一顆 transmon coupler 的 FTF 種類組合，但序列與分析並不依 fluxonium 種類選能階、coupler transition 或 flux point，因此也不必另寫一套 transmon 實驗。確有物理種類限制時，仍由該實驗的表單檢查。這不是取消 mux 的接線檢查；[雙重檢查的比較](2026-11-22-two-qubit-mux-binding-checks.md)記為什麼不能只驗 tone 數，[ADR-0069](../adr/0069-experiment-core-and-frontends.md#只驗實驗所需的能力)記同案後來獲得覆核。

方案是 adapter 在固定 capture 解析身分，把定位數值交 core；分析 options 另收顯示標籤。Notebook 可以手動給同樣的數值和標籤，GUI 不必為了 core 的 options 新增一個分析欄位。圖只印位置名，獨立 PNG 就看不出實際元件；把標籤移到 metadata 或 Plots 則混淆資料來源、呈現和圖形生命週期。

## 位置為何叫 qubit1／qubit2

保留 `f1/f2` 仍會讓讀者以為 F 指 fluxonium。改用 `qa/qb` 也中性，但當時 FTF alias preset 和模擬 entry template 已綁 `qubit1/qubit2`，沿用就不必多維護一套名字。Alias 用一套、cfg 用另一套會把翻譯留給 recipe。固定兩顆也不需照變長 mux 用 list；具名欄位比 `participants[0]` 清楚，不必為 list 的 tone index 加隱藏接縫。

[前一版 recipe](2026-11-20-two-qubit-recipes.md)的具名 target 保留，換掉的是 alias 名；cfg 不留舊名 alias，沿用[命名裁定](2026-11-20-experiment-naming-and-display.md)及 [ADR-0079〈Remote 與 recipe〉](../adr/0079-form-field-transitions.md#remote-與-recipe)不另加名稱轉換的取捨。代價是 `correction_qubit1_deg` 等衍生名較長，使用中的舊 point 需改 CZ slots、library keys 與 phase pair。當時沒盤點使用者其他 project，不做自動轉換；[two-qubit guide 的舊 point 重綁步驟](../../zcu_lab/v2/two_qubit/guide.md#rebind-an-old-point)提供現行操作。舊檔的軸相容另見 [native 軸名切換紀錄](2026-11-22-two-qubit-native-axis-cutover.md)。

## 依據與後記

調查對照 `cfg.roles` 的分類、寫回與顯示呼叫端，以及已有的 lab 元件與 Notebook 角色。Frontmatter 記變更前基準與既有中性角色的 commit；原始調查未入庫。

當時 GUI alias 與 Notebook 內建角色同名、各自綁定。後來 GUI 仍從 point aliases 選元件，Notebook 改為直接填元件名，不再推論內建角色；存檔使用同一套 alias 規則。
