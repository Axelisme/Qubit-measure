**讀者：** operator、agent。寬頻掃描 resonator 反射，選出凹陷位置供下一次窄掃。

# One-tone range find

每發 shot 在同一個絕對 RF 播放並解調 Readout，再積分 ADC window 得到 IQ。每輪掃完整條頻率軸，不打 qubit drive，也不做態分類。

## 設定掃描

- 綁定 resonator。先做 [lookback](../../lookback/guide.md)，核對 Readout 的 generator、mixer、ADC、gain 與時間窗。**Trig offset** 起點是 flight time + `5/(2π·κ)` µs，κ 以 MHz 計；無 κ 時只用 flight time。缺 flight time 時 trigger 與 pulse length 都是必填空欄。Pulse length 至少涵蓋 trigger 加 **RO length**，不短於範本。
- **Post-delay** 讓腔放空。從 `5/(2π·κ)` µs 開始；校準此等待時，比較 herald → 名目 Xπ 在此等待與更長等待下的結果。
- **Readout RF frequency** 的 Start／Stop 初始留空。填絕對 MHz，非 mixer offset；使用等頻距且至少 11 個不同頻率點供 Analyze 找谷。讓每個預期凹陷離邊界有餘裕、寬度跨數個點。Run 不需要 resonator 名單。

開啟表單、更新來源、採用與保存見 [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md)。

## 設定 Analyze

**Resonators** 填逗號分隔的名稱，例如 `R1, R2`，依預期頻率由低到高填寫。Run／Load 後預設為 `R1`，不是現用 alias。整欄留空時不命名。最多填 64 個名稱，名稱不得重複，逗號之間不能有空項。

- **Min SNR**（預設 8）：谷的 prominence 除以去背景後估計的雜訊。值越大，排除的弱谷越多。
- **Max FWHM (MHz)**（預設 25）：谷的半 prominence 寬度上限。寬度至少為谷兩側步距的平均，不是擬合線寬。
- **Min separation (MHz)**（預設 1）：候選中心的最小間距。過近時優先保留 SNR ÷ FWHM 較高者。

Analyze 依 SNR ÷ FWHM 選取候選，最多取名單長度，再按頻率升冪配名。候選不足時回報未配到的名稱，先前配對也可能錯位。沒有候選時仍顯示曲線；若掃描部分缺失或有非有限值，則回報失敗，需重掃完整頻窗。

## 讀圖與採用頻率

Live 和 Analyze 的圖都叫 `One-tone range find`。橫軸是量化後的絕對 RF（MHz），縱軸是複數 IQ 平均的幅值（a.u.）。
取數只保留平均 IQ，沒有逐發散布可估計 shot SEM。

- **Measured** 是量測曲線。**Named dips** 用紅星標出已命名谷，星號下方列出名稱與頻率。
- **Other dips** 用小黑叉標出全部未命名候選，以及摘要列出的落選谷。其他未通過門檻的谷不標記。摘要只列排名最高的 10 個未命名候選，並回報省略數。
- 摘要列出當次門檻、落選谷第一個未通過的門檻及數值，每類最多三筆。間距落選列另列擋下它的候選頻率。
- 摘要的 `edges` 標出仍可能有谷的掃描端。往該側延伸掃描，確認範圍外是否有谷。

若凹陷只有一兩個點寬，縮小步距重掃。先核對名稱與頻率，再用該點當 [one-tone 窄掃](../freq/guide.md)的中心，另校準線寬。

每個已命名谷提出一列 `<name>.freq`。未命名候選與落選谷不提案。採用時更新目前作用中的頻率；名稱不存在則建立 resonator，請核對拼字。任一頻率列失敗，所選列整批不寫。當缺少歷史頻率或捕捉到的頻率順序不符時，摘要與寫回說明會提醒核對身分；沒有提示也不代表配對已驗證。

Recipe `onetone_range_find` 執行 Run 與同步 Analyze。有已命名谷才詢問寫回。
分析例外使 recipe 回 `status="failed"` 與 `failure.reason`。子層分析取消時，報告的 `summary` 為 null，原因見 `analysis_failure`。兩種情況都不詢問寫回，仍保存已取得的 Run。
若在 recipe 將 `reps` 或 `rounds` 傳 null，又未用 `overrides` 補齊，Run readiness 會失敗。其餘輸入見 [recipes README](../../../recipes/README.md)。
