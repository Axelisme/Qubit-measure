---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0073-measure-form-derivation.md
  - ../adr/0075-agent-interface-layers.md
  - 2026-10-17-measure-form-initial-values-and-sweep-mode.md
basis:
  repo_commit: 32c7db0b57a71d503d2eca6ef29430416e9654cb
  external_sources: none
---

# 板子錯誤進知識庫，表單預設值另修

## 結論

使用者 2026-11-21 先選 Run 開頭檢查，後改判不加檢查。Guide 寫給懂物理、沒看過實作的讀者，只寫實驗和它的行為。當時把四類錯誤放知識庫：generator 樣本容量、pulse 編碼週期、gain 超界及 CPMG interval。另附症狀、判讀、改法與 FTF 案例。這次只修 `reset_check` 與 CPMG 原本不能執行的預設，不依板子容量改 Length Rabi 的初值。其中 CPMG 的公式沒有替時間取整留空隙，已由使用者 2026-12-24 裁定的[現行公式](../../zcu_lab/v2/twotone/time_domain/cpmg/guide.md#sequence-and-key-settings)取代。[ADR-0075〈判讀依據放知識庫〉](../adr/0075-agent-interface-layers.md#判讀依據放知識庫)記文件分工；[ADR-0073〈板子限制先不加程式檢查〉](../adr/0073-measure-form-derivation.md#板子限制先不加程式檢查)記檢查取捨。

## 為什麼不提早檢查板子

第一張離線牆鐘表中，本題處理的七個實驗都以預設值失敗。`singleshot/len_rabi` 跑過 23 點，第 24 點才撞 generator 2 的 8192 samples 上限；錯誤沒有換算表單的 µs 或指出要改哪一欄。當時 Open／Reset 捕捉的是 point、alias、library，板子設定到 Run 才和 cfg 一起交給 program。同一張表的 chain length 也以預設值失敗，原因是 pulse 與 ADC 視窗時序，見[另題的時序取捨](2026-11-21-readout-timing-defaults.md)，不是板子容量。

- 初案在 `adapter.run` 開頭拒絕，可以更早指出欄位，但要加 `program` 能力查詢、修改各實驗。當時額外實驗驗證放在這個入口；框架不提供 Run 前 hook。另加 preflight 還會擴大 admission。使用者認為需求不足以負擔維護成本，接受 cfg 只做自然的簡單檢查、Run 黑箱可能中途報錯。
- 使用者改選先補 guide，再把判讀移到知識庫，最後連不帶數字的板子限制也不放 guide。知識庫的 `judge` 按 Run 失敗的症狀提供候選原因和辨別方法。原案例不在本 repo；實際查找走 `measure_knowledge` 的 routing 症狀表。Guide 仍寫操作員會看到的 gain 初值。
- Length Rabi 保留 x180 形狀和四倍長的上限：按板子縮短會讓初值不一致；一律換 flat top 或 constant 會改變擬合與回寫的 π pulse 長度含義。使用者也確認 `singleshot/t1_tone` 無 T1 時的 150 µs 終點在該板子已超過單一 pulse 的編碼容量，但這是板子限制，不改初值。[ADR-0086〈支援格與模擬器邊界〉](../adr/0086-simulator-charter.md#支援格與模擬器邊界)處理的是實機契約內的程式模擬不準時如何退讓；此處根據實機 bitfile 的 profile，實機也會拒絕。

## 哪些預設值該改

`reset_check` 的測試 point 上 x180.gain 為 0.617，乘四是 2.468，必定超過固定上限 1.0。使用者要求在 expression 用 `min(1.0, 4.0 * x180.gain)`，和 singleshot Amplitude Rabi 一致。這和[初值討論](2026-10-17-measure-form-initial-values-and-sweep-mode.md)不把負 trigger offset 夾為零不同：這裡上限不依板子或校準浮動。手填超界另見[純量 gain 與掃描的檢查取捨](2026-11-21-form-gain-range.md)。

CPMG 的 Minimum time 原為 1 µs，預設 16 次 refocusing 時每段約 31 ns，容不下測試 pulse。使用者選擇把初值改成 π/2 與 π 脈衝長度總和的 16 倍，不把 interval 檢查移進 cfg。當時以兩個 0.48 µs pulse 離線核對，15.36 µs 通過、15.35 µs 被既有檢查拒絕。缺任一脈衝就留空必填。手改次數不重算，超過預設 Maximum time 時由操作員改時間窗。兩處公式分別見 [reset_check Form](../../zcu_lab/v2/singleshot/reset_check/form.py) 和 [CPMG Form 的初值與時間窗順序檢查](../../zcu_lab/v2/twotone/time_domain/cpmg/form.py)。實際 interval 是否太短仍由 [CPMG core](../../zcu_lab/v2/twotone/time_domain/cpmg/core.py) 在 Run 檢查。

## 後記

設計者代裁，任一脈衝使用取樣點定義的 arbitrary waveform 時也留空必填，即使兩個 pulse 都已校準。保留原公式，但任意波形的持久欄位只有資產 key，沒有可由初值 expression 直接讀取的長度。表單不讀樣本資產；Run 仍檢查實際長度。使用者 2026-11-21 隨同一批代裁追認。

原牆鐘表未入庫。[實驗 Run 牆鐘](../../tools/simulation-run.md#實驗-run-牆鐘)有現行場景的量測入口，不是原表配方。[qick_216_v2 profile](../../zcu_lab/simulation_envs/profiles/qick_216_v2.yaml)可核對 generator 2 的 8192 samples 容量。
