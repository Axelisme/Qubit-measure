---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0073-measure-form-derivation.md
  - ../adr/0083-program-macros-and-timelines.md
  - 2026-11-21-chain-readout-spacing.md
  - 2026-11-21-herald-wait-readout-post-delay.md
  - 2026-11-21-readout-template-window-margin.md
  - 2026-11-21-chain-length-fixed-margin.md
  - 2026-11-21-rpi-length-fixed-margin.md
basis:
  repo_commit: 3d73c92afee38e41c783b10777a7ca248344617c
  verified_integration: a80b1313bb1608777534ce11dc92c7feffc93aff
  external_sources: none
---

# Readout 初值採用固定長度差與線寬推導的等待

## 結論

使用者 2026-11-21 選擇讓 readout 範本在 ADC 視窗前後各留 0.015 µs。Chain length 和 Rπ length 每個掃描點都保留同一個可編輯的 pulse／視窗長度差，從捕捉的 module 取初值，缺 module 才讀範本。Mux 等待改以五個光子衰減時間作起點，取線寬而不把某次 FTF 比較的 2 µs 當通則。

## 保留實際 readout 的長度差

[舊 chain 公式](2026-11-21-chain-readout-spacing.md)用 trigger offset 減飛行時間，加視窗與 0.11 µs；Rπ 直接加 0.11 µs，普通範本又留 0.1 µs。使用者要固定的是 module 的 `waveform.length − ro_length`，不另填飛行時間，也確認 Rπ 一起改。若每點改成一律加 0.03 µs，FTF 的 R1 trigger offset 已含約 0.72 µs ring-up，pulse 會少蓋約 0.69 µs 的視窗尾端。這次不改原間隔規則。

0.03 µs 是範本差值，不是實驗常數。前緣留 0.015 µs，因此 trigger offset 是飛行時間加 0.015 µs。普通範本的 1.0 µs pulse 對應 0.97 µs ADC 視窗，DPM 範本與寫回也用 0.03 µs 差。當時的[範本取捨](2026-11-21-readout-template-window-margin.md#為什麼共用一處)說明為何把差值放在 Lab。現行[新建範本](../../zcu_lab/README.md#新建-module-的範本)和 [DPM 寫回](../../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)分開查。

兩個舊 Form 在 Open／Reset 填 `length_margin`，有 module 就取捕捉值，缺 module 才讀當次注入的範本；解不出就留空必填；若寫死 0.03 µs，換自訂範本時長度差就不會跟著換。當時只兩個 factory 需要這個值，設計者依既有注入規則代裁由 `register_all` 綁 `registry.templates`，不讀全域表。為兩個 caller 改共用 framework 介面不划算；有第三個 factory 要讀範本種子，再評估把目錄放進 `FormContext`；本文沒有記使用者另行裁定這個接法。Chain 拿掉 `time_of_fly`，schema 5.0→6.0；Rπ 3.0→4.0，都不轉舊 cfg。當時兩案的操作分見 [Chain length](2026-11-21-chain-length-fixed-margin.md#結論)和 [Rπ length](2026-11-21-rpi-length-fixed-margin.md#結論)。後來這兩張表單隨[舊讀出鏈原型](2026-12-03-remove-old-readout-chain.md#結論)一起移除。

## 等五個光子衰減時間，不等固定 2 µs

[共用 `post_delay` 的 FTF 比較](2026-11-21-herald-wait-readout-post-delay.md#為什麼先檢查-herald-後的等待)只試 0 和 2 µs；R2 線寬約 1.2 MHz 時，一個衰減時間約 0.13 µs，五倍約 0.66 µs，2 µs 約十五倍，不能當通用門檻。使用者依經驗認為五個衰減時間不會超過 100 ns，要求釐清這個數量級差異。Guide 面向懂物理但沒看過實作的人，用線寬推導起點。操作員再用 herald 後的名目 Xπ 比較算出的等待與更長等待。只改 guide 會讓新 mux module 仍一律從零開始。

當時 `wait_for_ringup` 用 `5/(2π·κ)` 填 `post_delay`，κ 是整個 mux group 的 resonator 最小線寬（MHz），不是只查選入 `participants` 的子集。有捕捉 module 就用已填的 κ，保留較長原等待，全未填則保留原值；blank 範本只有 κ 齊全才算，否則保留 0 µs。`post_delay` 仍由 readout 持有，herald 與 terminal 共用，自 waveform 結束起算。[當時的公式裁定](2026-11-21-mux-readout-post-delay-seed.md)區分場振幅和光子數的衰減時間。Mux Onetone guide 分列 [無 slot 的初值](../../zcu_lab/v2/mux/onetone/guide.md#readout-defaults-without-a-slot)和 [Xπ 比較步驟](../../zcu_lab/v2/mux/onetone/guide.md#next-step)；[ADR-0083〈Timeline 只存結尾，與 reference 分開〉](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)記 Program 如何分開 waveform 延遲與 ADC 視窗。

## 驗證到哪裡

Chain 與 Rπ 各試一個 FTF 表格列，在第一個 acquire 分別等到 180 秒、360 秒逾時。離線編譯核對了每點長度，沒有證明其餘模擬點跑得完，也沒做實機驗證。逾時是模擬執行時間問題，本次不因此改時序規則。原問答和單列結果未入庫。
