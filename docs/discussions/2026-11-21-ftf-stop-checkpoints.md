---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0083-program-macros-and-timelines.md
  - ../adr/0066-operation-lifecycle.md
basis:
  - "本 repo 候選 a3d1e64023cfc0370d8bd370f24ae3656c0c4b85"
  - "QICK 0.2.436，qick.qick_asm.AcquireMixin.finish_round"
---

# FTF Stop：合作式檢查點與取消傳輸

## 結論

2026-11-21，使用者選擇合作式 Stop，不訂強制上限。正常參數下相鄰兩個檢查點以 5 秒為設計目標，不是延遲保證。FTF 在每次 projective outcome advance 前查取消，Engine 在幾何規劃後也查一次。當時仍有區段超過目標。[ADR-0078〈FTF Stop 用合作式檢查點〉](../adr/0078-evolution-module-boundary.md)記放點原則及後續 cold path 診斷。

Designer 另外決定讓模擬 SoC 在 request 生命週期借用同一取消查詢，兩個 QICK round 入口都將它帶到 backend 與 pacing。中斷只保留完成輪，零輪由 mixin 拋 `StoppedPartialAcquireError`，不回空輪平均。使用者未覆核共用查詢的接線及這兩種模擬入口的零輪處置。見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉的 round 責任和零輪 owner](../adr/0083-program-macros-and-timelines.md)。

## 為什麼不訂硬上限

舊 GUI 的 `chain/amp_rabi` 從 Stop 到 Controller 終態或 idle 觀察到 24.9–34.2 秒。Projective 組裝區段曾耗 11.8–95.3 秒，逐 history 推進沒查取消。原收據未入庫，無法核對這組舊量測的執行 commit，不可用來估目前 GUI。30 秒原是[牆鐘工具的取消寬限](../../tools/README.md#實驗-run-牆鐘)，不是操作員 Stop 的目標。把 5 秒或 30 秒訂成硬上限會變成延遲保證；這與 [ADR-0066](../adr/0066-operation-lifecycle.md)將 Cancel 當請求、由 domain owner 定終態的做法不同。

## 怎麼把查詢送進求解

QICK 0.2.436 的 decimated round 走 `start_tproc()`，只改 `start_readout()` 到不了它。舊 decimated 路徑只能中斷 pacing。SoC 已持有 pacing 查詢，將它同時傳入求解即可。把旗標放進 `AcquireRequest` 會把執行控制混進數值 request；複製 decimated round 會多一份必須隨 QICK 升版對照的流程。

Backend 也可能在 caller 旗標未設時拋 `Cancelled`。只結束 round loop 會讓 QICK 對零個完成輪求平均，得到 NaN。沒有另加要傳遞和重置的停止狀態，也沒有要求 backend 等旗標為真才可拋錯。替 caller 呼叫 `AcquireCancelFlag.set()` 也不可行，因為它表示作者設定的資料停止條件已滿足。真 QICK 0.2.436 的公開 acquisition 測試涵蓋兩種模擬模式：首輪在旗標未設時拋 `Cancelled`，修前未報停止例外；修後兩種模擬模式都先清理，再對零輪拋例外，後續輪中斷只平均完成輪，caller 旗標不變，實機不改。現行[模擬取消契約](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)另區別原生 QICK 和框架各自的 decimated 入口；這不是上文的 accumulated／decimated 模式之分。

## 只量到哪些區段

在候選 `a3d1e640` 的非排他離線重測，原設定為 51 gains、100 reps、100 rounds，第 10 個 span 組裝時送 Stop。這次旗標在 0.0009 秒後被讀到，0.017 秒到離線 core 終態，沒有完成輪；這不含 Qt 或 Controller，不可與舊 GUI 秒數相比。

同批非排他的單點診斷，plan 和 WorkPlan 外層都有超過 5 秒的區段。空快取、關 warmup 的首個 cold chunk 觀察為 5.4–8.5 秒，並非 GUI 條件。單點 600 秒逾時，沒有覆蓋 Engine 後的讀出分布、raw 準備和抽樣，也不能外推到 51 點首輪。後續工作原定先拆查 plan 與 WorkPlan，再量 GUI cold 路徑，並裁定如何覆蓋 Engine 後區段。後來[必需 raw 新增檢查點，並把當輪提交移到 raw 成功後](2026-11-21-required-raw-stop-publication.md)，仍不能據此判 GUI 最差間隔。原始量測工作檔未入庫。
