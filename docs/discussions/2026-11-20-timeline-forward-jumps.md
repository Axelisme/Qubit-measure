---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-20-early-exit-and-control-flow-completeness.md
  - 2026-11-20-timeline-path-state.md
  - 2026-11-20-timeline-read-counts.md
basis:
  repo:
    integration: 5051ab6f8
  external: []
---

# Timeline 往後跳轉與 two-qubit RB 分塊

## 結論

2026-11-20，使用者把跳轉介面定在 Timeline program，讓 builder 只轉交同名動作。第一版把 `cond_jump`、`jump` 和 `label` 限在 `_body` 最外層，只准往後跳。[ADR-0083〈往後跳轉與 label 合併〉](../adr/0083-program-macros-and-timelines.md#往後跳轉與-label-合併)承載跳轉範圍與會合規則。

Agent 同日代裁用這套跳轉把 two-qubit RB 搬到板上掃 depth，程式放不下才分塊。使用者後來取消分塊，但保留板上掃 depth 和通用跳轉，見[覆核結果](#後記)。

## 從 RB 找到控制流缺口

[前一次討論的主機取數成本](2026-11-20-early-exit-and-control-flow-completeness.md#現在的做法與成本)記錄原本每個 depth、seed、arm 各編一支程式。使用者在 2026-11-19 要求 two-qubit 版也改成硬體掃 depth。同一 seed 和 arm 的淺序列可重用深序列的 random Clifford 前綴，但到達指定深度時，該點要離開前綴、播放自己的 recovery，再讀取。[早期原型](2026-11-20-early-exit-and-control-flow-completeness.md#hw3-spike-的結果)記 Repeat 和 Branch 卡住排程的位置；當時還在評估專用的提早結束本發。

使用者隔天判斷這是既有 timeline 結構不完備，要討論怎麼補全。當時的推進方案是先補通用控制流，再用來寫 RB。當時的 `exit_shot` 仍是提案，只能讓 builder 提早結束一發。使用者指出 builder 只是 helper，跳轉要設計在 Timeline program 上。原生 QICK JUMP 雖能跳，卻不會更新 timeline 的編譯狀態。若照原始指令順序累計，已跳過的動作還會影響結尾、ADC 重疊檢查和每發讀取數。模擬器也看不出沒有標記的 JUMP 屬於哪種控制結構。

## 第一版跳轉的範圍與代裁

使用者 2026-11-20 說：「真正通用的机制应该是 condition jump 跟 label。」使用者接受只往後跳，並採用其餘第一版的建議。往回跳涉及迭代間的狀態轉移，交給 Repeat 或 sweep。使用者另裁定 continue／break 沒有使用方，只留設計、不實作。

同日，使用者授權 agent 代裁並繼續推進，不必逐項詢問。Agent 保留第一版的最外層限制，補定下列合併、拒收與模擬行為，交使用者覆核：

- **不開放區域內跳轉。** RB 的檢查點、recovery 和共用讀取都在最外層。提早結束本發也可用 ADR-0083 所列的「跳到最後一個作者 label」寫法。即使只准在同一個 Repeat body 或 Branch case 內跳，也得逐層追蹤可到達性，模擬器還得在巢狀迴圈和分支中切換 lane mask。當時借用 [ADR-0075 對 MCP 介面的按需加法原則](../adr/0075-agent-interface-layers.md#先做簡單設計再按需加法)，沒有為尚無使用方的情況加這套規則。
- **由 label 合併可到達的入邊。** 合併共用 [PathState 的整份狀態存取](2026-11-20-timeline-path-state.md)。取編譯期最大結尾的先例是 `Branch(align_timeline=True)`；ADC 讀取數則沿用 [Branch 為何在出口逐 ADC 比對](2026-11-20-timeline-read-counts.md#考慮過的選項)。RB 把共用 trigger 放在全部跳轉範圍之後，因為讀取標記的解析不追控制流 label 的跳轉邊。這是 consumer 的限制，不是禁止所有跳轉區間放 trigger；[`read_axes.shot_sums` 的 ADC 拒收範圍](../../lib/zcu_tools/program/v2/read_axes.py)說明被檢查的讀取。
- **編譯器無法合一的執行期結尾就拒收。** 第一版要求入邊已有相同的 `RuntimeEnd` 物件或等值表示，不是在板上比較時間。例如，兩條路徑都保留入口的同一份執行期結尾就可合併；若兩邊把同一時間分別記進不同 register，表示已不同，不能據此合併。Branch 有單一 sweep selector，label 的入邊卻可能來自互不相關的 TEST。用執行期 select 合併就得在各入邊寫共用 register 並管理其存活期。第一版由作者先對齊，也不在條件跳轉前自動同步，避免移動沒有跳走的路徑。
- **驗證固定標記，不猜測原生 JUMP。** 編譯器附兩種標記，模擬 frontend 核對後才送出 request。當時沒有新增量測回饋。[ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)記標記的名稱、驗證契約和跳走的 lane 何時恢復。先前原型曾用原生 JUMP 並由作者手抄狀態；正式介面改由編譯器記帳。可到達處的 raw ASM 未新增跳轉檢查，以免改變既有寫法；模擬器仍拒收無標記跳轉。

## RB 分塊代裁，後來取消

Agent 以 [HW3 的排程比對與 PMEM 表](2026-11-20-early-exit-and-control-flow-completeness.md#hw3-spike-的結果)判斷前綴可共用，整段 depth 卻未必放得下。表中是 seed 7 的離線編譯，不是實板 tProc latency，也不能拿來保證其他 gate 或 reset 設定的容量。

是否實際把 RB 改成板上掃 depth，原定等跳轉做完後由使用者裁決。Agent 依授權代裁 plain 和 heralded 一起改，因為兩版共用序列與排程，分開改會留下兩種取數路徑。原方案先嘗試每個 seed、arm 各用一支 program；只有 PMEM 超量才按 depth 原順序對半切並重試，奇數時前半多一點，最小切到一點一支。主機按 seed、arm、塊、round 取數，不改 Result 的軸、形狀與 dtype。

每塊先播共用前綴。除最後一點外，各點從自己的檢查點跳到對應的 recovery。走完整段前綴的路徑進入最後一點的 recovery。各路徑進入共用終端讀取前用 `delay_by_timeline` 同步到自己的 default 結尾，不然共用 label 取最大結尾時會把短路徑的讀取往後推。

整份放不下就由主機掃 depth，會留下兩套取數路徑，也讓 201 點的案例完全用不到板上掃描。要求操作員減少點數則會讓原本可逐 depth 執行的 cfg 失敗。分塊原是為了在這兩者之間盡量保留板上掃描。這項代裁原留待使用者覆核。

## 當時未決與依據

- Branch 是否改用往後跳轉仍未決定。Repeat 的迭代 fold 保留自己的結構。
- 本發是否需要 break、如何回傳部分結果、巢狀跳出可否指名某一層 Repeat，以及如何表示目標 handle，留待有使用方再談。[Continue／break 草稿](../adr/draft/control-flow-completeness.md#迴圈的-continuebreak已設計不實作)記錄未實作的方案。
- 未量測實板的 tProc latency 與每次取數的往返時間。
- Repo 基準 `5051ab6f8` 已含跳轉、合併和模擬實作，尚無 RB 分塊。[跳轉與合併的程式位置](../../lib/zcu_tools/program/v2/_timeline_jumps.py)連到現行檔，不是該 commit 的快照。[Compiled request builder](../../lib/zcu_tools/program/v2/simulation/README.md#compiled-request-builder)說明模擬前端如何驗證跳轉，包括未走到的 JUMP；[IR 快照格式](../../lib/zcu_tools/program/v2/ir/README.md#pre-optimization-compile-snapshot)記標記位置與它是否占指令空間。原始設計與裁決工作檔未入庫。

## 後記

2026-11-20，使用者覆核代裁時取消 PMEM 對半分塊。板上掃 depth 保留。[接替方案](2026-11-20-rb-depth-program.md#結論)記 seed／arm 的編譯單位與 PMEM 超量處置；[recovery 的兩種跳轉](2026-11-20-rb-depth-program.md#考慮過的選項與比較)區分略過未命中和命中後跳往共用 readout。[否決分塊的理由](2026-11-20-rb-depth-program.md#被否決的選項與理由)記後來用稀疏 depth 做的容量比較，不能和前次全掃的案例直接互推。

同日，使用者確認第一版跳轉的範圍、合併、拒收和模擬細節。改的是 RB 程式的分塊與排程，不是通用跳轉規則。[同日稍後的取數歸約裁定](2026-11-20-rb-round-reduction-and-fit-quality.md)才另外移除 Result 的 round 軸。
