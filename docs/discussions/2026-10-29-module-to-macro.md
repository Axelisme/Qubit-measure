---
date: 2026-10-29
status: active
superseded_by: null
related:
  - lib/zcu_tools/program/v2/modules/README.md
  - lib/zcu_tools/program/v2/macro/__init__.py
  - lib/zcu_tools/program/v2/simulation/README.md
  - lib/zcu_tools/program/v2/ir/README.md
  - docs/adr/0083-program-macros-and-timelines.md
basis:
  - "repo@c30bf2bbd；qick 0.2.436"
  - "可行性調查與兩個丟棄式原型為未入庫的工作檔（2026-10-29），結論與必要事實寫在正文"
---

# 從 Module 時間計算到 QICK macro 與具名 timeline

## 結論

使用者 2026-10-29 要求先試原型。目的從可行性調查收斂成讓作者用近原生 QICK 的寫法，把 Reset 等操作和原生 macro 混用，不必另外學一套 Module 語法。當天最後的方案把 module 留作宣告物件，每次發射才產生 macro；具名 timeline 記結尾，不綁通道，也不等同 QICK 的參考時間。模擬前端改讀解析過的時間，以支援的 macro 子集為界。

早期「Module 本身即 macro」、「預設 timeline 等於參考時間」和「編譯輸出逐位相同」都在當天的後續討論中被替換。Builder 的 `with` 方案及模擬的早期型別黑白名單，後來也由其他裁定接替。查現行規則，見 [ADR-0083](../adr/0083-program-macros-and-timelines.md#program-基底與-module-owner)〈Program 基底與 Module owner〉、〈Builder 與 Schedule 的職責〉、〈Timeline 只存結尾，與 reference 分開〉與〈Compiled snapshot 與 simulation 入口〉。同一 ADR 的〈Fork、join 與 Repeat 邊界〉和〈IR analysis 與驗收責任〉有後續結構同步與驗收的分工。

## 調查：Module 的三項工作能否搬進 macro

討論始於 heralding。當時 `Module.run` 建立 QICK macro、立即算下一個起點，並保留供模擬使用的上層語意。使用者想查這三件事能否改由 macro 承擔。

| 工作 | 調查結果 |
| --- | --- |
| 建 macro | `Module.run` 本來就往 `prog.macro_list` 追加 macro，repo 的迴圈 macro 已有巢狀展開。QICK 只對頂層呼叫 `preprocess`，子 macro 由父層轉發；巢狀 OpenLoop 和 tag 不會被登記。 |
| 決定結束時間 | QICK 沒有向外報 macro 長度的 API。舊路徑在建構階段用 Python 算 `t`，新路徑需用延後解析的時間引用，並在 preprocess 重排 Join 的交錯順序。資料相依的結尾兩種都算不出，只能先同步再歸零。 |
| 給 IR 和模擬前端資訊 | IR 不需要改：它已有需要的結構資訊，只讀 `MetaMacro` 標記，不讀 Module 樹。逐 module 加邊界會切碎 basic block、限制優化並要改 parser。模擬前端才是按 Module 類別解讀、讀二十多個屬性的一方。 |

`Module.run` 原本就能呼叫 `read_input`、`cond_jump` 與 `asm_inst`；資料相依控制流不必等 macro 化。可省的是 `Module.run`、模擬器 `vector.py` 和 `timeline.py` 各自重算的時間。第一個方案不能完全移除 Module：`Module.init()` 必須在 preprocess 前宣告 generator、readout、pulse、register 和 dmem，搬不進 macro。收益集中在少算時間，不值得一次改寫約 3100 行 modules、1500 行模擬核心和 6000 行測試，還有約 80 個實驗 `core.py` 受影響。Advisor 建議晚點評估；使用者選先做原型，正式遷移排在 heralding 第一階段之後。

## 前兩個原型：時間能延後算，前端還需要發射來源

第一個原型以 `c30bf2bbd`、QICK 0.2.436 為依據。`TimelineMacro` 在 preprocess 才解出後繼起點。純量、掃 pulse 長度、掃 delay、Join 一支掃長度四組的 `prog_list`、labels、pmem 與舊 Module 逐位相同，Join 交錯順序也相同。用 `read_input` 讀取結果後再以 `cond_jump` 跳過 pulse 的範例可以編譯。沒有用私有屬性或 monkeypatch。只驗了固定排列、兩支 pulse-only 的 Join 和單維正向掃描；tag、巢狀 loop、其他 Module 與硬體回饋延遲未驗。保守 rounding 和 Join 重疊的 fallback 仍需保留。

第一個原型建議只推時間層，由框架用固定編譯路徑產生 timeline macro 並把同一棵 Module 語義樹留給模擬。模擬前端當時拒絕 macro 版，沒有 template 可比。使用者另提議用 macro 和附帶資訊轉 timeline，選擇立即做第二個原型，比直接讀 Module 語意與直接讀底層 macro。2026-10-14 的原裁定暫不改寫：前端解釋 Module 語意，持有局部 register、sweep、loop、table 和排程 context，不做通用 tProc ISA emulator 或全域 register table。兩種試案都只保留局部 register context 和封閉支援集、未知操作在 backend 前報錯，且不模擬資料相依 feedback。

第二個原型前，使用者更正方案一：不是讓 ModularProgram 產生和 Module 長得很像的語意 macro，而是讓 Module 類別自己繼承 Macro。作者仍寫 `Pulse(name, cfg)`，program 把物件放進 macro 序列，由 preprocess 算時間；前端直接讀這些物件。方案二改解讀底層 QICK macro，可涵蓋沒有 ModularProgram 祖先的程式。

第二個原型的兩個前端都不得讀 `prog.modules`。九組各試兩案，18 個 `TimelineTemplate` 逐欄等於舊前端結果：前述四組，再加 Repeat、LoadValue 表派發的 Branch、ScanWith、PulseReadout 終端讀出、MuxReadout 中途投影加終端讀出。方案二雖也能處理非 ModularProgram 程式，兩個不同名稱的 Pulse 共用 cfg 時，registry 只留第一個名稱，第二個 Pulse 的 source 還原錯誤，但物理欄位仍同。ComputedPulse 的最大候選排程、TableLengthPulse 的選中長度，以及 TablePulseReadout 的 init 與回繞，需要額外局部資料流與 template 更新，沒有做完。原先也要核對 projective 與 terminal 的分類，不能以這九例涵蓋所有操作。

原型建議方案一，回報時仍留待使用者決定是否改變 2026-10-14 的裁定。標準 `zcu_lab` 寫法當時估計零行改動；library 還需保留 `Module.init()` 的宣告時機、更新 factory，處理 `run()` 回傳時間、instance 重用及 tag 相容。方案一的前端估 800–1,200 行，Module／Macro 整合和時間層另估 400–700 行；方案二估 1,500–2,500 行，還需要發射來源契約。這是規模估計，不是交付行數。

## 使用者改以作者的學習成本為準

使用者先選方案一，再說目的是降低理解原生 QICK 之外的語法成本。使用者同意底層可手寫 QICK program，讓 Reset、Pulse、Readout、Join 等與原生 macro／指令混用；上層保留可選的 builder，產生同一批 macro。當時零行改動的預估只適用沿用 builder 的作者。這一版打算由底層基底與 acquire 參數處理 SweepCfg 轉換、retry、early stop 和 rounds 進度，builder 只轉呼叫。稍後把 retry 等移回 builder。

使用者指定模擬只支援明確的 macro 型別子集，不以 `pulse()`、`delay()` 等函式名稱定義支援。子集外在 backend 前報錯，沿用封閉集合與不做資料相依 feedback 的限制。手寫程式也可能有 Pulse 共用 cfg，仍需要逐次發射記錄來源。

### 第三個原型：兩層寫法

依 `a9b66c782`、QICK 0.2.436，第三個原型用 `_initialize` 宣告、`_body` 發射的手寫 program 和 builder 各做一次。對 T1 三組 cfg、兩支交錯的 Join、Repeat 和共用 cfg 的兩個 Readout，兩路的 `prog_list`、labels、pmem、wmem、dmem、asm 文字與 `ModularProgramV2` 逐位相同；更動 cfg 或 delay 的負向對照會被檢出。依 macro 型別派發的前端得到相同 `AcquireRequest`，body 的 `ReadInput`、`Resync` 等不支援型別在 backend 前報錯。

第三個原型指定驗證原生 macro 與 Reset／Readout 混用的時間銜接。混用時，原型把自己的 macro 接在前一個結尾，原生 `delay`／`delay_auto` 再將串接歸零。手算吻合，但作者要多記一條規則。它仍用 `total_length` 重算模擬長度、複製 QICK 的 `make_program`。同 instance 重複發射與 `herald_spec` 掃描、內層 tag 和 `get_time_param`、無 builder 時的 retry、early stop、進度、Branch／LoadValue／ScanWith／ComputedPulse／TableLengthPulse／MuxReadout 的轉換都沒解完。估計底層 120–200 行、時間層 200–300 行、19 個 module 類別淨增 300–600 行、builder 30–80 行、前端 500–900 行，測試改寫 300–600 行並新增 500–900 行，預估 88 個 `prog_builder(` 使用者不需改寫。

## 為什麼改做具名 timeline

使用者追問為何不用 `delay_auto`。當時未在 ADR、README 或 commit 訊息找到原理由；從 QICK 0.2.436 的 `Delay.preprocess` 可查到，`gens`、`ros` 各是一個布林值，`get_max_timestamp` 取整組 generator 或 readout 的最大結尾。全域屏障不能表達脈衝跨通道重疊。Module 自算時間可讓非 blocking pulse 之後仍從同一點起算，讓取代 NonBlocking 的 Join 各支線獨立計時（`074329ab9`），也讓 module 控制 swept pulse blocking timing 的捨入。使用者認為 program 作者應預設理解 QICK。

| 考慮的時間模型 | 取捨 |
| --- | --- |
| 原型的自有串接 | 支援重疊與 Join，可逐位對到舊輸出；混用原生指令多一套規則。 |
| 用 QICK 參考時間 | Blocking macro 用 `delay(長度)` 推進；hard delay 不擋其他通道，但多 `inc_ref`，驗收得改比 timeline。 |
| 每個 blocking macro 後接 `delay_auto` | 寫法自然，卻擋跨通道重疊，未採用。 |

使用者要保留局部對齊、用接近原生的機制表達。Timeline 是能跨通道對齊 pulse 的具名計時器，不是一 channel 一條。第一版設計暫把預設 timeline 當 QICK 參考時間；具名 timeline 在 preprocess 記 offset，由此算各 pulse 的絕對 `t`，不發 `inc_ref`。原生 `delay`／`delay_auto()` 推進參考時間時，具名 offset 跟著扣減，最低對齊參考時間。使用者同意前兩項，認為第三項可行，接受原生方法加 `timeline=` 的介面構想，背後可以是不同類別。原案讓 blocking pulse 發射後用 `delay_auto(timeline=目前)` 推進，非 blocking 不推；Join 分支結束回到最大的結尾。使用者後來刪除 block 屬性。QICK 的公開逐通道 timestamp 方法有 `get_timestamp`、`set_timestamp`、`decrement_timestamps`；接下來規劃用公開 API 驗證混用、讀法、指令數與 `prog_list` 的逐位結果。

### 第四個原型：重疊、掃描成本與捨入

以 `b1cca2691`、QICK 0.2.436 驗這版 timeline，只用公開 API，沒有私有屬性或 monkeypatch。狀態在 program 基底，僅 preprocess 更新，每次 compile 重置。覆寫 `decrement_timestamps`，原生延遲移參考時間時扣減 offset。四個混用例與手算一致；推進具名 timeline 只記帳，不發指令。頂層 tag、`get_time_param` 可用，readout 在 drive 結束就開始，不等長 flux。前端直接讀解析後的時間，不重算 delay。原型 timeline 核心約 100–120 行，小於原估的 200–300 行。

tProc v2 的常數時間可用字面值，掃描時間只能用暫存器，須初始化、每點加步長、每圈歸位。同一個 T1 掃 delay，舊寫法用 `inc_ref r2` 把掃描值併進參考時間，之後的 readout config、trigger、readout pulse 時間可用字面值，共 28 條指令。若把掃描留在具名 timeline，掃描 offset 傳進後續時間欄位，需要四個暫存器及初始化、搬移、更新、歸位，共 40 條。使用者先採主流程在預設 timeline、重疊在具名 timeline，並用 `sync(timeline=...)` 一次 `inc_ref` 移參考時間，其他 timeline 一起換算。後來預設 timeline 與 reference 分開，這條主流程建議也被接替。

使用者決定刪除 `block`，module 當時一律推進所在 timeline，以另一條 timeline 表達重疊。需遷移的 `block_mode=False` 用法是兩個 ac_stark 與 cpmg。推進長度比較三案：

1. 沿用 `total_length`，pre／波形／post 各自進位，可逐位對照舊輸出，不靠 QICK 捨入細節。
2. 取 QICK 實際結尾，整段向上取整一次，語意與原生 `delay_auto` 一致；不再兩邊重算 `total_length`，T1 的 pi 從 `@42` 提前到 `@39`。
3. 取實際結尾但照 QICK 四捨五入，該原型最差提早 1.1 ns，違反下一個不得早於上一個播完的要求，否決。

當時採第二案為最終設計。初定先用第一案驗證轉換逐位一致，再切第二案，每實驗報 timeline 差異，只允許提前且各元素最多數個 cycle。`wait_auto`／`resync`、多 readout 或窗比 pulse 長時的 post-delay、巢狀 tag、重複發射的 heralding `occurrence`、QICK 版本耦合，以及 Repeat、Branch、LoadValue、TableLengthPulse 的轉換，當時留給實作 spec。

## 實作前的 builder 與 program 分工

原案讓新基底直接繼承 QICK program、共用新舊的 dmem 緩衝和 route 保護。使用者容許為維護而適度覆寫 QICK 方法。Reps 與 shot body 靠覆寫 `make_program` 依原順序在初始化結束、body 開始、body 結束各插一個不發指令的標記，迴圈取 `self.loops`；模擬只讀兩個 body 標記之間，`final_wait`、`final_delay` 等外殼只驗型別。第一版在具名 timeline 的 body 拒絕 `wait_auto`／`resync`，不限制外殼的 `final_wait`。使用者接受 program 層的 `with self.join()`／`j.branch()`、`with self.repeat(...)`、`with self.branch(by=...)`／`b.case()` 草圖，dmem 表在 `_initialize` 宣告、body 使用。使用者把 retry、early stop、進度歸 builder；自行寫 program 的作者自己實作。

舊 builder 管 `.add(...)` 序列、`declare_sweep`、rounds／retry／early stop／進度／Stop／Schedule 整合，並 deepcopy cfg。使用者認為手寫版比包裝更易讀，要求重想 builder。只留取數執行器會失去 inline 序列與不用拆 init／body 的優點；手寫 program 在 emit 時自動宣告又不像原生。當天採 `with sched.builder(soc, soccfg, ...) as b`：範圍內任何位置可宣告 sweep，並像 `_body` 那樣記錄操作，例如用 `length = b.sweep("length", cfg.length)` 取得掃描值，再呼叫 `b.delay(length)`；離開範圍才建 program，此時才報錯。宣告入 `_initialize`、掃描變迴圈、發射依序入 `_body`；範圍之後用 `b.acquire(rounds=..., retry=..., stop=...)` 取數。範圍內與 program 方法同名，含 `timeline=`、`join`、`repeat`、`branch`。當時計畫等模擬器改讀 macro 再遷移新 builder 和實驗，逐一比 `prog_list`；下節改變了驗收基準。

## A 階段實作改了什麼

以下檢查以 `f93a2d859` 和 QICK 0.2.436 為依據，原測試工作檔未入庫。

### Module 身分與作者入口

使用者選擇顯式 module，卻不再把 module 本身放入 macro 序列。作者在 `_initialize` 建物件後 `declare(module)`，在 `_body` 用 `emit(module, timeline=...)`。每次 emit 建新的 emission macro，時間和 tag 屬於這次發射，同一 module 可多次使用。共用通用 emission macro，module 自己提供 lowering；只有 preprocess 或 expand 確有不同行為才另立類別，並未令類別數加倍。`declare(cfg)` 沒有一致介面：現有 cfg 只涵蓋 Pulse、Readout、Reset，Pulse 有 cfg 外參數，TableLengthPulse、LoadWord 還需長度表或 index 暫存器。使用者認為不值得為此多一套機制。

新基底改繼承 `MyProgramV2`，直接繼承 QICK 的試法缺了 IR 編譯、模擬取數和分類取數，令相同原生寫法編出不同結果。Constructor 沿用 `reps`、`initial_delay`、`relax_delay`。A 階段讓新路徑 `declare`、`lower` 與舊路並存，刪舊路時才移除 `init`、`run`、`block_mode`。

### 驗收基準改為預期行為

逐位相等在實作遇到三個反例。Pulse 後接掃描 Delay，新路徑逐 module 移參考時間而多一條 `inc_ref`；舊路徑在 Python 層合併 cursor 和掃描值，只有一條。SoftDelay 由兩個時間暫存器、25 條指令降成一個、23 條，時間相同。Pulse 後接 DelayAuto 新路徑晚一 cycle；舊 cursor 用 `total_length` 進位到 44，DelayAuto 不看 cursor，卻取 QICK timestamp 四捨五入的 43，讓間隔比作者要求短約 56 ps。若硬要還原舊暫存器排法，IR 得讀 QICK 的內部 sweep 資料並重建 cursor。

使用者裁定應符合預期行為，不必重現舊設計的怪癖。當時規劃用 IR 時序計算器從編譯結果讀暫存器初值、迴圈步長、`inc_ref` 和時間欄位，逐點比對手算的 pulse、trigger 絕對 cycle 和 shot 結尾。`resync` 由硬體時鐘決定推進，計算器遇到報錯，不猜零。新舊差異改為一次性遷移報告，分出舊怪癖和要修的新缺陷；不驗指令數或暫存器排法，合併掃描推進的 IR 優化待辦。使用者採納把整段只進位一次提前到 B 階段，和改完所有 module、移除 block 一起做。A 仍用逐段進位，最後階段只刪舊路徑。

### Timeline 模型：不綁定參考時間，只存結尾

使用者指出原生 QICK 已把各 channel 的 timestamp 與 `ref_time` 分開。新 timeline 只是解除 channel 綁定，也應只存當前結尾、不存開始。預設 `"default"` 不等於參考時間，取代原先將兩者綁在一起的設計。

- 每條 timeline 記相對 reference 的結尾，最低為 0。Reference 前進 `d`，所有結尾改為 `max(0, 結尾−d)`。原生 `delay`、`delay_auto`、`wait_auto`、`resync` 不增 timeline 參數，照原生行為，不操作具名 timeline。這是介面取捨，不是准許在 body 用所有四種操作；早期 body 限制見上節。
- `emit(m, timeline=X)` 從 X 的結尾開始排這次的全部事件，再推進 X；省略 X 時用 `"default"`。帶 timeline 的 `pulse`／`trigger` 從其結尾加 `t` 起算，同時更新結尾，相當於 QICK 的 `t="auto"`；省略就按 QICK 從 reference 起算。同條 timeline 依序播放；重疊用另一條或 Join 分支。
- `delay_timeline(t, X)` 只增加 X 的結尾；`sync(X)` 移 reference 到 X 的結尾。只有原生 delay 類指令、`sync` 和下列結構規則移 reference。因為只存結尾，「等 X 完成再加 t」和「X 推進 t」已相同，取消 `delay_auto_timeline`。Timeline 不分 generator／readout，原生 `delay_auto(gens=, ros=)` 不變。B 階段 lowering 最後用 `delay_timeline(post_delay, X)`，不用 module 回報長度。

同一掃描有正有負時，套用零下限會成為折線，單一線性時間暫存器表達不了。舊記錄指出，原生 QICK 在最小值大於零時保留整條掃描，否則將整條歸零。T1 的 pulse 若有 `post_delay` 而 delay 從零掃起，前幾點間隔就會短於 `post_delay`。使用者採用無法逐點證明同號就編譯報錯、提示用 `delay_timeline` 的建議；成功編譯的各點才按該模型精確排程。

當時的結構規則是：

- Join 從母 timeline 的結尾分支，離開時把最大結尾回饋給母 timeline。Branch 為每條 timeline 取 case 最大值；有 case 推 reference 時，較短 case 補 `inc_ref`。
- Repeat 每圈、shot 每個 body 結束，都把 reference 移到已用 timelines 的最大結尾，再歸零這些 timelines。Body 先對齊才進 `final_wait`／`final_delay`，免原生 `delay_auto` 忽略最後一個 module 的 `post_delay`。進 Repeat 若有未用而仍未結束的 timeline 就報錯、提示先 `sync`，免每圈反覆扣減。
- 暫存器決定的推進只能走 program 提供的 `delay_reg_auto`，不經 Module；所有 timeline 的結尾都須可證不超過推進量的靜態部分，否則報錯。

使用者沒有採每 channel 一條預設 timeline。等 channel 空已有原生 `pulse(t="auto")`；若任何 timeline 的 pulse 都更新 channel timeline，會多一套更新方式；若還可寫入，會改原生 `delay_auto` 的等待。若日後有需求，再加入唯讀的 channel 空閒時間。

### 模擬器的範圍

當時使用者採用 C 階段的封閉子集：`declare_gen`、`add_pulse`、`declare_readout`，原生 `pulse`、`delay`、`delay_auto`、`trigger`、`send_readoutconfig`、`add_loop` 掃描，以及 `delay_timeline`、`sync`、emission macro、`join`、`repeat`、`branch`、`declare_table`、`load_word`、`scan_with`。前端直接讀 QICK 解析後的時間。Runtime 暫存器運算和跳轉（含依量測分支的 `read_and_jump`）、`asm_inst`、非 table macro 的 dmem 讀寫、`wait`、`wait_auto`、`resync` 當時規劃在產生資料前報型別與位置。當時實驗均由 modules 組成，直接暫存器、dmem、跳轉操作只在 modules 內，當時因而判斷既有實驗不會受這項限制影響；C 階段仍須驗每種既有 module 的 macro 形式。同日稍後，使用者另採 compiled frontend，不保留舊前端，接受不成為瓶頸的效能條件，並採用按指令效果決定運算支援的方案。這取代早期按 macro 型別和 runtime 運算禁令的範圍；依據見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。

## 接替裁定與依據

2026-10-30，使用者取消 builder 的 `with`。Builder 不管理資源生命週期，顯式 build 即可；取數交給 Schedule。2026-11-01，使用者再裁定整批遷移到 TimelineProgram，不保留舊 ModularProgram 或 Join／Branch／Repeat／ScanWith control modules。見 [ADR-0083〈Builder 與 Schedule 的職責〉](../adr/0083-program-macros-and-timelines.md#builder-與-schedule-的職責)與[〈Program 基底與 module owner〉](../adr/0083-program-macros-and-timelines.md#program-基底與-module-owner)。

主流程的掃描等待當時建議用原生 `delay_auto(sweep)`，免後續每個具名 timeline pulse 都要時間暫存器。作者指引與可能的 IR 優化尚待處理。B 階段 spec 還要定其餘 lowering、移除 block、整段進位與遷移差異報告。

檔頭的兩個原型是最初的時間層與前端比較；後來另做第三、第四個原型。原型、調查及 A 階段的逐例輸出未入庫。原型和實作依據見各節；本文沒有記未入庫原型的精確執行 checkout。QICK 依據是 0.2.436 的 `asm_v2.py`，含 `Macro`、`TimedMacro`、`_make_asm` 的 preprocess／translate 順序、`AsmV2.extend_macros`。Repo 當時的原處是 `lib/zcu_tools/program/v2/` 下的 `modules/`、`macro/`、`ir/`、`simulation/`（`vector.py`、`timeline.py`、`frontend.py`）。10-14 的原裁定在當時的 `docs/adr/draft/simulation-environments.md`〈Compiled frontend 與小介面依賴〉；現行的編譯接縫見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。後續程式介面另見 [IR 時序分析](../../lib/zcu_tools/program/v2/ir/README.md#compiled-timing-analysis)與 [compiled request builder](../../lib/zcu_tools/program/v2/simulation/README.md#compiled-request-builder)，不供重做舊原型。
