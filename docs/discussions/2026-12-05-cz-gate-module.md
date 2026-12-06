---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - 2026-11-23-form-ref-not-copy.md
  - 2026-11-24-swept-drive-cfg-minor.md
basis:
  repo: 55fd73d2a9a1f607667a9494716e67437cd25f50
---

# 一個 library gate 保存兩路 CZ 與 local Z

## 結論

使用者選定在 library 加 `gates` 分區。`gate/cz` 把兩個有序元件名、兩支 inline pulse 和兩個 local Z correction 存成一筆，由 coupler 的 `module.cz` 選用。寫回以本次 Run 的 gate 為準，只改該實驗校準的欄位。`CZGate` 對齊播放兩支 pulse；序列讀 correction 並自行推進 frame。分組與 slot 規則記在 [ADR-0072](../adr/0072-module-boundaries.md#library-分組與-module-slot)，既有 point 按[操作指南](../../zcu_lab/v2/two_qubit/guide.md#rebind-an-old-point)手動重綁。

## 問題

同一個 CZ 原來拆成五筆：兩支 library pulse、兩個 module slot 和一筆 `ext.cz_phase`。表單只在需要讀 correction 時核對相位記錄的元件名。寫回時若只採用一支 pulse 或只更新角度，下一個實驗可能讀到不同次校準的 pulse 與角度。把資料合成一筆後，還要決定 gate 能不能播放，以及改 pulse 時怎麼處理舊 correction。

## 考慮過的選項與比較

| 問題 | 比較 |
| --- | --- |
| 把 gate 放在哪裡？ | Library 的 `gates` 分區沿用 slot、Library 編輯和 module 寫回，代價是 library 格式升版。存成 coupler 參數 `ext.cz` 不用加分區，但要為表單和寫回加另一條路徑。 |
| 子 pulse 是否保留 key？ | 初案讓子 pulse 接受 key 或 inline。Key 能共用 pulse，但 Run cfg 只有實際播放的值，沒有原 key。全用 inline 可以取 Run 的值，並保留表單試調；波形仍可引用 waveform key 或 arb 資產。 |
| Gate 自己播放嗎？ | 只存資料會讓各實驗繼續安排兩線。可播放的 module 沿用 `TwoPulseReset` 的共同起點與最晚結尾做法。掃參的實驗仍可選擇拆成兩支 pulse。 |
| 改 pulse 時怎麼處理 correction？ | 清成 null 會擋 RB 與 CZ optimize，直到重測。保留原值給下一次校正參考，但由操作員判斷是否仍適用。首次建立仍允許 null，表示未量。 |
| 角度欄位要改名嗎？ | `virtual_z_qubit1_deg`／`virtual_z_qubit2_deg` 可用來標出用途；沿用 `correction_qubit1_deg`／`correction_qubit2_deg` 不必再改一組名字。值仍是每個 CZ 後加到 frame 的角度，等於 Local Z 量得斜率的負值。 |

表單遵循[預設引用 library 的先例](2026-11-23-form-ref-not-copy.md)，只引用一次 gate，試調才 Convert to inline。[掃頻 drive cfg 的先例](2026-11-24-swept-drive-cfg-minor.md)曾允許兩支來源 pulse 的載波不同，因為 Run 會一起覆寫。單一 gate 要保存一個共同載波，這次取消該例外。此次也改了 cfg 欄位，按 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#cfg-欄位改名與-schema-版本) 升 major，不是原先只放寬值域的 minor 變更。

## 被否決的選項與理由

- 不加分區、存 `ext.cz`。既有 Slot 不讀該參數，Library 編輯和 module 寫回也不能沿用。
- 讓子 pulse 引用其他 pulse key。要保留 key 得擴充 Run 記錄，而且修改被引用的 pulse 會改到 gate 的播放資料。使用者改選子 pulse 一律 inline。
- 把 gate 做成只存資料的 module。使用者選擇讓它自行播放；單一 module 自動修改後續 pulse 的相位則會跨到序列管理的 frame，這次不做。
- 改 pulse 後清空舊 correction，或把欄位改名。清空丟失校正起點，改名不改變角度的意義。
- 同時加通用 module metadata。它影響所有 module 型別，和 CZ 的合併無依賴，另行處理。

## 留下的問題

Library 日後是否仍保留分區，尚未決定。自動推進 virtual Z 與提醒重測 local Z 也不在這次改動內。脈衝或 bias 改動後，原 correction 是否仍可用，由操作員判斷。

## 依據

使用者於 2026-12-05 選擇增加分區：「我其实不是很满意 coupler 下有一个子分类叫 get 叫 real 叫 post 之类的，就有一点鸡肋这一层中间层，但先不管，那你就先叫 get 吧，之后我再想办法怎么处理它。然后你举的这个例子，确实是我会想要的。然后我也确实是要动 library 格式。之后我应该会设计让 library 对于到底有几种 module 分区是无知的，甚至是根本没有分区。对，暂时先多加一个分区。」語音轉錄中的「get」指 gate，「real」指 readout，「post」指 pulse。後來他收窄子 pulse 格式：「那我觉得统一用 inline 吧。不要内部再 reference 其他 pulse」。

對可播放 module，他說：「然后关于第一点，我倾向加一个 module。当然，如果你这个实验本身就是在扫这个 module 的参数，你可以选择是一样用这个 module， 或者是把它拆开成底层，就按需处理。就像我做 reset 的校正一样，我有一些是直接用 reset module， 有一些是拆开成底层的 post。」對 frame，他說：「关于 virtual z，我理解為目前program與module框架的瑕疵，我有在考慮設計一些自動增加phase的設計，目前可以先用簡單的做法。」

對保留校準值，他說：「写回改动了 post， 我自己认为啦，其他的就不用动，不用清，因为就算它是无效的值，它也许给定了后续校正的范围也说不定，就是可以拿来作为参考。清空就丢失资讯了。然后这个 post 到底合不合法呢？目前我是交给使用者负责，之后有可能设计一些机制来提醒使用者要做一些后续校正流程。」對表單只顯示一個 gate 與允許 null，他答「1a 2可以」。對沿用 correction 欄位名，他答「好，那就 A 吧。」

對另行處理 module metadata，他答「1a」，並說：「那个 module data， 你帮我建一个 test， 我让另外一个 agent 来负责。」語音轉錄中的「test」指 task。原始討論未入庫。
