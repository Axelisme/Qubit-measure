---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../adr/0063-persistence-ownership.md
  - ../adr/0065-cfg-editing.md
  - ../adr/0069-experiment-core-and-frontends.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0074-flat-readout-module.md
basis:
  repo:
    main: de076f5488fbd0d446c425064f86665f5cdd44e3
    integration: c2215c65c678316cb8013f2ea43339f4f32b9692
  external_sources: none
---

# Module metadata 隨設定保存

## 結論

每個 module 都可用 `metadata` 保存給人看的資料，waveform 不加。Metadata 隨 Library Spec 展開到 Cfg 和 program native cfg，讓人直接查 Run 存檔的 `docs/cfg`。實驗與 program 不讀這些值。原本的頂層 `desc` 移到 `metadata.desc`。欄位契約見 [cfg_model README](../../lib/zcu_tools/cfg_model/README.md)。

Library 條目和寫回 Edit 對話框在表單下方列摘要，透過 Key/Value 表格彈窗編輯。Agent 可用自己的入口改同一份 Spec。寫回沿用整個 module 的提案，其他欄位有變也保留 Run 當時的 metadata。這次由 single-qubit RB、singleshot GE 和 mux singleshot GE 寫入 fidelity。

Metadata 不變更 Library 容器或實驗的 `cfg_schema_version`。本討論以 Library 2.0 為基礎；並行落地的 CZ gate 因新增 `gates` 分組另升到 2.1。舊 Library 用[離線工具](../storage-format-history/module-descriptions.md#library)搬移頂層 `desc`，框架不辨識或轉換舊欄位。

## 問題

操作員想知道某個 π pulse 或 readout 曾量到多少 fidelity。當時 single-qubit RB 的 target fidelity 沒有寫回，singleshot GE 的 fidelity 也只留在分析結果。把這些數值放在 component 下，一旦 slot 換綁 module，數值就可能指向舊 module，畫面上卻看不出來。原有的 `desc` 雖然和 module 一起保存，生成表單時卻被略過，提交其他修改就可能把它清掉。

2026-12-05，使用者：「我也认为一个可能的改动是，我允许让 module 自带一些 metadata。比如说，你可能 PyPost 它带它自己的 fidelity， 这个东西是做实验用不到的，但是是给人看的。然后可能 writeback 可以写它，就标记说我现在测的这个东西是多少 fidelity 之类的。」語音輸入的「PyPost」指 π pulse。

## 考慮過的選項與比較

**欄位與存檔。** 比較了自由 mapping、具名子模型和直接加 `fidelity` 欄位，也比較只存在 Library Spec 與一併帶進 Run cfg。選擇由寫入者命名的 mapping，讓每種 module 都能加新資訊，不必改 schema。Key 為非空字串。值須能寫成 JSON，可用巢狀 list 或 mapping，不接受 NaN 或無限值。空 mapping 等同未填。若只留在 Spec 快照，查閱 Run 的 cfg 時就看不到這些值。Measure 表單暫不顯示 metadata，Convert to inline 不帶原 module 的量測紀錄。

- 2026-12-05，使用者：「第一题我会选 A， 这样子维护会比较方便一点，因为这种东西不断的在更新。B 的话很容易就要处理迁移问题了。」「第二题的话，我会选 A， 这应该是每一个 module config 都值得有的栏位。这样子的话，基于这些 module 的资讯跟这些 module 的参数才可以比较好的呈现在一起，人读起来会比较方便一点。如果你是放到 component 下，我换一个绑定的 module， 那些参数就失效了。但重点是，你不会知道它失效了，你要自动侦测清理也很麻烦，这是我的考量。」
- 2026-12-05，使用者：「3的话，就是我要的，我就是要让 config 的栏位就是多这些资讯，存档的时候可以直接看，重点是给人看，而不是给程式执行。所以它真的就是类似 DECS， 只是 DECS 是人类的描述，人类语言的描述，所以我会选B 吧，如果我没理解错的话。」語音輸入的「DECS」指 `desc`。
- 2026-12-05，使用者：「值的类型，我觉得只要可以序列化，Python 读得懂，应该就可以了。」「然后表单的部分，可以先选 A， 要怎么呈现 metadata 还没有什么好想法。」

**編輯器。** 先比較在表單內嵌表格與用按鈕開彈窗。選擇彈窗後，再看三個原型：
- A 在 Name 旁放按鈕，彈窗用 Key/Value 兩欄表格，Value 填 YAML flow。錯誤能標到個別列。
- B 在表單下方常駐摘要，彈窗用 Key／Type／Value 樹。
- C 在 Name 旁放小按鈕，彈窗用 YAML 文字框。

選 A 的表格彈窗，加 B 的常駐摘要。摘要每行一個 `key = value`，`desc` 排第一行，唯讀時仍可看。Library 的 OK 一次提交，Cancel 不寫；寫回彈窗的 OK 只改草稿，Apply 才寫 Library。

- 2026-12-05，使用者：「那就按钮加弹窗吧。记得正式实作前给我看一下 prototype。」「我会选择 A 的弹窗加上 B 的区块。」

**編輯入口。** 條目編輯器保留完整 Spec，GUI 和 agent 各有入口。Agent 用 `context.ml_edit` 或 `context.ml_create_from_role` 的 `["metadata"]` 替換整份 mapping，或用 `["metadata", "<key>"]` 設定一個 key。Metadata 與其他 edits 同批驗證，有錯即回報路徑，不寫 Library。描述曾考慮升為一般表單欄位，或保留頂層欄位但改由專用編輯器處理；選擇併入 metadata，讓給人看的資訊只存一處。

- 2026-12-05，使用者：「我的设计想法是，有一个编辑器，下面有着全部的资讯，就这个模块全部的资讯，然后有一个 GUI 表单的显示端，然后这个显示端可以用一些自己内建的客制化的 UI/UX 来让用户去修改这个模块的内容。Agent 呢，则是透过 ML-edit 去修改这个模块的内容。也就是说，这两个东西是面对不同对象提供的交互界面接口。你说 metadata 不是表单栏位，所以 agent 不能改。它事实上是说，因为用户看不到，所以 agent 那边不能改，所以是不合理的。因为他们应该是各自用各自的入口去改背后的资料」
- 2026-12-05，使用者：「我会选 A 或者 B。哦 ，C 也有可能。C 好像也不错。」「我建议 C， 然后既有的可能就遵照迁移流程，走迁移工具来更新版本之类的吧。」

**寫回。** 新增只改 metadata 的提案，能在 Apply 時只補個別 key，但會多一種跨層的提案。選擇保留[完整 module 提案](../../lib/zcu_tools/gui/app/measure/writeback/README.md#complete-module-proposals)，從 Run 捕捉的 Spec 出發，只改 producer 負責的 key。比對受測 module 與來源時忽略 metadata，允許等值的 inline 副本。若 Run 後 Library 的 metadata 有變，Apply 仍會寫入提案版本；「Changes from library」會列出增減。是否過時由人判斷。

- 2026-12-05，使用者：「写回的部分，应该是 A 吧，但我不想要写其他栏位就把我这些资讯给清掉。然后5/2就保留吧。应该说，我不太想让实验之间有这种太细节的耦合，有人判断会比较简单可预测。这样的话，你就不需要解析它是不是有哪些栏位，是不是合法的之类的。」

**首批寫回。** 比較了只接 RB、再接 readout、再接 CZ RB。選擇同時接 RB 與 readout，不等 CZ gate module 落地。[Single-qubit RB](../../zcu_lab/v2/twotone/rb/guide.md)只對符合 Run 固定來源的 X180／X90 target pulse 提議寫 `fidelity` 和 `fidelity_ci95`。[Singleshot GE](../../zcu_lab/v2/singleshot/ge/guide.md)的 Primary 與 Post 提案帶相同的 assignment fidelity，避免後套用的提案把值拿掉。[Mux singleshot GE](../../zcu_lab/v2/mux/singleshot_ge/guide.md)按 tone 順序寫一份完整清單，未分析的 tone 用 null。

- 2026-12-05，使用者：「那就先B 吧。C 好像也可以。我说的是第6题。」「F4可以。」「F5都可以」

**遷移與版本。** 比較了替 Library 加版本與升級鏈、擴充長期升級 CLI、放一支獨立工具。選擇放在 [`migrations/`](../../migrations/README.md)，預設只預覽，套用前備份；若已有 `metadata.desc`，報衝突而不覆寫。Library reader 仍逐條依現行 schema 驗證，不會順便遷移。Native Run 的 Load 會忽略未知的 module 欄位，新版可忽略舊 `desc`，舊版可忽略新 metadata，因此不因這次更動升 major 或 minor。

- 2026-12-05，使用者：「关于迁移与升版我的要求是，框架内部不要有兼容邏輯，但麻煩在獨立的migration模塊中加入遷移工具，我讓agent幫我把既有的資料升級格式」。對不升實驗 cfg 版號，使用者同日答：「确认。」

## 被否決的選項與理由

- 不用具名子模型，也不只接受 scalar 或一層 list。前者讓新增紀錄種類也要改 schema，後者排除了可序列化的擬合摘要。也不把 `fidelity` 和執行欄位並列，不限 pulse 或 readout，不放在換綁後無法辨認失效值的 component 上。
- 不只留 Library Spec 快照，因為操作者要直接查看 Run cfg。不在 Measure 的 slot 選項旁顯示 fidelity，呈現方式還沒有定案。
- 不在表單內嵌編輯表格，以免擠占版面。原型的樹狀彈窗未採用，YAML 文字框不如表格能指出哪列錯，Name 旁的按鈕也不能取代常駐摘要。不為 agent 保留「改檔後 reload」這條唯一途徑，因為能否編輯不應取決於 GUI 是否畫出欄位。
- 不保留頂層 `desc`，不論是編入一般表單或另行編輯，都會讓給人看的資料分兩處存放。
- 不新增只改 metadata 的提案，也不因調參清空 metadata。讓每個實驗判斷其他實驗寫的值何時失效，會增加耦合。也不在 Library 加 run ID 或時間當作來源記錄。
- 不把這項改動疊在 CZ gate module 上。共用欄位不依賴 `gate/cz`；兩邊可以並行，後落地的一方再核對整合。CZ RB 寫回另議。
- 不加 Library 版本升級鏈，也不擴充長期 CLI。容器未變；使用者要的是與框架分開的單次遷移。也不把所有含 module 的實驗 cfg 升 major，否則舊 Run 將失去可正常還原的 cfg。

## 留下的問題

- Measure 表單日後在哪裡、用什麼方式顯示 metadata，尚未決定。
- 等 CZ gate module 落地，再處理 `two_qubit/rb` 與 `heralded/rb` 的 fidelity 寫回。
- `ml_edit` 的一般欄位仍按 Form wrapper 定址，不按 Spec 定址。使用者在 2026-12-05 判為瑕疵：「然后你看到的那个跟着 GUI 表单的结构走的那个问题，那确实是瑕疵，请你登记到 backlog」。已記下另議。
- ADR-0069 的文字仍需補出共用、只供顯示的 module 欄位這個邊界。
- 既有資料由使用者指派的 agent 執行遷移。這次交付工具，不對使用者資料執行。

## 依據

- **遵循 [ADR-0090](../adr/0090-working-document-validation.md#資料表示與完整性)。** Library 不存 provenance，Run 的 [ParameterSnapshot](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)仍保留持久 Specs。Module 的量測摘要不是來源記錄。讓 cfg 也帶這份摘要，是為了直接讀取當時用的設定。
- **使用者推翻 ADR-0065 在 basis commit 上的〈共用機制與領域 owner〉規則。** 現行分工見 [ADR-0089〈Library 與 Inspect〉](../adr/0089-inspect-document-commit.md#library-與-inspect)。舊規則讓生成器略過 `desc`，提交時也不保留。使用者選擇把描述改存 `metadata.desc`，由條目編輯器保留，生成器仍不把它當成執行參數。
- **區別 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#cfg-欄位改名與-schema-版本)。** 移除實驗自己的 cfg 欄位要升 major。這次移除的是共用、只給人看的 module 欄位。Native Load 忽略未知欄位，故不升版；使用者在 2026-12-05 確認。
- **遵循 [ADR-0072](../adr/0072-module-boundaries.md#共享核心-core-與-cfg_model) 的容器版號規則。** 改的是 Spec 欄位，Library header 和容器沒改。
- **區別 [ADR-0074](../adr/0074-flat-readout-module.md#表單與持久資料)。** Readout 平鋪後由作者手動重建舊條目。這次只是搬移一個描述欄位，使用者要求提供離線工具。兩次都不在框架內加相容讀取。
- **使用者推翻 [Measure authoring](../../zcu_lab/v2/measure-authoring.md#執行與分析契約) 的原規則。** Singleshot GE fidelity 原先只留在分析結果。這次也寫入 readout module 的 metadata；`ge_s` 仍只留在分析結果，兩者都不寫成 point 參數。
- **遵循 CZ gate module 的寫回取捨。** 那次決定寫回其他設定時保留 local-Z 修正。這次也讓改其他欄位的寫回保留 metadata，不由寫回流程自行判斷是否該清除。

原始工作檔、討論與 UI 原型未入庫。

## 後記

2026-12-05 稍後的討論改了 agent 的編輯入口。使用者問：「能不能精簡啊，就像我把library的修改改成讓agent直接去改檔案，或是像pi agent框架那樣只有四個工具，但覆蓋所有用途」，並以「10A 11A  9A 12A」裁定 agent 改 parameters、library、aliases 一律直接編輯檔案，再呼叫 `context.reload`。`context.ml_edit` 與 `context.ml_create_from_role` 隨之移除。Agent 改 metadata 時，直接編輯 `library.yaml` 中該條目的 `metadata` mapping。

因此上文三處不再適用：〈編輯入口〉中 `["metadata"]` 與 `["metadata", "<key>"]` 兩種路徑；〈被否決的選項與理由〉中「不為 agent 保留「改檔後 reload」這條唯一途徑」一條；〈留下的問題〉中 `ml_edit` 按 Form wrapper 定址的瑕疵。兩個入口改同一份 Spec，能否編輯不取決於 GUI 是否畫出欄位，這兩點仍然成立。見 [Agent 編輯規則討論](2026-12-05-agent-edit-contract.md) 與 [ADR-0075〈Agent 編輯規則〉](../adr/0075-agent-interface-layers.md#agent-編輯規則)。
