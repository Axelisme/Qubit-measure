# cfg_model — 共享配置核心

**Last updated:** 2026-12-05，module metadata 與 inline CZ pulse

**讀者：** framework-dev。配置模型、持久 Spec 與 materialization 邊界速查。

`cfg_model` 提供純資料配置模型與具名依賴契約，執行與 I/O 由 consumer 負責。
Caller 從 package root import 公開名稱。

`Slot` 宣告捕捉的 library 來源，`copy=True` 建立 inline 初值，`set` 只套用到 copy。缺來源時，Form 的 required 欄位留空並標 Invalid，nullable 且預設 None 的欄位停用且有效。作者在 factory 中明確選用 Slot 或 Template。`Template.seed_metadata` 以 root-relative canonical Form paths 宣告來源與校準提示，Form 只合併採用的 Template 自身 metadata。這些節點只保存宣告；TemplateDef 展開仍只改 Slot path。

`Template.bindings` 提供任意具名替換，是模板佔位符唯一的綁定來源。
`TemplateDef.placeholder_names()` 列出展開 seeds 所需的 binding 名稱，包含 nested format specs，不包含 escaped braces 或 Slot 的 consumer options。
`TemplateDef` 建構只驗語法，展開時缺 binding 就報 `ValueError`。展開保留 escaped braces，不解析 alias、不讀寫檔案。

- `ConfigBase` 提供 Pydantic 欄位驗證、巢狀更新與序列化。非 module consumer 的行為保持不變。
- `DeviceName` 是帶 `DeviceNameHint` 的字串 annotation，表示非空、非全空白且不含 ASCII `.` 的儀器名稱。點號用於 component 路徑與 record 攤平欄名的分隔。公開的 `validate_device_name(name: str) -> str` 回傳有效名稱的原字串，無效名稱則拋出指出名稱的 `ValueError`。DeviceName 與 DeviceManager 註冊共用這項規則，不查詢儀器、不做 I/O、不改序列化。有效名稱不 trim，前後空白、大小寫、Unicode 與其他字元維持原樣，不增加其他字元限制。可選名稱寫 `DeviceName | None`。Form adapter 將標記轉為固定捕捉的建議清單，Core 不依賴 GUI。
- `FieldMeta` 在 core 與持久 Spec 欄位承載 label、unit、decimals、description、group、readonly 與 element_label，不改 cfg 驗證或序列化的值。group 是 MCP schema 可用的前端中立分類名稱 hint。前端用 `get_field_meta` 讀取，並決定實際的 widget、排版與折疊行為。`readonly=True` 由上層 Form core 強制執行，同值寫入通過，不同值拒絕；element_label 提供 picker label。選填 calibration 接受 uncalibrated／None，供 Form 的逐位置 seed metadata 宣告校準狀態；None 表示未知。它不驗證 calibration 數值，也不推論缺值的校準狀態。
  `FieldMeta.unit` 只標示 cfg 值的顯示單位，不換算數值，也不指定磁碟軸單位。表單呈現見 [form adapter 的 `Display` 投影](../gui/form_adapter/README.md#依賴方向)；磁碟單位與換算由[存檔軸的 `unit`／`scale`](../../../zcu_lab/v2/experiment-authoring.md#存檔軸用關鍵字固定座標不塞進-result)定義。
  表單的欄位推導與唯讀規則見 [ADR-0073〈Form 的形狀與初值〉](../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值)。
- `Expr`、`Range`、`LogPoints`、`Hidden`、`Slot` 與 `Template` 是前端中立的起始值宣告。求值與來源讀取由 Form consumer 負責。`Hidden(value)` 攜帶 core 單位的 literal，包含明填 None；Form 隱藏欄位並保留 core 驗證。`Hidden()` 保留普通 core 欄位的 default 還原語意。`Template.set`／`Slot.set` 接受 dotted Spec 路徑的 `Hidden(value)`，不宣告值的來源或更動 Run。`LogPoints.include_zero` 預設 True，False 請求正值 Log／List；分支與產生規則由 form_adapter 擁有。固定欄位使用初值與 readonly。FormNode 的 list 按位置提供 model 元素或 scalar list 的初值，各位置的唯讀值可以不同。`TemplateDef` 的持久 Spec 目錄由呼叫者注入，Form 保留各範本的非 lock 初值與 input projection，不以單值 Literal 實作 lock。還原保留唯讀欄位的存檔值，不重算宣告初值。Core cfg 自有的單值 Literal 仍保留其固定值語意。
- `Template.set`／`Slot.set` 可提供 typed model-list 初值。List 元素以原 Spec 欄位名對應 literal 或 Expr 等 seed，consumer 按原 schema 遞迴驗證，不改 annotation。它不把 scalar list 擴成逐項編輯，也不產生 mux group 或校準政策。
- Pulse 與 Pulse readout 依模型宣告結構排列主要欄位，順序為 Waveform、Gen ch、Frequency、Gain。Pulse、pulse readout 與 mux tone 的 Frequency 單位為 MHz，Gain 單位為 a.u.，表示 DAC full-scale fraction，範圍為 [-1, 1]。`Gain` 以欄位的 ge／le 限制驗證固定值。QICK sweep gain 不在 cfg 層檢查範圍。Form 不另設前端排序表。Pulse 的持久欄位仍為 `ch`，Pulse readout 仍為 `gen_ch`；儲存形狀與驗證不因排版改變。Mux readout 沒有 waveform，不新增該欄位。
- `Range(start, stop, expts)` 的端點接受數值、`Expr`、expression 字串或 `None`。字串在建構時轉成 `Expr`，不當場求值。`None` 表示 Form 中可見空白且必填的端點，不是 0／1 或可執行預設。即使對應 input key 缺席，生成 model 仍要求操作員填入數字才能提交。另一端點與 `expts` 不受影響。Literal 與 `Expr` 端點沿用既有語意。
- `WaveformSamples` 由 core.waveform_format 擁有。它攜帶一次 asset 讀取的 reference time axis 與 normalized I/Q samples，不從 cfg_model re-export。
- `module_arb_keys(spec, resolver)` 沿能解析的 typed child refs 取得 arb data key。不讀資產，也不 materialize module。
- `ModuleSpec`／`WaveformSpec` 表示持久候選，保留具體 key 的 child 引用。兩個 `spec_from_raw` 入口驗證持久值，不查 library 或 assets，不將 runtime 資訊轉成字串。
- `partition_module_spec(raw)` 與 `partition_waveform_spec(raw)` 接受現行欄名與 discriminator 的 JSON mapping，回傳 `SpecPartition(spec, unrecognized)`。它們把巢狀未知欄位分出來，保留原名原值，已支援的 leaf 不另存。List 中的未知欄位保持原 index，沒有未知欄位的元素以空 object 佔位。缺少或非法的已知欄位、未知 family 仍 raise ValueError。輸出 Spec 再經普通 strict reader 驗證，runtime 不接受 extra。這兩個介面不處理舊 type、欄名或單位，也不解析引用。
- `spec_types` 集中持久 Spec union 的展開。`concrete_spec_types` 供 TemplateDef 檢查宣告中的具體型別；`is_module_spec_type`／`is_waveform_spec_type` 供 library consumer 判定 family，接受已宣告型別及其 subclass。
- `ModuleCfg`／`WaveformCfg` 表示已展開的執行參數。它們只提供欄位驗證與 `set_param`，不建立 program runtime 物件。
- Module 的 `metadata` 隨 Spec、materialized Cfg 與 program native cfg 保存，waveform 沒有此欄位。人類描述存為 `metadata.desc`。`ModuleMetadata` 接受非空字串 key 與有限 JSON 值，含巢狀 mapping、list 與 null。錯誤指出 metadata 內的位置。缺省與空 mapping 等價，序列化省略空 mapping。`set_param` 與執行不讀 metadata。Library 的無效條目政策見 [resources/context](../resources/context/README.md#module-library)。
- `readout/pulse` 獨立持有平鋪的 generator／ADC 欄位與 waveform。唯一 `freq` 同時供 generator／ADC 使用，waveform 仍可引用 key。Readout 不引用 Pulse，也沒有 DirectReadout；Reset 的 Pulse 引用保持不變。Pulse cfg 不保存 `ro_ch`，ADC matching 由 program runtime 提供。
- `readout/mux` 的持久 Spec 與數字 cfg 共用驗證。Module 明填 generator、Nyquist zone 與 mixer；有序的 1 至 8 筆 tones 各自保存頻率、gain、phase 與 logical ADC channel。每筆 tone 的選填 label 預設空字串，隨 Spec、cfg 與 library 保存，只作顯示且可重複。Tone 序號定義資料軸，program 不解讀 label。時間使用共用 const duration 與 ADC window，不含 waveform、逐 tone 引用或 sweep。整個 module 可透過固定 snapshot 的 key materialize；`set_param` 拒絕更新，caller 必須重建數字 cfg 與 program。
- `gate/cz` 的 Spec 保存兩個 qubit 元件名、各自的 inline PulseSpec，以及可為 null 的 virtual Z correction（度）。子 pulse 不接受 library key，但 pulse 的 waveform 仍可引用 waveform key 或 arb 資產。Materialize 後，兩線的 freq、gain、phase 及前後延遲都是有限 scalar。兩線的 freq、正值 envelope length、pre-delay 必須相等，post-delay 可不同。Correction 由序列使用，program module 不套用。Library 的 `gates` 分組見 [ADR-0072](../../../docs/adr/0072-module-boundaries.md#library-分組與-module-slot)。
- `reset/herald` 與 `reset/mux_herald` 的 Spec 保存 `readout` 和可選 `prepare` 的 inline Spec 或 library key。Mux `keep` 的 key 在 YAML 用加引號的十進位字串，materialization 轉成完整 tones 列表中的整數位置。普通 `ResetCfg` 不含 herald，`ResetWithHeraldCfg` 才接受兩種 herald。
- `CfgInputMap`／`CfgInputValue` 是 factory 的未驗證唯讀輸入，接受 recursive mapping／sequence 與 `ConfigBase` token。具體 factory 仍按自己的 schema 驗證，不因 token 已是 model 就信任它。
- 兩個 cfg factory 透過 `CfgValidationContext` 注入 `ModuleResolver` 與 `WaveformAssetInfo`。單次 materialization 共用引用鏈，錯誤保留 root、chain 與期望 family；既有 cfg child 也重新驗證。
- `ReadoutClassifier` 以 `mode` 區分 `CircleClassifier`、`LinearClassifier` 與 `Centroid3Classifier`。Centroid3 保存有限且相異的 g/e/f 中心與必填有限 3×3 training confusion，rows 準備態、columns 量到的態，順序 g/e/f。Pulse readout 與每筆 mux tone 的 `classifier` 預設 None，表示尚無校準，欄位歸 Advanced 群組。中心、radius 與 threshold 使用原始積分 ADC 值除以積分長度的座標，不扣 IQ offset。Linear angle 使用 radians，以 `exp(1j*angle)` 旋轉。Circle radius 可缺，提供時須有限且 >0。Circle 與 linear 矩陣可缺，提供時只驗有限值與形狀（circle 3×3、linear 2×2）；rows 是真實／準備態，columns 是量到的態，順序為 g/e/other 或 g/e，不轉置、不限制值域或 row sum。Readout 宣告和播放不執行分類。
- Scalar leaf 由 Spec／Cfg 共用。純 Spec 驗證拒絕 composite runtime cfg、QICK sweep、array，以及已綁定資產的 arb leaf。複數只用於 classifier 的 g/e/f 中心，持久表示沿用 `core.complex_codec` 的 `{__complex__: [re, im]}` tag。Classifier model 會編解碼這個 tag；其他 Spec leaf 仍拒絕 Python complex。
- `WaveformAssetInfo` 提供固定 scope 的 duration、samples、exists 與 path_for。Existence 和 path 查詢只驗 key 與檔存在，不讀 bytes。Provider 擁有 archive 驗證與 I/O，consumer 不重做這些工作。Arb binding 不序列化，cfg deepcopy 保留同一 owner，不凍結 bytes。

本 package 只依賴外部函式庫、utils、core.waveform_format 與 core.complex_codec，不 import `program`、`resources` 或 GUI。
Asset provider 固定目錄，不凍結 bytes。每次讀取都反映該目錄內的當下內容。

Readout 的跨 owner 契約見 [ADR-0074](../../../docs/adr/0074-flat-readout-module.md)。
