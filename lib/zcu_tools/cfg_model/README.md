**讀者：** framework-dev。選擇持久 Spec、執行 Cfg 或表單初值宣告，查各自驗證的範圍。

# cfg_model — 共享配置核心

從 `zcu_tools.cfg_model` 匯入[公開名稱](__init__.py)。[ADR-0072〈共享核心 core 與 cfg_model〉](../../../docs/adr/0072-module-boundaries.md#共享核心-core-與-cfg_model)規定依賴方向：此處不做檔案 I/O，不建立 program 或 GUI 物件。

要保存引用或展開執行設定，先查[驗證與展開](#驗證與展開)。欄位與單位見 [Module 模型](#module-模型)。只改表單宣告時，查[初值與提示](#初值與提示)。

## 驗證與展開

| 要處理的資料 | 入口 |
| --- | --- |
| Pydantic 配置及巢狀更新 | [`ConfigBase`](base.py)。 |
| 持久 `ModuleSpec`、`WaveformSpec` | [`module_spec_from_raw`、`waveform_spec_from_raw`](materialization.py) 驗證內容，保留 child keys，不查 library 或 assets。Arb key 的檢查時機見 [ADR-0008〈Arb 引用只在解析波形時檢查〉](../../../docs/adr/0008-cfg-editor-session.md#arb-引用只在解析波形時檢查)。 |
| 將未知欄位分離供修復 | [`partition_module_spec`、`partition_waveform_spec`](partition.py) 用現行 schema 分出未知欄位，保留 list 原位置；必填欄位不合法或 family 不識別仍報錯。這不是遷移舊名稱、單位或型別的入口。 |
| 展開成 `ModuleCfg`、`WaveformCfg` | [`ModuleCfgFactory`、`WaveformCfgFactory`](materialization.py) 透過 [`CfgValidationContext`](dependencies.py) 注入 resolver 與 asset provider。一次展開共用引用鏈，重新驗證已是 Cfg 的子項；錯誤保留根、鏈與預期 family。 |
| 查支援的持久 family | [`spec_types`](spec_types.py) 提供具體型別展開及 family 判定。 |

[`CfgInputMap`、`CfgInputValue`](inputs.py) 是未驗證的遞迴唯讀輸入；接受 model token 不等於信任其內容。[`WaveformAssetInfo`](dependencies.py) 規定 duration、samples、path_for；provider 擁有 I/O 與封存驗證。Arb binding 不序列化，deepcopy 保留 owner，不凍結資產 bytes。取樣格式見 [core.waveform_format](../core/waveform_format/README.md)。

## Module 模型

- [`PulseSpec`、`PulseReadoutSpec`、`MuxReadoutSpec`](module.py) 定義持久欄位。Pulse 的 generator 欄位是 `ch`，Pulse readout 是 `gen_ch`；Frequency 用 MHz，[`Gain`](gain.py) 以 DAC full-scale fraction 表示，固定值限制為 [-1, 1]，不在這一層驗證 QICK sweep 的範圍。[ADR-0074〈Readout 擁有 generator 與 ADC 配置〉](../../../docs/adr/0074-flat-readout-module.md#readout-擁有-generator-與-adc-配置)說明 Pulse、Readout、Reset 引用分界。
- Mux model 的 tone 次序定義資料軸；選填的 label 只供顯示，可重複。Mux 不接受 `set_param`，要修改就重建 Cfg／program。tone 數量、通道、時間欄位及限制見 [`MuxReadoutTone` 與 `MuxReadoutSpec`](module.py)；跨 owner 規則見 [ADR-0074〈Mux readout 保存有序 tones〉](../../../docs/adr/0074-flat-readout-module.md#mux-readout-保存有序-tones)。
- [`ReadoutClassifier`](classifier.py) 用 `mode` 區分 circle、linear 和 centroid3；預設無 classifier 代表未校準。每種 model 的 `labels` 依欄序列出它分成哪幾類。中心採原始 ADC 積分除以積分長度，不扣 IQ offset。各 model 的 docstring 列角度單位、中心、radius／threshold 與 confusion matrix 的限制。複數中心使用 [core 的複數 tag](../core/README.md)，其他 Spec leaf 不收 Python complex。播放和分類的分工見 [ADR-0074〈Classifier 隨 readout 保存〉](../../../docs/adr/0074-flat-readout-module.md#classifier-隨-readout-保存)。
- `PulseReadoutSpec.weights` 引用 arb 資產當積分權重，留空就不寫進檔案。取樣與限制見 [Program readout〈Integration weights〉](../program/v2/modules/README.md#integration-weights)。
- [`CZGateSpec`](module.py) 收具名 qubit、inline PulseSpec 及選填的 virtual Z correction。子 Pulse 不接受 library key，waveform 可引用 waveform key 或 Arb 資產。展開後 `CZGateCfg` 的兩線同步限制見同檔 `CZGatePlaybackFields`；序列負責套 correction。Library key 見 [ADR-0072〈Library key 與 module slot〉](../../../docs/adr/0072-module-boundaries.md#library-key-與-module-slot)。
- [`HeraldResetSpec`、`MuxHeraldResetSpec`](module.py) 接受 inline 或具名 readout 與 prepare。Mux 的 `keep` 在 YAML 使用加引號的十進位字串，展開後是完整 tones 的原始索引。`ResetWithHeraldCfg` 才接受 herald。
- [`ModuleMetadata`](module_metadata.py) 存 module 描述及其他有限 JSON，沿 Spec、Cfg 和 [program native cfg](../program/v2/modules/base.py) 保留，不參與執行。Waveform 沒有此欄位。空 mapping 不序列化；無效 library 條目的處理見 [Module library](../resources/context/README.md#module-library)。

## 初值與提示

[`Slot`、`Template`、`Expr`、`Hidden`](template_nodes.py) 與 [`Range`、`LogPoints`](form_nodes.py) 是宣告。Docstring 說明 copy、inline seeds、typed model-list、空端點和 Hidden 的 default／literal 差異。[`TemplateDef`](templates.py) 驗證並展開 placeholder；具名 binding 由 caller 提供，展開不查來源或求值。[ADR-0073〈Form 的形狀與初值〉](../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值)及 [Form adapter〈Seed diagnostics〉](../gui/form_adapter/README.md#seed-diagnostics)說明來源、唯讀及還原。

[`FieldMeta`、`get_field_meta`](field_meta.py) 傳遞顯示及 seed metadata，不更動 cfg 值。單位只供顯示，不換算數值或決定存檔軸；`calibration` 為 `uncalibrated` 或 `None`，未知時不推論。前端用 [Form adapter 的 Display 投影](../gui/form_adapter/README.md#依賴方向)，存檔軸另有 [unit／scale 契約](../../../zcu_lab/v2/experiment-authoring.md#存檔軸用關鍵字固定座標不塞進-result)。

## 裝置名稱

宣告儀器名稱欄位用 `DeviceName`，選填欄位用 `DeviceName | None`。直接驗證字串時用 [`validate_device_name`](device_name.py)，字元限制與錯誤見其 docstring。名稱通過驗證後，登記與改名仍有各自的條件，見 [DeviceManager 單名稱登記](../device/README.md#devicemanager-單名稱登記)與 [Session〈Disconnected device rename〉](../gui/session/README.md#disconnected-device-rename)。
