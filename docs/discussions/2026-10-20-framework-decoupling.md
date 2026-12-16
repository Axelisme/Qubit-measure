---
date: 2026-10-20
status: active
superseded_by: null
related:
  - docs/adr/0063-persistence-ownership.md
  - docs/adr/0064-process-startup.md
  - docs/adr/0067-gui-application.md
  - docs/adr/0072-module-boundaries.md
  - docs/adr/0073-measure-form-derivation.md
  - docs/discussions/2026-10-13-simulation-environment-ftf-preset.md
basis:
  - "repo@24b58fe9d：框架 alias、template 與 lab helper 去具體化落地"
  - "repo@4cd9a0900：point 各自的 alias 表與明填 template 綁定落地"
  - "repo@72da0677a：entry 層 predictor 檔落地"
  - "repo@0e0cb61ad：共用 session 移除 chip／qubit 政策"
  - "repo@a501b9352：撰寫時的 main HEAD"
---

# 框架去具體化：alias、模板、predictor 與一晶片一 qubit 假設

## 結論

2026-10-20，使用者把具體 alias、系統裝了哪種儀器與元件、實驗室模型的認知留給 `zcu_lab`，不讓通用框架依這些名稱分支，也不要求框架靠注入提供所有能力。Form adapter 的模板只展開呼叫端明填的名稱，startup 或 Inspect 設定的是 alias，不是模板。Predictor 直接讀自己的參數檔，不再由 component 轉換。共用 session 移除「一個晶片一個 qubit」的假設；分析工具以 entry＋component 為改造目標，舊資料走離線遷移。[ADR-0072〈分析 app 的 entry/component owner〉](../adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)記錄後續各層的責任。

## 查到哪些耦合

GUI 移除模擬專用知識後，使用者要求調查框架還在哪裡按具體名稱或配置分支。三份調查分別查 GUI、experiment／MCP／Notebook／scripts，以及 `device`、`program`、`simulate`、`resources`、`analysis`、`cfg_model`、`utils`，共列 54 項。主要問題是寫死的儀器、alias、模板名、predictor 與 recipe，以及仍假設兩層資料夾對應 chip／qubit 的 session。另一類是程式放在哪裡，例如 `experiment/ftf` 的模擬組裝、GUI 裡的 flux-pick、`experiment/utils` 的 t1_sampling／single_shot／snr、Notebook 的 fluxonium 分析、scripts 內可重用的演算法，以及跨能力模組依賴（program → resources、simulate → QubitParams、analysis 直接讀寫 h5py）。Fluxdep GUI、dispersive GUI 與 dispersive MCP 則是刻意做成的專用工具，不一概視為框架耦合。

## 儀器與對外說明

`experiment/utils/device.py` 當時用 `isinstance` 判別四種儀器。它的五個 helper 除了測試只有 `zcu_lab` 在用，lib 內沒有使用者，所以整檔搬到 lab，不另定一個由各 driver 實作的 capability Protocol。`DeviceInfo` 保留四種儀器的聯集：`device` 知道自己支援哪些儀器是它的職責，不必改成 `BaseDeviceInfo` 或 TypeVar。

MCP 原來按 YOKO 名稱檢查 value 更新是否明填單位。改成具體 Info 有 `value_unit` 欄位時，patch 有 `value` 就必須明填 `value_unit`；FakeDevice 也適用。Agent 可能以為值是 A，而快照單位是 V，因此要查呼叫端有沒有明說單位。不把責任移進 `YOKOGS200Info`：會破壞從 mode 推導單位的契約，而且 merged cfg 已帶快照單位。也不為這一條規則新增跨層的 partial-validation 接縫。

使用者保留 `mcp/fluxdep` 的 onetone／twotone 分支，它本來就是專用工具；Measure MCP 的說明寫死了 recipe 名稱與規則，其中的規則移到各 recipe guide，框架只留通用說明。Workflow 快取檔名和 RPC server 名稱移除 T1，不相容舊快取。

## 模板與 alias 分開

舊模板只接受 `{qubit, resonator}`。起初使用者說框架應以空狀態開始、由 startup 填。Advisor 一度代裁由 `cfg_model` 提供 `PlaceholderRegistry`，session 組裝，startup 用 `ctx.placeholders` 填預設值，再和 `Template.bindings` 合併；這會多一層與 alias 重複的對照。使用者審閱時更正：startup 填的是 alias；模板只是 form adapter 提供的展開語法。由呼叫端在 `Template.bindings` 填任意佔位名所指的 alias，例如用不同名稱區分 `$qubit` 和 `$qubit1`，少 binding 就在展開時報錯。定案沒有 session／startup 層的模板預設值；現行的兩步解析見 [ADR-0073〈持久範本目錄〉](../adr/0073-measure-form-derivation.md#持久範本目錄)。不必再手列 `library_entry` 支援的 7 種 ModuleSpec 與 6 種 WaveformSpec，改從 union 推導。Sample writeback 不固定讀 `$flux_dev`，改由 lab adapter 宣告；workflow 移除對 `$qubit.kind` 的預檢。

Alias 則與元件及 module cfg 一起走。每個 entry 只放一份表，切 point 要手改，同時會影響舊 point；setup 與 point 繼承覆寫，則讓值的來源難辨。使用者選 setup 和每個 point 各有一份 `aliases.yaml`，與 `point.yaml`、`module_cfg.yaml` 並列。新 point 複製 setup 的表、clone 複製來源 point 的表；之後各改各的。既有 point 缺檔視為空，不自動套 setup，使用者可在 Inspect 填。一般 startup 不寫 alias，恢復 point 就帶回其表；當時只有模擬腳本初始化用 `ctx.context.apply_alias_rows`。

## Predictor 不轉換使用者的 component

原 dialog 由 component kind 前綴與 `qubit` alias 選對象，再用注入的 `params_for` 把 component 轉成 fluxonium 或 transmon 理論參數。最初想為每個模型做類似 device adapter 的內聚模組。使用者指出兩種理論模型有自己的參數格式，不必轉換 component，選擇讓 fluxdep 工具寫 entry 層的 `result/<entry>/predictors/<名稱>.json`，不放 point 層。檔案含 model、params、`flux_unit`、source。Dialog 選檔載入後可手改；移除 `params_for` 注入，不再列 component、不偏好某個 alias，也不帶預設校準式。[ADR-0067〈獨立 predictor〉](../adr/0067-gui-application.md#獨立-predictor)交代現行 GUI 邊界。

## 先清掉 session 假設，再改分析工具

Measure 和 Workflows 已採 `ResultEntry`；共用 session 的 `chip_name`、`qub_name`、`res_name` 當時卻永遠是 `unknown_*`，還會進 writeback 和 MCP 回覆。Fluxdep／dispersive GUI 與 `ResultScopeManager` 仍沿 `result/<chip>/<qubit>` 找 `params.json`。

比較過三種順序與資料模型：一次全改為單層 ResultEntry，由各 point 的 components 承載多顆 qubit；讓 ResultEntry 接受兩層 namespace／sub-entry；或先清掉共用 session 的假設，不動既有資料。中性兩層會與 entry 的 `points/` 重疊，也沒解決一個 entry 怎麼對應多顆 qubit。一次改完符合 ADR-0063 的 entry 與保存分工、ADR-0067 的 session 佈局，但改動面最大。使用者選先清 session 與 wire 的死欄位，讓分析 GUI 自己持有 `ProjectInfo`、`ProjectDialog`、`ResultScopeManager`（移到 `gui.app.analysis_project`）；分析工具後續才改成選 entry 與目標 component。舊 `result/<chip>/<qub>/params.json` 由 `migrations/` 轉成 entry，工具不保留舊格式相容。

## 注入不是預設做法

使用者否決為上述放置問題一律導入外部注入或 Protocol。框架常用的支援能力可以用內聚子模組提供；腳本為了獨立執行可以內含演算法。這類擺放問題當時不另開工作、不進待辦，但 `scripts/create_entry.py` 的 `materialize_entry` 已被測試 import，不符合使用者腳本不承擔共用實作的分工，這次刪除了該 helper。FTF 環境薄包裝另外移除；替代的直接組裝入口見 [Python 與 preset 的分工](../adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。

當時分析工具的 entry＋component 工作還沒開始，Fluxdep GUI、Dispersive GUI、Dispersive MCP 是否繼續只做 fluxonium 也沒有裁定。Notebook 和 experiment 分析演算法的擺放及能力模組間依賴當時維持原狀；`.importlinter` 的 `ignore_imports` 記錄既有例外。

## 依據與後記

三份調查未入庫。Frontmatter 分別列出 alias、template 和 lab helper 去具體化、point 的獨立 alias 表與明填綁定、entry predictor，以及從共用 session 移除 chip／qubit 政策的 commits。跨 package 放置見 [ADR-0072〈模組定位〉](../adr/0072-module-boundaries.md#模組定位)。

後記：原文把儀器 helper 的使用範圍限為 `zcu_lab/v2/jpa/auto_optimize`，但搬移前的程式顯示 `zcu_lab` 還有其他實驗使用，lib 沒有呼叫端，因此移到 lab 的理由不變。

後來 startup 的初始化入口改為 `ctx.context.apply_aliases(aliases)`，接收有序 mapping；各範圍仍各存自己的 alias 檔。現行 [ContextService API](../../lib/zcu_tools/gui/session/README.md#contextserviceapply_aliases)說明寫 point 時怎麼指定目的地；[ADR-0064〈保存與關閉〉](../adr/0064-process-startup.md#保存與關閉)記保存責任。
