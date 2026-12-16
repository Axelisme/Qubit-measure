**讀者：** operator、lab-author、agent。啟動六顆 fluxonium 的離線環境並準備 mux 量測。

# Six-fluxonium 模擬環境

模型有六顆獨立 fluxonium。局部 `Qn_bias` 只改對應 qubit，`coil_bias` 作用於全部；各 qubit 的兩路 reduced flux 相加，係數見[欄位指南的 DC 設定](field-guide.md#dc-and-control-units)。沒有耦合、串擾或快磁通，不能驗證耦合閘或共線腔體的集體效應。要只建 entry，請用 [six-fluxonium kickstart](../../kickstart/six_fluxonium/README.md)；它使用不同接線。

<a id="trusted-startup"></a>

## 啟動與 entry

1. 初次在 repo root 複製 [default.yaml](default.yaml)。已有工作副本就先核對[更新步驟](#migrate-existing-working-copies-and-entries)，不要覆寫。

   ```bash
   cp zcu_lab/simulation_envs/six_fluxonium/default.yaml zcu_lab/simulation_envs/six_fluxonium/six_fluxonium.yaml
   ```

2. 選可信的 [startup.py](startup.py)。建議加 `--project-root`，把離線結果存到另一個既存目錄。腳本讀相鄰工作副本，缺檔不讀 preset；修改後重啟。

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --project-root /absolute/path/to/existing-project \
     --script zcu_lab/simulation_envs/six_fluxonium/startup.py
   ```

   Windows options 見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)；新程序的 MCP 入口見 [Startup scripts](../../../lib/zcu_tools/mcp/measure/README.md#startup-scripts)。離線驗收若不需 MCP，可加 `--no-control`，並以 `QT_QPA_PLATFORM=offscreen` 及獨立的絕對 `ZCU_TOOLS_CACHE_DIR` 避開桌面或其他 session 的 layout；這些設定不授權操作硬體。

3. 確認 GUI 選到 `six-fluxonium-demo/initial`，並依[來源查核](../README.md#查核目前的模擬來源)核對模擬 SoC。首次會用 [entry template](entry-template.yaml) 建元件與 aliases，不建立 library。既有 entry 保留修改；若不完整就報錯，不切到別的環境。要用新版範本開新 entry，請選新的專案根目錄；原 entry 的校準、模組和 `Database/` 成果不移到新專案。

範本中的 flux frame 和讀出欄位是模擬初值，不是量測校準。啟動與環境所有權見 [ADR-0064](../../../docs/adr/0064-process-startup.md) 和 [ADR-0097](../../../docs/adr/0097-simulation-environment.md)；元件的 offset 與 signed period 見 [ADR-0082](../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)；提交時可各自選取這兩個候選，見 [ADR-0008 的 Selected Apply](../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。

<a id="migrate-existing-working-copies-and-entries"></a>

## 更新既有工作副本與 entry

先備份工作副本及 entry。Startup 不改這些檔案，也沒有舊板子 fallback。

1. 對照 [preset 的路由](default.yaml)，更新工作副本頂層 `mux_gen_ch`、`pulse_gen_ch`、`pulse_ro_ch`，以及各 qubit 的 `readout.drive.gen_ch` 和 `readout.adc.ro_ch`。保留原物理參數、seed 與校準。V6 drive 不額外填 mixer。
2. 對照 [entry wiring](entry-template.yaml) 更新 R1–R6 的 pulse wiring 和 MG123456 的 mux wiring，保留 tone 順序與 mux mixer 設定。將 resonator 與 group 的 `ext.time_of_fly` 搬到頂層 `time_of_fly`，loader 不自動搬移。舊版元件 YAML 另走[升級命令](../../../docs/parameter-upgrades.md)。
3. 核對保存的 readout、pulse module 和表單的舊 channel IDs；不把 pulse 路徑抄到 mux。重啟讀取 YAML，再重開或按 Defaults 更新表單初值。

用 [cache 欄位指南](field-guide.md#cache-residency-budgets) 核對已退役的工作副本欄位；用 [receiver background 指南](field-guide.md#receiver-background) 選擇要採用的背景項目。這些變更不更新已保存的量測。

## 開始量測

1. 先用 [OneTone Range Find](../../v2/onetone/range_find/guide.md) 找腔共振。填絕對頻率範圍、讀出波形長度與 trigger offset；避開兩顆腔的精確頻率中點，因為無法判定最近的腔。可從[走查設定](field-guide.md#acceptance-timings)找離線起點，不把示例時間或 reps 當成要求。
2. 用量得的中心準備 [Mux OneTone](../../v2/mux/onetone/guide.md)。`mux` alias 指向 MG123456，`qubit` 只改 scalar 目標。缺 readout slot 時檢查 group wiring 與表單 timing；通道或校準初值缺失時先補齊。設定來源見 [Mux readout 與表單初值](../../v2/README.md#mux-readout-與表單初值)。
3. 先量 qubit 躍遷，再填 `mux/twotone_spectrum` 或校準 `mux/t1` 的激發。選 Participants 不會免除完整 tone 的表單驗證；查 [Mux recipe guide](../../recipes/mux-guide.md#choose-inputs) 的原始索引與參與清單。依實際對比與散布選平均數，不用非零曲線跨度證明已校準。

出現[光子數上限警告](../../../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit) 時降低警告 tone 的 gain。[原 mux 案例的頻率、讀出條件與量測紀錄](https://github.com/Axelisme/Qubit-measure/blob/941f3113112be6d8c12719ca2917a4802dd1a575/zcu_lab/simulation_envs/six_fluxonium/README.md) 的同頻率和模型設定下，Q3 與 Q6 分別降到 0.051 與 0.0449 或更低；這不是其他設定的上限。中途讀出與終端 tone 的要求見 [Six-fluxonium〈Routing and acquisition〉](../../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md#routing-and-acquisition)；有[殘場警告](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads) 時延長 `post_delay`。

數值準入見 [ADR-0086](../../../docs/adr/0086-simulator-charter.md)；[低頻演化檢查](field-guide.md#low-frequency-drive-evolution)說明哪些 drive 仍需另做收斂驗證。與 single-fluxonium 比較時，先把兩邊工作副本的物理設定對齊；共用的腔體、Purcell 與 bath 假設見 [Single-fluxonium 欄位指南](../single_fluxonium/field-guide.md#readout-and-limitations)。
