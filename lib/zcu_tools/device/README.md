**讀者：** framework-dev。登記與關閉儀器、讀取活動，或新增 driver。

# `zcu_tools.device`

[`BaseDevice`](base.py) 管 VISA session 和操作互斥。子類封裝儀器指令，並以自己的 `BaseDeviceInfo` 子類表示完整設定與讀回。`DeviceInfo` 在 [package 入口](__init__.py) 匯集這些 model。用 [`DeviceManager`](manager.py) 持有已開啟的 driver；實驗借用 driver，不接管連線。

裝置身分、活動與讀回分工見 [ADR-0076](../../../docs/adr/0076-device-activity-and-readback.md)；關機何時可釋放資源見 [ADR-0066](../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。

登記與關閉儀器見 [DeviceManager](#devicemanager)。新增或變更名稱時，核對[裝置名稱](../cfg_model/README.md#裝置名稱)。查目前是否忙碌，見[活動觀察](#活動觀察)；讀取已保存的數值，見[實驗控制與 acquisition snapshot](#實驗控制與-acquisition-snapshot)。要實作 driver，從[新增裝置](#新增裝置)開始。

<a id="devicemanagermanagerpy14"></a>

## DeviceManager

### DeviceManager 單名稱登記

共享 driver 的呼叫端也共用一個 manager。[ADR-0076〈單名稱 registry〉](../../../docs/adr/0076-device-activity-and-readback.md#單名稱-registry)說明登記身分與關閉權。[`DeviceManager.register_device`](manager.py) 拒絕非 `BaseDevice`，同名警告並覆寫。名稱沿用 [`cfg_model` 的 DeviceName 規則](../cfg_model/README.md#裝置名稱)。`get_device(name)` 借用原 driver；`get_all_devices()` 複製的是名稱表，不是 driver。

`setup_devices(dev_cfg, *, progress=True, cancel_signal=None)` 先在 registry 鎖內確認所有設定名稱並固定 driver 對應。缺一個名字就整批不做。放鎖後逐一 setup；即使已收到取消也先檢查名稱，只使用 caller 明傳的取消訊號，在開始下一台前檢查。Busy 或其他 driver 錯誤直接傳出。`get_info` 和 `get_all_info` 也在 registry 鎖外讀硬體。

[`close_device` 和 `close_all_devices`](manager.py) 的 docstring 列出關閉權競爭、替代登記及失敗收據。批次依起始登記快照操作，一般失敗與關閉權競爭以 `ExceptionGroup` 交回。失敗保留登記供處置，不保證連線可用或能重試成功。Disconnect 不改輸出；需要安全狀態時須另外操作並確認。管理的 driver 都成功斷線後，建立 `ResourceManager` 的 owner 才關閉 factory。GUI 哪些路徑已做清理，見 [ADR-0076〈單名稱 registry〉](../../../docs/adr/0076-device-activity-and-readback.md#單名稱-registry) 的 GUI teardown 連結。

## Driver 操作與活動

真儀器需要 pyvisa 與 VISA backend。[`BaseDevice.__init__`](base.py) 說明開啟 timeout、身分查詢及失敗；`FakeDevice` 不開 session。`BaseDeviceInfo.with_updates` 會重驗新值，不允許改 `type` 或 `address`。

公開 mutator 使用 [`device_operation`](base.py)，同 thread 可重入，另一個 thread 競爭即得 `DeviceBusyError`，不排隊。`is_busy()` 只供診斷，不能先查再決定操作是否放行。單次 session I/O 另有短鎖，getter 不持長操作鎖，可能讀到 ramp 中途值。不要在 driver 或 registry 鎖內交外部 callback。

`BaseDevice.setup` 先驗 cfg address，再驗 `info_model`，兩者不合都拋 `RuntimeError`。子類 `_setup` 收到的已是正確 Info，不再做型別檢查。有 ramp 的 driver 在每步前查 `stop_event`，收到取消就停在當前值，不自動歸零。

### 活動觀察

[`BaseDevice.activity` 與 `DeviceActivity`](base.py) 說明外層操作何時標成進行中、何時記 monotonic 結束時間。Watchers 可用 [`DeviceManager.activity_snapshot`](manager.py) 依登記名查活動；它不讀硬體、不等長操作。各欄位和各 driver 不是原子取樣。此快照不放行操作、不取消，也不證明工作已收尾。

## 實驗控制與 acquisition snapshot

實驗如何選具名 driver、檢查單位、保存 Run 前的讀值，見 [experiment〈Device 操作邊界〉](../experiment/README.md#device-操作邊界)與 [ADR-0076〈活動資訊與數值讀回〉](../../../docs/adr/0076-device-activity-and-readback.md#活動資訊與數值讀回)。

[`snapshot_scalar_values` 與 `snapshot_numeric_values`](snapshot.py) 只讀歷史 Info JSON，不查儀器。前者按指定名稱讀，缺席略過、在場卻沒有有限實數則報錯；後者按快照順序取所有有限實數。兩者不換算單位，缺 `value_unit` 用 `native`，非法單位不補值。[`snapshot_numeric_names`](snapshot.py) 用和 `snapshot_numeric_values` 相同的條件依序列出名稱（不含布林），不讀單位。

## 子類實作

| Driver | 操作入口 |
| --- | --- |
| [`YOKOGS200`](yoko.py) | DC 電源，提供電流／電壓 ramp。 |
| [`RohdeSchwarzSGS100A`](sgs100a.py) | 微波 LO／IQ，各 setter 直接送設定，沒有 ramp。 |
| [`AnritsuMG3692`](mg3692.py) | 微波訊號源。 |
| [`FakeDevice`](fake.py) | 記憶體裝置，模擬 ramp、進度與取消；`fast_mode=True` 略過每步等待。 |

YOKO 的輸出與步長上限在 [`YOKOGS200Info`](yoko.py)，不由 setup 改。這些上限不判定 sample 或線路能承受的值；caller 須按實際接線與 sample 選較嚴的操作範圍。單位隨 mode 保存，電流用 A、電壓用 V；顯式矛盾的單位拒絕。`setup` 先嘗試依 cfg 切換 output，從 off 切到 on 會警告。實際變更 output 只允許當下 level 為零。Setup 不切換 mode；應先歸零，再用 `set_mode` 明確切換。`set_voltage`、`set_current` 在 output off 時拒絕非零目標。`get_info` 只讀回，不寫設定。

Fake 的 value、步長與讀回用固定單位，不換算。`setup` 在寫入前拒絕不匹配的 `value_unit`。微波訊號源以 Hz／dBm 欄位表示頻率和功率，不另存 `value_unit`。

### 上下限由 Info 檢查

**規則。** 儀器可設定的上下限寫在 `XxxInfo`，固定範圍用欄位 annotation 的 `ge`／`le`，隨 mode 改變的用 validator。`setup` 只收 Info，因此第一次寫入前整份設定已在範圍內。GUI 面板、遠端設定和 Notebook 都先建立 Info，不另寫一份範圍，也不必連線才能檢查。單獨呼叫的 setter 用同一組常數再查一次。讀回也建立 Info，儀器當下的值超出範圍時，讀回或連線會失敗。

**依據。** 使用者 2026-12-20 裁定。原本 SGS100A 面板和 driver 各寫一份且不同，driver 又在寫入輸出與頻率後才拒絕功率。

### FakeDevice 的 address 身分

[`FakeDevice`](fake.py) 的 docstring 定義 address 重用、匿名裝置、固定單位和現行 1024 個 address 的上限。`close()` 不移除 address。測試需隔離時用 `isolated_instances()`，進入與離開前都要確定沒有仍在建構或操作裝置的 worker。

**規則。** 顯式 address 的 driver 存在 `FakeDevice` 的 class 容器。滿額時拒絕新 address，不淘汰既有實例。上限用來避免容器無限增長，不是日常操作配額。

**依據。** 使用者 2026-10-19 裁定以 address 識別單例、用 class 容器，並在額滿時拒絕新項。GUI 登記名與 address 的分界見 [ADR-0076〈FakeDevice 的 address 身分〉](../../../docs/adr/0076-device-activity-and-readback.md#fakedevice-的-address-身分)。1024 和測試隔離是實作選擇，不是使用者裁定。使用者 2026-11-18 說明這類未經直接裁定的規則只能當建議；不影響 10-19 的裁定。Git：`d94f2daa60`、`1f4b16aa0`。

## 新增裝置

1. 定義 `XxxInfo(BaseDeviceInfo)`，用 `type: Literal["Xxx"] = "Xxx"` 做序列化辨識，並寫入[上下限](#上下限由-info-檢查)。
2. 繼承 `BaseDevice` 並在 class body 設 `info_model = XxxInfo`。Base 在 class 定義時驗證此型別。實作 `_setup(cfg, *, progress, stop_event)` 與 `get_info()`。
3. 公開 mutator 加 `@device_operation`。Getter 透過 `query()` 取得短 I/O 鎖，不自行再鎖。Ramp 可重用 [_ramp.py](_ramp.py)，但 mode、output、限制仍由 driver 驗證。
4. 把 Info 加進 [DeviceInfo 與 `__all__`](__init__.py)，讓建立者用 `register_device(name, instance)` 安裝 driver。
