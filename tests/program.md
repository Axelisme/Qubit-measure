**讀者：** framework-dev、agent。選編譯與取數 fixture，驗收 Program、IR 和 cfg 解析。

# Program 編譯與回歸測試

## QICK 編譯 fixture

[`mock_soccfg`](program/v2/conftest.py)跑真 QICK ASM，不連板。用 `TimelineBuilder.build()` 或 `TimelineProgramV2`，依需要選 [`_profiles.py`](program/_profiles.py) 的輸入：

| Helper | 何時用 |
| --- | --- |
| `profile_soccfg(name)` | 用具名測試 YAML，保留板卡設定，不從模型 wiring 猜 channel 數。 |
| `load_soccfg` | 一般 compile-only；需要指定 channel 數時由 YAML 原型拓展。 |
| `load_mux_soccfg` | 要 PFB readout、指定 `ro_chs` 的 compile-only 案例。 |

用測試自己的 YAML 經 `program.build_soccfg` 和公開時脈換算推導期待值，或驗證量化後的相等、整除或單調性。不硬寫 profile 時脈、channel 數或 PFB 間距。只有驗 builder 公式才用專門小 YAML 和手算值。[Compile profiles](../lib/zcu_tools/program/README.md#yaml-compile-profiles)列板卡輸入與換算入口。QICK 升級缺欄位時，先找使用中的 YAML／builder，不在測試期待值補另一份設定。

## Module declaration fixture

[Module fixtures](program/v2/modules/conftest.py)的 `ProgramTrace`／`mock_prog` 隔離硬體，供 cfg parsing、constructor overrides、declaration、emission 與 `set_param` 契約使用。只在順序本身是契約時斷言順序。Program emission 用 typed recorder，不用鬆散 `MagicMock`；刻意注入錯誤或非 program 協作者另選替身。

## Offline acquisition transports

一般無模擬 binding 的取數用[確定性 transport](program/_acquisition_soc.py)。要驗模擬取數時，明建 `white_noise(soccfg, std_adc=..., seed=..., routes=...)` 或數值 `SimulationBinding`，再經公開 acquire／get_raw。沒有 fixture 默裝白噪音。離線取數的 cache 也要隔離。Window／RPC 用[合成實驗](gui/app/measure/test_simulation_run.py)驗宿主接線，不驗物理模型真值。

## Program 與 IR 回歸

Compile regression 先找 [module integration](program/v2/test_modules_integration.py)的同一契約，用該檔的 `_make_prog(modules=[...])` 建構，再從編譯結果檢查該案區分的語意。Register-driven repeat 的 count 要有合法 producer，例如從現有 sweep index `LoadValue` 載入；branch 用現有 loop 的零起算 index，case 只計局部 timeline。Parallel body 經公開 compiled timing 檢查共同起點和逐點最大結尾。

### LoadValue 壓縮閾值

依 [DMEM tables](../lib/zcu_tools/program/v2/modules/README.md#dmem-tables)選跨壓縮閾值且可 packing 的輸入。壓縮路徑可用 64 個值，非壓縮路徑用 3 個值。[Lookup 回歸](program/v2/modules/test_dmem.py)須驗 [tProc shift-count 限制](../lib/zcu_tools/program/v2/README.md#打包的-data-memory-lookup)下 register／data-memory 的取值，僅看物理模擬事件不足。

### Dispatch 與最佳化 guard 驗收

[IR pass reference](../docs/reference/ir-pass-behavior.md)說明 pass 做什麼。從[公開 IR pass 或 pipeline](program/v2/ir/)用有效 block 驗輸出；不要以 `_optimize_tree()` 物件身分判斷改動，或繞過 block 不變量測私有方法。`estimate_*` 接受 `list[IRNode]`，fixture 宣告此元素型別，不傳 invariant 的 `list[BasicBlockNode]`。

Register-driven unroll 要有非空 body、可用 register，以及足夠時間與 PMEM 預算。[Loop pass 的 jump-table 案例](program/v2/ir/test_ir_passes_loop.py)有可用 register 與 `pmem_budget=1024` 的 setup。[Pipeline 測試](program/v2/ir/test_ir_passes_optimization.py)從 branch 目標驗 dispatch，例如用 `PipeLineConfig(pmem_capacity=512)` 明配低容量。`disable_opt` 用有效 block 輸入並比 IR，不斷言 `_process_block` 是否被呼叫。驗 peephole 分清可清掉的 `IR_` 註記與必須保留的 `NOP`。驗 constant unroll 填顯式 `IRLoop.trip_count`，不從 QICK loop asm 形狀推論。

### Cfg 解析測試的 import 注意事項

持久 Spec 及引用展開用 `zcu_tools.cfg_model.ModuleCfgFactory` 或 `WaveformCfgFactory`；經 `from_raw` 注入明示 resolver、asset capability 的 `CfgValidationContext`，不需要這些依賴的 inline cfg 可省略 context。Native program cfg 的轉換用 `zcu_tools.program.v2.modules.ModuleCfgFactory`。Unknown cfg 的負向案例須不在 `ModuleCfg` union，才能驗 factory 的拒絕而非某個已登錄類別。
