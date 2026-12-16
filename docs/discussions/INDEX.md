# 討論紀錄索引

**讀者：** framework-dev、agent。按主題找一次設計裁定的結論，以及當時比較過的選項。

每列摘要的是當時的結論，日期指紀錄，不一定是各項裁定的日期。從各篇的狀態和接替連結判斷後來改了什麼，不把索引摘要當成現行規則。何時另寫一篇、怎麼更新索引，見[文件規範〈討論紀錄〉](../documentation.md#討論紀錄)。

## Agent 介面

- 2026-10-12 [QCA 作為前端的可行性評估](2026-10-12-qca-frontend-evaluation.md)：外部工具評估。當時不採用 QCA 前端，只留下事前約定判準與用校準 VLM 複核圖兩個待評估方向。
- 2026-10-12 [Agent 介面分層的推導](2026-10-12-agent-interface-layers.md)：介入點。當時保留讓 agent 自行分步操作的低層入口，將高層流程的判斷交接交給腳本作者；現行起始層與降層順序見 [ADR-0075〈選層〉](../adr/0075-agent-interface-layers.md#選層)。
- 2026-10-12 [Fluxdep MCP 的定位與介面重設計](2026-10-12-fluxdep-mcp-design.md)：介面設計。當時按六個判斷點組裝 RPC 和證據圖，也留下 MCP 共通原則的取捨；遠端入口後由 [ADR-0075〈L3 跨實驗整合分析〉](../adr/0075-agent-interface-layers.md#l3-跨實驗整合分析) 的檔案分析取代。
- 2026-10-16 [Recipe 與 workflow 的協作模型：generator、阻塞函式或 async](2026-10-16-recipe-workflow-yield-vs-async.md)：協作語法。當時選有型別的 `yield from` helper，後改用 [ADR-0095〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令) 的 coroutine。
- 2026-10-21 [Recipe 介面重設計](2026-10-21-recipe-interface-redesign.md)：作者介面。當時把 GUI 操作與驅動引擎分開，讓作者自訂輸入和報告；generator 介面後改為 [ADR-0095 的 async 契約](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。
- 2026-10-21 [三角色協定：Wait／Ask／Signal](2026-10-21-three-role-protocol.md)：協作協定。當時讓 recipe 與 workflow 共用 generator 協定、不合併 driver，後改用 [ADR-0062 的 workflow operation](../adr/0062-experiment-workflow.md#一個-run-的-operation)與 [ADR-0095 的 async 協作](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。
- 2026-10-21 [Workflow 定位、承載與執行基底](2026-10-21-workflow-positioning-and-hosting.md)：執行分工。當時選由 measure-gui 承載 workflow、Engine 跑實驗；原定與 core 並列的 helper 後改回 workflow 目錄。
- 2026-10-22 [Workflow 改為單一 generator：取消、Signal、step 模型與回退](2026-10-22-workflow-single-generator.md)：協作協定。當時刪除 Signal 與 step 模型；同日又改用 [ADR-0095 的 async 契約](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。
- 2026-10-22 [中斷 scope 成為顯式的 core 契約](2026-10-22-explicit-scope-contract.md)：停止範圍。當時讓作者顯式傳 Scope，並用 `with`、`for` 決定壽命。
- 2026-11-19 [Recipe 的寫回 helper 與 ask 原語](2026-11-19-recipe-ask-helpers.md)：提問。當時為 GE 兩個分析階段各問一次寫回，沒有新增協作原語。
- 2026-11-20 [Agent 只用 logical cfg 路徑；recipe overrides 支援 value、select、command](2026-11-20-logical-cfg-paths-and-overrides.md)：路徑與操作。當時收窄 tab 方法，並為 recipe 啟動輸入的 overrides 定操作種類，暫留的 `tab.get_cfg` 整表診斷例外後由 [`draft_read`](2026-12-15-agent-draft-tools.md#tabget_cfg-的例外)接手。
- 2026-11-20 [Recipe 報告與執行進度](2026-11-20-recipe-report-polish.md)：介面回報。當時選在 recipe 報告轉出擬合診斷和 STIRAP 網格峰值，並將 Run 進度投影到 execution。
- 2026-11-20 [Two-qubit MCP recipes 的首版範圍與輸入](2026-11-20-two-qubit-recipes.md)：首版範圍。當時選七個單輪 recipe，由作者宣告開 tab 欄位，agent 判斷下一輪。
- 2026-11-20 [Fluxdep GUI 跟隨 agent 操作](2026-11-20-fluxdep-gui-follows-agent.md)：顯示跟隨。當時讓成功的遠端操作切換譜與頁面；該入口後由 [ADR-0075〈L3 跨實驗整合分析〉](../adr/0075-agent-interface-layers.md#l3-跨實驗整合分析) 的檔案分析取代。
- 2026-12-03 [Recipe 寫回題的分析證據與選擇](2026-12-03-recipe-writeback-review.md)：分析證據。當時決定寫回題首次送達附當次分析產生的 PNG，並在同一題逐筆選擇或覆寫。
- 2026-12-03 [Recipe 交接的等待預算](2026-12-03-recipe-handoff-wait.md)：等待行為。當時選讓啟動、回答、互動完成採同一種逐次呼叫的等待機制，期滿不停止腳本。
- 2026-12-04 [Recipe 審查圖與正式存檔](2026-12-04-recipe-review-figures.md)：保存時機。當時選將審查 PNG 暫存到 MCP 關閉，與正式 Run 產物另存。
- 2026-12-04 [Recipe 固定 Run 的收尾與保存收據](2026-12-04-recipe-run-save-scope.md)：保存來源。當時選由進入收尾區塊時的 Run 持有 handle 和收據。
- 2026-12-05 [Agent 只用檔案改持久文件，路徑參數改用陣列](2026-12-05-agent-edit-contract.md)：介面收窄。當時刪除持久文件的 RPC 寫入，並讓 snapshot 與 recipe overrides 改用陣列路徑。
- 2026-12-15 [Agent 讀寫 GUI 草稿共用三個工具](2026-12-15-agent-draft-tools.md)：草稿介面。當時統一三類草稿的工具和路徑，另記哪些整合細節未經使用者覆核。

- 2026-12-03 [Measure 具名視窗的遠端開啟與取圖](2026-12-03-measure-named-dialogs.md)：具名視窗。當時以同一份 GUI 名單處理明確開窗請求與取圖，並限制 Predictor 在 Remote 時的本機操作。

## 模擬量測環境

- 2026-12-13 [Floquet k=0 的實際狀態誤差上界](2026-12-13-floquet-state-bound.md)：有限諧波推導。試作用保留 density 界住省略浴與 probe 諧波的誤差，另開一條放行而不取代舊路徑。
- 2026-12-06 [Secular 浴保留旁觀 qubit 的相干轉移](2026-12-06-secular-coherence-transfer.md)：物理模型。共同跳躍取代逐對分跳。首批產品路徑只收無驅動 `t4`；獨立參考解另含有驅動場景。
- 2026-12-04 [原生 QICK 使用同一條模擬路徑](2026-12-04-native-qick-simulation-boundary.md)：模組邊界。使用者要求模擬能獨立使用，接受安裝 `zcu-tools` 與工廠、mixin 兩個接點。原生 QICK 共用編譯資料流，不另拆套件，也不把模擬來源放進 Run。

- 2026-11-24 [ADC raw 停線只放行一次 flat 跳轉試驗](2026-11-24-adc-raw-flat-jump-exception.md)：停線例外。只准試一次兩態基線優化：原模型多於兩態的 integrated raw 不回 trace、全為 flat 且有跳轉才適用；試驗通過後使用者同日追認，另撤回一般停線。
- 2026-11-23 [同頻多線在 Evolution 的表示](2026-11-23-same-carrier-merge.md)：模擬器路由。當時保留原 slot 對照，只合併同載波同形線；異形原型未通過誤差檢查。
- 2026-11-23 [模擬器優化嘗試記在哪裡](2026-11-23-simulator-attempts-log.md)：文件組織。使用者選擇另設[嘗試索引](../simulator-attempts/INDEX.md)、一次嘗試一檔，首批補登舊做法。
- 2026-11-23 [FTF multitone sampled RWA 探針的快取壽命](2026-11-23-ftf-rwa-probe-memo.md)：快取壽命。使用者准同一次 FTF preparation 重用精確的探針證明，各次 evolve 仍獨立執行。

- 2026-11-22 [舊實測數字當現況](2026-11-22-stale-measured-numbers.md)：量測新鮮度。舊數字曾誤導派工；當時修了引用與 telemetry，未到階段記為 `null`、實測零留原值；另見[現行量測引用規則](../documentation.md#實測數字)。
- 2026-11-22 [模擬器接收雜訊只保留等向設定](2026-11-22-isotropic-receiver-noise.md)：收窄模型設定。使用者以每個 receiver 的單一 PSD 取代 2×2 矩陣，維持等向假設。
- 2026-11-22 [FTF 樣板的 projective floor](2026-11-22-ftf-projection-weight-floor.md)：精度取捨。使用者在 11-21 只把樣板 floor 由 `1e-9` 改為 `1e-5`；舊 history 的 `chain/amp_rabi` 原表單首點缺參考解；Markov 用同模型的兩種 floor 對照，舊例外不再適用。
- 2026-11-22 [ADC raw plan 由誰持有](2026-11-22-adc-raw-plan-acquire-owner.md)：快取歸屬。Designer 讓 ADC 擁有 plan 與鍵，FTF 和 standalone single 各自用 acquire session 管壽命，換 batch 或結束就退役；使用者同日覆核接受。
- 2026-11-22 [FTF projective 從真空續演化並改用 Markov chain](2026-11-22-ftf-projective-markov.md)：表示與資料格式。新路徑投影後從真空續算，同點、同層、同 DC 態共用一列。`e602f0dc6` 的獨立數值對照在 floor `0` 與 `1e-5` 都只有 41／75 個 key 獨立驗證通過，不含跨版分類與 compact 統計。
- 2026-11-22 [模擬器的時間門檻與驗證成本](2026-11-22-simulator-speed-first-verification.md)：速度與精度。當時優先守整次核心 180 秒、先做局部驗證；隔日[掃描與逐次評估改按點](2026-11-23-simulator-speed-per-point.md)，無軸 shots 仍按整次；精度與驗證取捨未變。
- 2026-11-22 [牆鐘工具的 worker 數與量測範圍](2026-11-22-wall-time-worker-policy.md)：量測條件。CLI 保留單 worker 預設，當時以非排他 CPU slot 仿照 GUI 的 worker 數，不是 GUI 實測或配對加速證據。

- 2026-11-21 [Projective 腔場改走 ADC flat span 合併解](2026-11-21-projective-span-reuse.md)：快取歸屬。當時 projective 接上 [MIST 已用的](2026-11-21-mist-cavity-reuse.md) ADC flat span 合併解；舊 history 的三個前綴只驗數值與計數；[Markov](2026-11-22-ftf-projective-markov.md)接替逐 history 帶場續算，未撤掉 ADC 合併解。

- 2026-11-21 [FTF Stop：合作式檢查點與取消傳輸](2026-11-21-ftf-stop-checkpoints.md)：停止與取消。使用者選合作查詢，以相鄰檢查點相隔不超過 5 秒為設計目標；離線取證未證明 GUI 路徑達標。
- 2026-11-21 [當輪必需 raw 的取消檢查與發佈](2026-11-21-required-raw-stop-publication.md)：取消與發佈。Designer 代裁讓 SoC 在當輪必需 raw 驗證成功及通過最後取消查詢後才計入當輪，使用者隔日覆核接受；這不代表 5 秒已達標。

- 2026-11-21 [FTF 合法讀出時序的 ADC image、drive admission 與到達時間缺口（部分已取代）](2026-11-21-ftf-legal-readout-timing.md)：時序邊界。舊 raw 同餘解調由[編譯拒絕](2026-11-21-raw-adc-word-reject.md)接替，[裝置時間配對](2026-11-21-ftf-readout-device-time-pairing.md)移除在途守門；具名 ADC image、純 drive DAC 另行宣告、整份範本無讀出脈衝時的 receiver-only 輸出都保留。
- 2026-11-21 [FTF 讀出窗依裝置時間配對](2026-11-21-ftf-readout-device-time-pairing.md)：事件時序。當時將 ADC 觀察窗換到裝置時間，逐窗配對相交 block，取最後一個為 owner；跨投影仍用同一 owner 態，不切窗。
- 2026-11-21 [同 owner 的讀出窗共用脈衝歷史](2026-11-21-shared-owner-readout-membership.md)：事件成員。Designer 代裁同點、同 ADC、同 owner block 的有場事件取各窗相交 block 的 pulse 聯集，不重判逐窗 owner；後續依使用者的保留成本條件維持此做法。

- 2026-11-21 [raw ADC 頻率字改成編譯時拒絕](2026-11-21-raw-adc-word-reject.md)：收窄編譯範圍。使用者改為拒絕窗首生效的無具名來源 raw 字，移除 DDS 同餘解調與選路。

- 2026-11-21 [MIST 腔場重用：ADC 擁有 flat span 的結果](2026-11-21-mist-cavity-reuse.md)：快取歸屬。使用者追認 ADC 在 MIST 同時保有 flat 二階矩與端點場，後續[才擴至 projective](2026-11-21-projective-span-reuse.md)。

- 2026-11-21 [FTF projective 列身分與失敗定位（history 表示已取代）](2026-11-21-ftf-projective-row-provenance.md)：識別作用域（history 表示已取代）。當時依原點和 history 給穩定列 ID 並保留 capture 來源，後改用 [Markov 節點](2026-11-22-ftf-projective-markov.md)；[現行列來源和診斷](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)另見 FTF 說明。

- 2026-11-20 [FTF cavity Stark 反轉：從報錯改成警告](2026-11-20-ftf-stark-inversion-warning.md)：警告與拒絕。相鄰態反轉後，微波驅動與 projective 讀出仍能按原模型算；使用者選警告模型超出適用範圍，不拒絕 Run。

- 2026-11-19 [Evolution 輸出合法 density](2026-11-19-evolution-valid-density.md)：數值保證。短列積分曾使純態的最小特徵值變負，當時改由 Engine 在預算內修正交給讀出的 density，不改內部 prefix。

- 2026-11-18 [Full-drive gate 比較直接 CPU 積分的估價](2026-11-18-gate-direct-duration-price.md)：價格重校。當時選定按列長估直接 CPU 積分，以決定是否建多 tone gate。第一版低估留出的 DRAG lab，重擬時改列訓練。新版未完成留出驗收，剩下的 flat-top lab 未量。

- 2026-11-18 [成形脈衝的 fallback 共用與 prepare key 建構次數](2026-11-18-shaped-fallback-key-reuse.md)：重用與診斷。當時提前解析 guard，讓不同 timeline 共用備援 period table，保留 timeline 內的 Sambe 共用；同一 key 重建也另計一次。

- 2026-11-18 [移除 private replay](2026-11-18-remove-private-replay.md)：介面退役。FTF 與 single 不再維持逐位重算和舊 archive 入口，除錯改讀當次 capture。

- 2026-11-18 [短 `dop853` row 改用 DP5(4)](2026-11-18-short-dop853-dp54.md)：短列積分。當時讓符合條件的短列改用同一 family 的 DP5(4)，按實際採用的積分法分開計數；另以 FTF 批次量速度、以實際單點驗精度。

- 2026-11-18 [`dop853` 的 OpenCL GPU backend](2026-11-18-ftf-gpu-dop853-backend.md)：執行後端。當時採可選 OpenCL 批次與 GUI 背景暖機，沒有合格裝置仍走原 CPU；後來[移除 private replay](2026-11-18-remove-private-replay.md)，綁裝置的除錯重算改讀 capture。

- 2026-11-17 [Capture 的唯讀體檢與 typed metadata](2026-11-17-capture-inspection.md)：唯讀診斷。當時用 schema 擁有者的 reader 解 metadata，按檔名對回一次 acquire，指定的比對條件和實錄不符時只作標記，不重算。

- 2026-11-17 [Capture 的發布與 acquire 關聯](2026-11-17-capture-publication.md)：發布邊界。當時由 acquire 結束後原子發布一次 manifest，以已發布的檔名關聯 telemetry，編譯失敗也可發布含零筆演化紀錄的 manifest。

- 2026-11-17 [Engine capture 的逐輪選路事件](2026-11-17-engine-capture-events.md)：逐輪實錄。當時錄下 caller 延後選路、worker 接受或拒絕候選，以及共用 prefix 的代表執行，避免事後查詢冒充原路由。

- 2026-11-16 [Acquire wall 的分組與未量測資料](2026-11-16-acquire-wall-analysis.md)：耗時彙總。當時按正常返回與否分組，四個 wall 值齊才納入耗時；失敗列未進入階段原填零，[11-22 改填 `null`](2026-11-22-stale-measured-numbers.md)。
- 2026-11-16 [Single 與 six 的 acquire telemetry](2026-11-16-single-six-acquire-telemetry.md)：計時聚合。當時 single 和 six 以 acquire 為單位聚合各 source 與 projective span，沿用 binding 成敗。
- 2026-11-16 [FTF acquire 的演化與讀出 wall](2026-11-16-ftf-layer-walls.md)：分層計時。當時 FTF 在 Engine 和 ADC 接縫累計各 round 與 continuation，拋錯也保留已耗時間。

- 2026-11-16 [Acquire outcome 的作用域與編譯交接](2026-11-16-acquire-outcome-scope.md)：生命週期。當時由 binding 判定 acquire 是否正常返回，含編譯失敗；mixin 只量 builder 的編譯時間，environment 收同一 outcome。

- 2026-11-16 [共用 acquire telemetry writer](2026-11-16-shared-acquire-telemetry.md)：資料契約。原 FTF writer 移到共用層，當時明列八欄 summary，FTF 的 projection 統計放進 `extras`，不另設頂層欄位。

- 2026-11-17 [DOP853 加速路線的證據與未驗項](2026-11-17-dop853-speed-route-summary.md)：證據比較。當時只有指定 Gaussian 批次的多 worker 有合格配對數字，載波原型未過精度，前導共享與 GPU 收益未量。

- 2026-11-18 [FTF 模擬的子空間約化：各做法的結果與結案](2026-11-18-ftf-subspace-reduction.md)：已部分接替。原案不在 Engine 約化、由使用者固定維度；[同日後案](2026-11-18-ftf-dynamic-dimension.md)改為上限與 FTF runtime pilot，Engine 不變。

- 2026-11-18 [FTF 動態維度：以 `retained_levels` 為上限，用 pilot 選維度](2026-11-18-ftf-dynamic-dimension.md)：維度上限。接替[手動固定維度](2026-11-18-ftf-subspace-reduction.md)，當時 FTF 對合格 acquire 做一次上限 pilot，划算才驗算較小基底，未選中則照上限。

- 2026-11-17 [DOP853 profile 場景的單列選取與 producer 接線](2026-11-17-dop853-profile-scenario-routing.md)：場景接線。當時 profile owner 先選名稱再建單一 Input，新增宣告不改 Pareto 預設，也不自動準備場景或參考解。

- 2026-11-17 [Projective read 的輸出改成 Markov chain](2026-11-17-projection-markov-chain-readout.md)：輸出表示。Single／six 當時以逐點 Markov chain 取代逐條枚舉投影結果路徑，採 identity floor 與逐態 flow counts；該案不改 FTF。

- 2026-11-17 [共用清單的 Pareto 選集與明確新增場景](2026-11-17-pareto-selection-and-scene-append.md)：選取契約。當時 Pareto 自持預設名稱；明示更新才向共用場景清單附加一列，不改預設，reference producer 只解所選列。

- 2026-11-16 [常數雙 tone 的 secular guard 與唯讀診斷](2026-11-16-constant-multitone-guard-diagnostic.md)：適用域收窄。當時以固定雙 tone 案例加上 secular guard，唯讀查詢共用判定；未驗日常 FTF 或選路價格。
- 2026-11-15 [`common_frame` 收窄 coherent 門檻](2026-11-15-common-frame-coherent-narrowing.md)：適用域收窄。當時把 coherent 上限降到 0.0018，也適用兩 tone 取樣列；拒收後仍由價格選路。


- 2026-11-16 [凍結場景改存跨 worktree 快取（共用場景庫另有入庫例外）](2026-11-16-frozen-scene-storage.md)：資料入庫。數值當時全移到共用快取，後來 Pareto 共用特徵場景庫改為入庫。

- 2026-11-16 [Exclusion estimator 退休](2026-11-16-exclusion-estimator-retirement.md)：介面退休。Estimator 無非測試呼叫者，因此移除；guard 的實際耗時差改量前後版本。

- 2026-11-16 [樣本允許零秒，成對比值要求正總和](2026-11-16-measurement-sample-durations.md)：值域取捨。樣本保留有限非負秒數；成對統計另驗兩側總和為正。

- 2026-11-16 [成對 Engine 計時的 process、身份與統計](2026-11-16-paired-engine-timing.md)：跨 process 計時。當時 warm 保留 child，first／cold 每筆新開；校準兩側、兩鐘後才共同開 telemetry。

- 2026-11-16 [共用模擬器計時與 reference 必填](2026-11-16-shared-simulator-measurement.md)：計時歸屬。當時量表共用了 session 與時計管理，但保留 reference 檢查、結果與摘要。

- 2026-11-16 [Family 量表改為整批 cache-only](2026-11-16-family-pareto-cache-only.md)：介面退休。量表當時改為先讀齊參考解再量測；過渡用 manifest 後由共用清單接替。

- 2026-11-16 [模擬器場景凍結與參考解的數值交接（入庫方案已取代）](2026-11-16-frozen-simulator-inputs.md)：資料交接。保留場景 producer、codec 與參考 solver 的分工；數值入庫方案已由共用快取接替。
- 2026-11-23 [Evolution 保留完整 collapse operators](2026-11-23-evolution-full-collapse-operators.md)：數值能力擴充。固定 H 的 CPU dop853 當時保留同一 jump 的相干轉移，不增加 FTF 專用入口。
- 2026-11-23 [凍結數值升到 physical v2（已取代）](2026-11-23-frozen-physical-v2.md)：資料格式版本。當時以 physical v2 保存完整 jump 並隔離舊快取，後由 physical v3 接替。

- 2026-11-14 [Single-tone RWA 以 endpoint kick 保留，guard 改用 κ₂](2026-11-14-single-tone-rwa-kick.md)：保留或刪除。當時用頭尾 kick 保留 RWA；調價延期，脈衝長度和雙 gate 間 idle 掃描仍比 floquet_period 慢。

- 2026-11-16 [Floquet 的保留與價格重校](2026-11-16-floquet-kept-price.md)：保留或刪除。入庫批次曾顯示 Floquet 有勝出區間，當時保留並重校它與 DOP853 的價格，不改放行。
- 2026-11-16 [Floquet 提前拒絕，單次 evolve 內重用 frame](2026-11-16-floquet-refusal-cost.md)：拒絕成本。當時提前既有拒絕條件並重用同次 evolve 的 frame，不改收拒、不跨呼叫快取。

- 2026-11-15 [單段雙 tone benchmark 的量測邊界](2026-11-15-single-segment-benchmark-boundary.md)：量測邊界。單段研究當時另建兩音同起同止的 Engine 輸入，不把 acquire 總時間當 kernel 成本。

- 2026-11-21 [實驗 Run 牆鐘工具（判定指標已更正）](2026-11-21-experiment-run-wall-time.md)：量測邊界。工具當時入庫並跑完整 Run；三分鐘指標更正為從 Run 取得的模擬器核心耗時。
- 2026-11-21 [牆鐘報表的 guide 與輸入（全表稽核已取代）](2026-11-21-wall-time-coverage.md)：宣告歸屬。當時按 adapter 宣告核對 guide；後來手選場景的工具只核對場景引用，不再稽核整庫。
- 2026-11-21 [牆鐘工具把 Run 失敗記成單列](2026-11-21-wall-time-run-failed.md)：失敗隔離。當時先保存 Controller 的 Run 失敗，再依 idle 決定是否續跑；未判定與工具錯誤分開。
- 2026-11-21 [牆鐘報表不從中斷 journal 推算 Run 下限](2026-11-21-wall-time-interrupted-rows.md)：刪除或收窄。當時停止從派送前紀錄推估中斷列的 Run 下限；只有工具實際觀察到逾時才有 Run 下限。
- 2026-11-22 [固定 FTF fixture 缺路由的十列（已取代）](2026-11-22-wall-time-fixture-flux-routing.md)：量測邊界。原 fixture 的十列曾因缺路由明示未量；手選場景後以更新輸入另驗派送，不等於完成計時。
- 2026-11-23 [牆鐘工具量手選場景](2026-11-23-curated-wall-time-scenes.md)：資料與量測邊界。工具自備 FTF 設定與 point，按手選輸入跑現行實驗；十列派送驗收不要求完成 Run。
- 2026-11-21 [模擬器核心耗時從完整 Run 讀取](2026-11-21-simulator-core-time.md)：量測指標。不凍結場景，從 Run 彙總模擬器四項耗時；掃描與逐次評估的 180 秒判定後改為按點。
- 2026-11-23 [模擬器速度改按每格點](2026-11-23-simulator-speed-per-point.md)：量測指標。掃描與有 acquire 的逐次評估改按平均每點 0.1 秒；無軸 shots 保留 180 秒，縮減實測與外推分欄。

- 2026-11-15 [模擬器測試與量測的分層](2026-11-15-simulator-test-measurement-layering.md)：分層。退休 acquire 端到端 benchmark，多段序列驗最終誤差與耗時；不禁止操作者用完整 Run 驗收。

- 2026-11-15 [t6 只保留 direct](2026-11-15-t6-channel-removal.md)：刪除。代表性工作負載未用到 channel，刪除其建置與價格；保留 direct 的容差、候選順序和其他 family。

- 2026-11-14 [Sampled multitone 的過渡期拒收（已取代）](2026-11-14-sampled-multitone-interim.md)：收窄 admission。兩個 family 暫停 sampled 列；後由逐群抽查的 RWA 和 full-drive gate 接替。
- 2026-11-18 [Sampled multitone RWA 的實測放行](2026-11-18-sampled-multitone-rwa-admission.md)：實測放行。恢復逐群抽查的 RWA；成形雙音增益掃描的成對計時支持放行，拒收回原路由。
- 2026-11-19 [成形雙 tone 的共同選路](2026-11-19-shared-multitone-pricing.md)：候選排序。CPU 重疊群改以同一成本比較；RWA 抽查後，以 gate 剩餘使用次數重核建構成本。

- 2026-11-14 [RB 型相位序列作為固定量表輸入](2026-11-14-random-gate-sequence-workloads.md)：場景擴充。Constant 與 Gaussian 共用離線固定的 phase prefix 和 recovery；參考解逾時後從 24 點減到八點。

- 2026-11-14 [common_frame 的步長成本歸 dispatch](2026-11-14-common-frame-step-pricing.md)：成本歸屬。移除 kernel 以 2 ns 步長作為成本下限，改由 dispatch 按步數估價，仍用數值 guard 決定能否執行。

- 2026-11-13 [Family 支配以最終精度合格為前提](2026-11-13-family-dominance-within-tolerance.md)：取捨。合格者只比耗時；刪除前須有同型態長序列證據並經使用者確認。

- 2026-11-14 [Family 量表的單場景重量與摘要](2026-11-14-family-pareto-remeasurement.md)：資料入庫。參考解與完整結果留在共用本機儲存，每場景的一次量測摘要入庫；原單命令凍結流程後改為整批 cache-only。

- 2026-10-13 [FTF 模擬量測環境與 preset 的早期選項（已取代）](2026-10-13-simulation-environment-ftf-preset.md)：原型。Conditional Ramsey 的 I/Q 支持繼續設計 FTF preset；環境組裝由 [ADR-0097](../adr/0097-simulation-environment.md) 承接，現行支援判準見 [ADR-0086](../adr/0086-simulator-charter.md)，各機制限制見[機制目錄](../../lib/zcu_tools/simulators/README.md#mechanism-catalog)。
- 2026-10-15 [離線建庫與插值重用（已取代）](2026-10-15-offline-propagator-library.md)：重用。原擬離線建檔、runtime 載入插值，後改為 runtime 按需建立含耗散的分段傳播子。
- 2026-10-16 [FTF 模擬加速：統計抽樣、分段分派與快取](2026-10-16-ftf-simulation-speedup.md)：演化與讀出。每點演化後統計抽樣，改用 runtime 分段分派和快取；同日用波次取代 ready queue。
- 2026-10-17 [FTF 的 Dyson 分類成本與事後檢查](2026-10-17-ftf-dyson-guard-and-classification.md)：數值驗收。分類只做輕量判斷，apply 後偏差只記錄不重算；隔日由解析 B2 接替原分類提案。
- 2026-10-18 [Dyson 的解析分類、輸入共用與 sparse scan](2026-10-18-dyson-input-reuse.md)：選路與成本。B2 與 post-check 分工，共用前綴輸入；R37 的 sparse scan 未達整次 acquire 的速度目標而未採用。
- 2026-10-18 [常數 tone 的週期準備](2026-10-18-constant-period-builders.md)：改良 CF4 建表、採 Padé7 和 gain anchors，按 key 比較成本，在 Sambe 與 CF4 間選路；L7strong 的相鄰載頻延拓試了 1103 次都沒通過檢查，未採用。
- 2026-10-18 [Shaped Sambe 的建表重用與舊 gate cache](2026-10-18-shaped-period-and-gates.md)：Shaped Sambe 沿用數值檢查算出的資料，只有符合窄頻條件的載頻群組才插值；後來移除的 `gate_cache` 曾用獨立探針選相位格點。
- 2026-10-18 [雙 tone Floquet 的側帶與選路](2026-10-18-two-tone-floquet.md)：長段在原檢查拒絕後才試保留近共振側帶，證書只界定有限 Fourier 模型內省略側帶的誤差上界；在受測短段的配對計時中，DOP853 比 Floquet 快，選路改用 direct。
- 2026-10-18 [Direct 積分的 RHS、步長與旋轉座標](2026-10-18-direct-integration.md)：利用 Hermitian 對稱性少算一次矩陣乘法，按作用中包絡的樣本間距限步，合條件的單 tone 列各自在旋轉座標積分；正式版未採用受 worker 切法影響的 gain grouping。
- 2026-10-18 [Flat readout 直接求 ADC 樣本和](2026-10-18-readout-discrete-sums.md)：判定快路徑與回退時，各份讀出內容分開處理；快路徑用指數等比級數加總原 ADC 樣本，要求 trace 的讀出走場解。
- 2026-10-18 [Constant planner 的完整 Engine 呼叫驗收](2026-10-18-planner-evidence-and-overhead.md)：精度過關，沒有候選設定通過整次呼叫的效能門檻；後來移除 planner 與 checked replay。
- 2026-10-21 [CKP 條件相位校準的約化腔模型](2026-10-21-ckp-reduced-closure-study.md)：Displaced-Fock 把總激發數截到 2，通過六點精度，但全圖耗時外推超過目標；使用者改選 joint Fock 性能研究。
- 2026-10-21 [Joint Fock CKP 的兩能階保守版](2026-10-21-joint-fock-performance-study.md)：使用者選固定 1 ns RK4 做原型，在自適應的總激發數上限多留一階；局部精度合格，完整腔中心未驗，全圖耗時只有外推。
- 2026-10-28 [FTF 磁通重置的固定 DC 投影測試](2026-10-28-ftf-fixed-dc-flux-benchmark.md)：保留 8 態與 16 態在共同投影下結果仍有差異。首個 24 態案例和唯一 32 態參考都撞上相位與 gauge 求積上限，其餘五個 24 態案例未跑，未認證 reset fidelity。
- 2026-10-29 [從 Module 時間計算到 QICK macro 與具名 timeline](2026-10-29-module-to-macro.md)：原型後讓 module 只提供宣告；建構時每次 `emit` 各建 macro，timeline 與參考時間分開。另見[現行 macro 與 timeline 規則（ADR-0083）](../adr/0083-program-macros-and-timelines.md)。
- 2026-11-14 [常數單 tone 的 t6 保底曾盤點整批、逐 key 選路](2026-11-14-t6-direct-strategy.md)：翌日覆核[t6 改為只走 direct，移除 channel 與成本估價](2026-11-15-t6-channel-removal.md)，仍按誤差預算設容差。

## Program 與 timeline 編譯

- 2026-10-31 [Timeline 編譯：變數模型、通用 join 與 s14 事件時間](2026-10-31-timeline-variable-model.md)：時間證明。所有合流先化簡，只為無法剔除的分支生成 runtime max；同日以 Abs 取代極值分支證明，ref 不自動推進。
- 2026-11-20 [Two-qubit RB 在板上掃 depth：提早結束本發](2026-11-20-early-exit-and-control-flow-completeness.md)：控制流原型。原型能提早結束本發，但手抄狀態太脆弱；後續交付的是[最外層往後跳轉](../adr/0083-program-macros-and-timelines.md#往後跳轉與-label-合併)，[迴圈 Continue／Break](../adr/draft/control-flow-completeness.md#迴圈的-continuebreak已設計不實作)未實作。
- 2026-11-20 [Timeline 共用的編譯期狀態：PathState 與 capture／restore](2026-11-20-timeline-path-state.md)：狀態歸屬。Branch 與 Repeat 改用一份按路徑擷取和還原的 `PathState`，各自保留合併規則。
- 2026-11-20 [Timeline 編譯器推算每發 ADC 讀取數](2026-11-20-timeline-read-counts.md)：會合規則。使用者選逐 Branch 出口比對 ADC 讀取數，不追蹤跨 Branch 的整發路徑；編譯器代填 QICK buffer 所需的讀取數。
- 2026-11-20 [CZ 優化候選用記憶體 arb 播放](2026-11-20-in-memory-arb-waveforms.md)：執行期波形。CZ 優化以記憶體樣本試播候選，只在接受寫回時把最佳波形發布成 arb 資產。
- 2026-11-20 [Timeline 往後跳轉與 two-qubit RB 分塊](2026-11-20-timeline-forward-jumps.md)：控制流範圍。裁定跳轉限於 `_body` 最外層，由 label 合併入邊；RB 分塊代裁已由[不分塊的板上掃描](2026-11-20-rb-depth-program.md)取代。
- 2026-11-20 [板上 RB 程式改寫](2026-11-20-rb-depth-program.md)：容量取捨。取消[原先的超量分塊](2026-11-20-timeline-forward-jumps.md)，每 seed、arm 編一支板上掃描，recovery 就地插入，超量就報錯；[後續改取數歸約與擬合品質](2026-11-20-rb-round-reduction-and-fit-quality.md)。
- 2026-11-20 [RB 取數歸約與衰減擬合品質](2026-11-20-rb-round-reduction-and-fit-quality.md)：資料與分析。由 acquire 歸約 rounds，不保留 round 軸；two-qubit RB 用衰減長度的相對誤差回報擬合品質。

## Measure UI

- 2026-12-06 [實驗 tab 的資料來源提示](2026-12-06-measure-tab-source-tooltip.md)：呈現位置。把 Run／載入來源和已記錄的原始 Entry／Point、完整 Run ID 放在頂層 tab 的 tooltip，Analyze 保留實驗摘要。
- 2026-12-03 [Workflow 趨勢圖用點與誤差棒](2026-12-03-workflow-trend-errorbars.md)：圖形呈現。逐輪估計畫實心點和誤差棒，採用的設定畫空心點；兩者都不連線。
- 2026-12-02 [Single-shot T1 的 gain 與 RF 分別決定分析座標](2026-12-02-singleshot-t1-sweep-analysis-coordinates.md)：分析座標。Gain 才能用 AC-Stark 係數換成光子數，RF 在 GUI 與 Notebook 都用原始 MHz；同日補定新 Gain Run 不收負端點。
- 2026-12-01 [實驗圖標題只寫實驗名稱](2026-12-01-experiment-figure-titles.md)：圖形呈現。標題寫實驗名稱，可加重要結果或圖的用途；不重複軸上已有的量與單位。
- 2026-12-01 [Range find 改用靜態分析](2026-12-01-range-find-static-analysis.md)：刪除互動。用固定門檻找谷，按品質選候選再依頻率配名；只有已命名谷提議寫回。
- 2026-11-30 [Guide 示意圖以宣告指名](2026-11-30-guide-schematic-declaration.md)：宣告或發現。Adapter 以同一個 Guide 值指名正文與選填示意圖，不猜檔名；讀圖失敗警告但仍開 tab。
- 2026-11-26 [實驗選單 key 路徑警告](2026-11-26-registry-key-path-warning.md)：公開命名。目錄對齊是慣例，成功登錄後的命名或來源問題只警告，載入與登錄本身的錯誤仍失敗。
- 2026-11-24 [實驗選單 key 跟隨定義目錄](2026-11-24-registry-key-paths.md)：公開命名。當時讓選單 key 跟完整定義目錄對齊，同目錄多入口才加變體；後記保留 11-26 改作慣例的裁定。
- 2026-11-23 [Heralded RB 與 conditional phase 合併顯示 gg、ee](2026-11-23-heralded-pooled-display.md)：圖形呈現。RB 與 Conditional phase 的 Live 和主圖合併 gg、ee，分組留診斷；次日主估計擴為四類。
- 2026-11-23 [CZ phase 的 contrast 標準誤](2026-11-23-phase-contrast-sem.md)：圖形呈現。三個 phase 入口都顯示 contrast 的 shot SEM；獨立 X/Y 恰為零時，取較大的投影 SEM。
- 2026-11-23 [Conditional phase 與 Local Z 的圖照推導順序](2026-11-23-phase-figures-physics-order.md)：圖形呈現。主圖照 Bloch 向量、累積相位、斜率差的推導排；診斷另放，Live 不改取數排程。
- 2026-11-23 [Singleshot T1 以振幅分 T1／T1b](2026-11-23-singleshot-t1-amplitude-naming.md)：讀圖語意。以 e 準備、量 e 布居的絕對振幅區分主副模，兩版都提議寫回主模。
- 2026-11-23 [Single-shot T1 的兩個衰減時間與 tone Stop 初值](2026-11-23-singleshot-t1-relaxation-times.md)：讀圖語意。已由[振幅命名](2026-11-23-singleshot-t1-amplitude-naming.md)取代短到長的代裁；tone Stop 的五倍初值保留。
- 2026-11-23 [一維反演量的誤差棒與圖上事實](2026-11-23-inverted-error-bars-and-figure-facts.md)：圖形呈現。可傳遞 shot 共變異的一維反演量也畫棒；圖報品質與計算結果，寫回建議留在 Writeback。
- 2026-11-23 [已存統計量的第一層誤差棒](2026-11-23-errorbars-tier1-saved-stats.md)：範圍分層。先補已存統計量足以估的 reset、chain joint residual 與 readout power 誤差棒，不改取數或格式。
- 2026-11-23 [MIST 距離的一階誤差棒](2026-11-23-mist-trace-propagated-sem.md)：圖形呈現。用同批 IQ 六矩傳遞平均位移大小的 shot SEM，Live 和 Analyze 同式；只存平均 IQ 的舊檔不補棒。
- 2026-11-23 [IQ 六矩共用原始矩捨入界](2026-11-23-shared-iq-rounding.md)：數值判準。矩陣與線性投影共用六矩的捨入界，但不保證同時可估；不可估時留有限中心，只略相依的棒。
- 2026-11-23 [讀出矩陣奇異就當作沒有矩陣](2026-11-23-singular-matrix-as-absent.md)：Analyze 失敗語意。保存矩陣奇異或反解溢位時視同沒有矩陣，保留實驗原有的未校正 fit、摘要和寫回。
- 2026-11-23 [無校正的 Raman／STIRAP 分類圖與摘要](2026-11-23-classified-raman-stirap-analysis.md)：Analyze 失敗語意。用合法保存來源的分類比例出圖，不把未用矩陣當診斷；STIRAP 無校正時另報分類 f 峰。
- 2026-11-23 [一維讀出校正無解時保留分類比例](2026-11-23-singular-readout-analysis.md)：Analyze 失敗語意。只出分類圖的夜間代裁，已由[視同無矩陣](2026-11-23-singular-matrix-as-absent.md)取代。
- 2026-11-23 [圖磚沿用存檔幾何](2026-11-23-figure-fixed-geometry.md)：圖形呈現。沿用 12×9 in 存檔排版，GUI 整圖等比嵌入；R7 在 PNG 驗版面，Data 保留 `View figure`。
- 2026-11-22 [在 Measure Data 頁讀原圖](2026-11-22-data-figure-reading.md)：圖形呈現。保留縮圖選圖和同頁 `View figure`；原先捲動閱讀後由[固定幾何](2026-11-23-figure-fixed-geometry.md)取代。
- 2026-11-22 [Live-only 實驗的 figures-only Analyze](2026-11-22-figures-only-analyze.md)：Analyze 能力。四個原本只有 Live 的入口可從明確來源重畫具名圖，不新增數值分析或寫回。
- 2026-11-22 [非均勻熱圖在建構時選色盤](2026-11-22-nonuniform-heatmap-cmap.md)：繪圖介面。非均勻熱圖在載入佔位資料前選色盤；均勻模式同義，預設不變。
- 2026-11-22 [GE 寫回保護先於診斷圖交付](2026-11-22-ge-gate-split-from-diagnostic.md)：交付切分。離線窄磚仍碰字，先獨立驗收與交付寫回保護，直方圖和同次 SNR 等診斷改版留續作。
- 2026-11-22 [GE 診斷圖保留四格](2026-11-22-ge-diagnostic-layout.md)：圖面取捨。四格保留，assignment 移到兩列之間；翌日改 γ=6 混色，圖上留品質值而非門檻判定。
- 2026-11-22 [GE Post 的準備顏色與分類邊界](2026-11-22-ge-post-preparation-majority.md)：讀圖語意。共格按準備多數取色的代裁已取代；Post 回到準備分格，分類邊界仍獨立呈現。
- 2026-11-23 [GE Post 以分類結果上色](2026-11-23-ge-post-classified-color.md)：讀圖語意。GE Post 保留準備分格，格內顏色改為分類結果；Analyze Fit、Diagnostic 保留準備色。
- 2026-11-23 [Mux GE Fit 用準備色，圖例標出 probe 來源](2026-11-22-mux-fit-preparation-color.md)：讀圖語意。Mux Fit 和 Diagnostic 用準備色，Fit 圖例註明對應的 probe 列以便追溯 Live。
- 2026-11-22 [實驗 guide 只寫操作者需要的內容](2026-11-22-guide-content.md)：文件範圍。一次清理 111 份 guide，通用操作移到共用頁，排錯與可重用判讀留知識庫。

## Cfg 與表單

- 2026-10-13 [Measure 表單重設計：從 builder 重抄到 core cfg 推導](2026-10-13-measure-form-redesign.md)：表單形狀從 core cfg 推導，說明與初值各有 owner，決策見 [ADR-0073](../adr/0073-measure-form-derivation.md)。
- 2026-10-13 [表單選項的分層：生成器給選項，widget 照清單畫](2026-10-13-form-options-layering.md)：生成器給選項而 widget 只呈現，現行分工見 [ADR-0079](../adr/0079-form-field-transitions.md#模組分工與可執行依賴規則) 與 [ADR-0073](../adr/0073-measure-form-derivation.md)。
- 2026-10-17 [Measure Form 的校準初值與 sweep 模式切換](2026-10-17-measure-form-initial-values-and-sweep-mode.md)：校準初值在開 Form 時算成數字，缺值、無效值與故障分流，決策見 [ADR-0073](../adr/0073-measure-form-derivation.md)。
- 2026-10-29 [Singleshot 分類參數放進 readout cfg](2026-10-29-readout-classifier.md)：Classifier 隨 readout cfg 保存，作者明確傳入 acquisition，決策見 [ADR-0074](../adr/0074-flat-readout-module.md)。
- 2026-11-20 [v2 實驗命名與顯示：先對齊 two_qubit 的圖](2026-11-20-experiment-naming-and-display.md)：命名取捨。全 v2 共用分類，先定使用者看得到的名字；第一批只對齊 two_qubit 的圖與 guide 首標，不改 key、tag 或 cfg。
- 2026-11-21 [表單預設超過板子限制，錯誤解析放知識庫](2026-11-21-form-board-limits.md)：文件邊界。指南描述實驗行為，知識庫說明板子限制與錯誤；修正 `reset_check` 的 gain 和 CPMG 的 Minimum time 預設值，決策見 [ADR-0073](../adr/0073-measure-form-derivation.md)、[ADR-0075](../adr/0075-agent-interface-layers.md#判讀依據放知識庫)。
- 2026-11-21 [Gain 固定範圍：表單只驗純量，掃描留給 Run](2026-11-21-form-gain-range.md)：刪除或收窄。表單以既有 annotation 限制純量 gain；一般掃描保留 `SweepCfg`，超界點在 acquisition 前被拒。
- 2026-11-21 [readout 時序預設：固定長度差與光子衰減等待](2026-11-21-readout-timing-defaults.md)：初值與預設值。範本前後各留 0.015 µs，chain／Rπ length 改用可編輯長度差（schema 6.0／4.0），mux post_delay 種子取 5/(2π·κ)；範本差值讀注入的 catalog。
- 2026-11-22 [實驗呈現規範：圖、摘要與讀者檢查](2026-11-22-presentation-rules.md)：呈現規範。圖只放理論重點，採集設定進摘要，對數值大小敏感的一維資料畫 error bar，規範集中在 `figure-style.md`。
- 2026-11-22 [量測點何時連線與 spectrum 的 error bar](2026-11-22-data-point-lines.md)：呈現規則。無擬合曲線的一維圖連線、有擬合只畫點；有 shot 資料就畫 SEM，spectrum 不再例外；wrapped phase 只斷跨切口、恰半圈與缺值的線段。
- 2026-11-22 [Analyze 摘要與逐點誤差棒的責任分工](2026-11-22-shared-presentation-facts.md)：呈現責任。GUI 與 MCP 共用 adapter 摘要行，analysis 計算 shot SEM，實驗 core 寫標題與圖例。
- 2026-11-23 [平均 IQ 圖的投影慣例](2026-11-23-mean-iq-plot-projection.md)：呈現規則。同類實驗沿用同一 IQ 轉換，一維預設用主軸投影，二維 flux／頻率圖逐 bias 扣背景再取幅值。
- 2026-11-23 [Live 圖不顯示進度計數](2026-11-23-live-no-progress.md)：圖形呈現。進度只由 GUI progress bar 顯示；Live 保留描述資料與判讀的標註。
- 2026-11-22 [Two-qubit mux 綁定與編輯後的檢查](2026-11-22-two-qubit-mux-binding-checks.md)：驗證位置。Open／Reset 驗有序元件連結，提交時按同次 capture 驗實際 readout tone 數。
- 2026-11-23 [掃描初值至少 31 點、用奇數](2026-11-23-scan-defaults-min-31-odd.md)：預設值。等距掃描初值每軸 ≥31 點，以中心為準者用奇數；只改初值不擋輸入，離散 protocol 序列除外。
- 2026-11-23 [表單預設引用 library](2026-11-23-form-ref-not-copy.md)：表單預設。只在表單改了 Run 不會覆寫的欄位時複製，試調先 Convert to inline。
- 2026-12-03 [Measure 表單診斷與操作拒絕分開](2026-12-03-measure-form-feedback.md)：錯誤呈現。目前無效的輸入擋 Run；選項已還原時只在狀態列說明原因。
- 2026-12-04 [Lab 實驗不再提供首發等待欄位](2026-12-04-lab-first-shot-wait.md)：刪除或收窄。首發等待沿用 builder 預設或在取數時明填零，不從 `relax_delay` 推導。決策見 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#首發等待屬於-program)。
- 2026-12-05 [Module metadata 隨設定保存](2026-12-05-module-metadata.md)：資料格式。描述與 fidelity 隨 module 進 Library 和 Run cfg，實驗執行不讀這些值。

## 模組邊界

- 2026-12-06 [舊 Fluxdep 頻譜升級移到 migrations](2026-12-06-fluxdep-spectrum-upgrade-owner.md)：遷移入口。舊格式的轉換和 CLI 一起搬到 migrations，測試用同一入口，runtime 仍只讀 v2。
- 2026-11-15 [模擬器封閉成子模塊](2026-11-15-simulator-closed-submodule.md)：依賴邊界。先封閉 simulate；數值元件留在模擬器，裝置組合由使用方聲明，獨立發佈仍是草案。
- 2026-11-17 [封閉 simulate 的搬遷順序](2026-11-17-simulate-closure-expand-order.md)：搬遷順序。新位置先轉出舊定義，分兩批改 importer，再搬定義並啟用封閉檢查；main 不留轉接。
- 2026-11-14 [Lab 依賴只經 assembly 入口](2026-11-14-lab-dependency-boundary.md)：組合入口。保留直接 Python import，只經 assembly 取得 lab 宣告；舊資料的離線遷移例外。
- 2026-10-20 [框架去具體化：alias、模板、predictor 與一晶片一 qubit 假設](2026-10-20-framework-decoupling.md)：責任分界。具體 alias 與 lab helper 留在實驗室；模板由呼叫端綁定，predictor 不轉換 component，session 移除 chip／qubit 假設。
- 2026-11-22 [Two-qubit 的身分、定位與中性位置名](2026-11-22-two-qubit-identity-and-neutral-positions.md)：位置與身分。沿用 `qubit1/qubit2`；當時的 Notebook 綁定方式已由[直接指定元件](../adr/0069-experiment-core-and-frontends.md#綁定身分留在-adapter)取代。
- 2026-11-22 [頻譜擬合模型的求值歸 fitting](2026-11-22-spectrum-fit-evaluation-owner.md)：擬合邊界。頻譜線用同次擬合的係數求值，窗內網格與呈現留給實驗。
- 2026-11-23 [Program 的模擬邏輯只在 mixin 內](2026-11-23-program-simulation-mixin.md)：模擬接縫。使用者追認將單輪模擬估時與接線要求移出 Program 共用入口；拿掉 mixin 不留模擬行為。
- 2026-11-23 [哪些取捨要寫進 ADR](2026-11-23-adr-inclusion-criteria.md)：文件分工。以 heralded 頻譜與 Evolution 的取捨說明為什麼不能只收跨模組決策；[現行收錄規則](../documentation.md#使用者決策的引用)。

## 測試與驗證

- 2026-12-06 [品質工具的 base 以 merge-base 判定](2026-12-06-gate-base-merge-base.md)：比較基準。明填的 base 解析成與 HEAD 的 merge-base，移動中的 base 分支不再把新改動算給候選；派工時手算的改動清單也用同一個 base。
- 2026-12-05 [實驗定義的快照比較](2026-12-05-entry-snapshot.md)：驗收方式。改 Form、adapter 或預設值時比較 base 與 candidate 的 entry 快照，不寫 pytest 預期值、不存標準答案；共用 fixture 補合成 JPA 讓 JPA 入口開表。
- 2026-12-03 [pytest 中的 Matplotlib callback 例外](2026-12-03-pytest-matplotlib-callbacks.md)：測試例外政策。新 registry 省略處理器時重拋原例外，明定處理器、Qt 捕獲與產品行為不變。
- 2026-11-27 [測試進程的 QApplication 所有權與 Qt 進程守衛](2026-11-27-qt-app-owner.md)：測試護欄。pytest-qt 按需提供進程共用的 app，守衛在破壞 app 生命週期或 wrapper 失效機制的測試 teardown 回報違規。
- 2026-11-17 [GUI teardown 的可見視窗 guard 與 owner 清理](2026-11-17-gui-teardown-visible-window-guard.md)：測試護欄。GUI 測試 teardown 後仍可見的 top-level 視窗讓該測試失敗；guard 立即取樣，不先交付 DeferredDelete；fixture 只退休自己擁有的視窗；產品退休的 form row 明確隱藏。
- 2026-11-16 [Tools 標準化：補工具缺口，不搬目錄、不加硬閘](2026-11-16-tools-standardization.md)：工具標準化。品質工具補 `-h`／argv 與 docstring，加只報告的 docstring 現況列與 README 正向規則；不搬目錄、不加硬閘。
- 2026-11-16 [實驗 probe 的 snapshot 保存與比較](2026-11-16-probe-snapshots.md)：工具範圍。保存與比較留在 tools，階段不寫 snapshot，環境清理由獨立 context manager 收尾。
- 2026-11-15 [Doc relations 略過 fenced code 示例連結](2026-11-15-doc-relations-fenced-links.md)：檢查器誤報，修正 checker 對示例的判讀，保留正文連結與 ADR 檢查。
- 2026-10-16 [Agent 自行做 UI e2e：元件驅動情境](2026-10-16-agent-ui-e2e.md)：Agent 經使用者可操作的元件驗證可見行為，使用者走查判品味。
- 2026-11-22 [Families 部分交付與代表 R0 缺口](2026-11-22-families-partial-delivery.md)：驗收範圍。已驗 leaf 與 mux reducer 進版；Coherence 四葉、MIST、JPA、Fast-flux、Chain 等代表 R0 未驗時如實保留缺口，不寫成通過。

## 存檔與資料格式

- 2026-10-14 [量測成果 Artifact、設定快照與讀回的推導](2026-10-14-artifact-persistence.md)：設定快照正本只在 data.h5，保存與讀回決策見 [ADR-0063](../adr/0063-persistence-ownership.md)、[ADR-0069](../adr/0069-experiment-core-and-frontends.md) 與 [ADR-0067](../adr/0067-gui-application.md)。
- 2026-10-23 [Store 讀取效率與寫入慣例](2026-10-23-store-read-efficiency.md)：保留分組提交，以增量讀和內容 hash 快照減少重複驗證。
- 2026-11-16 [range_find 的 writeback：沒有就建立，有就覆寫](2026-11-16-range-find-writeback-upsert.md)：寫回目標缺元件。參數列帶選填 create_kind，Apply 在同一次 edit 先建元件再設值；不加列種類或入口，決策見 [ADR-0008](../adr/0008-cfg-editor-session.md)。
- 2026-11-17 [Global／point 參數型別收斂與文件組](2026-11-17-global-point-parameter-types-and-document-set.md)：型別收斂。Global 與 point 共用 `ParameterView` 等一套型別，以 `point=None` 選 global；三檔合稱文件組由 session 持有，每種檔一個形狀相同的開檔入口，決策見 [ADR-0081](../adr/0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)。
- 2026-11-17 [Aliases 綁檔物件的讀取、refresh 與候選准入](2026-11-17-alias-file-cached-observation.md)：公開契約語意。當時選擇由 session 驗語法並以候選准入。語法歸屬已由 [ADR-0081](../adr/0081-point-data-disk-sync.md#global-與-point-alias-表) 取代，候選准入不變。
- 2026-11-18 [Results Browser 開窗與背景索引](2026-11-18-results-browser-open-speed.md)：背景工作邊界。開窗逐批交付，隱藏不重掃；唯讀索引不算 operation，見 [Measure README](../../lib/zcu_tools/gui/app/measure/README.md#owners)。
- 2026-11-19 [Point 與 library 資料流的摩擦](2026-11-19-point-library-frictions.md)：便利功能取捨。Ramsey 頻率寫回、回滾、過時 tab 都不改，crosstalk 只做純函式；小功能要多次遇到才加，原則見 [ADR-0075](../adr/0075-agent-interface-layers.md#先做簡單設計再按需加法)。
- 2026-11-19 [單 qubit RB 與 IRB 合併成 twotone/rb](2026-11-19-single-qubit-rb-irb-merge.md)：實驗合併與資料格式。`target_gate=None` 只跑 reference，指定 gate 才跑兩臂；Result 改為 (round, seed, arm, depth)；`twotone/irb` 移除不留 alias，舊 run 只保留原檔。
- 2026-11-20 [用 writeback 發布 CZ 的 arb 資產](2026-11-20-arb-asset-writeback.md)：資產發布。Apply 先發布不覆寫的 entry 資產，再寫引用該 key 的 library 提案。
- 2026-11-22 [Two-qubit 新 native 軸名與舊格式](2026-11-22-two-qubit-native-axis-cutover.md)：資料格式。只有模擬測試資料的家族不新增不相容舊 layout 的 reader，原檔保留。
- 2026-11-22 [Amp Rabi 的 shot moments](2026-11-22-amp-rabi-shot-moments.md)：資料格式。同批校正 IQ 保留既有平均，native 可選 moments；驗所有現有變數後，Labber 仍只匯出原單 log。
- 2026-11-22 [Mux 逐 tone 校正 IQ 矩與 R11](2026-11-22-mux-iq-moments-and-r11.md)：資料格式。Reducer 按參與 tone 順序計算完成輪的同批校正六矩，保留既有平均與舊檔。
- 2026-11-23 [Labber scalar 匯出的索引軸](2026-11-23-labber-scalar-index-axis.md)：資料格式（已撤回）。原做法是替無軸 scalar 加一點索引軸。
- 2026-11-23 [CZ 最佳化的 Labber 選集](2026-11-23-cz-optimize-labber-selection.md)：資料格式（superseded）。匯出 `params` 矩陣的做法由 [具名 Native 與 Labber 欄位](2026-11-24-cz-optimize-native-labber-format.md) 取代。
- 2026-11-23 [Coherence 的 shot SEM 只隨當次 Run 交接](2026-11-23-coherence-run-only-shot-sem.md)：資料入庫（superseded）。只在記憶體交接矩的保存決策已由 [Native 保存六矩](2026-11-23-coherence-native-shot-moments.md) 取代。
- 2026-11-23 [Coherence 的 shot 矩寫入 Native 檔](2026-11-23-coherence-native-shot-moments.md)：資料入庫。三個 leaf 可選保存同次六矩，重載後重算 SEM；Labber 匯出與三個歷史輸入契約不變。
- 2026-11-23 [舊 MIST gain Labber 的同版轉換](2026-11-23-mist-legacy-labber-equivalence.md)：歷史格式。固定原單 log 宣告，兩種 profile 證明等價才保留版號。
- 2026-11-24 [掃頻 drive cfg 的值域擴張升 minor](2026-11-24-swept-drive-cfg-minor.md)：資料格式（superseded）。保留兩個來源載波的做法已由[單一 CZ gate](2026-12-05-cz-gate-module.md)取代。
- 2026-11-24 [CZ 最佳化的具名 Native 與 Labber 欄位](2026-11-24-cz-optimize-native-labber-format.md)：資料格式。逐欄保存參數及單位；cfg 無法還原時保留量測和分析，舊格式用原版本開啟。
- 2026-11-24 [Run 時固定值另存 Native 文件](2026-11-24-run-values-native-document.md)：資料格式。Run 時固定值另存獨立的 `docs/run_values` 文件，由實驗層宣告與編解碼；缺文件等同缺欄。
- 2026-12-02 [舊 Zigzag gain 離線另存](2026-12-02-zigzag-gain-offline-cutover.md)：資料格式。先辨識實驗和資料，再查 cfg；只將有唯一 gain 證據的舊版面另存。
- 2026-12-02 [掃描身分與容器選讀](2026-12-02-native-sweep-identity-and-selective-read.md)：資料格式。選讀實際量測後再查 cfg，具名 cfg 只收該變體的掃描軸，既有 Labber 匯入不代選變體。

- 2026-11-25 [多台電腦使用同構資料樹](2026-11-25-multi-machine-data-sync.md)：資料格式。每個來源 prefix 自成 project root，當時的 push 只寫設定的雲端前綴，彙整機分開開啟各來源。
- 2026-11-25 [以逐檔基準交接 Labdata](2026-11-25-bidirectional-labdata-sync.md)：雙向同步。當時的逐檔計畫先攔下未解衝突，再按方向傳輸與核對基準。
- 2026-11-27 [LabData 用 rclone 原生命令傳輸](2026-11-27-native-rclone-labdata.md)：原生命令。每個動詞採同名 rclone 命令，預設整根，checkout 資料另行連結。
- 2026-11-30 [LabData setup 預設沿用兩端根](2026-11-30-labdata-setup-reuse.md)：設定流程。已有設定時先讓操作者沿用；首次設定和改根保留官方 Web GUI。
- 2026-12-01 [LabData 的預設傳輸 prefix 由 setup 保存](2026-12-01-labdata-default-prefix.md)：傳輸範圍（superseded）。當時的預設獨立於資料連結，整根改用 `--all`。
- 2026-12-01 [Checkout 的資料連結與傳輸共用 prefix](2026-12-01-labdata-checkout-prefix.md)：設定流程。`setup` 和 `link` 共用保存流程，`status` 只讀設定。
- 2026-12-02 [Results Browser 資料根連結](2026-12-02-results-browser-linked-data-roots.md)：索引來源。只在設定的資料根接受目錄連結；`Database` 改指後舊索引拒絕讀檔與 Open。
- 2026-12-05 [一個 library gate 保存兩路 CZ 與 local Z](2026-12-05-cz-gate-module.md)：資料格式。Coupler 用一個 slot 選擇可播放的 gate，整筆保存兩支 inline pulse 和 local Z correction。
- 2026-12-14 [LabData 雙向同步的六組取捨](2026-12-14-labdata-bisync-rules.md)：同步政策。保留 `bisync` 命令名，改由套件比對變動，首次同步不用初始化。同一台電腦同一對根的重疊範圍共用紀錄，衝突由人處理，刪除預設確認。正文也比較寫入偵測、完整列舉時機與執行鎖的邊界。

## 量測策略

- 2026-12-14 [TwoTone 逐 trace 白化與分段快取](2026-12-14-twotone-trace-whitening-stage-cache.md)：偵測流程。兩來源共用逐 trace 白化；來源 2 改用全譜雜訊尺度，記兩路預設 NFA 的驗收。J3 只補算當前頁或 Finish 所需結果。
- 2026-12-10 [Twotone 逐格偵測：方向加權的同調平均取代同向檢查](2026-12-10-twotone-direction-weighted-coherent-average.md)：訊號處理。前後不同長度的窗格用中心訊號與方向權重壓低彎線旁的切線；同日後續裁定用於來源 2，不連鏈。
- 2026-12-10 [Twotone 候選點的 NFA：點這一層定案，鏈這一層停在原型](2026-12-10-twotone-candidate-nfa.md)：誤報控制。兩來源合併點曾共用白雜訊評分；來源 2 在五格同調譜 `S` 上的取峰門檻改用閉式上界，連鏈只做到原型。
- 2026-12-09 [Twotone 第二個來源：流程重排、預設值與在 S 上找點](2026-12-09-twotone-source2-pipeline.md)：偵測流程。兩來源共用前處理、各自取峰再合併；其後更換同調窗格及白化流程，不再另扣背景 E。
- 2026-12-08 [Twotone 第二個來源的同調平均頻譜：白化、限幅與格子同向](2026-12-08-twotone-coherent-average-spectrum.md)：訊號處理。用逐 trace IQ 白化、限幅及五格同向檢查提起弱線；後續以方向加權與中心檢查接替同向檢查。
- 2026-12-08 [Twotone flux 譜的線訊號保持複數，不投影到單一方向](2026-12-08-twotone-line-signal-complex.md)：訊號表示。同條 trace 上的線在轉折點附近不同軸；單點投影沒有提高偵測率，沿路徑先加複數 IQ 再取模。
- 2026-12-04 [One-tone 用同一條 IQ 檢查兩個 pole](2026-12-04-onetone-two-pole-analysis.md)：分析選項。預設 One pole；Two poles 能拆分才公布個別估計，否則只留總擬合；此模式一律不提議寫回。
- 2026-12-04 [在 Analyze 表單預填電延遲](2026-12-04-onetone-delay-seed.md)：分析選項。從 Run／Load 的固定來源預填同 generator／ADC 的電延遲；清空即自動搜尋；摘要移除 `edelay_source`。
- 2026-12-04 [One-tone 頻譜擁有自己的分析選項](2026-12-04-onetone-freq-analysis-options.md)：介面收窄。Python 分析入口只收 `FreqExp.Options`，不再收 `ResonanceOptions`；One pole 擬合不變。
- 2026-12-03 [刪除舊讀出鏈原型](2026-12-03-remove-old-readout-chain.md)：移除原型。刪除循環式讀出鏈、two-tone 讀出鏈掃頻及兩種讀出調參，不留舊存檔相容層。
- 2026-12-02 [FAST-DRAG 公式資產怎麼選渲染密度](2026-12-02-fast-drag-formula-render-density.md)：資料格式。公式資產逐筆選渲染密度，FAST-DRAG 改存可編輯公式，不動其他波形的播放。
- 2026-12-02 [FAST-DRAG 起始波形怎麼設計與保存](2026-12-02-fast-drag-designer.md)：波形設計。獨立設計器聯合搜尋 I 權重與 Q 的導數係數，在設計載頻壓低列出的一光子窗；原先只存 raw，渲染密度另案裁定後改存公式。
- 2026-11-30 [預設 hanger 的複數投影擬合](2026-11-30-onetone-hanger-projection.md)：數值選路。只在 `onetone/freq` 明選 hanger 且符合預設背景與自由 delay 條件時用投影擬合，共振估計與電延遲的寫回分開判斷。
- 2026-11-22 [K-cycle chain 只留主擬合](2026-11-22-chain-joint-fit-only.md)：擬合診斷（已取代）。當時移除巢狀擬合，符合限定的失敗條件時，第一讀或投影缺席不丟主解；其後移除整套舊循環式實驗。
- 2026-11-22 [Fast-flux 頻譜擬合失敗](2026-11-22-fastflux-distortion-fit-failure.md)：失敗語意。一列的 IQ 值皆為有限數值、但擬合仍失敗時，整次 Analyze 失敗；掃描資料與 Live 圖照留。
- 2026-10-27 [T1/T2 over flux：選 flux 的收益小，改 delay 取樣的收益較大](2026-10-27-coherence-strategy-levers.md)：量測設計。離線比較未量到自適應選點的增益；衰減時間估計誤差 50% 時，穩健 delay 下單曲線衰減時間估計的標準差是均勻取樣的 0.73 倍，使用者未採用穩健設計。
- 2026-10-29 [Heralding：在 host 取數時後選，不做 FPGA active reset](2026-10-29-heralding-post-selection.md)：後選。選 host 篩 shot，不做 FPGA 回饋；後來[單類後選改由既有實驗的 `reset` 欄位設定](2026-11-20-herald-reset-shot-masks.md#結論)，仍是 host 篩 shot。
- 2026-10-30 [Readout 優化：用兩次讀出分開估 SNR、QND 與 π 失效](2026-10-30-readout-optimization-metrics.md)：讀出優化。八分支的 IQ 矩分開估 SNR、狀態保持與中間 π 失效，先畫分離度和 QND 的 Pareto 前緣由人選。
- 2026-11-02 [Herald 與 signal 的二階矩自校準：從聯合機率取 C](2026-11-02-herald-transfer-matrix.md)：讀出自校準。不經分類後選，用早晚兩次讀出的 36 個總和估早晚兩次狀態不同的機率 C，先不直接擬合轉移矩陣。
- 2026-11-03 [重複讀出鏈：用參考鏈分離待測操作與讀出反作用](2026-11-03-repeated-readout-chain.md)：讀出鏈。交錯鏈與只讀出的參考鏈各存相隔 1、2 次讀出的二階乘積，用來分離讀出反作用並檢查漏態。
- 2026-11-03 [白化 trace：用讀出鏈相對比較待測操作（已取代）](2026-11-03-readout-chain-trace-invariant.md)：相對指標。不另量參考鏈，以 lag trace 相對比較待測操作；[次日取代的是 trace 指標，不是參考鏈方案](2026-11-04-readout-chain-information-limits.md)。
- 2026-11-04 [讀出鏈：顯示 λ，分析用完整 lag 矩陣與自校準](2026-11-04-readout-chain-information-limits.md)：資訊上限。逐點顯示只留 λ，等時間模擬指出將讀出視為未知及捨棄平均通道是主要的精度代價。
- 2026-12-01 [讀出鏈能辨識哪些布居：共軛對稱與舊 single-shot 檢驗](2026-12-01-readout-chain-identifiability-singleshot-check.md)：可辨識性。讀出不設限時不能定絕對布居，舊資料也不支持整窗等速的兩態模型；三態若以不流入 f 的讀出作參考，可把漏態寫成相對於 K 目標 f 布居的比值；所測條件下逐點只能偵測，不能可靠量出大小。
- 2026-11-15 [Two-qubit RB 的兩組都同時打單 qubit gates](2026-11-15-two-qubit-rb-simultaneous-gates.md)：並行排程。普通與 heralded RB 的基準組、插入 CZ 組都同時播單 qubit gate；[Clifford 邊界的對齊](2026-11-20-rb-clifford-barrier.md)後來另加。
- 2026-11-20 [Herald 改為 reset 模塊與逐 shot 遮罩](2026-11-20-herald-reset-shot-masks.md)：取數分工。Herald 成為 reset 的模塊選項，依實測分類只留指定初態，不做主動 reset；其遮罩由取數層統一處理，tracker 換成 reducer，FTF 模擬保留逐發 IQ 抽樣；[多類分析另開實驗](2026-11-24-heralded-family.md)。
- 2026-11-20 [只為共用參數保留獨立 heralded 實驗（已取代）](2026-11-20-heralded-experiment-pruning.md)：入口收窄。當時只為讓 gg、ee 共估同一個量而保留 RB 與 conditional phase，後改按[分析是否需要多類](2026-11-24-heralded-family.md)決定。
- 2026-11-23 [以準備後的 herald 分支量條件頻譜](2026-11-23-heralded-conditional-spectroscopy.md)：新增入口。先做名目 I／Xπ 準備，再按實測 gg、ge、eg、ee 畫終端 P(e) 的條件頻譜；後搬入 [heralded 家族](2026-11-24-heralded-family.md)。
- 2026-11-24 [多類 herald 分析改用獨立家族](2026-11-24-heralded-family.md)：實驗家族。多類分析改在與 `two_qubit` 並列的 `heralded` 開啟，搬入 RB、conditional phase 與條件頻譜的多類入口，另增五個入口；reset 仍只留一類。
- 2026-11-19 [Integer fluxonium 的 MIST 與 erasure check](2026-11-19-integer-fluxonium-mist.md)：物理研究。對照零磁通與半磁通的 MIST；精確零磁通的單頻 drive 禁止 e/f 經零光子避交叉交換；在 gf 編碼中，check 要防 e 轉回計算態、漏到無旗標高態，以及 g/f 腔場分歧。
- 2026-11-20 [T1 二階矩實驗以 t1_cov 恢復](2026-11-20-t1-cov-restore.md)：恢復實驗。更名區分二階矩自校準與 herald post-selection，先恢復 T1、加可選脈衝 reset，不載入舊 `heralding/t1` 檔。
- 2026-11-20 [Two-qubit RB 在 Clifford 邊界對齊兩條時間線](2026-11-20-rb-clifford-barrier.md)：排程修正。普通與 heralded RB 的基準組、插入 CZ 組都在 Clifford 結尾 join；原先只有基準組可跨界重疊，加上對齊後也只有基準組變長。
- 2026-11-20 [RB 每個 depth 的誤差棒](2026-11-20-rb-errorbars.md)：圖上診斷。裁定用 seed 間標準差看序列的分散，不另畫 shot noise 參考線；同次合併 RB 與 IRB 的數值工具。
- 2026-11-21 [Herald 後的等待由 readout 的 post_delay 擁有](2026-11-21-herald-wait-readout-post-delay.md)：欄位歸屬。Herald 和終端讀出共用 `post_delay`，不另加欄位；這次只補指南，用名目 Xπ 查等待不足；[表單給初值](2026-11-21-mux-readout-post-delay-seed.md)是後續裁決。
- 2026-11-21 [Mux readout 的 post_delay 從五個光子衰減時間起步](2026-11-21-mux-readout-post-delay-seed.md)：表單初值。啟用 ring-up 推導的 Mux 表單在 Open／Reset 以 `5 / (2π · κ)` 給出五個光子衰減時間，κ 取最窄的半高全寬（MHz）。
- 2026-11-21 [讀出鏈的步間等待與舊長度公式](2026-11-21-chain-readout-spacing.md)：九個 chain 實驗在 pulse 結束後只等 `post_delay`，不另等 ADC 關窗。步間規則未變；後續 [`chain_length` 改用固定長度差](2026-11-21-chain-length-fixed-margin.md)。
- 2026-11-21 [Chain length 掃描固定 pulse 與 ADC window 的長度差](2026-11-21-chain-length-fixed-margin.md)：讀出時序。每點 pulse 和 ADC window 同增同減，用模組長度差作可編輯初值，移除唯讀的飛行時間欄位。
- 2026-11-21 [Rπ length 沿用讀出模組的長度差](2026-11-21-rpi-length-fixed-margin.md)：讀出時序。交替讀出和 π 脈衝的 Rπ 掃描以讀出模組的長度差當初值，[用與 chain length 相同的規則](2026-11-21-chain-length-fixed-margin.md)，保留原序列和結果形狀。
- 2026-11-21 [讀出範本在 ADC 窗口前後各留 0.015 µs](2026-11-21-readout-template-window-margin.md)：預設時序。範本在 ADC 窗口兩端各留 0.015 µs；DPM 寫回和普通 one-tone 的窗口初值引用總長度差 0.03 µs。
- 2026-11-23 [MIST single trace 保留平均 IQ 的位移大小](2026-11-23-mist-single-trace-observable.md)：讀圖語意。Live 與預設 Analyze 把掃描開頭 5% 的 IQ 點平均成同一複數參考，各點畫平均 IQ 到該參考的距離；同日[新增從同批 IQ 矩推算的誤差棒](2026-11-23-mist-trace-propagated-sem.md)。
- 2026-11-24 [CZ 最佳化只搜尋等長的 arb 脈衝](2026-11-24-cz-optimize-search-space.md)：搜尋空間。第 0 次評估照播原脈衝，候選只搜尋與起點等長的 arb，另調共同倍率和兩個 local Z；[候選後改搜 FAST-DRAG 權重與 β](2026-11-25-cz-optimize-fourier-basis.md)。
- 2026-11-25 [CZ 最佳化搜尋 FAST-DRAG 權重](2026-11-25-cz-optimize-fourier-basis.md)：搜尋空間與資料格式。用傅立葉權重讓 I 的端點值與斜率都為零，Q 由 I 的導數與 β 決定，另搜尋共同場倍率與兩個 local Z。保留等長與評估 0 原樣首播；Native 換 tag 拒讀舊樣條節點檔。
