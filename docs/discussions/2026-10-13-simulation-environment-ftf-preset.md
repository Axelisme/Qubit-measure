---
date: 2026-10-13
status: superseded
superseded_by: docs/adr/0097-simulation-environment.md
related:
  - docs/adr/0094-simulation-readout.md
  - docs/adr/0064-process-startup.md
  - docs/adr/0069-experiment-core-and-frontends.md
  - docs/adr/0072-module-boundaries.md
  - docs/adr/0086-simulator-charter.md
basis:
  - "repo@007a30ccc5e25d4d68300b5c6ea2ddb9dfa693b5，撰寫本快照時"
  - "repo@179882fd00d583bffabe86c6b99ca54c796a92dd，第一輪速度 prototype"
  - "repo@ff31a20528fa8dc108fdbb93192fe98696905d5a，多體投影與 conditional Ramsey prototype"
  - "repo@6c6e164e69ea4d426a123211ed2dc00122226768，dispersive readout prototype"
  - "本機 prototype 環境：Python 3.13.11、scqubits 4.3.1、QuTiP 5.3.0、NumPy 2.4.6、SciPy 1.17.1、Matplotlib 3.11.0"
---

# FTF 模擬量測環境與 preset 的早期選項（已取代）

## 結論

離線原型在 fluxonium–transmon–fluxonium（FTF）聯合模型上，用帶雜訊的 I/Q 找回約 π 的 conditional Ramsey 相位。使用者把目標定為 two-qubit gate 量測能運作，不要求先把完整 density 誤差壓得很小，並提出讓 Python environment 搭配 FTF preset YAML 以方便調參。工作因而轉向 preset 欄位、第一版物理範圍和 acquire 介面。

這個早期方案已由後續設計接替：逐 round 環境捕捉見 [ADR-0097〈每輪輸入〉](../adr/0097-simulation-environment.md#每輪輸入)，固定投影與 ADC 訊號契約見 [ADR-0094](../adr/0094-simulation-readout.md#projective-chain) 的〈Projective chain〉及〈固定訊號契約與重現〉。現行支援範圍的判定見 [ADR-0086〈支援格與模擬器邊界〉](../adr/0086-simulator-charter.md#支援格與模擬器邊界)，方法驗證門檻見同篇〈用途與影響關〉及〈成本關與數值精度〉；查已列出的機制及限制，見[機制目錄](../../lib/zcu_tools/simulators/README.md#mechanism-catalog)。本篇的原型不是正式功能或效能驗收。

## 要模擬的行為

目標是讓 agent 接入真實量測前，能用既有 GUI／MCP 練習單 qubit、多 qubit、coupler 和 FTF two-qubit gate。結果必須對 pulse、裝置設定與讀出有物理反應，不只是曲線外觀合理。首個目標是 CZ 類量測，沒有預先指定 pulse 機制。模擬來源可追溯，真值可事後對照；使用者把評分、成功判準和知識接受制度排除在這次基礎設施之外，能查真值不表示要做訓練或評量。

使用者提議第一版用 Python 腳本，不另做複雜 DSL。環境不只填固定 SimParams，可組合自己的實作並共用 eigensystem、propagator；GUI／MCP 生命週期仍由框架處理。Preset YAML 則讓 FTF 的常用模型真值、耗散、讀出、數值截斷、裝置初值可調，不另做 registry 或自動探索，也不把當次 program 的 gain、frequency、length 蓋掉。拓樸或新模型仍由 Python 組裝。[ADR-0097〈Python 是環境入口，preset 的 YAML 是參數〉](../adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)可查後續分工。[ADR-0064〈Process startup〉](../adr/0064-process-startup.md)與 [ADR-0069〈顯式 cfg 與裝置環境〉](../adr/0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境)說明框架邊界，當時擬議的固定啟動模式與隔離目標尚未實作。

相較於延續背景時間、漂移與量子態，使用者選擇每次 program acquire 捕捉所需參數並產生資料，跨 acquire 不延續量子態與演化歷史。這不是重設環境的 bias；純數值快取可保留，但不重用已抽好的 shots 或 noise。這時的跨 acquire 裁定沒有一併決定同次 acquire 的初態、reps、rounds 或 reset。對未支援操作以白雜訊、實機模式或舊值代替也未採用，否則設定失敗會看似正常量測。

## 多體演化和讀出試了什麼

使用者先以掃描平均每點約一秒為目標並授權原型，要求驗聯合多 qubit，不用單 qubit 的快速度推論。完整乘積空間帶兩路不同的 microwave carrier、coupler 控制和耗散，直接含時積分偏貴；部分 RWA 與粗分段雖快，沒有保住足夠的 state 或量測行為。使用者提出從無外驅的整體 Hamiltonian 取前 M 個 dressed states，不必全用 `4×3×4`。做法是用較大的基底建 H0，再一致投影控制、初態與耗散，不只截取 Hamiltonian 對角元素。以 `ff31a205` 為 tracked 基準，75／144 維 parent basis 投影到 M=8，完整 carrier 小掃描不含完整讀出鏈，平均約 0.45 至 0.47 秒／點，名義點最大聯合機率差約 0.0021。這不保證任意 pulse 在 M=8 都夠準，中間 M 的 state 誤差也不保證單調。

同一基準的 conditional Ramsey 原型另設示範耦合與 coupler bias，準備及 analyzer 用理想局部旋轉，gate 本身仍由耦合 Hamiltonian 演化，沒有套入預設 CZ 矩陣。從帶 shot noise 的 fringe 找到 hold 約 426.26 ns、含 ramp 約 626.26 ns，再以獨立新資料量到 1.00445π；關耦合後相位差近零，做兩次 gate 接近 2π。這筆 coupler detuning gate 的冷點平均約 0.061 秒。這是量測流程可行的證據，不是 gate fidelity 或完整 CZ 校準。

使用者提出不把 resonator photon states 加入含時演化，改用 dispersive shift 推算 S12，涵蓋 readout gain、frequency、length、noise 和平均次數。`6c6e164e` 基準的原型從虛躍遷估 frequency pull，以共用傳輸線上兩個 resonator 的複數響應處理有限 pulse、ring-up、demodulation 和積分。原型用 co-located、reciprocal 近似，不主張任意線路的 S12 都等於 S21。Single-shot 先抽聯合狀態再加接收雜訊，平均模式也保留兩種雜訊。只用兩個固定 I/Q 點，或只對平均 population 加 noise，不能解釋頻率、長度、聯合抽樣和平均次數的變化。

分析只取已知準備的校準 I/Q 和新量測 I/Q，不讀隱藏 population。I/Q-only Ramsey 找到 hold 約 423.39 ns，新資料量到 0.99805π；平均數 16 增到 1,024，波動縮小約 7.95 倍，接近獨立抽樣預期的八倍。Gain 降低會讓 cloud 更難分，gain=0 時拒絕校準。含重建模型和生成 4,096 shots 的平均是約 0.066 秒／冷點，仍用理想局部旋轉。弱讀出、線性 resonator、讀出期間狀態固定是這組結果的前提，不含強讀出 transitions、T1 跳變、非 QND backaction 或 Kerr。

三項速度來自 Intel Core Ultra 7 258V、BLAS／OpenMP 各一個 thread；不含 import、GUI、program 編譯或保存。都是不同工作量的原型實測，不能相除當同算法加速，也不能當 acquire latency 保證。各 commit 是 tracked tree 基準，不包含原型；逐輪原型、I/Q、S12、原始結果及 manifest 未入庫。

## 當時未決與 10-14 接替

10-13 尚未決定正式 coupler 控制、shot 初始化、YAML 欄位、單位與預設、偏壓映射及範圍，以及演化、讀出與 program acquire 的正式輸入和輸出型別。`build_environment()` 的具名回傳、多通道 shape、第一版讀出能力的邊界要另定，還要定來源及 seed 紀錄和盲測真值限制。原型的 number detuning 不是完整的 flux-dependent circuit。當時打算先收斂這些，再接最小實際量測路徑，不在沒有具體疑問時擴大數值原型。

草稿記載使用者在 10-13 較後的討論已接受獨立 shots、熱初態及共同溫度。10-14 交接的後續方案採獨立 Gibbs shots，另有固定座標 coupler 和固定投影、多能階 relaxation 及條件平均讀出，並以固定 ADC 契約交接。Acquire 固定量測要求，環境逐 round 捕捉；第一版僅同步 acquire，不採分步使用權或 abort。完整 YAML schema 和預設、Python 型別、保存遷移與整體效能當時仍未完成。T1、pointwise Q、Purcell 的單位修正另已交付，見 [ADR-0071〈Coherence 頻率與時間單位〉](../adr/0071-coherence-units.md)。
