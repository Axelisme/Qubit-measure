---
date: 2026-10-21
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-21-ckp-reduced-closure-study.md
  - zcu_lab/simulation_envs/FTF/field-guide.md
  - lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives
basis:
  - "repo@14c13fbea：半古典 finite-drive 腔模型 partial land；joint qubit-cavity Fock Lindblad reference 為研究基準"
  - "研究腳本、計時原始資料與 reference 未入庫；結論與必要數字寫在本文"
---

# Joint Fock CKP：兩能階保守版外推 129 秒

## 結論

2026-10-21，使用者選擇用通過局部門檻的保守版建 prototype，再做全圖精度驗證和 production wall 實測。它用兩能階 joint qubit-cavity Fock Lindblad、固定 1 ns 的 RK4，以及在 pointer 自適應 cutoff 上多留一階的總激發上限。單核 2,550 點含 cutoff selection 外推 129 秒，低於 200 秒目標；當時只實跑三個完整的 51 點 `q` 行，並沒有算完其他 22 個 `rf`，也沒驗完整的 cavity-centre。

直接擴成 16 能階的成本當時不可行，先確認兩能階路線再談擴充。後續多能階方向改為動態 `[0,2]` 加最低四階截斷診斷，仍保留完整 16 能階的 virtual sum；這不是物理截斷已通過驗證。

## 比較範圍

[前一輪的成本結論](2026-10-21-ckp-reduced-closure-study.md#結論)沒找到同時達標的 reduced closure，保存的 joint Fock 參考全圖曾實跑 714 秒；[前一輪六點取樣方式與 shot σ 範圍](2026-10-21-ckp-reduced-closure-study.md#六點能分辨哪些腔歷史)是本次局部對照的依據。這輪改從該參考出發，比較 solver、共用 preparation 與截斷。六點 `Pe` 相對保存參考的最大差須在 shot `σ` 內；另取三個腔頻率 `rf`，各跑完整 51 個 qubit 頻率 `q`，兩種 preparation 共六條線。候選的 qubit line-centre 必須落在參考逐行 residual-scaled SE 內。完整 cavity-centre 只拿 hybrid map 做敏感度診斷，不算驗收通過。

| 方案 | 全圖成本或外推 | 六點精度 | 中心驗收 |
| --- | ---: | --- | --- |
| 保存的參考，CSR `expm_multiply`、sparse Krylov | 同機重測外推 1,708 秒；714 秒是另一設定 | 基準 | 基準 |
| Dense DOP853 | 外推 9,434 秒 | 通過 | 未測；只作同 generator 控制組 |
| SciPy／Numba CSR DOP853 | 外推 831／690 秒 | 通過 | 未測；有容差控制但成本超標 |
| 固定 RK4 2 ns，不另改 cutoff | 外推 238 秒 | 通過 | 未測；單獨比較 solver 時最快 |
| CSR Krylov 加自適應 cutoff | 加權外推 543 秒 | `0.06σ` | 通過；只改 cutoff 還不夠 |
| RK4 2 ns 加自適應 cutoff N | 外推 20 秒 | `0.06σ` | 最大 `0.92 SE`，未採用 |
| RK4 1 ns 加 cutoff N+1 | 含 cutoff selection 外推 129 秒 | `0.005σ` | 最大 `0.06 SE`，採用 |
| 當時的半古典 production | 同機 274 秒 | `10σ`，未過 | 模型不同，只作成本分母 |

快版在 `rf12` 的 ground line-centre 已偏 `0.92 SE`。它沒有超過門檻，卻為尚未全圖驗證的速度用掉太多精度餘裕。保守版在三個受測 `rf` 的 cutoff 分別是 N2、N3、N2；局部結果值得做一輪 prototype，還不是完整 production 速度驗收。Dense 顯式解沒有取代 sparse Krylov 參考，只留作控制組。

排程讓同一 `rf` 共用 preparation。相鄰 `rf` 的腔 pointer 只當線性方程的數值 warm start，不改各 `rf` 的物理初態。

## 為什麼不先擴到 16 能階

以 simulate 引擎既有的 16 能階 `JointModel` 和逐能階腔頻移為輸入，旋轉框架沿用 `multitone_rwa` 公開的 coefficient owner，不在研究原型重做 kernel 的 admission 或 pruning。既有公開模型的 4、8 能階各實測一次 batch，為 23、93 秒；多能階 DOP853 外推全圖 42–66 小時。沒有 16 能階的實測成本。4 到 8 能階的六點 `Pe` 差為 `4e-13`，8 能階中 level 4 以上的總 population 最大 `5e-82`。這些數字只在 RWA mask 下取得，不能當 lab-frame leakage 上界。

## 留下的問題

保守版還要驗其餘 22 個 `rf` 和完整 cavity-centre，量跨核心與 production runtime guard 的實際 wall，並確認其他驅動下的固定步長穩定性。多能階的 RWA omission、kernel admission 和驅動後 leakage 界未證明。若兩能階 joint Fock 進 production CKP，當時也還沒定半古典模型要留給哪些用途。

## 依據

保存的參考、六點 `Pe` 與逐行 fit 的 SE 定義來自前一輪研究的未入庫工作檔。成本是在同台機器單核、固定 commit 的 detached worktree 量的，單次配對、未取中位數；外推以三個完整 `rf` 行加權。本文沒有記研究的確切量測 commit；只能確認 `14c13fbea` 是半古典部分落地，不能把它當候選計時的收據。

[FTF field guide 的 CKP 對照](../../zcu_lab/simulation_envs/FTF/field-guide.md#cavity)有半古典基線的物理輸入，[環境的腔驅動入口](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)有後續半古典演化契約；[刪除前的 joint Fock prototype 章節](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#joint-fock-prototype)供查後續原型契約，不是本次全圖驗收的證據。原型沒有接到取數，使用者 2026-12-22 裁定刪除。
