**讀者：** framework-dev、agent。改模擬器時照這份的六個步驟走；門檻數字與細節在每步連到的文件裡。

# 模擬器維護流程

範圍：`simulate`、`simulators` 的三個環境，以及服務它們的 `tools/` 量測工具與 `tests/simulate` 精度測試。

這份只寫方向與步驟，不寫門檻數字。數字與細節由各步連到的 ADR 與 README 擁有，依情況套用。

## 1. 定對象

從使用者在等的場景開始。用[牆鐘工具](../../../tools/README.md#實驗-run-牆鐘)跑一次完整 Run，錨定主要成本。
新機制或新算法先定適用範圍與目標；支援範圍由物理與介面決定，不看使用頻率。

見 ADR-0078〈[模擬器速度目標](../../../docs/adr/0078-evolution-module-boundary.md#模擬器速度目標)〉〈[先保證正確，再優化瓶頸](../../../docs/adr/0078-evolution-module-boundary.md#先保證正確再優化瓶頸)〉〈[支援範圍不看使用頻率](../../../docs/adr/0078-evolution-module-boundary.md#支援範圍不看使用頻率)〉、ADR-0086〈[用途與影響關](../../../docs/adr/0086-simulator-charter.md#用途與影響關)〉。

## 2. 備場景

確認特徵場景覆蓋第 1 步的主要成本，沒覆蓋就加。
場景直接用物理量宣告，具體實驗只對應到座標；比較單一 kernel 時，場景只有一段。

見 ADR-0078〈[場景覆蓋靠約化的參數空間](../../../docs/adr/0078-evolution-module-boundary.md#場景覆蓋靠約化的參數空間)〉〈[每個 kernel 的量測場景只有一段](../../../docs/adr/0078-evolution-module-boundary.md#每個-kernel-的量測場景只有一段)〉、[Freeze numeric scenes](../../../tools/README.md#freeze-numeric-scenes)。

## 3. 改

先改既有路徑的內部做法，再考慮新 family；有誤差的 family 先修，不先刪。
新物理機制走 ADR-0086 的變更流程與成本關。

見 [Adding a family](evolution/README.md#adding-a-family)、ADR-0078〈[快速算法先修好，不輕易放棄](../../../docs/adr/0078-evolution-module-boundary.md#快速算法先修好不輕易放棄)〉、ADR-0086〈[成本關與數值精度](../../../docs/adr/0086-simulator-charter.md#成本關與數值精度)〉〈[變更流程與先例](../../../docs/adr/0086-simulator-charter.md#變更流程與先例)〉。

## 4. 驗

在特徵場景上對獨立參考解比誤差，成對比耗時。測試與比較只依賴模擬器，分層進行。

見 ADR-0078〈[模擬器的測試與量測分層，不做 e2e](../../../docs/adr/0078-evolution-module-boundary.md#模擬器的測試與量測分層不做-e2e)〉〈[歷史控制與精度驗收](../../../docs/adr/0078-evolution-module-boundary.md#歷史控制與精度驗收)〉〈[Family 去留：合格只比耗時](../../../docs/adr/0078-evolution-module-boundary.md#family-去留合格只比耗時)〉、[Evolution 精度矩陣](../../../tests/README.md#evolution-精度矩陣)、[Paired Engine benchmark](../../../tools/README.md#paired-engine-benchmark)。

## 5. 確認

用牆鐘工具再跑一次完整 Run，和第 1 步比。
使用者回報的錯在各層都重現不了時，也可以跑一次 e2e 定位。

見 ADR-0078〈[模擬器速度目標](../../../docs/adr/0078-evolution-module-boundary.md#模擬器速度目標)〉。

## 6. 落地

更新 owner 文件：[kernel 表](evolution/README.md#kernel-summary)與[機制目錄](../simulators/README.md#mechanism-catalog)；依 repo 規則寫討論紀錄。

## 依據

第 1、2、5 步依 [ADR-0078〈特徵場景做比較，完整 Run 做低頻驗收〉](../../../docs/adr/0078-evolution-module-boundary.md#特徵場景做比較完整-run-做低頻驗收)。這份守則只寫方向與步驟，是使用者 2026-12-07 裁定。原始討論未入庫。
