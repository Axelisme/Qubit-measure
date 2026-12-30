# 歷史匯入工具退役與 Run 檔名

**讀者：** operator、lab-author、framework-dev。程式變更見 `e8139e684`。這次整理不改 Container 3.0，也不改新 Run 的保存格式。

## 在 Run 目錄找量測

`data.h5` 是現行量測檔。[Native 4 切換](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)後，先看檔頭的 `format_version`：major 3 的 `data.h5` 要先[轉成 major 4](../../migrations/README.md#convert-native-major-3-to-major-4)。舊 cfg 不相容時，仍可讀取有效的量測結果，不代表能用舊設定重跑。轉換會保留 Run ID、量測陣列的物理意義與歷史設定。舊實驗名稱可從匯入證據查回。以保存的實際 shot 數為準，不按 cfg 裁掉資料。

`legacy.h5` 是未能可靠轉換的原檔，內容不變。它留在同一個 Run 目錄，圖與分析結果仍在原處。普通索引不把它當成可載入的 Native 資料。若早期讀取器要求特定檔名，只在工作副本改名。依[格式歷程](INDEX.md)找相符的實驗版本，不能靠改名補出缺少的統計量。

## 工作文件與離線工具

現行參數文件的 general 不含舊 entry_id。轉換前先備份，只移除這個直屬欄位，保留使用者的 ext。這不改歷史 ledger。Library 2.x 仍拒讀，不再提示目前 checkout 不提供的升級指令。

整樹匯入、舊 Run 改名、CSV、Library、Zigzag、Spectrum 轉換與窄掃平均值的離線重分析，改查 [歷史工具入口](../../migrations/README.md)。使用 `c8cde6520` 的工具時只操作副本。該版本不是所有舊資料的通用 reader。參數與 record 的[長期升級入口](../parameter-upgrades.md)仍維護。
