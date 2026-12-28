**讀者：** operator、lab-author、agent。辨認退役的單 qubit T1 cov 檔案，查可讀取的版本。

# 單 qubit T1 cov 退役

Native tag `twotone/ge/t1_cov` 對應舊 Measure 入口 `twotone/time_domain/t1_cov` 與 recipe `t1_cov`。新版移除三者的量測、Load 和專用自校準分析入口。不改寫或刪除原始檔，也不提供離線轉換工具。

要讀取或重新分析原檔，請在另一個 checkout 使用退役前的 Git 版本 `e1e321b50`。該版本的 `zcu_lab/v2/twotone/time_domain/t1_cov/guide.md` 說明操作和分析限制。

舊結果在每個延遲點保存 `sums`，兩個長度為 6 的特徵軸依序對應第一次與第二次讀出。這 36 個同發外積總和不能直接當作讀出鏈的 49 維統計與計數，舊檔不轉成讀出鏈格式。
