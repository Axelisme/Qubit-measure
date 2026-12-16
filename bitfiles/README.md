**讀者：** operator、lab-author。選擇板端 QICK server 使用的 bitfile。

# 板端 bitfiles

[`bitfiles.get_bitfile(version)`](__init__.py) 回傳對應 `.bit` 的絕對路徑字串。表中的 `.hwh` 是目錄裡同名的資產，不是函式的回傳值。

| 版本 | Bitfile | 同名 `.hwh` 資產 |
| --- | --- | --- |
| `v1` | `qick_216.bit` | `qick_216.hwh` |
| `v2` | `qick_216_v2.bit` | `qick_216_v2.hwh` |

其他版本拋出 `ValueError`。函式不檢查檔案是否存在或相容，也不載入硬體。這些資產不隨工作站的 `zcu_tools` 安裝。

資產來源與版本相容性**待核實**。板端環境、啟動及實機部署驗證狀態見 [Scripts〈GUI 與板端 server〉](../scripts/README.md#gui-與板端-server)。
