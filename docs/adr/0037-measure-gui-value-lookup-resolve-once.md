---
status: accepted
---

# 0037 — Session 即時 scalar 查詢

## 結論

Session 對 adapter 提供唯讀的 `SessionEnv.values`，只供跨來源的 scalar 查詢，不取代穩定的 typed dependencies。只有 Session 組裝與來源 owner 使用 `ValueRegistry` 的註冊介面。Adapter 依賴唯讀 `ValueLookup` 契約，不依賴 registry 實作或 app service；此限制不是執行時權限隔離。來源按 owner 整組換掉，避免殘留失效的 provider。Provider 同步、唯讀，不做硬體 I/O。具名裝置的值來自觀察 cache，不推斷哪台裝置代表 flux。

參數、library 與 alias expression 讀的是宿主的固定文件組，不走即時 lookup。見 [ADR-0065〈固定來源與 Form library key〉](0065-cfg-editing.md#固定來源與-form-library-key)。Run 不取這份 cache，讀取時機見 [ADR-0066〈問題與決策〉](0066-operation-lifecycle.md#問題與決策)，讀取失敗的行為見 [session README〈Run capture〉](../../lib/zcu_tools/gui/session/README.md#run-capture)。

## Resolve-once 輸入

[`ValueRef` 與 `resolve_value_ref`](../../lib/zcu_tools/gui/session/value_lookup.py) 在呼叫時核對參照宣告、provider 與呼叫者要求的型別，回傳普通值，不保存 lazy reference，也不從字串猜型別。[Measure RPC 的值查詢](../../lib/zcu_tools/gui/app/measure/remote/method_entries/context.py)只用 `value.list` 與 `value.read`；沒有可寫入草稿的 value-ref wire 表示。接縫的依據是區分當下查值與既有草稿的求值來源，不把 registry 做成通用 expression 或參數容器。

本文沒有記唯讀 lookup 和 resolve-once 的裁定者或日期。Provider 名稱、不可用與失敗的區分，以及固定來源 expression 的查值入口，見 [session README〈值來源與 Expression〉](../../lib/zcu_tools/gui/session/README.md#值來源與-expression)。Predictor 是獨立的查詢工具，不是已安裝的 session value 來源，見 [session README〈獨立 predictor〉](../../lib/zcu_tools/gui/session/README.md#獨立-predictor)。
