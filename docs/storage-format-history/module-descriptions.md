# Module 描述移入 metadata

**讀者：** operator、lab-author、framework-dev、agent。辨識需要遷移的 Library，確認舊 Run 的 Load 行為。

2026-12-05，Module 的人類描述改存 `metadata.desc`。實驗與 Program 不讀這個值。表單與 Library 條目編輯器的分工見 [ADR-0089〈Library 與 Inspect〉](../adr/0089-inspect-document-commit.md#library-與-inspect)。

## Library

`library.yaml` 的 `format_version` 不因 metadata 變更；離線工具保留原版號，只接受 2.0 與 2.1。含頂層 `desc` 的 2.x 檔要先搬描述，再[升級到 3.0](2026-12-24-library-names.md#既有的-entry)。當前格式把描述和其他 metadata 放在一起：

```yaml
metadata:
  desc: Drive pulse
  fidelity: 0.99
```

對要保留的舊 Library 先跑[離線預覽](../../migrations/README.md#module-descriptions-to-metadata)，再決定是否加 `--apply`。套用時先備份原始 bytes。有 `metadata.desc` 的條目報衝突，不覆寫。

## Run 存檔

新 Run 的 cfg 保存 module metadata。此變更不提升實驗的 `cfg_schema_version`。Load 用既有的忽略未知 cfg 欄位規則還原舊 Run；舊的 module `desc` 不會變成 `metadata.desc`。舊 Run 不需要重寫。
