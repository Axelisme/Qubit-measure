---
date: 2026-11-15
status: active
superseded_by: null
related:
  - ../../tools/README.md#document-relations
  - ../../tools/doc_relations.py
  - ../../tests/tools/test_doc_relations.py
  - ../adr/0072-module-boundaries.md#模組之間的合作
basis:
  repo_commit: 3182ad615c469629ff5d51f297d744815d764690
  external_sources: none
---

# Doc relations 略過 fenced code 示例連結

## 結論

2026-11-15 的修正讓 `tools.doc_relations.check_references` 略過 fenced code 裡的示例連結。正文連結仍按原行號檢查，fence 內的 ADR 引用也照查。不改公開簽名、回傳型別或 CLI。當時比較模式和 `--check` 都略過討論快照與退役 ADR，本次沒改。2026-12-07 的 `7cdb831d6` 才讓 `--check` 也查這兩類文件的連結，仍不查其中的 `ADR-NNNN` 引用。現行兩種模式的範圍見 [Document relations](../../tools/README.md#document-relations)。本次沒有新增依賴或跨模組決策。

## 為什麼改 checker

`doc_relations.py --check` 曾把 `zcu_lab/v2/measure-authoring.md` 的 fenced 示例 `[...](pulse.png)` 當成正文，回報圖片未入庫。示例只教怎麼引用本機圖片，不需要 repo 提供該檔。舊 checker 逐行找連結，不分正文與 fenced code，因此在不同交付反覆報同一筆錯。

改示例雖然簡單，卻讓教學為 checker 的誤判遷就，其他文件仍會誤報。此前有一次只核對沒有新增診斷，接受 raw exit 1，讓個別交付繼續，但每次仍得辨認同一筆既有誤報。這次要求 raw `--check` 回傳 0，不把單次例外變成通用規則。

依 [ADR-0072〈模組之間的合作〉](../adr/0072-module-boundaries.md#模組之間的合作)，修正放在原有工具，不新增 checker、CLI 或 Markdown parser 依賴。局部辨識 fence 已能修這次的誤報，不改其他 Markdown 語法或 ADR 引用的意義。

## 依據

Frontmatter 的 basis 是修正前版本；本次修改見 `13d97d391`。當時工作檔未入庫。現行 [checker 程式](../../tools/doc_relations.py)可查 fence 和 ADR 引用的處理。[回歸測試](../../tests/tools/test_doc_relations.py)用合成 Markdown 從 `check_references` 與同 process 的 `main(argv)` 驗證結果和行號，不固定 repo 文件的措辭或行號。本文沒有記裁定者。
