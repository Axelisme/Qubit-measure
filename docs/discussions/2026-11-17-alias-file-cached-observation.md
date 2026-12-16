---
date: 2026-11-17
status: superseded
superseded_by: ../adr/0081-point-data-disk-sync.md#global-與-point-alias-表
related:
  - 2026-11-17-global-point-parameter-types-and-document-set.md
  - ../adr/0063-persistence-ownership.md
  - ../adr/0081-point-data-disk-sync.md
  - ../../lib/zcu_tools/resources/entry/README.md
basis:
  repo: ed552a79b287db464bce43c1414252f221f16fdb
  external: none
---

# Aliases 綁檔物件的讀取、refresh 與候選准入

## 結論

Designer 依 2026-11-17 授權代裁：`AliasFile` 綁一份 `aliases.yaml`、持有最近一次磁碟觀察，查詢不重讀；session 另開候選，當時由 session 驗語法，表與綁檔物件一起安裝。使用者當日追認，見[後記](#後記)。

2026-12-12 的裁定取代語法歸屬，不取代候選准入。[ADR-0081〈Global 與 point alias 表〉](../adr/0081-point-data-disk-sync.md#global-與-point-alias-表)說明為什麼改由 entry 驗語法；[entry 的檔案契約](../../lib/zcu_tools/resources/entry/README.md#global-與-point-alias-表)和 [`AliasFile.save` 的 docstring](../../lib/zcu_tools/resources/entry/aliases.py)說明現行替換與 revision 檢查。寫入鎖是 `bc69e4a04` 的另一項變更，不是這次語法移交才加的。

## 為什麼讀取不動 revision

[文件組裁定](2026-11-17-global-point-parameter-types-and-document-set.md)已統一三種檔的 refresh 及 revision 入口，未定 aliases 何時 I/O、refresh 比什麼、嚴格失敗怎麼處理。原本 aliases 用無狀態函式分別做寬鬆讀、嚴格讀和無鎖寫，只有 session 記住已安裝的表。若 `read()` 每次重讀且更新 revision，後續 refresh 就看不到那次外部修改；對已安裝物件呼叫 read 也會在沒有語法驗證的情況下改狀態。

`ed552a79b` 的 ADR-0063〈Setup 與 point alias 表〉已讓 caller 讀一次固定觀察，由 session 驗語法。採用案比照 `ParameterView` 和 `ModuleLibrary`：開檔讀一次，查詢回深拷貝。

- Opener 寬鬆讀一次；缺檔不建檔，記空表和 revision `None`。解碼、header、schema 等格式錯誤記在觀察裡，revision 是壞 bytes 的 hash；其他 I/O 錯誤拋出。`read()` 深拷貝觀察，revision 查詢也不做 I/O。
- 寬鬆 refresh 接受帶格式錯的觀察；嚴格 refresh 遇格式錯則拋出、不換狀態。I/O 錯誤兩種模式都拋出、不換狀態。回傳 bool 比的是有序表和格式有效性，不是 revision；兩次都無效但 bytes 不同則回 true。缺檔換有效空表或反方向、只改註解或排版都回 false。表的順序有意義，因為 alias 只能連到前面已定義的名稱。
- 存檔原子寫、不加鎖、不先讀舊檔，所以可覆寫壞檔修復。成功後保留輸入深拷貝及 writer 給的 revision，不再 refresh。

## 為什麼另開候選

當時綁檔物件只驗格式，session 的 `AliasTable` 驗語法。若在已安裝物件原地 refresh 後才發現語法錯，物件的 revision 已前進，session 還保留舊表，revision 查詢、FileSync 和下次 refresh 的答案就會不一致。既有測試要求無效候選保留記憶體、revision 和檔案 bytes。開 entry、切 point 或嚴格重載都用 opener 開候選。前兩者照舊可安裝帶錯的觀察，不讓壞 aliases 擋住參數及 library；嚴格重載才在格式或語法檢查失敗時拒絕候選。嚴格重載通過才一起換上表與物件並發 fact。做法涵蓋 global、作用中 point 與選 point 時的 global，代價是要維持物件觀察與 session 表同步，且只能用契約避免對已安裝物件誤呼 refresh。

- 只在候選上每次 read 都讀檔，仍使 read、revision 和 refresh 的比較基準分離，opener 後又讀一次。無狀態綁檔物件則拿掉了使用者要求的共用 refresh 與 revision 契約。
- 另加 `candidate()` 不能阻止誤呼 refresh；session 已知 entry 和 point，可直接開候選。若加 `validate=` hook 讓三種檔都原地 refresh，只有 session 會用到 hook；有第二個長期持有且需原地驗語法的使用者才考慮。
- 把語法搬到 resources 才能消除格式與語法分家，估計移約 40 行並改三處 session 程式。但這會推翻當時的語法 owner。原提案只在使用者同意改歸屬時才改採，不當作本次實作細節。

## 後記

使用者 2026-11-17 追認由 session 驗語法並以候選准入，當時不採把語法搬到 resources 並原地 refresh；等有第二個需要長期持有並原地 refresh 的使用者再議。後來的語法歸屬變更見〈結論〉。調查基準 `ed552a79b` 在 git；調查和審查未入庫。
