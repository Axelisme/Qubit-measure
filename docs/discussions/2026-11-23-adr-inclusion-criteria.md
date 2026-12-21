---
date: 2026-11-23
status: active
superseded_by: null
related:
  - "docs/documentation.md#使用者決策的引用"
  - docs/adr/README.md
  - docs/discussions/2026-11-23-heralded-conditional-spectroscopy.md
basis:
  - "repo@3e86bba6d8c9e3e9cacf25599c7bb82566a82050"
  - "PEP 1: https://peps.python.org/pep-0001/"
  - "PEP 659: https://peps.python.org/pep-0659/"
---

# 哪些取捨要寫進 ADR

## 結論

2026-11-23，使用者同意三項 ADR 收錄判準：會約束或可能約束多個底層模組；定下子系統各部件共用的架構；難以撤回或需要保留否決方案的理由。符合其中一項就收錄。其餘取捨若只在單一 owner 使用、能在一個 task 內撤回，就放 owner README，元件閾值與校準常數放模組 README 或程式旁。

使用者 2026-12-22 裁定，局部取捨改由 README 或專題文件擇一維護，取代原先只放在 owner README 的要求。三項 ADR 收錄判準不變。現行條文見[文件規範〈使用者決策的引用〉](../documentation.md#使用者決策的引用)。

## 為什麼不限於跨模組

Designer 原擬在 ADR-0074 為這個實驗加例外；[heralded 條件頻譜的入口比較與 README 落點](2026-11-23-heralded-conditional-spectroscopy.md)交代為什麼另開入口。使用者指出只有該入口自己用，裁定移到 README，當時的說法是 ADR 只收會或可能會跨多個底層模組的決策。但如果只收跨底層模組的決策，Evolution 內各 kernel 共同遵守的架構也會被排除，例如 family 和 dispatch 的分工、accuracy budget 與 guard、數值結果的壽命。使用者舉這個反例，要求再比較收錄界線。

第二種寫法把子系統的共同架構也收進來。最後再加第三項，讓只在一處生效、但難以撤回或必須說明為何否決替代方案的取捨也能留下。沒有這項，讀者事後可能找不到不能照其他方案做的原因。

使用者建議參考 Python PEP，並同意在條文旁保留類比。[PEP 1](https://peps.python.org/pep-0001/)說明可記錄哪些資訊及 Python、流程或環境的新做法；[PEP 659](https://peps.python.org/pep-0659/)以 CPython 直譯器特化示範內部架構也值得記錄。借它說明應記錄架構、無須記每個小改進。這次不採用 PEP 編號、狀態或審查流程。

## 後續盤點

當時使用者要求先分類再決定既有條文留、移或縮小。後來用這三條判準普查 28 篇現行 ADR 的 297 個決策單位，不含索引、草稿或退役文件。284 個留在原 ADR，9 個局部單位搬到 7 份 owner README 與 [Notebook 互動分析的註解](../../lib/zcu_tools/notebook/adapter.py)，原處留指標；4 段已被取代的原文封存，原處連到接替決策和封存原文。這次只調整位置與指標，不改規則。`07ed4ef00` 曾把判準摘要與例子寫在 `docs/adr/README.md`；[現行 ADR 索引](../adr/README.md)轉介文件規範，按主題列現行入口與封存條目，不是普查的逐項對照表。原始決策及分類工作檔未入庫。
