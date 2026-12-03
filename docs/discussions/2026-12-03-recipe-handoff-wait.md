---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../../lib/zcu_tools/mcp/measure/README.md
basis:
  repo:
    main: f38c8a925aace46b2958692ad152279c3f3d362c
---

# Recipe 交接的等待預算

## 問題

Single fluxonium 校準中，recipe 可能在可取得 execution ID 之前等待量測與分析。原本的 `answer` 也會等下一個問題或結果，名稱讓人預期送達就會返回。

## 決定

啟動 recipe、`answer_and_wait` 與 recipe 互動分析的 `done` 先確認該次動作，再等下個問題、互動或終態。每次呼叫的 `timeout` 介於 0 至 300 秒，預設 300 秒。零秒在確認後回當前進度。期滿時 recipe 持續執行，caller 可持同一 execution ID 透過 `wait` 接續。

單一回答工具由名稱表明等待行為。等答覆的問題依舊由 recipe 的 ask 決定何時出現。確認送達的答案或已完成的互動隨即從待辦移除。

## 依據

使用者提出「什麼時候 Agent 要等待，什麼時候不要。那等待的需求是什麼」，接著指出「我擔心answer名字不包含這個行為」。確認採用一個 `answer_and_wait` 工具，並使用同一個 `timeout` 表達回傳時機。
