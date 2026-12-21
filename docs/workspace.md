# 工作區

**讀者：** framework-dev、lab-author、agent。建立或清理 worktree、同步環境，以及決定暫存檔放哪裡、何時刪除。

執行 Python 與同步環境的指令、受管理 lane 的定義，以及共享資源的限制見 [CLAUDE.md〈使用正確環境〉](../CLAUDE.md#3-使用正確環境)。

## 受管理 lane 的環境

Orchestrator 建立 lane 後、派發任何 role 前，先執行[同步指令](../CLAUDE.md#3-使用正確環境)。成功後才派發 role；失敗時停止。`<lane>/.venv` 隨 worktree 清除。本 repo 的 Python 指令不使用 worktree 外的 interpreter。

修改 tracked dependency files 後，Orchestrator 先重新同步，roles 再使用 `--no-sync`。`--no-sync` 不自動修復環境：環境與 lockfile 不符時讓指令失敗，由 Orchestrator 決定是否重新同步。

## 讀或執行別的 commit

讀 base 或 pinned candidate 的檔案，用 `git show <sha>:<path>`。要執行它，用 `git worktree add --detach <worktree 外的暫存路徑> <sha>` 建臨時 worktree，跑完當場移除。

## 暫存檔生命週期

| 生命週期 | 位置與清理方式 |
| --- | --- |
| 不長過 worktree | 放在 worktree 內。 |
| 一張票 | `.agent_state/plans/<task>/scratch/<ticket>/`，收票時刪除。 |
| 一個 task | `.agent_state/plans/<task>/scratch/`，task 封存時清理。 |
| 跨 task 的 effort | `.agent_state/maps/<effort>/scratch/`，effort 結束時清理。 |
| 永久 | 進 git：數據放在使用它的工具旁，結論依[決策收錄判準](documentation.md#使用者決策的引用)留存。 |
| 必須使用 `/tmp` | 任務結束前刪除。 |

`/tmp` 是 RAM-backed tmpfs，不讓平行 lanes 共用具名路徑。

Scratch 只放這次產生的腳本、輸出與收據，不放 repo 原始碼的複本。調查與研究的產出放在提出問題的 task 或 map 的 scratch。要留存的結論依上表選定唯一的決策條目。條目放不下時依[討論紀錄](documentation.md#討論紀錄)提議另寫。

`.agent_state/` 最上層只有 `plans`、`maps`、`archives`、`worktrees`、`backlog`、`measurement-tasks`、`ratchet`、`benchmark` 與 `quality`，不放散檔，也不放沒有主人的 scratch。

保留下來的證據以能重新核對結論為準，原始大檔在 task 封存時刪除。

## 移除 worktree

每個 worktree 有主人與移除時機：

| Worktree | 何時移除 |
| --- | --- |
| 票的 lane | 收票或放棄時 |
| Integration | 落地後 |
| Spike | 報告被接受時 |
| 小修改 | 合併後 |

移除包含 worktree、分支與空掉的上層目錄。有設定 `PYTHONPYCACHEPREFIX` 時，一併移除其下對應該 worktree 絕對路徑的 bytecode 目錄。
