**讀者：** framework-dev。核對五讀窗 sweep 的統計和、量測分數與選點來源。

# 讀出調諧 sweep 的參考資料

[`t26_scene_000.npz`](t26_scene_000.npz) 保存讀出鏈研究 `readout-chain-research-20261203` 的正式 `t26-interior-v1` 模擬中場景 000 的三條掃描。原型 `bundle/run26.py` 生成掃描，`bundle/design26.py` 的場景、dose、panel 根種子依序為 202612052601、202612052602、202612052603。每點的 panel 以根種子、場景 ID、軸 ID 及格點索引派生種子。

| 入庫欄位 | 如何由研究輸出取得 |
| --- | --- |
| `<axis>_sums` | 將 `scratch/t26/remote-output/scene-000.npz` 的 `<axis>` 沿輪次軸加總，從 `(31, 30, 56)` 到 `(31, 56)`。每輪 1,000 個區塊。 |
| `<axis>_r2` | 取同目錄 `scene-000.json` 中 30,000 區塊的 `score` 曲線，形狀為 `(31,)`。這是抽樣估計，不是模型精確相關。 |
| `<axis>_pick` | 取 `scratch/t26/analysis/results.tsv` 場景 0、`n = 30000` 的零起算索引，與 checkpoint 相同。 |

來源 NPZ 的 SHA-256 為 `023677adef262a8ce3daf86cb99092385fac3b6d8433449527dbc7004bbe4162`。來源 JSON 的 SHA-256 為 `ef4d27ae310afef7eff4d8e62f33f2240713a15f86fa8b92060864cef2b6c5c4`。原型 `bundle/panel.py` 對十個投影後的交叉共變異數做不加權最小平方。`bundle/metrics.py` 在 log 空間平滑正分數，反射時重複邊界格。

[調諧分析的資料契約](../../../lib/zcu_tools/analysis/readout_tuning.py)定義 56 維欄位、r²、保持率與可靠度。[重播測試](../test_readout_tuning.py)以相對差小於 10⁻⁶ 核對整條 r² 曲線，並要求選點索引完全相同：

| 軸 | 選點索引 | 選點的量測 r² |
| --- | ---: | ---: |
| Power | 22 | 0.28696110531090613 |
| Length | 14 | 0.26159988730385647 |
| Frequency | 16 | 0.27307431519818937 |
