**讀者：** lab-author。篩選設計候選，並把模型掃描和實測樣本放在同一張圖比較。

# 設計分析

| 問題 | 入口 |
| --- | --- |
| 哪組 `EJ / EC / EL` 通過門檻？ | [`search.py`](search.py) 建候選表、附上能譜、頻率、矩陣元、T1 與讀出 SNR，再對碰撞和門檻篩選，例如最低 f01 和矩陣元。門檻由呼叫端選。 |
| HFSS sweep 的頻率及 anticrossing 怎麼讀？ | [`hfss.py`](hfss.py) 讀 sweep CSV，[`fit_hfss_anticross`](hfss.py) 擬合反交叉。 |
| 各 photon number 下的讀出 SNR 是多少？ | [`snr.calc_snr`](snr.py) 計算 photon sweep。 |

[`search.add_real_sample`](search.py) 收樣本表、`(EJ, EC, EL)` 和 resonator，把最接近操作點且有 `t1_us` 的一列和模型預測畫在同一處。樣本表要先有 `flux` 欄，見[紀錄 flux 換算規則](../../../resources/record_table/README.md#作者-flux-換算)。設計值只存在候選表裡，不另存參數檔。

操作見[設計分析 Notebook](../../../../../notebook_md/analysis/design.md)。這裡組裝評估步驟，物理求解屬於 [`simulate.fluxonium`](../../../simulate/fluxonium/README.md)；[ADR-0072〈模組定位〉](../../../../../docs/adr/0072-module-boundaries.md#模組定位)說明這條依賴方向。這裡不建構版圖；需要畫幾何或輸出 GDS 時，見 [Notebook 電路設計 README](../../circuit_design/README.md)。
