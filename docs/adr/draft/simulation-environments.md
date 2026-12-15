# 模擬環境草稿的後繼文件

- [環境的 Python 組裝與 YAML preset](../0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)、[資源清理](../0097-simulation-environment.md#獨立模擬的組裝與清理)與[每輪輸入](../0097-simulation-environment.md#每輪輸入)
- [物理模型的支援範圍與機制准入](../0086-simulator-charter.md#支援格與模擬器邊界)
- [Evolution 的數值邊界](../0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)與[共用耗散](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)
- [凍結數值與參考解](../0096-simulation-validation.md#凍結數值輸入與參考解交接)、[精度驗收](../0096-simulation-validation.md#歷史控制與精度驗收)與[速度目標](../0096-simulation-validation.md#模擬器速度目標)
- [早期 FTF preset 的方案與原型限制](../../discussions/2026-10-13-simulation-environment-ftf-preset.md)

## 固定訊號契約與重現

- [ADR-0094〈固定訊號契約與重現〉：固定訊號格式及抽樣身分](../0094-simulation-readout.md#固定訊號契約與重現)
- [量測 agent 何時可讀模擬真值](../0097-simulation-environment.md#每輪輸入)
- [維護者如何讀當時另存的 debug dump 與 telemetry](../0097-simulation-environment.md#debug-接線)

## Acquire 接線與 projective readout

- [編譯結果如何交給模擬取得 request，以及完成輪次如何發佈](../0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)
- [ADR-0094〈Projective chain〉：中途投影讀出的支援範圍與續接](../0094-simulation-readout.md#projective-chain)
