# 單張參考圖分割實驗｜2026-12-14

[回專題首頁](../../README.md) · [方法平均](summary.csv) · [各 seed](seed.csv) · [各 fold](fold.csv)

## 六個資料集的消融結果

Lung、SUIM、COCO、PASCAL-Part、PACO-Part 和 iSAID 各跑三次。所有方法沿用 DINOv3 ViT-L/16、1024 輸入與 640 CRF。表中 mIoU 以百分比表示。

| CSV 欄位 | 方法 | 六組平均 | LVIS seed 0 |
|---|---|---:|---:|
| original | 原版重跑 | 54.83 | 41.85 |
| ss_gate | Self-Support 0.5，Leak Gate 0.1 | 56.33 | 41.99 |
| local_only | 單用 2×2 局部投票 | 52.87 | 34.57 |
| mg | SS + Gate，四種分群粒度至少三票 | 57.73 | 45.52 |
| local_semantic | MG 與單尺度局部投票做語意修正 | 59.12 | 43.34 |
| cycle | 從包含 MG 的九種候選挑回投分數最高者 | 57.99 | 40.23 |
| cycle_gate | 通過額外門檻用 Cycle，否則沿用 MG | 58.32 | 44.62 |
| **cycle_semantic** | **MG 與 Cycle 的分歧區做語意修正，分支選項 `--cycle-semantic`** | **60.03** | **45.51** |
| cycle_semantic_gate | 通過額外門檻用 Cycle，其餘做語意修正 | 59.47 | 44.92 |

額外門檻要求回投 soft IoU ≥ 0.55 且比 MG 高至少 0.03，與 SS 的 Leak Gate 分開。採用的版本保留 Leak Gate，省略額外門檻。以相同候選比較，語意修正讓 Cycle 的六組平均增加 2.04 點。Local + Semantic 與 Cycle + Semantic 的候選集合不同，無法單獨估計回投排序的效果。

## 資料範圍與計算方式

- 六組每個 seed 共 36,981 題，seed 0、1、2 合計 110,943 題。LVIS 另有 23,000 題，僅 seed 0。合計 133,943 題、19 組資料集與 seed 配對、61 筆 fold 結果。題數含不同 seed 重複出現的目標圖。
- 每個 fold 先對每類累加前景交集與聯集，再求各類 IoU 的平均。各 fold 等權得到資料集分數，各 seed 等權得到資料集平均，最後每個資料集等權。分數保留六位小數供重算，表格顯示兩位。原版與 SS + Gate 沿用先前每 fold 記至一位小數的歷史資料，重算時可能有末位差異。
- `summary.csv` 的 `six_datasets_seeds_012` 排除 LVIS。`seven_datasets_seed_0` 只比較七組共同的 seed 0，原版 53.23、MG 56.23、Cycle + Semantic 58.11。`gain_over_mg` 是 Cycle + Semantic 減 MG，單位為百分點。
- MG 至最後一欄共六個方法共享本輪影像配對和特徵。Local 單獨使用的結果來自前一輪，逐題核對了配對識別碼和類別。原版和 SS + Gate 引自先前完整測試，未逐題核對。部分開發決策參考過相同資料集的抽樣結果。
- 完整結果由獨立實驗程式產生。[分支實作](https://github.com/nick157667/CVPDL/blob/8bc9139564f0cb9004674d2141af02e4e2de73fb/docs/cycle_semantic.md) 另以 164 組快取特徵檢查 patch 遮罩，並核對七組各四題含 CRF 的前景交集與聯集。分支文件的 3,660 題抽樣消融不計入本表。

## RTX 3090 推論成本

七組各取 fold 0 前四題，兩題暖機後輪替順序，從記憶體輸入到 CRF 結束同步計時，不含讀檔、模型初始化與評分。峰值為 PyTorch allocated，包含模型。

| 方法 | 平均 ms | 中位數 ms | P90 ms | 峰值 MiB |
|---|---:|---:|---:|---:|
| MG | 467.64 | 465.89 | 499.47 | 1630 |
| Local + Semantic | 469.44 | 467.93 | 503.24 | 1630 |
| Cycle | 473.74 | 471.34 | 509.82 | 1630 |
| Cycle + Semantic + 額外門檻 | 473.40 | 470.34 | 507.25 | 1630 |

這批計時沒有單獨測量首頁採用的無額外門檻版本。
