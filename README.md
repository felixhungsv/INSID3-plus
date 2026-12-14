# CVPDL 期末專題｜從單張參考圖到影片分割

給模型一張圈出物件的參考圖，它能在另一張圖中找出同類物件嗎？我們以 [INSID3](https://arxiv.org/abs/2603.28480) 為基礎，固定 DINOv3 權重，研究如何利用目標圖本身的特徵，補回漏掉的區域並減少背景誤判。

**六個資料集、三個 seed 的平均 mIoU 從原版重跑的 54.83 提升至 60.03。** 在已加入 Self-Support、Leak Gate 和多粒度分群的基準上，局部匹配、回投選擇與語意修正合計再提升 **2.30** 個百分點。

[最新實驗與 CSV](results/benchmark_2026_12_14/README.md) · [影片可信影格的反向比對分數、多張參考圖](docs/multi_reference_and_back_score.md) · [資料與權重](dataset.md) · [前期報告](REPORT.md) · [歷次實驗](docs/problem_and_solution.md) · [INSID3 原版說明](README_original.md)

## 從分群到局部匹配

| 步驟 | 要處理的問題 | 做法 |
|---|---|---|
| Self-Support（SS） | 參考圖和目標圖中的物件外觀不同 | 對第一次預測的前景取平均特徵，與參考前景各占一半，重新聚合分群。 |
| Leak Gate | 第二次預測可能把背景也納入 | 若新增區域和參考物件的相似度比原區域低超過 0.1，就退回第一次預測。 |
| Multi-Granularity（MG） | 固定分群尺度容易漏掉細節或合併相鄰物件 | 在同一棵分群樹上取 τ = 0.5、0.6、0.7、0.8。每個 patch 至少三票才保留為前景。 |
| Local Matching | 單一平均特徵容易掩蓋局部差異 | 在參考圖各區塊分別建立前景與背景原型，依面積和特徵相似度投票。 |
| Cycle Consistency | 不知道哪個尺度或融合方式適合當前圖片 | 將九張候選遮罩分別投回參考圖，選出與已知標註 soft IoU 最高的一張。 |
| Semantic Refinement | 回投得分高的遮罩仍可能切錯 | 用 MG 和選中遮罩一致的前景與背景建立目標圖原型，只重新判斷兩者分歧的位置。 |

## 影像分割結果

2026-12-14 完成 **133,943** 組單張參考圖評估。下表為 mIoU（%），每個資料集取 seed 0、1、2 的平均，最後一欄是相對 MG 的差值。MG 已包含 SS 和 Leak Gate。

| 資料集 | 原版重跑 | SS + Gate | MG | MG + Local + Cycle + Semantic | Δ MG |
|---|---:|---:|---:|---:|---:|
| Lung | 78.47 | 78.47 | 82.14 | 87.49 | +5.35 |
| SUIM | 53.80 | 56.83 | 56.14 | 58.67 | +2.53 |
| COCO-20i | 57.73 | 58.80 | 58.77 | 59.73 | +0.96 |
| PASCAL-Part | 49.10 | 52.12 | 54.15 | 57.18 | +3.04 |
| PACO-Part | 38.62 | 39.59 | 42.92 | 43.94 | +1.02 |
| iSAID-5i | 51.24 | 52.18 | 52.24 | 53.14 | +0.89 |
| **六組平均** | **54.83** | **56.33** | **57.73** | **60.03** | **+2.30** |

六組的 18 個資料集與 seed 組合都高於 MG。另測的 **LVIS-92i** 只有 seed 0，MG 為 45.52，加入三步後為 45.51，幾乎持平。差值由未四捨五入的分數計算。

單用 Local Matching 的六組平均只有 52.87。以 COCO 為例，回投選擇得到 54.26，加入語意修正後達到 59.73，才超過 MG 的 58.77。[消融表與評估限制](results/benchmark_2026_12_14/README.md) 列出所有版本。

前期報告另測了依穩定度選 τ 和圖內標籤傳播，八組基準平均從 53.5 提升到 55.7。這批實驗的資料集和方法不同，詳見[前期數據](results/README.md)。

## 執行單張參考圖分割

最新程式在 [experiments/local-matching-one-frame](https://github.com/nick157667/CVPDL/tree/experiments/local-matching-one-frame)。依[環境安裝說明](README_original.md)和[資料指南](dataset.md)準備 DINOv3 ViT-L/16、資料集與 CRF。以下在同一個 COCO fold 比較四種設定。

```bash
git fetch origin
git switch experiments/local-matching-one-frame

# Bash，從 repo 根目錄執行
common=(--dataset coco --fold 0 --seed 0 --shots 1 --crf-mask-refinement --num-workers 0)
ss=(--self-support 0.5 --ss-max-ref-drop 0.1)
python inference_segmentation.py "${common[@]}" --exp-name original
python inference_segmentation.py "${common[@]}" "${ss[@]}" --exp-name ss-gate
python inference_segmentation.py "${common[@]}" "${ss[@]}" --tau-ensemble 0.5 0.6 0.7 0.8 --exp-name mg
python inference_segmentation.py "${common[@]}" --cycle-semantic --exp-name cycle-semantic
```

`--cycle-semantic` 已內建 SS、Leak Gate、MG 和局部匹配。單獨的 `--local-matching` 會直接用局部投票取代分群，兩個選項互斥。完整評估來自獨立實驗程式，分支版已做抽樣核對。[實作細節與核對範圍](https://github.com/nick157667/CVPDL/blob/experiments/local-matching-one-frame/docs/cycle_semantic.md)

## 影片延伸

**自動傳播**　從其他影片取得五張有標註的參考圖，先逐幀分割，再依分群穩定度挑出最多五幀，將其預測沿相似的 patch 傳到全片。下圖下排由左至右為標註、原版逐幀、改良逐幀與傳播結果。

![船隻分割的逐幀與傳播結果](outputs/report/fsvos/ship_or_boat_506_XmnmK7k8TkY.gif)

| 資料集（J / F） | 原版逐幀 | 可信幀傳播 |
|---|---:|---:|
| MiniVSPW | 56.9 / 65.2 | 63.9 / 72.5 |
| YouTube-VIS 2021 自訂四折 | 71.2 / 75.0 | 75.3 / 79.9 |

**挑可信幀時加入反向比對分數**　除了穩定度，也看預測能不能對回參考圖的正確遮罩。MiniVSPW 測試集上，同一個環境重跑的可信幀傳播是 64.2 / 72.8，加入後是 **65.8 / 74.5**。[做法、信賴區間與限制](docs/multi_reference_and_back_score.md)

**代表幀選擇**　若能多標一幀，系統會推薦前景外觀與全片最相似的影格，再把修正結果傳給其他幀。在 YouTube-VIS 2021 的 16 部影片、三組參考圖上，用真實遮罩模擬標註，排除該幀後平均 J&F 提升 6.38 點。隨機多標一幀也提升 5.19 點，兩者都包含人工標註的收益。[選幀指令、配對比較與限制](https://github.com/nick157667/CVPDL/blob/experiments/local-matching-one-frame/results/local_one_frame/README.md)

## 來源與引用

本專題從 [visinf/INSID3](https://github.com/visinf/INSID3/tree/0c165a1) 延伸，保留[原作者說明與論文引用格式](README_original.md)及[授權條款](LICENSE)。資料集、權重、逐題遮罩與原始日誌未收錄於此 repo。
