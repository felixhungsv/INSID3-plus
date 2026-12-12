# 局部特徵匹配與單幀修正

兩個選用功能，沿用原本的 DINOv3 權重。下列數據來自獨立實驗程式。移植至此分支後，已對照 Lung 前 12 題逐像素結果，以及 16 部影片原始抽樣的推薦幀與修正前後每幀 IoU。

## 單張參考圖的分割

參考前景的不同部位可能有不同外觀。將去除位置偏差後的參考特徵分成 2×2 patch 區塊，各區塊分開平均前景、背景特徵並正規化。目標 patch 以各局部向量的面積乘 exp((cos−1)/0.045) 加權，前景票重過半就保留。沿用候選區為空時回傳空遮罩的規則。此選項會跳過一般分群與 SS，僅適用 1-shot。

準備 data 與 pretrain 後，從 repo 根目錄執行。省略選項就維持原本流程。

```bash
for seed in 83 84 85; do
  python inference_segmentation.py --dataset lung --num-workers 0 --seed "$seed" --exp-name "base-$seed"
  python inference_segmentation.py --dataset lung --num-workers 0 --seed "$seed" --self-support 0.5 --ss-max-ref-drop 0.1 --exp-name "ss-$seed"
  python inference_segmentation.py --dataset lung --num-workers 0 --seed "$seed" --local-matching --exp-name "local-$seed"
done
```

Lung，ViT-L/16，1024，不開 CRF，單位為 mIoU。各 seed 內三種方法用相同配對。每次 600 題，三次共有 646 張不同目標影像。影像列舉順序和執行環境可能影響重跑數值。

| seed | 原版 | SS + gate | 局部匹配 |
|---|---:|---:|---:|
| 83 | 76.88 | 76.88 | 87.32 |
| 84 | 76.94 | 76.94 | 87.37 |
| 85 | 77.45 | 77.40 | 87.53 |
| 平均 | 77.09 | 77.07 | 87.41 |

按目標圖分組重抽 5000 次，局部匹配相對 SS 的平均差 +10.33，95% 區間 [9.70, 10.95]。Lung 是初篩後選定的資料集，重抽配對不能證明跨資料集泛化。[完整摘要](lung.txt) 的 soft_only 是這裡的局部匹配，soft 為另行測試的 SS 融合，ot_only 為非平衡傳輸對照。

## 影片多標一幀

先用 tools/fsvos_minivspw.py 產生含穩定度的第一遍預測（SS 0.5、gate 0.1、tau_select 為 0.5 至 0.8 間隔 0.05）。以下使用同一部影片的壓縮遮罩與影格目錄。第一次執行會印出建議標註的檔名，第二次提供該影格完整的二值 PNG。可用 --index 指定其他幀，從 0 起算。

```bash
python -m tools.one_frame "$PASS1_NPZ" "$FRAME_DIR"
python -m tools.one_frame "$PASS1_NPZ" "$FRAME_DIR" --mask "$ANNOTATION_PNG" --output output/corrected.npz
```

輸出含 frames、index、before、after。將第一遍和可信幀傳播結果的聯集作為每幀前景，取前景特徵平均後正規化，選與全片平均餘弦相似度最高的影格（負值截為零）。以修正幀作為唯一來源，top-20、溫度 0.1 傳到其他幀。空標註時其他幀維持原預測。此流程會讀完整影片。

### 額外標註的收益

YouTube-VIS 2021 自訂保留組，9 類、16 段、465 幀，使用原始 MP4 影格及 240×424 評估。固定查詢影片，五張外部支援圖抽三組，draw 0 代表先前保存的原始組合，43、44 為新抽樣。每個方法都使用一張真實遮罩模擬人工修正，排除該幀後與原本的可信幀傳播比較。各片等權，再平均三組。隨機法枚舉每個可能標註幀取期望值。

| J&F 增量 | 原組 | 43 | 44 | 平均 |
|---|---:|---:|---:|---:|
| 代表幀 | 6.20 | 6.00 | 6.94 | 6.38 |
| 隨機 | 4.85 | 4.89 | 5.84 | 5.19 |
| 中間幀 | 4.53 | 4.51 | 5.45 | 4.83 |

另將雙方標註的幀都排除後再直接比較，代表幀相對隨機 +1.23，95% 區間 [0.34, 2.38]。相對中間幀 +1.53，區間 [−0.34, 4.19]，尚無法確認勝過中間幀。以影片為單位重抽 10000 次，三次抽樣共用同一批影片。這批影片曾用於前期分析，屬探索性驗證。額外標註的收益不可全部歸給選幀策略。

[逐片結果](per_video.tsv) · [支援影片及幀號](supports.tsv) · [統計摘要](video.txt)
