# 多張參考圖的 cycle-semantic，以及影片的可信影格分數

接在 `experiments/local-matching-one-frame`（8bc9139）之後。所有新功能都是選項，不加選項時行為不變。

## 新增內容

| 功能 | 選項 | 檔案 |
|---|---|---|
| cycle-semantic 支援多張參考圖 | `--cycle-semantic --shots N` | `models/local_matching.py`、`models/insid3.py` |
| 影片：用反向比對分數挑可信影格 | 第一遍 `--back-score`，傳播 `--score stab_back` | `tools/fsvos_minivspw.py`、`tools/fsvos_propfuse.py` |
| cycle-semantic 可以搭配 `--fast-ops` | `--fast-ops` | `models/insid3.py` |

- **多張參考圖：** 局部匹配把所有參考圖的區塊放在一起投票，回投選擇取各參考圖 soft IoU 的平均。只給 1 張時，8 個資料集共 80 題（含 CRF）的輸出和原本逐像素相同。
- **反向比對分數：** 把每一格的預測用注意力投回 5 張參考圖，算它和參考圖正確遮罩的 soft IoU，取平均，再乘上原本的穩定度來排名。穩定度只代表不同切法的結果一致，可能「很穩定但切錯」；這個分數會檢查它和參考圖是否吻合。

## 執行方式

```bash
# 圖片，5 張參考圖
python inference_segmentation.py --dataset coco --fold 0 --shots 5 --cycle-semantic --fast-ops --num-workers 0 --exp-name cyc-5shot

# 影片：第一遍存下反向比對分數，再挑影格並傳播
python tools/fsvos_minivspw.py --split val --fold 0 --back-score \
  --cfg '{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"tau_stab_q":0.95}' \
  --out output/fsvos/val0_tsel
python tools/fsvos_propfuse.py --split val --fold 0 --w 1 --score stab_back --pass2 'output/fsvos/{split}{fold}_tsel'
```

## 圖片：cycle-semantic 的完整測試

1 張參考圖、CRF、seed 0、完整測試集。每次執行的分數在 [results/cycle_semantic_runs.csv](../results/cycle_semantic_runs.csv)。

**同一個環境、同一批題目（`--num-workers 2`）：**

| 資料集 | 原版 | main 最終版 | cycle-semantic |
|---|---:|---:|---:|
| PerSeg | 92.6 | 92.9 | **95.1** |
| Kvasir-SEG | 59.8 | 61.7 | **65.9** |
| PASCAL-5i（4 fold 平均） | 未跑 | 73.3 | **75.8** |
| FSS-1000 | 未跑 | 86.4 | **87.7** |
| DeepGlobe | 48.8 | **51.6** | 51.0 |
| ISIC | 54.0 | 未跑 | **55.7** |

**和 repo 主表比（題目不同，只能參考）：**

| 資料集 | repo 原版 | repo main 最終版 | cycle-semantic |
|---|---:|---:|---:|
| LVIS-92i（10 fold 平均） | 41.95 | 43.36 | 45.45 |
| Chest X-ray | 78.90 | 81.64 | 87.60 |

### 比較分數前要注意

- **`--num-workers` 會改變題目。** 題目在讀檔時抽，每個讀檔程序有自己的亂數。Kvasir-SEG 和 DeepGlobe 用 0 個和 2 個程序抽到的 600 題沒有一題相同。要和主表比，請用預設的 0。PerSeg 的題目是固定的，不受影響。
- **只有 600 題的資料集，換環境可能差到 1.5 分。** 用預設題目重跑原版：DeepGlobe 47.5（主表 47.5）、ISIC 54.9（主表 56.1）、Kvasir-SEG 58.3（主表 56.8，但影像來源可能不同）。比較方法時，請用同一個環境跑的數字。
- **建議的設定是 `--cycle-semantic --intra-prop-w 0.7`。** 照 `REPORT.md` 5.2 用訓練集選（COCO fold 0、1 和 LVIS fold 0 各 250 題，seed 0、1、2）：三組平均比 main 最終版高 1.55（95% 信賴區間 +0.78～+2.00）；只用 cycle-semantic 是 +0.82（+0.03～+1.23）。這個設定的完整測試還在跑，所以上表只有 cycle-semantic。
- cycle-semantic 是隊友依 [cycle_semantic.md](cycle_semantic.md) 的抽樣比較選出來的，這裡直接沿用，沒有再調參數。上面的完整測試只用來報告。

## 圖片：5 張參考圖

訓練集，每組 250 題，不加 CRF，和 `REPORT.md` 的調參設定相同。這和 1 張參考圖的主表是不同設定，要分開報告。

| 題組 | 原版 | main 最終版 | cycle-semantic | cycle-semantic + 圖內傳播 |
|---|---:|---:|---:|---:|
| COCO fold 0 | 62.3 | 64.3 | 64.6 | **65.4** |
| COCO fold 1 | 63.6 | 65.2 | 66.6 | **67.0** |
| LVIS fold 0 | 12.5 | 13.4 | 13.3 | **13.7** |

LVIS 的數字低，是因為 250 題只抽到部分類別，沒抽到的類別以 0 分計入平均，只能看相對高低。完整測試集還沒跑。

## 影片：可信影格

MiniVSPW 驗證類別，5 張參考圖，支援幀抽法和 `fsvos_minivspw.py` 相同（seed 42），分數是 J&F。

| 方法 | val0 | val1 | val2 | 平均 |
|---|---:|---:|---:|---:|
| main 最終版：最穩定的 5 格 | 72.4 | 63.8 | 67.0 | 67.71 |
| **穩定度 × 反向比對分數的前 5 格** | 73.0 | 64.2 | 68.3 | **68.52** |

- **證據還不夠強：** 平均多 0.81，95% 信賴區間是 −0.01～+1.81（以影片為單位重抽樣）。三個 fold 共 142 題，但很多是同一題，不重複的只有 68 題：22 題進步超過 1 分，19 題退步超過 1 分，其餘差不多。
- 這是在驗證集試過多種做法後選出來的，增幅可能略為高估。測試集的結果見下一節。

### 測試集（4 個 fold，570 題，只跑一次）

方法在跑之前就固定。兩個方法用同一批第一遍預測，只差在挑哪 5 格。

| 方法 | J：fold 0 / 1 / 2 / 3 | J 平均 | F 平均 | J&F |
|---|---|---:|---:|---:|
| main 最終版 | 55.2 / 68.7 / 65.0 / 67.9 | 64.2 | 72.8 | 68.50 |
| **穩定度 × 反向比對分數** | 59.0 / 70.4 / 66.2 / 67.7 | **65.8** | **74.5** | **70.16** |

- J&F 平均 +1.67，95% 信賴區間 +0.33～+3.01（以影片為單位重抽樣）。
- 進步不平均：fold 0、1、2 是 +4.25、+1.84、+0.96，fold 3 是 −0.39。570 題裡 184 題進步超過 1 分，137 題退步超過 1 分。
- main 最終版的團隊文件數字是 J 63.9 / F 72.5，這裡重跑得到 64.2 / 72.8，很接近。
- 這是用離線程式算的；`tools/fsvos_propfuse.py --score stab_back` 只在 6 部驗證影片上比對過，J 和 F 差 0.1 以內。

### 瓶頸

可信影格的遮罩如果完全正確，驗證集 J&F 會到 92.2；只把影格挑對、遮罩不變，是 73.9。問題在遮罩本身，不在傳播。142 題裡有 41 題的 J 低於 50，其中 20 題是只切到物體的一部分。

### 試過、沒有採用

| 做法 | 驗證集 J&F | 說明 |
|---|---:|---|
| 整部影片一起分群，只做一次決定 | 65.71 | 比 main 最終版差 |
| 可信影格數 3、8、12 | 68.36～68.56 | 和 5 差不多 |
| 有分歧的區域改由同影片的確定區域投票 | 69.00 | 和 68.52 的差在誤差內（−0.45～+1.22） |
| 加入參考圖的比對分數、混合三種遮罩、傳播兩輪 | 68.42～68.65 | 在誤差內 |
| 每部影片產生多個候選物體再挑一個 | 68.68 | 在誤差內；每次都挑對是 76.95 |
| 把可信影格的遮罩沿分群樹放大 | – | 可信影格的 IoU 沒有變好 |
| 偵測物體不在畫面上的影格 | – | 門檻只在 val1 有用；完美偵測也只多 1.1 |

## 測試

```bash
python -m unittest discover -s tests -v
```

共 6 個測試。`test_several_references` 檢查多張參考圖：重複同一張參考圖，或多加一張空遮罩的參考圖，結果都不變。`--score stab_back` 用 6 部驗證影片和離線實驗比對過，J 和 F 都相同（差 0.1 以內）。
