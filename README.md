# TEAM_11483：太陽能板瑕疵檢測與根因分析 — 程式碼包

> **GitHub 版說明**：本 repo 只放程式碼與文件（224 個檔案）。**模型權重、各模型測試分數與中間檔**太大，放在完整程式碼包
> `TEAM_11483_code.zip`（8.79 GB，SHA256 `F053CFA8C7D9DF62F9539E602A1C11BBD3E4D771E76A36A6781FF9A2EB3F2AA6`）：
> - Google Drive 資料夾：https://drive.google.com/drive/folders/13-4ZxMmBftHC0yk-3jqp1wIL7VKWhxhk?usp=sharing
> - zip 檔直接連結：https://drive.google.com/file/d/109INUS9IXkCUyxncvUQeUAlcgK0DgziY/view?usp=sharing
>
> 要重現提交檔，請下載並解壓該 zip（內容與本 repo 的程式相同，另含權重），再依下方第 4 節執行 `run_inference.ps1`。


本包可以重現本隊最後一次有效提交 **`v30_v18a_m3removeonly.json`**（Private Leaderboard **0.8801017，第 23 名**；Public 0.8834927）。
方法說明見書面報告；本文件只說明怎麼安裝、放資料、執行。

| 你想做的事 | 看哪一節 | 時間 |
|---|---|---|
| 只用已訓練權重重現提交檔（推薦先做） | 第 4 節 | 約 12.5 分鐘（RTX 3080 實測，含重建測試切圖約 4 分鐘），需 GPU |
| 從頭訓練所有模型 | 第 5 節 | 數小時（大部分模型的訓練時間沒有留下紀錄） |

---

## 1. 資料夾結構

本包保持開發時的相對位置，程式都用「相對於自己位置」找檔案，**不要搬動子資料夾**。

```
TEAM_11483_code\
├─ README.md、requirements.txt、run_inference.ps1（第 4 節的一鍵重現）
├─ SHA256SUMS.txt（權重與參考輸出的雜湊）、檔案清單.txt、未附的大型中間檔.txt
├─ 參考輸出\              當初上傳的 v18a.json、v28_v18a_m3_w030.json、v30_v18a_m3removeonly.json（比對用）
├─ 重建測試切圖\          rebuild_v8_ctx135_te.py（由測試影像重建 v8_ctx135_te.npy；本包不附含測試影像像素的檔案）
├─ 資料\                  ← 比賽資料放這裡（不隨包附，見第 3 節）
├─ 05_GitHub提交_V15c\    主流程 V15c（產生 v15c 等級的所有模型分數）
│  ├─ 程式\ChatGPT\        模組定位 ModuleNet（solar_v2_*.py；權重 artifacts_v2.0.0\models\seg_fold0–2.pt）
│  ├─ 程式\Gemini\         Gemini V1–V15（V13／V15 為 Claude 清理版）：ResDefectNet、MONO／COLOR 熱斑分類器、色帶反解、
│  │                       自我訓練第 2 輪、融合匯出；權重與模型分數在 artifacts_v1、v4–v8、v11–v13、v15
│  ├─ 程式\Claude_branch_b\ 邊界感知分割 b17、b9_refine、第 1 輪自我訓練 b15；artifacts_b
│  ├─ 產出\               V15c 融合會讀取的中間提交檔（Gemini V1／V3／V4／V11、Branch B 的 EO 分割框）
│  ├─ tools\、logs\       路徑修正工具、清理版與原版的執行紀錄
│  └─ 資料                ← 執行時自動建立的連結（junction），指向上層 資料\
└─ 02_Claude程式\
   ├─ V25_熱斑框幾何\      v25_fuse.py（最終融合主程式）、v25_splice.py、v25_verify.py
   ├─ V18_熱斑集成\        6 個新 COLOR 學生（訓練程式＋權重＋測試分數）
   ├─ V20_B1_外部熱影像\   比賽 IR 切圖與 InfraredSolarModules 的下載、前處理（方法 3 訓練用）
   ├─ V23_外部資料訓練\    sUAS、PVF-10 的下載、前處理（方法 3 訓練用）
   ├─ V27_方法1_上色訓練\  方法 3 的 M1（權重、測試分數）
   ├─ V28_方法3_合併融合\  方法 3 的 M2 與 M1＋M2 排名平均分數 out\p28_m3_test.npy
   ├─ V30_方法3只採刪除\   v30_remove_only.py
   └─ V19_自我一致性檢查\  v19_common.py（v25_verify.py 會 import）
```

各子資料夾的 README.md 是開發當時的紀錄（含當時的公榜量測與決策），可當補充說明。

## 2. 環境

| 項目 | 開發與驗證時使用 |
|---|---|
| 作業系統 | Windows 11（PowerShell 5.1） |
| GPU | NVIDIA RTX 3080 10 GB（推論峰值約 1.7 GB；訓練一次只跑一個 GPU 工作） |
| CPU／記憶體 | AMD Ryzen 7 7840HS、約 44 GB RAM |
| Python | 3.12.7（Anaconda） |
| CUDA／cuDNN | 12.1／9.1.0 |

```powershell
conda create -n team11483 python=3.12.7 -y
conda activate team11483
pip install -r requirements.txt
```

- 推論（第 4 節）**不需要網路**，也不下載任何預訓練權重（`HF_HUB_OFFLINE=1`）。
- 路徑含中文。程式一律用 `cv2.imdecode(np.fromfile(...))` 讀圖；執行前會設 `PYTHONUTF8=1`。
- Gemini 程式檔頭有一段 NumPy 1.x／2.x 的 pickle 相容處理（`sys.modules["numpy._core"] = ...`），請勿刪除。

## 3. 放置比賽資料

比賽資料由主辦單位提供，本包不附。請依下列結構放到 `資料\`（就是官方壓縮檔解開後的原始結構）：

```
資料\
├─ Train\9_16_train_set\train\{EO,IR}\{image,label}\...      訓練集
└─ test\
   ├─ 9_30_test_set\test\{EO,IR}\image\...                   測試集 696 + 696 張
   ├─ author-kit_1012\make_submission.py、test_images.csv     官方工具（格式檢查用）
   └─ SolarDefectDataset_supplement\train_groups.csv         訓練分組 G01–G12
```

`run_inference.ps1` 會自動建立 `05_GitHub提交_V15c\資料` → `資料\` 的連結。手動建立：

```powershell
New-Item -ItemType Junction -Path ".\05_GitHub提交_V15c\資料" -Target (Resolve-Path ".\資料").Path
```

## 4. 只用已訓練權重重現提交檔

```powershell
powershell -ExecutionPolicy Bypass -File .\run_inference.ps1 -Python "C:\path\to\python.exe"
```

腳本依序執行（所有參數都寫在腳本與程式內，沒有任何人工步驟）：

| 步驟 | 指令（步驟 2–3 在 `02_Claude程式\V25_熱斑框幾何\` 執行） | 輸出 |
|---|---|---|
| 1 | `重建測試切圖\rebuild_v8_ctx135_te.py`：由測試影像重建 IR 模組切圖（不用 GPU，約 4 分鐘；檔案已存在就跳過） | `05_GitHub提交_V15c\程式\Gemini\artifacts_v8\v8_ctx135_te.npy` |
| 2 | `v25_fuse.py`，環境變數 `V18_A=1`、`V18_ART_DIR=<本包>\02_Claude程式\V18_熱斑集成\artifacts_v18`、`V24_COLOR_N=1230` | `輸出\v18a.json` |
| 3 | 同上，再加 `V23_EXT=<本包>\02_Claude程式\V28_方法3_合併融合\out\p28_m3_test.npy`、`V23_EXT_W=0.30`；再 `v25_splice.py v18a v18a <步驟3輸出> v28.json` | `輸出\v28.json` |
| 4 | `v30_remove_only.py v18a.json v28.json v30.json`（在 `V30_方法3只採刪除\`） | `輸出\v30_v18a_m3removeonly.json` |
| 5 | 官方 `make_submission.py --check`，並比對 SHA256 | 螢幕顯示 |

**為什麼要重建切圖**：`v8_ctx135_te.npy`（26,733 × 160 × 112 × 3）是從主辦單位的測試影像裁出來的，含影像像素，
本包要公開下載，所以不附，改由步驟 1 重建。重建的檔案和當初的檔案（Gemini 在另一台電腦產生）有少量像素差異
（約 2.6% 的像素，多數只差 1 個灰階，來自 OpenCV／JPEG 解碼函式庫版本），但最終融合只用到 COLOR 模組的核心與外圈最高溫，
16,390 個 COLOR 模組中只有 1 個的外圈最高溫差 0.06，不影響輸出（見下方預期結果）。細節見該程式檔頭。

`v25_fuse.py` 讀取各模型已存好的測試分數（`artifacts_*\*_preds.pkl` 等）、跨影格追蹤與成因預測器，在 GPU 上執行 b17 IR 分割模型（4 折）修框，完成門檻選擇、根因指派、後處理與格式檢查。
它的檢視圖與中間檔寫在同資料夾的 `產出\`、`audit\`、`reports\`、`masks\`、`v15_fusion_results.pkl`。

**預期結果**（2026/12/11 在本包內實測，RTX 3080）：

| 檔案 | SHA256 | 內容 |
|---|---|---|
| `輸出\v18a.json` | `B260388AC35F0B5A3CFE7BDC0F60C7EA15C0351AE43BD85EC7D3E9168F4E3734` | 熱斑 1,347 |
| `輸出\v28.json` | `049652F08CBCA3B8FF031299FE688DDF72B077F648814FEED061277137C2AE74` | 熱斑 1,345 |
| `輸出\v30_v18a_m3removeonly.json` | `C3622EC0701B433566C8BBCE372BCF5B232F18B0FA9AC2DDA8D9D13143B8D659` | **最終提交檔**：EO solar_panel 36,144、crack 48；IR hotspot 1,322 |

三個檔案都和 `參考輸出\` 裡當初上傳的檔案逐位元相同。驗證紀錄見第 8 節。

> 若 SHA256 不同：開發期間曾觀察到不同環境下少數 IR 面板框差 1 像素（GPU 浮點運算差異）。
> 可用 `python -I 02_Claude程式\V25_熱斑框幾何\v25_verify.py <你的輸出> 參考輸出\v30_v18a_m3removeonly.json` 檢查差異範圍。

## 5. 從頭訓練

下表依資料相依順序排列。每一步讀取前面步驟寫出的 artifacts。我們在開發期間分次執行這些步驟，**沒有把整條訓練鏈從頭連續重跑過**；
重新訓練含 GPU 非決定性運算（cuDNN、AMP、資料載入順序），模型分數會有小幅差異，最終熱斑集合可能與上傳檔不同。
COLOR 熱斑數量以 `V24_COLOR_N=1230` 固定，可以降低這個影響。

### 5.1 需要下載的預訓練權重（timm／torchvision，首次訓練時自動下載）

訓練前請把 `HF_HUB_OFFLINE` 設為 `0`（多數程式預設為 1）：
`convnext_tiny.in12k_ft_in1k`、`convnext_tiny.fb_in22k_ft_in1k`、`swin_tiny_patch4_window7_224.ms_in1k`、`swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`、
`efficientnet_b0.ra_in1k`、`efficientnet_b2.ra_in1k`、`mobilenetv3_large_100.ra_in1k`、`maxvit_tiny_tf_224.in1k`、`resnet34.a1_in1k`、torchvision `resnet34`（ImageNet）。
ModuleNet 不使用預訓練權重。

### 5.2 訓練順序

| # | 資料夾 | 指令（依序） | 主要輸出 |
|---|---|---|---|
| 1 | `05_GitHub提交_V15c\程式\ChatGPT` | `python solar_v2.py segment` | 資料索引、ModuleNet 3 折 `artifacts_v2.0.0\models\seg_fold*.pt` |
| 2 | `05_GitHub提交_V15c\程式\Gemini` | `python gemini_run.py`（Step 2 模組定位與幾何切分 → Step 3 ResDefectNet 與特徵 → Step 4 第 2 階段融合與成因 → Step 5 OOF 評估與匯出） | `artifacts_v1\*`、`產出\gemini\summit_v1_*.json`、`summit_v3_*.json`（Gemini V1／V3 的提交檔，後續版本以它們為底稿） |
| 3 | `Gemini\v4_hotspot` | `v4_features.py` → `v4_train_cnn.py` → `v4_train_fusion.py` → `v4_export_and_audit.py` | `artifacts_v4`、`summit_v4_*.json` |
| 4 | `Gemini\v5_hotspot` | `v5_train_maxvit.py`、`v5_train_ctx_swin.py`、`v5_train_fullframe_fpn.py` → `v5_calibrate_color_domain.py` → `v5_train_fusion.py`（含 IR 成因預測器） | `artifacts_v5` |
| 5 | `Gemini\v6_hotspot` | `v6_build_tensors.py` → `v6_build_rpure.py` → `v6_train_models.py` → `v6_score_and_train.py` | `artifacts_v6` |
| 6 | `Gemini\v7_hotspot` | `v7_build_tarc.py`（色帶反解 T_arc）→ `v7_score_and_train.py` → `v7_fuse_audit_export.py` | `artifacts_v7`（含 `v7_tarc_meta.pkl`、`v7_fusion_results.pkl`） |
| 7 | `Gemini\v8_hotspot` | `v8_build_ctx135.py` → `v8_train_ctx_models.py` → `v8_fuse_audit_export.py` | `artifacts_v8` |
| 8 | `Gemini\v10_hotspot` | `v10_train_da_ctx135.py` → `v10_fuse_audit_export.py` | `產出\gemini\summit_v10_*.json`（第 11 步 EO 框的底稿） |
| 9 | `Gemini\v11_hotspot` | `v11_build_fullframe_data.py` → `v11_build_color_tracks.py` → `v11_build_widectx240.py` → `v11_train_widectx240.py`、`v11_train_ff2d_models.py` → `v11_fuse_audit_export.py` | `artifacts_v11`、`summit_v11_wctx_ff2d_*.json` |
| 10 | `Gemini\v12_hotspot` | `v12_build_clean_color_tracks.py` → `v12_build_colordom_data.py` → `v12_train_colordom_models.py` | `artifacts_v12`（COLOR 追蹤 `v12_clean_color_tracks.pkl`） |
| 11 | `05_GitHub提交_V15c\程式\Claude_branch_b` | `b16_ctx_crops.py` → `b15_selftrain.py 1`（四種組合：環境變數 `INPUT`=`tarc`／`ctx` × `BASE`=`v7`／`v8`）→ `b17_seg_train.py EO`、`b17_seg_train.py IR` → `b9_apply.py <V10 提交檔>`（修框，輸出 `*_edge.json`）→ `b18_export_eo.py <*_edge.json> 0.6`（EO 分割框合併），輸出另存為 `產出\Claude\summit_v11_eoseg60.json` | `artifacts_b\selftrain_r1*.pkl`、`seg_*_fold*.pt`、`seg_IR_oof.npy`、EO 框（最終流程只讀取這個檔的 EO solar_panel） |
| 12 | `Gemini\v13_hotspot` | `v13_peer_and_corners.py`（角點修補、同位置鄰板特徵）→ `v13_train_color_round2.py` → `v13_fuse_audit_export.py` | `artifacts_v13` |
| 13 | `Gemini\v15_hotspot` | `v15_train_clean_r2.py`（第 2 輪 4 個學生 × 4 折，交叉擬合）→ `v15_fuse_audit_export.py`（輸出 v15c） | `artifacts_v15` |
| 14 | `02_Claude程式\V18_熱斑集成` | 先把 `ctx_crops_color.npy` 複製到 `02_Claude程式\B05-B29_BranchB_開發版\artifacts_b\`（`v18_color_students.py` 從這裡讀）→ `v18_color_students.py` →（驗證用）`v18_proxy_build.py` → `v18_proxy_score.py` | `artifacts_v18\v15_r2_*.pt`、`v18_students_preds.pkl` |
| 15 | `02_Claude程式\V20_B1_外部熱影像` | `b1_download.py`（InfraredSolarModules）→ `b1_prepare.py` | `out\comp_train.npz`、`comp_test.npz`、`ext.npz` |
| 16 | `02_Claude程式\V23_外部資料訓練` | `ext_download.py`（sUAS、PVF-10）→ `b23_prepare.py` → `b23c_prepare.py` | `out\ext23.npz`、`out\color23.npz` |
| 17 | `02_Claude程式\V27_方法1_上色訓練` | `python -I v27_train.py` | `models\m1_seed{0,1}.pt`、`out\p27_m1_test.npy` |
| 18 | `02_Claude程式\V28_方法3_合併融合` | `python -I v28_train.py` | `models\m2_seed{0,1}.pt`、`out\p28_m3_test.npy` |
| 19 | 本包根目錄 | `run_inference.ps1`（第 4 節） | 最終提交檔 |

說明：

- 第 2–14 步的程式在檔頭 docstring 寫明輸入、輸出與方法；Gemini 程式中標 `[V13c clean]`／`[V15c clean]` 的地方，是移除原版中依公榜分數對齊的設定與逐張規則之處（最終流程只用清理版）。
- 第 4 步之後的部分版本資料夾也有 `*_fuse_audit_export.py`：它們各自輸出當版提交檔，最終流程只需要它們寫出的 artifacts。
- `artifacts_v10`（Gemini V10 的領域適應模型權重）沒有被最終推論讀取，本包不附；第 8 步重新訓練會產生。
- 大型中間張量沒有放進本包（共 17 個、約 9.7 GB），清單與產生它們的程式見 `未附的大型中間檔.txt`。只做第 4 節的推論不需要它們。

### 5.3 主要參數在哪裡

| 參數 | 位置 |
|---|---|
| COLOR 熱斑數量 1,230、V18 學生混合 0.5、方法 3 混合權重 0.30 | `run_inference.ps1` 的環境變數；`v25_fuse.py` 中 `[V18-A]`、`[V23]`、`[V24]` 標記處 |
| COLOR 融合權重、追蹤比例、背景／陰影折扣 | `v25_fuse.py`（源自 `v15_fuse_audit_export.py`） |
| MONO 門檻 tw = 0.685、tc = 0.46（由訓練集按組留出選出） | `v25_fuse.py` 執行時重新計算並印出（`V18SUMMARY` 一行） |
| 根因預測器與「每類至少 6 個」保底 | `Gemini\v5_hotspot\v5_train_fusion.py` 的 `train_v5_ir_cause_predictors` |
| 6 種根因描述文字 | `Gemini\gemini_common.py` 的 `REASONS` |
| 各模型的訓練超參數 | 各訓練程式檔頭的常數 |

## 6. 外部資源與授權

| 資源 | 用途 | 授權 | 本包處理方式 |
|---|---|---|---|
| InfraredSolarModules（Raptor Maps） | 方法 3 的 M1／M2 訓練 | MIT | 只附下載程式與 `download_manifest.json`（含 SHA256），不附資料 |
| sUAS 熱影像模組切圖（Zenodo 10.5281/zenodo.20860870） | 同上 | CC BY 4.0 | 同上 |
| PVF-10 | 同上 | 僅限非商業研究 | 同上；**不重新散布**原始資料或其衍生切圖 |
| timm／torchvision 預訓練權重 | 各分類器與分割編碼器初始化 | 依各模型卡 | 不附原始預訓練權重（訓練時自動下載）；`ChatGPT\artifacts_v1.1.0\external\` 有一份 EfficientNet-B0 權重 |

本包不含任何人工標註或人工修改的測試資料。開發期間其他工具產生的人工審查資料夾沒有放進本包，也從未進入提交流程。
本包不含比賽影像；由測試影像裁出的切圖 `v8_ctx135_te.npy` 也不附，執行時由第 4 節步驟 1 重建。

## 7. 已知限制

- 少數不在主流程上的稽核腳本（`Gemini\v3_eval_hotspot.py`、`v5_hotspot\v5_audit_color.py`、`v6_hotspot\v6_forensic_audit.py`、`v11_train_ff2d_models.py` 的快取路徑預設值）寫死了開發機的路徑，單獨執行前需修改。
- 各資料夾的開發紀錄（README.md、*.log）保留當時的資料夾名稱；其中的本機使用者路徑已換成 `<user>`、`<專案根目錄>`。
- `v25_fuse.py` 每次執行都會覆寫同資料夾的 `v15_fusion_results.pkl`；這是它自己的輸出，不影響其他資料夾。

## 8. 驗證紀錄

- 2026/12/11 以本包（獨立資料夾、只連結比賽資料、不放 `v8_ctx135_te.npy`）執行 `run_inference.ps1`：
  步驟 1 由測試影像重建切圖 219 秒，步驟 2 融合 245 秒、步驟 3 融合 251 秒，全部 12.5 分鐘；
  三個輸出檔的 SHA256 與上表相同，官方 `--check` 通過（1,392 張；solar_panel 61,888、hotspot 1,322、crack 48）。紀錄：`驗證紀錄_run_inference.log`。
- 同日用「當初的切圖檔」跑同一流程（不重建），三個輸出也相同，約 7 分鐘。
- 同日在開發資料夾另外量測 GPU 記憶體：一次融合的峰值 1,710 MiB（nvidia-smi），PyTorch 配置峰值約 1,074 MiB。
