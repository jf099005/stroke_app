# stroke_app：以筆畫指定挑染的互動網頁

選髮型檔 → 在照片的頭髮上畫螢光筆 → 即時看到挑染結果。模型與資料來自 `../stroke_highlight`（只 import）。

## 怎麼跑

```bash
cd /home/kyh/Desktop/P76154862/stroke_app
bash run.sh --open                     # 預設模型 = SV_b / SV_a / SL_s2 中第一個存在的，開 http://127.0.0.1:7860（Ctrl+C 停止）
bash run.sh --hair sample:dense/rlift_450/case_00053          # 啟動時直接載入
bash run.sh --hair /path/strands.npz --image /path/photo.jpg  # 自己的髮型檔 + 照片
bash run.sh --run proj --port 7870                            # 投影基準、換 port
```

遠端機器：自己電腦先 `ssh -L 7860:127.0.0.1:7860 <帳號>@<機器>`，再開 http://127.0.0.1:7860 。
環境：`~/anaconda3/envs/hair_exp`（可用 `PYTHON=...` 覆寫）；不需額外套件（標準函式庫 http.server + 單一 HTML）。

## 介面

- **髮型檔**（上方輸入框，有下拉清單；相對路徑以啟動時的目錄為準）。旁邊的「📂 選擇…」開小視窗挑檔：
  只能瀏覽下面這幾個髮型資料夾（`hairsrc.ROOTS`）與 GT samples，DiffLocks 資料夾（含 `strands.npz`）直接當一個髮型；
  照片欄的 📂 同樣只在這些資料夾裡挑圖。**最近使用**：成功載入的髮型（兩個頁面共用，最多 15 個）記在 `data/app/recent.json`，
  出現在挑檔視窗的「最近使用」與下拉清單最上面（`[最近]`）；主頁啟動時預填最近一個。
  **預覽**：每個髮型檔都有一張 4 視角圖（正面 / yaw 90 / 後腦 / yaw -90，髮絲光柵化、統一棕色，非 Blender），
  挑檔視窗右邊顯示選到 / 滑鼠停著的那個；「▦ 縮圖」模式改成卡片格狀排列（「☰ 清單」切回）。
  圖存在 `data/app/thumbs/`（依路徑 + 髮絲檔修改時間快取，髮型檔改了會重畫）。app 啟動時在背景把清單中所有髮型與
  GT samples 缺的預覽畫好（第一次全部約幾分鐘；`--no-thumbs` 關掉，仍會在打開時即時畫，每個 ~1–2 s）；
  也可離線先畫：`PYTHONPATH=<同 run.sh> python -m strokeapp.thumbs [--samples] [--force]`。
  - DiffLocks 輸出資料夾（`strands.npz` + `crop.json`）：`../stroke_highlight/data/difflocks_mono/<key>`、
    `../highlighting/reconstruction/data/difflocks/{real,synth}/<name>`；合成樣本自動改用 stroke_highlight 的**單色**裁切圖
    （recon 的 synth 資料夾是從挑染圖重建的）。
  - 任一 `.npz` / `.npy`（`positions` (S, P, 3)）：同資料夾有 `crop.json` 就用它，否則在「照片」欄填照片路徑（臉部 landmark 裁切 + 對齊）。
    自己的檔案放 `data/hairs/` 會出現在清單中。
  - `sample:<id>`：資料集樣本的 GT 髮型（顯示對 GT 的 IoU、GT 挑染圖、模擬筆畫與精確 mask）。
  - **HairCS 特殊髮型**（清單分組 `haircs special`，`data/haircs_special/<類別>_<編號>`）：辮子、馬尾、包頭、雙馬尾、雙包頭各 2 個，
    來自 HairCS gather 子集（`/media/kyh/新增磁碟區/P76154862/HairCS/special_picks`，已轉到 DiffLocks 座標）。
    髮絲依弧長從 64 點重採樣到 256 點，並補上 `root_uv` / `root_normal`（融合頁可用）；照片是 stroke_highlight 單色設定的
    Blender 正面渲染（棕色、DiffLocks 中位數髮絲半徑）。沒有 GT 挑染。`data/` 不在 git，重建用
    `PYTHONPATH=<同 run.sh> python -m strokeapp.prep_haircs [--set special|regular] [--force]`（GPU，每個約 10 秒）。
  - **HairCS 一般髮型**（清單分組 `haircs regular`，`data/haircs_regular/<類別>_<編號>`）：沒有綁起來的頭髮，HairCS v0 的四個類別各 3 個，
    格式與照片同上：短髮 `short_*`（碎層次、上梳、瀏海）、鮑伯 `bob_*`（中分、側撥、瀏海）、及肩 `shoulder_*`（直、捲、瀏海）、
    長髮 `long_*`（超長直、瀏海、波浪）。要增減就改 `prep_haircs.REGULAR`（類別看 `HairCS/label/v0.csv`）再跑上面的指令：
    缺的檔案從 Hugging Face（`HairCS2027/HairCS`，每個約 18 MB）下載到 `HairCS/subset_regular`，用 `HairCS/alignment` 的程式轉到 DiffLocks 座標，
    存到 `HairCS/regular_picks/difflocks`。
- **模型**：`../stroke_highlight/data/runs/` 下有 `ckpt.pt` 的 run，或 `proj`（投影基準），可隨時切換。
- **繪製視角**（輸入面板上方）：除了正面照片，也可以在其他角度畫筆畫（yaw -75..75°，相機 = stroke_highlight 訓練視角用的 orbit 相機）。
  每個角度各有一張筆畫，分別送進模型，髮絲機率取各角度的最大值（聯集：每個角度的筆畫都是「這裡要染」）；只重算筆畫有變的角度（每角度 ~0.15 s）。
  影像來源：`sample:<id>` 在已渲染的角度（標「Blender」）= 該樣本的單色 Blender 渲染（訓練用的影像，「模擬筆畫」/「GT 挑染」也可用）；
  其他角度與其他髮型（標「光柵」）= 髮絲光柵化影像（照片的髮色，非訓練影像；5 個測試視角上 IoU 與 Blender 影像相近）。
  每個角度第一次 ~1.5 s。結果面板「視角標籤」= 繪製角度上的預測標籤。需要用視角資料訓練的模型（`SV_a` / `SV_b`）；`SL_s2` 只看過正面。
- **畫筆畫**：筆刷或圈選筆刷（圈一圈，放開後自動填滿圈內，同融合頁）；筆刷邊畫邊算（每筆 ~0.1 s 網路 + ~25 ms 其他；同時只送一個請求、取最新筆畫）；橡皮擦 / 復原 / 清除。
- **單一區域**（三頁都有，門檻旁的按鈕；融合、拖曳頁預設開，主頁預設關）：選到的髮絲在頭皮上分成好幾塊時，只留一塊連續區域，其餘不選（`strokeapp/region.py`，在 Wisp 投票之後）。
  把選取依融合 mask 的算法畫到 256 頭皮貼圖（每格平均 ≥ 0.5、開閉運算），取 8 連通區塊中選到髮絲最多的一塊，加上離它 3 格內的髮絲；標籤、融合 mask、拖曳區域都用這個結果。
  融合頁對第 1 階段 mask（髮絲抽樣後）再取最大一塊；融合 mask 用 A、B 合併（加權 / 平均）時，先用兩邊完整的選取合併、再取最大一塊（先各取一塊再合併，重疊處會變很小）。精修 preset 之後的 mask 不處理。狀態列列出原本幾塊、去掉幾根。
  沒有 `root_uv` 的髮絲檔用髮根最近的頭皮點。主頁預設關是因為挑染本來就有很多條（12 個 GT 樣本各 8–54 塊，最大一塊只占 7–41 %），開了會刪掉大部分。
- **Wisp 投票**（三頁都有，門檻旁的選單）：模型逐根判斷後，再以「撮」（wisp）為單位決定。整頭髮絲依 Strands2Cards（SA 2025）3.1 節分組：
  每根重取樣 100 點，特徵 = 髮根位置 3 維 + 其餘點相對髮根的 PCA 16 維，k-means（`strokeapp/wisps.py`；未做論文的離群髮絲剔除）。一撮中過半的髮絲被選到 → 整撮選取，
  否則（含剛好一半）整撮不選；重新上色、頭皮圖、融合 mask 與拖曳區域都用投票後的結果。每個髮型、每種撮數只分組一次（300 撮約 0.1–0.4 s、4000 撮約 1.5 s），同一髮型每次分組相同。
  狀態列列出選到幾撮、補進 / 去掉幾根。預設：主頁 2000 撮、融合與拖曳頁 300 撮；「不使用」= 原本的逐根判斷。
  - 評估（SV_b、正面筆畫、門檻 0.5；test 樣本依髮型分兩半，一半選設定，下表是**另一半**。全部髮絲 IoU，括號 = 正面可見髮絲 IoU）：

    | 筆畫 | 樣本 | 不使用 | 300 撮 | 2000 撮 |
    |---|---|---|---|---|
    | 圈一塊區域（頭皮上的圓，合成） | 46 | 0.245（0.559） | 0.244（0.523） | 0.244（0.550） |
    | 細條挑染 dense | 5 | 0.258（0.378） | 0.118（0.163） | 0.245（0.337） |
    | 臉側 money_piece | 5 | 0.530（0.612） | 0.494（0.533） | 0.533（0.598） |
    | random | 11 | 0.525（0.814） | 0.529（0.806） | 0.524（0.811） |

  - 也就是投票**不會提高準確度**，作用是讓選取成撮、不零散：圈區域時頭皮 mask 的碎塊由平均 4.5 塊降到 2.7 塊（300 撮；2000 撮仍 4.5）。
    細條挑染比 300 撮的一撮還窄，會整條被投掉，所以主頁預設用 2000 撮。
- **結果**：重新上色的照片（依預測髮絲或 2D head）、正面標籤、2D head 機率、3D 預覽（numba 髮絲光柵化 + Kajiya-Kay 著色，
  拖曳或 yaw / pitch 旋轉；每個角度第一次 ~0.6 s，載入後背景預先算好）；3D 預覽切到「頭皮」= 無頭髮的人頭，頭皮依每個髮根位置挑染髮絲的比例著色（base 色 → 挑染色；需髮型檔有 `root_uv`）。
  **滾輪放大**（三個頁面的預覽都有，1–12 倍）：以游標處為中心，Shift + 拖曳平移，雙擊或右上角「× N ⟲」還原；放大時伺服器用全部髮絲點重畫該範圍
  （每張約 0.2–0.5 s，畫好前先顯示拉大的舊圖），不是把圖拉大。儲存的預覽圖一律不放大。所有算繪結果（預覽、頭皮、特寫、存檔）的底色與輸入圖相同，都是純黑（`raster.BG`）。**3D 預覽不是 Blender 渲染**；正式渲染用
  `../stroke_highlight` 的 `bash run.sh infer --render`。
- **儲存**：`data/app/<時間>__<名稱>/`（stroke.png（正面）、其他角度的 stroke_yaw±d.png / input_yaw±d.png / labels_yaw±d.png、pred.npz（`prob` = 模型的每根髮絲機率、`selected` = wisp 投票後的選取）、重新上色圖、正面標籤、4 個角度預覽與頭皮圖、meta.json）。

## 兩個髮型融合（http://127.0.0.1:7860/fusion）

A 的髮型，把圈選區域換成 B 的頭髮。

1. 左邊載入 **A**（底），中間載入 **B**（提供頭髮），髮型檔格式同上（同樣有「📂 選擇…」與最近使用）。
   B 預設是 HairCS 特殊髮型（辮子 `braid_*` 優先，沒有就依序雙馬尾、雙包頭、馬尾、包頭；`app.FUSION_DEFAULT_B`）。
2. 在兩張照片上**圈選筆刷**（預設：用筆刷圈一圈，放開後自動填滿圈內；頭尾靠近時自動接起，沒圈起來就只是一般筆畫）、
   套索（細線，放開後填滿）或筆刷標出區域。模型即時標出選到的髮絲（「模型選到的髮絲」）。
   **視角**：每個面板可轉到其他角度圈選（滑桿 -180..180°、快捷鈕 正面 / 側 ±90° / 後腦 180° / 樣本的 Blender 角度，
   或 Shift + 拖曳畫布）；每個角度各有一張筆畫，分別送進模型，髮絲機率取各角度最大值（聯集，同主頁「繪製視角」），
   融合 mask 就由這個多視角機率建。頁面預設用多視角模型（config `views > 0`，SV_b 優先；選單標「多視角」）。
   SV_* 訓練視角只有正面與 |yaw| 15–70°，超出範圍（正側面、後腦）會標警告。粗測（8 個 test 樣本、由 GT 生成的圈選、
   可見髮絲 IoU 中位數）SV_b / SL_s2：0° 0.43/0.34、45° 0.55/0.42、90° 0.58/0.40、-90° 0.43/0.33、135° 0.38/0.24、180° 0.31/0.23。
   載入後背景預先算各角度影像（第一次每角度 ~1.5–3 s）。儲存會多存 `stroke_<a|b>_yaw<±d>.png` 與該角度影像。
3. 融合（勾「畫完自動融合」就自動跑）。右邊顯示融合後的 3D 預覽、頭皮貼圖上的 A / B 機率、第 1 階段與最終（精修後）mask；
   預覽切到「頭皮 mask」= A、B 兩顆無頭髮的人頭並排，各自的髮根區域依 mask（最終 / 第 1 階段）或各自機率著色：
   A 頭 = 保留（A 色）/ 換成 B（B 色），B 頭 = 取用（B 色）/ 未用（灰）；還沒融合時先顯示這兩顆頭與各自的髮根區（拖曳頁 = B 的頭），一樣可旋轉；可同樣旋轉（DiffLocks 的 scalp.ply 依其 UV 貼上頭皮貼圖）；
   兩張照片切到「融合使用」，可看 A 被換掉、B 被取用的髮絲。
- **融合 mask**：`A 的區域`（預設，B 的筆畫只標要取 B 的哪裡，可不畫）/ `A、B 合併`（加權或平均）/
  `直接`（A 未選髮絲 + B 已選髮絲，不經頭皮 mask，沒有 `root_uv` 的髮型檔只能用這個）。
- **精修**：預設 `none` = mask 直接依髮根切（~0.1 s，畫完自動跑）。`../NCKU_3D_hair_reconstruction/inference/fusion_refine`
  的 preset（`comb20_slab1` 等）只在按「融合」時跑：兩邊各 ~10 萬髮絲全部用約 4 分鐘（4060 Ti 實測 263 s），
  所以先把每頭隨機取樣到「精修髮絲上限」（預設 2 萬，結果的髮絲也只剩這些）。
  跑的時候「融合」旁邊有進度條：目前階段（機率貼圖 → A / B 髮絲→格點 → 交叉邊 → FM 精修 → 梳理 → 結果與預覽）、
  已用時間與估計剩餘時間。估計來自之前各階段的實測（`data/app/fusion_timing.json`，依 preset 與髮絲數），
  第一次跑某個 preset 只是粗估，之後會準。
  結果面板上方的狀態列標出目前顯示的是哪一次融合（完成時間、精修、融合 mask、髮絲上限、門檻、模型、耗時）：
  綠 = 與目前設定一致；黃 = 之後改了設定或筆畫（列出改了什麼）；藍 = 融合中（並標出畫面上仍是哪一次的結果）；紅 = 失敗。
- **base(kung)**（「精修」選單；`kung.py`）：對照組，學姐論文的方法 `../NCKU_3D_hair_reconstruction/inference/img2hair_kung_mul2.py`（`run_kung`），
  用**同一張融合 mask**（第 1 階段；拖曳頁 = 放置區域）。直接呼叫她的函式與參數（不改、不重寫）：髮線對齊（`align_hairline_by_shifting`，soften σ 3、noise 0.08）→
  65 通道貼圖（髮絲 latent + 密度）以 σ 9 模糊後的 mask 混合 → 依混合後的密度重新取樣髮根 → VAE 解碼全部髮絲。約 4–10 s，按「融合」才跑；
  髮絲上限與「Gaussian mask」選單不適用（停用）；Perm 要維持「不投影」才是原方法。已驗證：同樣的貼圖、mask、亂數種子，與照 `run_kung` 的順序直接呼叫她的程式輸出的髮絲完全相同。
  - 輸入貼圖：DiffLocks 髮型用資料夾內 diffusion 原本產生的 `scalp_texture.npz`（= 原方法的輸入）；HairCS、資料集 GT 沒有貼圖，改用髮絲 VAE 編碼（與原方法不同，
    狀態列標「由髮絲編碼」）。**要嚴格對照請選兩個 DiffLocks 髮型。** 亂數固定種子，同樣輸入結果相同。
  - 不加任何本專案的修正：髮線處 mask 不正規化、不修穿過頭的髮絲（只列出根數）。mask 比模糊範圍小時 B 會被沖淡（狀態列「模糊後 mask 最大值」；例：佔頭髮區 0.7 % 的瀏海只剩 0.26）。
  - 每根髮絲都是混合的結果，A / B 來源（根數、特寫、向量場的交界）只依髮根在不在 mask 內；「各自照片的髮色」= 兩色以同一張模糊 mask 混合（同她的 color map）。
  - 拖曳頁是延伸（原方法沒有拖曳）：提供的貼圖 = 整頂 A 一起移動後重新編碼（沒移動時 = A 的原貼圖），移動後 A 的密度只留在 B 的頭髮區與放置區內，否則髮線對齊會讓臉上長頭髮。
  - 儲存另有 `mask_kung_blurred.png`（模糊後的 mask）。
- **Gaussian mask**（「Gaussian mask」選單，預設不套用；`latent.py`）：後處理，在精修之後、Perm 之前，做法同
  `../NCKU_3D_hair_reconstruction/inference/img2hair_kung_mul2.py` 的 `scalp_texture_blending`：A、B 兩個髮型用 DiffLocks 髮絲 VAE 的 encoder
  投影成 64 通道的 latent 頭皮貼圖，以高斯模糊的融合 mask 混合 `(1 − M)·T_A + M·T_B`，再用 decoder 解回 3D。σ = 模糊程度（貼圖格數），原程式是 9；
  約 1–3 s，不擋自動融合。與原程式不同處：
  - 原程式的貼圖直接來自 diffusion，這裡由髮絲編碼而來；自己那一側用髮絲本身的 latent（DiffLocks 髮型同一格的髮絲 latent 相同，等於該格貼圖），另一側取該格貼圖，沒有髮絲的格以 push-pull 補值。
  - 髮根不變（不混合密度圖、不重新取樣髮根），也不做髮線對齊；所以 mask、來源、頭皮圖照舊。
  - 模糊只在髮根區內正規化，否則髮線外的 0 會被當成接縫。
  - 模糊沒有碰到的髮絲（離接縫超過 2σ 格）完全不動。VAE 來回一次的誤差約 0.06 cm（DiffLocks 髮型）、0.3 cm（辮子、馬尾）。
  - 圈選區小時選小的 σ：半徑 9 格的圓在 σ 9 時中心只剩約 0.4 的 B，B 的造型會被 A 沖淡。
  - 混合後穿過頭的髮絲用下面的穿頭修正處理。
- **Perm 投影**（「Perm」選單，預設「不投影」）：融合（上面任一種 mask / 精修）之後，把結果投影進
  [Perm](https://arxiv.org/abs/2407.19451)（`../perm`，ICLR 2025）的參數空間再解碼，依論文的擬合方式：
  1. 髮絲 → 256 × 256 PCA 係數貼圖（Perm 的 64 係數 strand codec；每格先取髮根最近的髮絲，沒有頭髮的格存零長度髮絲，再最佳化 300 步讓取樣出的髮絲
     位置 / 方向 / 曲率對上，同 `preprocess.py` 的 `fit_neural_textures`）；
  2. 投影（同 `projector.py`）：θ（導引髮絲 StyleGAN2 的 W+）單獨最佳化 *warmup* 步，再 θ、β（殘差 VAE 的 W+）一起 *steps* 步，
     loss = 髮絲幾何 loss（隨機取 1 萬個髮根，整次固定）+ 對擬合貼圖的 L1，lr 0.1 加 ramp 與遞減雜訊；
  3. 在原本每根髮絲的髮根解碼。髮根、`source`、`root_uv` 不變，所以 mask / 頭皮圖照舊；捲髮與接縫會被撫平（Perm 的 v1 模型
     捲髮少，見它的 README）。
  **範圍**（Perm 旁的選單，預設「接縫 3 cm」）：投影永遠用整頭髮（參數描述的是整個髮型），但只把結果用在 A / B 交界附近：
  髮根離交界（最近的另一來源髮根）N / 2 cm 內完全用 Perm，到 N cm 漸變回原髮絲，更遠的一點不動；「全部髮絲」= 整頭換掉。
  上一次投影會留著，只換範圍再按「融合」不必重算。實測（dense case_00053 半邊換成 braid_00299、8 萬根、200 + 800 步）：
  接縫兩側相鄰髮絲的形狀差 9.33 → 3.12 cm（各範圍都一樣），改動的髮絲 1.5 cm 20 %、3 cm 37 %、6 cm 67 %、全部 100 %；
  平均捲度（每段轉角）原本 11.9°，1.5 / 3 / 6 cm = 10.9 / 9.9 / 7.9°，全部 4.0°。髮根就在接縫旁的瀏海仍會被 Perm 撫平。
  選項：200 + 800 步（~1.5 分）、300 + 2700、論文設定 1000 + 4000（附錄 B.5，~6 分）、repo 設定 1000 + 9000（`../perm` 的 README，~12 分）；10 萬根髮絲時擬合貼圖約 35 s、每投影步約 0.07 s。
  只在按「融合」時跑，進度條多出 Perm 各階段。結果面板多一個「後處理前」分頁可對照 Gaussian mask / Perm 之前；統計列顯示改動根數、接縫兩側差異（前 → 後）、貼圖擬合誤差與投影解碼後對輸入髮絲的平均點距離（cm，Perm 座標）。
  - **穿頭修正**（`headfix.py`，投影後自動做，約 1 s）：Perm 沒有碰撞處理，分線附近解碼出的髮絲常是左右兩側的平均，會直直穿過頭、從臉或眼窩鑽出。
    穿入超過 7 mm 的髮絲改用附近正常髮絲的形狀（取最像投影前的那根），其餘淺穿的推回頭表面；「頭」= DiffLocks 與 Perm 頭的聯集（到脖子為止，不含肩膀），
    有號距離場第一次用時計算（約 2 s），存 `data/app/head_sdf.npz`。範圍以外沒被 Perm 改動的髮絲不動。統計列顯示穿過頭的根數（前 → 後）。
  - 座標：DiffLocks（公尺）→ Perm / USC-HairSalon 的頭（`../perm/data/head.obj`，約公分）是一個相似變換，第一次用時以 ICP
    把 DiffLocks 頭皮網格貼到 Perm 頭上求得（縮放 ~98、俯仰 ~5.6°、平均殘差 ~0.12 cm），存 `data/app/perm_align.npz`；
    髮絲依弧長重採樣為 Perm 的 100 點，解碼後再採回原點數。
  - Perm 在獨立的 worker 行程跑（`strokeapp/perm_worker.py`，同一個 python、`sys.path` 只有 `../perm/src`，避免它的
    `hair` / `models` / `utils` 等套件名和 app 撞名），第一次用時啟動（載入 ~10 s）並常駐。不改 `../perm` 的程式；
    只為了這個環境：CUDA 自訂 op 用它的 pure-torch 參考實作（不用編譯）、`requests` 以空模組代替（只用於下載 URL）、
    頭部網格的射線求交改用 torch（trimesh 的需要 rtree）、貼格最近鄰改用 torch（不需 torch_cluster）。
- 融合程式來自 `../NCKU_3D_hair_reconstruction/scribble_fusion/fuse_pair.py`（只 import），只把逐髮絲機率換成本 app 的筆畫模型。
- **儲存**：`data/app/fusion/<時間>__<A>__<B>/`（`fused_strands.npz`（positions、root_uv、source：0 = A / 1 = B；
  有 Perm 投影時另存投影前的 `fused_strands_pre_perm.npz` 與 `preview_pre_perm_yaw*.png`；有 Gaussian mask 時檔名改為 `..._pre_post...`（兩個後處理之前））、
  兩邊的筆畫與機率、mask（`mask_stage1.png` / `mask.png`）、4 個角度預覽、4 個角度的頭皮 mask、meta.json）。

### 用分頁比較不同設定（融合頁與拖曳頁）

融合結果面板上方有一排結果分頁。按「＋」開新分頁（沿用目前設定），改設定後融合，結果放在新分頁，原分頁的結果不動；融合一律寫進**按下時所在的分頁**
（自動融合也是）。切換分頁時，融合設定（拖曳頁含放置位置與旋轉）換回該分頁的，角度、縮放、顏色、「髮型 / 後處理前 / …」則所有分頁共用，方便對照同一處；
接合部特寫、Perm 頭型、向量場、「融合使用」與儲存都跟著分頁。筆畫、載入的髮型與模型不分頁（每個結果記得融合當時的髮型、髮色與筆畫，之後換髮型不影響舊分頁）。
最多 6 個；結果在伺服器記憶體（10 萬根約 0.3 GB，有 Perm 約 0.6 GB），超過 6 個（例如重新整理過頁面）時放掉最久沒用的，關分頁立即釋放。

### 看接合是否自然（融合頁與拖曳頁）

- **只看 A / 只看 B**：結果面板切到載入時的原髮型（不是融合結果），載入後就能看、不必先融合；相機與融合結果相同，
  旋轉、放大、「顏色」都能用，方便和融合結果對照。
- **統一髮色**：結果面板「顏色」選「統一髮色」，整頭（A、B 兩邊的髮絲）用同一個照片髮色，旁邊選「A 的髮色」（預設）或「B 的髮色」。
- **接合部特寫**：融合後自動顯示。沿 A / B 髮根交界（髮根 6 mm 內有另一來源的髮根）分群，挑最多 4 處（彼此至少 3 cm），
  各從正對該處頭皮的方向放大（倍率 2–10，預設 4）。髮色同「顏色」；滑鼠停在圖上或勾「標示來源」= A / B 色；點一下 = 預覽跳到該處。
  選「後處理前」分頁時特寫（與下面的向量場）也是後處理前的。儲存時另存 `seam<i>_yaw<y>_pitch<p>.png` 與 `..._source.png`。
- **Perm 頭型**：用了 Perm 投影的結果會多一個「融合結果（Perm 頭型）」面板，把同一頭髮絲畫在 Perm 自己的頭（`../perm/data/head.obj`，
  用投影時的座標對齊放回）上；角度、縮放、顏色、分頁與融合結果同步，在任一張上拖曳 / 滾輪都可以。沒用 Perm 的結果不顯示。
  儲存時另存 `preview_perm_head_yaw*.png`。
- **頭皮向量場與 |div|**：融合後自動計算（10 萬根單獨算約 0.5 s，頁面上與背景預覽同時跑約 1–3 s，不擋融合結果）。頭皮 32 × 32 格，每格取其法向柱體內髮絲的加權平均切線（箭頭），
  以及穿過柱體各面的淨通量的絕對值（|div|，越大 = 流向越不連續：分線、髮旋、接不順的地方）；標出 A / B 交界，並比較交界格與其他格的平均。
  定義與 `../hair_algorithms/flow_field`（`compute_grid_vector_field` / `cal_grid_flux_3d`）相同，`flow.py` 用 numba 一次算完（原版兩個 Python 迴圈約 11 s，
  結果差 < 1e-6）。面板上的分頁可切到載入時的 A、B 各自的向量場與 |div|（載入後就能看，不必先融合），用來對照。儲存時另存 `flow.png`、`div.png`、`flow.npz`。

## 拖曳融合（http://127.0.0.1:7860/drag）

把 A 圈選的一塊頭髮（例如辮子）搬到 B 頭上的任意位置。

1. 左邊載入 **A**（提供區域；預設是 HairCS 特殊髮型，辮子優先），像融合頁一樣圈選（圈選筆刷 / 套索 / 筆刷，可換視角）。
   A 的區域 = 頭皮貼圖上被選到的髮根格子（與融合頁「A 的區域」同樣的 mask：每格平均機率 ≥ 0.5，再平滑）。
2. 載入 **B**（底，不用圈選）。
3. 「頭皮」面板：A 的區域（A 色）畫在 B 的頭皮上（B 的髮根區 = B 色），**拖曳它換位置**，滾輪 / 滑桿旋轉，「歸位」放回原處。
   可切「3D 頭」（yaw / pitch，拖曳頭皮以外的地方轉頭）或「頭皮貼圖」（256 × 256 UV，最精確；淡藍 = A 原本的位置）。
   拖曳是在頭皮貼圖座標上平移 / 旋轉（`u' = 中心 + R(角度)(u − 中心) + 位移`），網頁端即時畫，放開後才融合（~0.5 s + 預覽）。
4. 融合（`fusion.drag_run`）：A 區域內的髮絲移到新位置，髮根落在 DiffLocks 頭皮網格的新位置上；
   **B 的 mask = 放置位置的補集**：B 只留髮根不在放置區域內的髮絲。移過來的髮絲方向兩種：
   `保持原方向`（預設，髮絲只平移，辮子仍往下垂；旋轉只轉髮根排列）/ `跟著頭皮轉`（在局部頭皮座標系中搬過去，隨法向與旋轉轉向；
   移到頭頂時辮子會往外翹）。移出頭皮網格的髮絲略過（會顯示數量）。
5. **精修**（上方「精修」選單，同融合頁的 preset）：`none` = 直接依放置區域切（放開後自動融合）；其他 preset 只在按「融合」時跑
   fusion_refine：頭 0 = B（底）、頭 1 = 移過來的 A 髮絲、mask = 放置區域，每頭先隨機取樣到「精修髮絲上限」（預設 2 萬，
   約 15–20 s；結果的髮絲也只剩這些）。進度條與剩餘時間同融合頁（共用 `/api/fusion_progress` 與 `fusion_timing.json`，
   兩頁同時只能跑一個融合）。結果的「頭皮 mask」可切「最終 mask（精修後）」/「放置區域（精修前）」。
   **Gaussian mask** 與 **Perm 投影**同融合頁（精修之後；「後處理前」分頁、另存 `fused_strands_pre_perm.npz`，有 Gaussian mask 時名為 `..._pre_post.npz`）。
- 兩邊都要有 `root_uv`。A、B 用 session 的 `da` / `db` 槽，跟融合頁（`a` / `b`）互不影響。
- **儲存**：`data/app/drag/<時間>__<A>__<B>/`（`fused_strands.npz`（positions、root_uv、source：0 = A / 1 = B）、
  `mask_a_source.png` / `mask_a_placed.png` / `mask_final.png`（精修後）/ `mask_b.png`、A 的筆畫與機率、4 個角度預覽與頭皮、meta.json（位移、旋轉、方向））。

## 程式結構（`strokeapp/`）

| 檔案 | 角色 |
|---|---|
| `hairsrc.py` | 髮型檔 → 模型輸入（髮絲、裁切圖、對齊、GT 若有） |
| `prep_haircs.py` | HairCS 特殊 / 一般髮型 → `data/haircs_special/`、`data/haircs_regular/`（256 點髮絲、root_uv、Blender 正面圖、crop.json） |
| `live.py` | 互動推論 session：每個髮型只算一次與筆畫無關的部分（髮絲取樣 / 投影 / 可見性、傳播權重、各視角髮絲 id 圖），每筆只跑網路；繪製視角（`draw_view`）與多角度筆畫（`predict_multi`） |
| `raster.py` | 快速髮絲預覽（id 圖 + 著色，任意 yaw / pitch）；放大視窗（`view(win=)` / `zoom_view`）；接合部位置與視角（`seam_views`）；Perm 頭型（`view(head="perm")`）；無頭髮人頭 + 頭皮貼圖（`head_view` / `shade_head`） |
| `fusion.py` | 兩個髮型融合：逐髮絲機率 → 頭皮貼圖 mask → scribble_fusion / fusion_refine（→ Perm 投影）；拖曳融合（`scalp_maps` 每格頭皮位置與座標系、`drag_run`） |
| `perm.py` / `perm_worker.py` | Perm 投影：座標對齊（ICP）、髮絲重採樣、常駐 worker 管理 / worker 本身（貼圖擬合 → θ → θ、β 投影 → 解碼） |
| `latent.py` | Gaussian mask：髮絲 VAE 編碼成 latent 貼圖、以模糊 mask 混合、解碼回 3D |
| `headfix.py` | Gaussian mask / Perm 投影後的穿頭修正：頭的有號距離場、換掉深穿的髮絲、推出淺穿的點 |
| `kung.py` | 對照組 base(kung)：以本專案的 mask 呼叫 `img2hair_kung_mul2.py` |
| `wisps.py` | 把髮絲分成 wisp（髮根 + PCA、k-means）與以 wisp 為單位的投票 |
| `region.py` | 單一區域：選取只留頭皮上最大的一塊連通區域 |
| `slot.js` | 融合頁與拖曳頁共用的髮型面板（載入、圈選、多視角筆畫） |
| `flow.py` | 頭皮向量場與 \|div\|（`compute`）、每格來源與交界統計、兩張圖 |
| `preview.js` | 三個頁面共用：預覽的滾輪放大 / 平移（`PrevZoom`）；融合頁與拖曳頁的接合部特寫面板（`SeamPanel`）、結果分頁（`ResultTabs`）、Perm 頭型面板（`PermHeadPanel`）與向量場面板（`FlowPanel`） |
| `picker.js` | 挑檔小視窗（兩個頁面共用；`/api/browse` 只列 `hairsrc.ROOTS`、`/api/recent`；4 視角預覽 `/api/thumb?spec=`） |
| `thumbs.py` | 挑檔預覽：髮型檔 → 4 視角圖（`raster`），快取於 `data/app/thumbs/`，啟動時背景預先畫 |
| `app.py` / `app.html` / `fusion.html` | HTTP API（`/api/{list,load,model,predict,view,draw_view,sim_stroke,save,browse,recent,thumb,log}`、`/api/fusion_{list,load,predict,draw_view,run,progress,view,seam,flow,save}`、`/api/drag_{source,head,run,view,seam,flow,save}`、`/api/result_close`）與網頁（`/`、`/fusion`、`/drag`） |

## 開發守則

- 不改 `../stroke_highlight`、`../highlighting`、`../NCKU_3D_hair_reconstruction`、`../perm` 的程式（只 import）。
- 輸出放 `data/`（不在 git）。
