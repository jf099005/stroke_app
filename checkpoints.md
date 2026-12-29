# checkpoints：可用版本

拖曳融合保留 B 被切髮絲的做法 = `strokeapp.rescue.rescue(mode=...)`，即 `fusion.drag_run(rescue=...)`。
比較：`python -m strokeapp.rescue_eval --modes none tuck under --out data/rescue/<名稱>`（PYTHONPATH 同 `run.sh`；指標定義在檔頭）。
數字 = 4 個測試 case 的範圍（LOG [2]、[3]）：補回 = 空洞補回比例（越高越好）、cover = A 可見像素被蓋掉的比例（越低越好）、轉折 = p95（原本 26–29°）。

## Promising

### `tuck`：髮根不動，重疊段貼頭皮壓低，自由段原樣（2026-12-14）
- 補回 0.81–0.99、cover 0.03–0.26、轉折 27–33°、保留 96–100 %；真實筆畫案例 0.91 / 0.17 / 34° / 88 %。
- 優點：最完整、最平順，髮根都在頭皮上且不擁擠，順便修掉穿頭。缺點：B 會從 A 的上方垂過，蓋住 A 區域下緣。
- 頁面選項「沒碰到 A 的部分全保留」。

### `viewkeep`：保留圈選視角造型（2026-12-27）
- `fusion.drag_run(viewkeep=dict(views=, beside=True))`；版本、數字與比較在 `../view_keep/checkpoints.md`。圈選造型幾乎完整保留，接縫比純平滑明顯。

### `curlstyle`：捲度過渡（2026-12-28）
- `fusion.run / drag_run(style=dict(mode="smooth" | "a" | "b"))`；比較 `bash data/curlstyle/run.sh <輸出資料夾>`（LOG [23]）。
- 優點：捲度連續、髮型輪廓不變、捲不會被平均掉。缺點：比一個波長短的髮絲捲不起來；辮子的編織起伏會被當成捲度。

## Experimental

### `align_flow`：先轉到髮流方向再平均 latent（2026-12-29）
- `latent=dict(sigma=None, flow={}, space="align_flow")`；比較 `. data/seamflow/r6/env.sh; $PY data/seamflow/r6/test.py <case>`（LOG [33]）。
- 優點：保住 mask（×10）時接縫夾角 6–21° → 5–9°。缺點：兩邊走向差很多的長髮（辮子）根部會成結；多約 5 s。

### `under`：tuck + A 正上方也算 A，離開 A 之後才抬起（2026-12-14）
- 補回 0.49–0.87、cover 0–0.08、轉折 28–41°、保留 96–100 %；真實筆畫案例 0.66 / 0.04 / 71° / 67 %。
- 優點：搬過來的造型完整可見。缺點：A 邊緣外一圈被壓扁，A 厚時轉折大。改進方向：抬升長度依 A 的厚度、加平滑。
- 頁面選項「保留，A 一律在最上面」。

## Baseline

### `none`：B 髮根在放置區內就整根刪掉（原本行為，預設）
- 補回 0、cover 0。長髮 B 會出現凹陷、露頭皮、硬階梯。

## 已棄用

- `trim`：在 A 裡剪斷。補回 0.92–0.97、cover 0.03–0.26，外觀和 tuck 差不多，但 38–85 % 的髮絲沒有髮根（不能再做以髮根為準的處理）。
- `curve`：髮根搬到區域外最近的頭皮 + Hermite 曲線。補回 0.79–0.94，但轉折 123–157°、邊界髮根密度 2.9–8.3 倍。
- `host`：沿附近一根保留髮絲接過去。轉折 28–31°，但只留下 9–56 %、補回 0.10–0.80、邊界髮根 1.9–3.4 倍。
- `full`：整根原樣放回（參考用）。補回 0.99–1.00，cover 0.04–0.27，會從 A 裡面穿出來，也保留原本的穿頭。
