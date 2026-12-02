# SynthID-Text

## 參考論文

Dathathri, S. et al. *Scalable watermarking for identifying large language model outputs.*
Nature 634, 818–823 (2024). https://doi.org/10.1038/s41586-024-08025-4

官方程式碼：https://github.com/google-deepmind/synthid-text

線上版：https://f115118101.github.io/SynthID-Text/ （首頁是投影片版；[完整版](https://f115118101.github.io/SynthID-Text/web/synthid.html)）

## 內容

| 檔案 | 說明 |
|---|---|
| `web/synthid.html` | 互動導讀網頁（左邊公式、右邊互動圖，中英切換）。直接用瀏覽器開啟即可；公式用 KaTeX CDN，需要網路 |
| `web/synthid_v2.html` | 投影片版：左邊公式欄相同，右邊是一路往下捲的 16:9 投影片，文字只留重點 |
| `notes/SynthID_翻譯.md` | 論文正文、Methods、圖說與 Extended Data 說明的中文翻譯（不含參考文獻清單） |
| `notes/SynthID_概念與公式整理.md` | 概念與公式解說，含補充資料（評分函數、無失真證明、浮水印強度理論、推測取樣）的重點 |
| `dathathri24 - Scalable watermarking ... .pdf` | 論文正文 PDF |
| `dathathri24 - SynthID-Text supplementary information.pdf` | 補充資料（Supplementary Information）PDF |

網頁中標 `TOY` 的互動圖，是在瀏覽器裡用論文的演算法跑虛構資料（玩具語言模型、32 位元非密碼學雜湊）；標 `PAPER` 的設定與數字才是論文的。

## 授權與出處

論文正文與補充資料以
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
授權發布，版權屬原作者所有。本 repo 收錄的兩個 PDF 未經修改。
`notes/` 中的翻譯與整理、`web/` 中的網頁為本 repo 製作的改作（翻譯、摘要、重畫圖 1 與圖 2），並非原作者的內容。
