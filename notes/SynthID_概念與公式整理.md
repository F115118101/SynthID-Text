# SynthID-Text 論文：概念與公式整理

> 論文：Dathathri, S. et al. *Scalable watermarking for identifying large language model outputs.* Nature 634, 818–823 (2024). DOI: [10.1038/s41586-024-08025-4](https://doi.org/10.1038/s41586-024-08025-4)
> 程式碼：<https://github.com/google-deepmind/synthid-text>
>
> **標註約定**
> - 【原文】= 正文或 Methods 明確寫出的內容／公式
> - 【SI】= 補充資料（Supplementary Information）的內容，附章節編號
> - 【補充】= 論文沒有直接寫、由我推導或依教科書補充的說明（幫助理解，不是論文原文）
>
> 正文的完整翻譯見《SynthID_翻譯.md》。

---

## 目錄

1. [一句話總覽與整體流程](#1-一句話總覽與整體流程)
2. [背景：LLM 怎麼取樣、什麼是熵](#2-背景llm-怎麼取樣什麼是熵)
3. [為什麼用生成式浮水印](#3-為什麼用生成式浮水印)
4. [元件一：隨機種子產生器](#4-元件一隨機種子產生器)
5. [g 值](#5-g-值)
6. [元件二：錦標賽取樣](#6-元件二錦標賽取樣)
7. [無失真：品質為什麼不會變](#7-無失真品質為什麼不會變)
8. [浮水印強度：熵、層數與 g 值分布](#8-浮水印強度熵層數與-g-值分布)
9. [元件三：評分函數](#9-元件三評分函數)
10. [偵測指標與選擇性預測](#10-偵測指標與選擇性預測)
11. [基準方法：Gumbel 與 Soft Red List](#11-基準方法gumbel-與-soft-red-list)
12. [推測取樣](#12-推測取樣)
13. [實驗設定與結果](#13-實驗設定與結果)
14. [限制](#14-限制)
15. [公式速查表](#15-公式速查表)
16. [名詞對照表（中英）](#16-名詞對照表中英)

---

## 1. 一句話總覽與整體流程

**SynthID-Text** = 在 LLM 每一步取樣下一個 token 時，用一個由「前 4 個 token + 秘密金鑰」決定的隨機種子，讓模型稍微偏好某些 token（g 值高的 token）；偵測時只要用同一把金鑰重算 g 值，看平均是否明顯高於 0.5。

```
生成（每一步 t）
  前 H=4 個 token + 金鑰 k ──雜湊──► 隨機種子 r_t
  r_t ──► 每個候選 token、每一層 ℓ 各有一個 g 值 g_ℓ(x, r_t) ∈ {0,1}
  LLM 分布 p_LM(·|x<t) ──► 取 2^m 個候選 ──► m 層兩兩淘汰（第 ℓ 層比 g_ℓ）──► 輸出 x_t

偵測（整段文字）
  文字 x_1…x_T + 金鑰 k ──► 重算每一步的 r_t 與 g_ℓ(x_t, r_t)
  ──► 分數（平均 g 值 / 貝氏後驗）──► 與門檻比較 ──► 有／沒有浮水印
```

**三個重點**

1. **不動模型**：不改訓練、不改權重，只改取樣那一步。【原文】
2. **偵測不需要 LLM**：只需要分詞後的文字、金鑰、種子產生器。【原文】
3. **可以做到無失真**：每場比賽只有 2 個參賽者（N = 2）時，對金鑰取平均後，輸出分布和原模型完全一樣。【原文、SI G.1】

---

## 2. 背景：LLM 怎麼取樣、什麼是熵

### 2.1 自迴歸生成【原文】

$$p_{\text{LM}}(x_t\mid x_{<t}),\qquad x_{<t}=x_1,\dots,x_{t-1}$$

每一步從 $p_{\text{LM}}(\cdot\mid x_{<t})$ 取樣一個 token，接到後面，重複到 EOS 或最大長度。

### 2.2 解碼設定會改變分布【原文 Methods】

- **溫度** $\tau$【補充：標準式】：$p_\tau(x)\propto\exp(z_x/\tau)$，$z_x$ 是 logit。$\tau$ 越小越尖銳（熵越低）。
- **top-k**：只保留機率最高的 $k$ 個 token 再正規化。實驗用 $k=100$。
- **top-p**：保留累積機率達到 $p$ 的最少 token。
- 論文把「修改後的分布」定義為 LLM 分布（定義 1）。SynthID-Text 套在這些修改之後，只要熵不為零就相容：$k\ge2$、$p\in(0,1]$、$\tau>0$。

### 2.3 熵與碰撞機率【補充 + SI H】

- **Shannon 熵**：$\mathcal H(p)=-\sum_x p(x)\log p(x)$。
- **碰撞機率**（collision probability，SI 定義 22）：獨立抽兩次抽到同一個 token 的機率
  $$C_p=\sum_x p(x)^2$$
  $1-C_p$ 就是「兩次抽到不同 token」的機率。碰撞熵 $=-\log C_p$。
- 為什麼重要：錦標賽要靠「兩個候選不同」才能比出高低。如果模型幾乎確定（$C_p\approx1$），兩個候選幾乎總是同一個 token，比賽沒有作用，浮水印就嵌不進去。

**熵受什麼影響**【原文】：模型越大、越先進越確定（熵低）；RLHF 會降低熵（mode collapse）；提示、溫度、top-k／top-p 也會影響。

---

## 3. 為什麼用生成式浮水印

### 3.1 三種辨識 AI 文字的策略【原文】

| 策略 | 做法 | 缺點 |
|---|---|---|
| 檢索式 | 保存所有生成文字，拿待查文字去比對 | 需要規模與協調；要儲存所有互動，有隱私疑慮 |
| 事後偵測 | 統計特徵或訓練分類器區分人寫／AI | 運算成本高、表現不穩；領域外資料差；對非母語寫作者偽陽性高；需持續重新訓練 |
| 文字浮水印 | 在文字上做標記，之後辨識 | 需要業者配合；可被改寫削弱 |

### 3.2 三種文字浮水印【原文】

| 類型 | 做法 | 問題 |
|---|---|---|
| 編輯式 | 同義詞替換、插入特殊 Unicode 字元 | 留下明顯痕跡 |
| 資料驅動式 | 讓模型在觸發片語上訓練 | 只在觸發時有浮水印；目的是抓濫用，不是一般性的來源判斷 |
| **生成式**（本文） | 修改取樣程序 | 品質影響可控、計算成本低 |

### 3.3 生成式浮水印的三個元件【原文，沿用文獻 [21] 的框架】

1. **隨機種子產生器**：每一步給出 $r_t$。
2. **取樣演算法**：用 $r_t$ 從 $p_{\text{LM}}$ 取樣 $x_t$，讓 $r_t$ 與 $x_t$ 產生相關性。
3. **評分函數**：給定文字與金鑰，量化這個相關性，與門檻比較。

SynthID-Text 的新東西只有第 2 個：**錦標賽取樣**。第 1 個沿用滑動視窗，第 3 個提出幾種新的（含貝氏）。

---

## 4. 元件一：隨機種子產生器

### 4.1 定義【原文 Methods】

$$r_t:=f_r(x_{<t},k)\in\mathcal R,\qquad \mathcal R=\{0,1\}^{n_{\text{sec}}}$$

- 要求：金鑰隨機時種子也隨機，$\mathbb P_{k\sim\text{Unif}(\mathcal R)}[f_r(x_{<t},k)]=\text{Unif}(\mathcal R)$。
- $n_{\text{sec}}$ 是安全參數（種子的位元數）。

### 4.2 滑動視窗【原文】

$$f_r(x_{<t},k):=h(x_{t-H},\dots,x_{t-1},k),\qquad H=4$$

- 只看前 $H$ 個 token，所以偵測時只要有文字就能重算種子。
- $h$ 假設是偽隨機函數族：好算，而且在不知道 $k$ 時看起來像真正的隨機函數。
- 和 Aaronson [22]、Kirchenbauer [23] 用的一樣。論文強調錦標賽取樣可以搭配任何種子產生器。

### 4.3 重複上下文遮罩【原文 Methods 演算法 3】

**問題**：同一個 4-gram 上下文再次出現時，種子一樣、偏好一樣，可能造成重複迴圈、降低品質。

**做法**：記錄已用過的上下文集合 $C_i$；如果當前上下文已出現在最近 $K$ 個回應的集合中，這一步就**不加浮水印**，直接照原分布取樣。

$$\text{if }(x_{t-H},\dots,x_{t-1})\in C_i\cup C_{i-1}\cup\dots\cup C_{i-K+1}:\ x_t\sim p_{\text{LM}}\ \text{else}\ x_t:=\mathcal S(p_{\text{LM}},r_t)$$

- $K=1$：只在同一個回應內記錄（實驗用這個）。
- $K$ 越大越無失真，但被遮掉的步驟越多（可偵測性下降），也要存更多歷史。
- 偵測時被遮掉的步驟也要排除（SI A.1：只對集合 $\hat T$ 中的步驟計分）。

---

## 5. g 值

### 5.1 定義 4【原文 Methods】

$$g_\ell(x,r):=F_g^{-1}\!\left(\frac{h(x,\ell,r)}{2^{n_{\text{sec}}}}\right)$$

讀法：
1. 對 (token $x$, 層號 $\ell$, 種子 $r$) 做雜湊 → 一個 $n_{\text{sec}}$ 位元整數。
2. 除以 $2^{n_{\text{sec}}}$ → 近似 $[0,1]$ 上的均勻數 $u$。
3. 反轉換取樣 $F_g^{-1}(u)$ → 服從 g 值分布 $f_g$ 的樣本。

### 5.2 兩種 g 值分布

| $f_g$ | g 值 | 反轉換【補充】 | 論文使用 |
|---|---|---|---|
| Bernoulli(0.5) | 0 或 1 | $u<0.5\Rightarrow0$，否則 $1$ | **主要設定** |
| Uniform[0,1] | $[0,1]$ 實數 | $g=u$ | 比較用（Gumbel 也用這個） |

### 5.3 論文圖 2 的例子【原文】

上下文「… my favourite tropical fruit is」：

| token | $p_{\text{LM}}$ | $g_1$ | $g_2$ | $g_3$ |
|---|---|---|---|---|
| mango | 0.50 | 1 | 0 | 1 |
| lychee | 0.30 | 0 | 1 | 0 |
| papaya | 0.15 | 0 | 0 | 1 |
| durian | 0.05 | 1 | 0 | 0 |

**關鍵**：g 值跟 LLM 機率無關，只跟 (token, 層, 種子) 有關。沒有金鑰的人看不出哪些 token 是 1。

---

## 6. 元件二：錦標賽取樣

### 6.1 單層（演算法 1）【原文】

1. 從 $p_{\text{LM}}$ 取 $N$ 個候選（可重複）。
2. 留下 $g_1$ 最大的那些。
3. 在留下的裡面均勻選一個。

### 6.2 多層（演算法 2）【原文】

- 取 $N^m$ 個候選（$N=2$ 時是 $2^m$）。
- 第 $\ell$ 層：每 $N$ 個一組，用 $g_\ell$ 比，勝者晉級。
- $m$ 層後剩 1 個，就是 $x_t$。
- **每一層用不同的 g 函數**，所以每一層都獨立地加了一點偏好。

### 6.3 向量化形式（不用真的抽 $2^{30}$ 個候選）【SI E.1.1 系理 14 + 定理 15】

$m=30$ 時要抽 $2^{30}\approx10^9$ 個候選不實際。SI 證明可以直接算出勝者的分布。$N=2$、Bernoulli g 值時，單層的勝者分布是：

$$p_{\text{wm}}(x)=p(x)\Big(1+g_1(x,r)-\sum_{y:\,g_1(y,r)=1}p(y)\Big)$$

多層就是把這個轉換重複套用 $m$ 次：$p^{(0)}=p_{\text{LM}}$，$p^{(\ell)}=W(p^{(\ell-1)},g_\ell)$，最後從 $p^{(m)}$ 取樣一次。

**【補充】推導（N = 2，Bernoulli）**：兩個候選 $Y_1,Y_2\stackrel{iid}{\sim}p$。令 $\bar g=\sum_y p(y)g(y)$（抽到 g = 1 的機率）。
- 兩個都是 $x$：機率 $p(x)^2$，輸出 $x$。
- 一個是 $x$、另一個是 $y\ne x$：機率 $2p(x)p(y)$。$g(y)<g(x)$ 時 $x$ 贏；$g(y)=g(x)$ 時平手，$x$ 有 1/2 機率贏。
- 若 $g(x)=1$：$P(\text{out}=x)=p^2+2p\big[(1-\bar g)+\tfrac12(\bar g-p)\big]=p(x)\,(2-\bar g)$。
- 若 $g(x)=0$：$P(\text{out}=x)=p^2+2p\cdot\tfrac12(1-\bar g-p)=p(x)\,(1-\bar g)$。
- 合起來就是 $p(x)(1+g(x)-\bar g)$。

**例（圖 2，第 1 層）**：$\bar g_1=p(\text{mango})+p(\text{durian})=0.55$。
- mango：$0.50\times(1+1-0.55)=0.725$
- lychee：$0.30\times0.45=0.135$
- papaya：$0.15\times0.45=0.0675$
- durian：$0.05\times1.45=0.0725$

g = 1 的 token 機率被放大 $1.45$ 倍，g = 0 的被縮成 $0.45$ 倍。

### 6.4 有失真設定【原文】

每場比賽超過 2 個參賽者（$N>2$）：浮水印更強，但 token 層級就有失真（SI 定理 19）。

---

## 7. 無失真：品質為什麼不會變

### 7.1 四個等級（由弱到強）【原文 + SI G.3】

| 等級 | 意思 | 怎麼達成 |
|---|---|---|
| 單 token 無失真 | 對種子取平均，一步的輸出分布 = $p_{\text{LM}}$ | 無失真取樣演算法（N = 2 錦標賽、Gumbel） |
| 單序列無失真 | 對金鑰取平均，一整段回應的機率 = 原模型 | + 1 序列重複上下文遮罩（**論文實驗設定**） |
| K 序列無失真 | 連續 K 個回應的聯合機率 = 原模型 | + K 序列遮罩 |
| 無限序列無失真 | 任意多個回應 | $K=\infty$ |

### 7.2 正式定義【SI 定義 16、20】

單 token：
$$\mathbb E_{r\sim\text{Unif}(\mathcal R)}\big[P(\mathcal S(p,r)=x)\big]=p(x)$$

K 序列：對任意 $K$ 個提示與回應，
$$\mathbb E_{k}\Big[\prod_{i=1}^{K}P_{\text{wm}}\big(y^i\mid x^i,k;(x^1,y^1),\dots,(x^{i-1},y^{i-1})\big)\Big]=\prod_{i=1}^{K}p_{\text{LM}}(y^i\mid x^i)$$

### 7.3 定理【SI G.1、G.2】

- **定理 17／18**：$N=2$ 的單層／多層錦標賽取樣是單 token 無失真的（任何 g 值分布）。
- **定理 19**：$N>2$ 時（g 值分布不是退化的）就有失真。
- **定理 21**：無失真取樣演算法 + K 序列重複上下文遮罩 ⇒ K 序列無失真的浮水印方案。

### 7.4 【補充】N = 2 無失真的一行證明（Bernoulli）

對種子取平均時，每個 $g(y)$ 是獨立的 Bernoulli(0.5)：

$$\mathbb E_r\big[p(x)(1+g(x)-\bar g)\big]=p(x)\Big(1+\tfrac12-\big(p(x)\cdot\tfrac12+\textstyle\sum_{y\ne x}p(y)\cdot\tfrac12\big)\Big)=p(x)\Big(1+\tfrac12-\tfrac12\Big)=p(x)$$

直觀：某個種子下 mango 被放大，另一個種子下它被縮小，平均起來剛好抵銷。偏差只存在於「知道金鑰的人」眼中。

### 7.5 取捨【原文 + SI G.3】

- 單序列無失真保證**每一則回應**的品質平均不變（困惑度、成對比較、基準測試都應一致）。
- 但它**不保證回應之間的多樣性**：同一個提示多問幾次，帶浮水印的回應彼此更像（Extended Data Fig. 4，以 Self-BLEU 衡量）。這也可能讓攻擊者從多次回應中偷到浮水印。
- 想要更強的無失真就要更大的 $K$，代價是可偵測性下降、儲存成本上升。

---

## 8. 浮水印強度：熵、層數與 g 值分布

### 8.1 帶浮水印 token 的 g 值分布【SI 定理 25、系理 26–28】

令 $C=C_{p_{\text{LM}}}$（碰撞機率）。單層、$N=2$：

$$F_g^{\text{w}}(z)=C\,F_g(z)+(1-C)\,F_g(z)^2$$

- Bernoulli(0.5)：
  $$\mathbb E[g]=f_g^{\text{w}}(1)=\frac12+\frac{1-C}{4}$$
- Uniform[0,1]：
  $$\mathbb E[g]=\frac12+\frac{1-C}{6}$$

**讀法**：沒有浮水印時 $\mathbb E[g]=\tfrac12$。浮水印讓它升高，升高的量和 $1-C$（兩次抽到不同 token 的機率）成正比。

**例**：圖 2 的分布 $C=0.5^2+0.3^2+0.15^2+0.05^2=0.365$，所以 $\mathbb E[g_1]=0.5+0.635/4\approx0.659$。【補充：數字是我代入算的】

### 8.2 N 越大越強【SI 定理 29、系理 30】

$N+1$ 個參賽者的浮水印強度 > $N$ 個；$N\to\infty$ 時 $F_g^{\text{w}}\to F_g^{|V|}$（$|V|$ 是分布支撐集大小）。這就是有失真設定的來源。

### 8.3 層數的報酬遞減【原文 + SI H.4 定理 31–32】

- 每一層錦標賽之後，分布的期望碰撞機率**變大**（熵變小）。
- 下一層可用的熵變少，所以 $\mathbb E[g_\ell]-\tfrac12$ 隨 $\ell$ 遞減。
- 因此層數不是越多越好：Mean 分數在某個深度達到最佳後會下降（SI C.1 圖 C1）；貝氏分數會學著降低後面層的權重，所以只會持平。
- 論文實驗用 $m=30$，因為超過 30 層報酬很小。

### 8.4 Bernoulli vs Uniform【SI H.4.1、H.5】

- 單層來看，Uniform 給的證據比 Bernoulli 多。
- 但 Uniform 用掉更多熵，後面的層就更弱。
- 結論：**很多層弱的 Bernoulli** 通常比**少數層強的 Uniform** 好；這是論文選 Bernoulli(0.5) + 30 層的理由。

---

## 9. 元件三：評分函數

所有分數都只用 g 值 $g_{t,\ell}:=g_\ell(x_t,r_t)$。被重複上下文遮罩排除的步驟不計。

### 9.1 平均分數【原文 式 (1)、SI A.2】

$$\text{Score}(x)=\frac{1}{mT}\sum_{t=1}^{T}\sum_{\ell=1}^{m}g_\ell(x_t,r_t)$$

沒有浮水印時期望值 0.5，有浮水印時較高。

### 9.2 加權平均【SI A.2.1】

$$\text{WeightedMeanScore}(x,\alpha)=\frac{1}{mT}\sum_{t=1}^{T}\sum_{\ell=1}^{m}\alpha_\ell\,g_{t,\ell},\qquad\sum_\ell\alpha_\ell=m$$

前面的層證據較多，所以給較大的權重。實驗用從 10 線性遞減到 1，再正規化成總和為 $m$。

### 9.3 頻率學派（假設檢定）【SI A.3】

虛無假設：文字沒有浮水印 ⇒ 每個 $g_{t,\ell}$ 獨立服從 $f_g$。

- Bernoulli(0.5)：$\displaystyle p\text{-value}=1-\text{CDF}_{\text{Binomial}(mT,\,0.5)}\Big(\sum_{t,\ell}g_{t,\ell}-1\Big)$
- Uniform：用 Irwin-Hall 分布。
- 加權版本用 Z 檢定（常態近似），Bernoulli 時單步加權和的變異數 $\sigma^2=\tfrac14\sum_\ell\alpha_\ell^2$。
- 好處：p 值可以**精確控制偽陽性率**。
- 文字長度都相同時，它和平均分數的排序一樣，所以實驗直接用平均版本。

**【補充】常態近似的 z 分數（Bernoulli、不加權）**：
$$z=\frac{\sum g_{t,\ell}-mT/2}{\sqrt{mT/4}}=2\sqrt{mT}\,\big(\text{Score}-\tfrac12\big)$$
例如 $m=30$、$T=200$、Score = 0.52，則 $z=2\sqrt{6000}\times0.02\approx3.1$。

### 9.4 貝氏評分【SI A.4，論文實驗的預設】

$$\text{BayesianScore}(x)=P(w\mid g)=\sigma\big(\log P(g\mid w)-\log P(g\mid\bar w)+\log P(w)-\log(1-P(w))\big)$$

- 沒有浮水印：$P(g\mid\bar w)=\prod_{t,\ell}f_g(g_{t,\ell})$。
- 有浮水印（定理 6）：
  $$P(g\mid w)=\prod_{t=1}^{T}\prod_{\ell=1}^{m}\sum_{c=1}^{N}P(g_{t,\ell}\mid\kappa_{t,\ell}=c)\,P(\kappa_{t,\ell}=c\mid g_{t,<\ell})$$
  $\kappa_{t,\ell}$ = 第 $\ell$ 層那場比賽中不同 token 的個數。只有 $\kappa=2$（兩個參賽者不同）時比賽才會影響 g 值。
- $P(\kappa_{t,\ell}=2\mid g_{t,<\ell})$ 用邏輯迴歸學：$\sigma(\beta_\ell+\sum_{j<\ell}\delta_{\ell,j}g_{t,j})$。直觀：前面幾層的 g 值都高，代表這一步熵高，後面的層也比較可能有效。
- 定理 7（N = 2、Bernoulli）：每一項化簡成 $\log\big[P(\kappa=1)+(g_{t,\ell}+0.5)P(\kappa=2)\big]$。
- 訓練：10,000 帶浮水印 + 10,000 不帶浮水印，30% 做交叉驗證；學習率 1e-3、批次 64、50 epochs；訓練時把帶浮水印文字截到 200 token 增加難度。【SI C.1】

---

## 10. 偵測指標與選擇性預測

### 10.1 TPR@FPR=x%【原文 Methods】

1. 算出不帶浮水印文字的分數，取「最高 1%」處當門檻。
2. 帶浮水印文字中分數高於門檻的比例 = TPR。

只看 1% 偽陽性下抓到多少，比 AUC 更貼近實務（誤指控人類寫的文字代價很高）。

### 10.2 選擇性預測（Selective prediction）【SI C.8】

對每種文字長度設兩個門檻：
- 高於 $\tau_{\text{positive}}$（由 FPR 目標決定）→ 判定有浮水印
- 低於 $\tau_{\text{negative}}$（由 FNR 目標決定）→ 判定沒有
- 兩者之間 → **棄權**（不判斷）

圖 3b：為了在 FPR 1%、TPR 95% 下做判斷，短文字要棄權較多；文字越長、溫度越高，棄權越少（Extended Data Fig. 3）。

---

## 11. 基準方法：Gumbel 與 Soft Red List

為了公平，所有方法用同一個種子產生器（H = 4）與同一個遮罩，只換取樣演算法。【原文】

### 11.1 Gumbel 取樣（無失真類別）【SI B.1.1】

Gumbel trick：$x=\arg\max_i[\log p(x_i)+G_i]$，$G_i\sim\text{Gumbel}(0,1)$。等價寫法：

$$x=\arg\max_i\,U_i^{1/p(x_i)},\qquad U_i:=g(x_i,r_t)\sim\text{Uniform}[0,1]$$

- 確定性：給定種子就只有一個答案，沒有剩餘的隨機性。
- 偵測：$\text{LogScore}(x)=-\sum_t\log(1-g_t)$，或學習式貝氏分數（MLP）。
- 結果：SynthID-Text 可偵測性較好，**熵越低差距越大**；多樣性與可偵測性的取捨也較好。

### 11.2 Soft Red List（有失真類別，Kirchenbauer 等）【SI B.1.2】

詞彙表比例 $\gamma$ 是綠色（$g=1$），把綠色 token 的 logit 加 $\delta$：

$$\text{logit}(x)=\log p_{\text{LM}}(x\mid x_{<t})+\delta\,g(x,r_t),\qquad p_{\text{wm}}\propto\exp(\text{logit})$$

- 有失真：$\delta$ 大或 $\gamma$ 小時困惑度上升。
- 偵測：綠色 token 比例的二項檢定。
- 結果：同樣的 log(perplexity) 代價下，SynthID-Text 偵測率明顯較高（圖 3c）。

### 11.3 其他【SI B.1.3】

Hopper 等人的方法等同於 $m=1$、$N=2$、Bernoulli(0.5) 的錦標賽取樣特例；一般化的錦標賽取樣是本文首創。

---

## 12. 推測取樣

### 12.1 推測取樣是什麼【原文 + SI I.1】

小的**草稿模型** $p$ 一次提出 $K$ 個 token；大的**目標模型** $q$ 平行檢查：
- 以機率 $\min\big(1,\,q(\tilde x)/p(\tilde x)\big)$ 接受草稿 token；
- 拒絕時從 $(q-p)_+$（正規化後）重抽一個，然後結束這一輪。

輸出分布和直接從 $q$ 取樣完全一樣（SI 定理 36）。**接受率**越高越快。

### 12.2 三個願望【SI I.2】

1. 無失真性質不變
2. 接受率不變（速度不變）
3. 可偵測性不變

兩種演算法各放棄一項：

| 演算法 | 做法 | 保持 | 可能損失 |
|---|---|---|---|
| 高可偵測性浮水印推測取樣（SI I.4，演算法 5） | 把 $p,q$ 都換成用同一把金鑰加浮水印後的 $p_{\text{wm}},q_{\text{wm}}$，再跑一般推測取樣 | 可偵測性（等同直接對目標模型加浮水印，定理 38） | 接受率（期望值 ≤ 不加浮水印，定理 39） |
| 快速浮水印推測取樣（SI I.5，演算法 6） | 草稿用金鑰 $k_D$、目標與重抽用金鑰 $k_T$ | 接受率（需取樣演算法為單 token 無失真） | 可偵測性（偵測時要對兩把金鑰都檢查） |

- 演算法 5 需要能直接算出 $p_{\text{wm}}$ 的機率，所以錦標賽要用向量化實作。
- 演算法 6 只需要從加浮水印的分布**取樣**。
- 實驗：目標 Gemma 7B-IT、草稿 Gemma 2B-IT、每次 3 個前瞻 token；有無浮水印的接受率非常接近。【原文】

---

## 13. 實驗設定與結果

### 13.1 設定【原文 Methods】

| 項目 | 設定 |
|---|---|
| 模型 | Gemma 2B-IT、Gemma 7B-IT、Mistral 7B-IT v0.2 |
| 解碼 | top-k，$k=100$；溫度 0.5／0.7／1.0 |
| 資料 | ELI5；無失真實驗：開發／測試各 10,000 提示；有失真：1,500 提示 |
| 負例 | ELI5 的人類回答（兩組各 10,000，互不重疊） |
| 種子產生器 | 滑動視窗 $H=4$，1 序列重複上下文遮罩 |
| SynthID-Text | $m=30$、Bernoulli(0.5)、$N=2$、貝氏評分 |
| 指標 | TPR@FPR=1% |

### 13.2 結果

| 主張 | 證據 |
|---|---|
| 品質不變（大規模） | Gemini 線上實驗約 2,000 萬則回應：按讚率差 0.01%（浮水印較高），倒讚率差 0.02%（浮水印較低），都不顯著、在 95% 信賴區間內 |
| 品質不變（受控） | Gemma 7B-IT × 3,000 個 ELI5 問題，五個面向（文法／連貫、相關、正確、有用、整體）偏好無顯著差異 |
| 品質不變（自動） | 困惑度與自動基準測試無顯著差異（SI C.5） |
| 可偵測性較好 | 無失真：勝過 Gumbel，熵越低差距越大（圖 3a、ED Fig. 1）；有失真：取捨勝過 Soft Red List（圖 3c） |
| 多樣性較好 | 多樣性／可偵測性取捨勝過 Gumbel（ED Fig. 4） |
| 延遲極小 | Gemma 7B-IT on 4 × TPU v5e：15.527 → 15.615 ms/token（+0.57%）；Gumbel +0.26%、Soft Red List +0.28% |
| 能與推測取樣結合 | 快速浮水印推測取樣的接受率幾乎不變 |
| 跨語言一致 | SI C.7：事後偵測器在沒訓練過的語言上表現差，浮水印不會 |

**部署**：無失真 SynthID-Text 已在 Gemini、Gemini Advanced 上線，是第一個大規模部署的生成式文字浮水印。

---

## 14. 限制【原文 討論 + SI C.6】

1. **需要業者配合**：只能偵測有加浮水印的服務產生的文字；其他來源要靠事後偵測。
2. **開源模型**：去中心化部署很難強制加浮水印。
3. **攻擊**：竊取、偽造、清除攻擊仍是開放問題。
4. **編輯與改寫**：隨機刪掉 20%／50% 的字會削弱偵測，但文字夠長仍能偵測；用 Gemini Ultra 逐句改寫是很強的攻擊。
5. **低熵**：模型很確定時（低溫、事實性答案、短文字）幾乎嵌不進浮水印。
6. **多樣性**：單序列無失真不保證回應之間的多樣性。

---

## 15. 公式速查表

| # | 名稱 | 公式 | 來源 |
|---|---|---|---|
| 1 | 隨機種子 | $r_t=h(x_{t-H},\dots,x_{t-1},k)$ | 原文 |
| 2 | g 值 | $g_\ell(x,r)=F_g^{-1}\big(h(x,\ell,r)/2^{n_{\text{sec}}}\big)$ | 原文 定義 4 |
| 3 | 單層勝者分布（N=2, Bernoulli） | $p_{\text{wm}}(x)=p(x)\big(1+g(x)-\sum_{y:g(y)=1}p(y)\big)$ | SI 系理 14 |
| 4 | 單 token 無失真 | $\mathbb E_r[P(\mathcal S(p,r)=x)]=p(x)$ | SI 定義 16 |
| 5 | 碰撞機率 | $C_p=\sum_x p(x)^2$ | SI 定義 22 |
| 6 | 帶浮水印的期望 g 值 | Bernoulli：$\tfrac12+\tfrac{1-C}{4}$；Uniform：$\tfrac12+\tfrac{1-C}{6}$ | SI 系理 27、28 |
| 7 | 平均分數 | $\frac{1}{mT}\sum_t\sum_\ell g_\ell(x_t,r_t)$ | 原文 式 (1) |
| 8 | 加權平均 | $\frac{1}{mT}\sum_t\sum_\ell\alpha_\ell g_{t,\ell}$，$\sum\alpha_\ell=m$ | SI A.2.1 |
| 9 | 二項 p 值 | $1-\text{CDF}_{\text{Bin}(mT,0.5)}(\sum g-1)$ | SI A.3 |
| 10 | 貝氏分數 | $\sigma(\log P(g\mid w)-\log P(g\mid\bar w)+\text{logit}\,P(w))$ | SI A.4 |
| 11 | Gumbel 取樣 | $\arg\max_i U_i^{1/p(x_i)}$ | SI B.1.1 |
| 12 | Soft Red List | $\text{logit}=\log p+\delta g$ | SI B.1.2 |
| 13 | 推測取樣接受機率 | $\min(1,q(\tilde x)/p(\tilde x))$ | SI I.1 |

---

## 16. 名詞對照表（中英）

| 中文 | 英文 |
|---|---|
| 生成式浮水印 | generative watermarking |
| 錦標賽取樣 | Tournament sampling |
| 隨機種子產生器 | random seed generator |
| 浮水印金鑰 | watermarking key |
| 滑動視窗 | sliding window |
| 評分函數 | scoring function |
| g 值／g 值分布 | g-value / g-value distribution |
| 無失真／有失真 | non-distortionary / distortionary |
| 單 token／單序列／K 序列無失真 | single-token / single-sequence / K-sequence non-distortion |
| 重複上下文遮罩 | repeated context masking |
| 碰撞機率 | collision probability |
| 偽隨機函數族 | pseudorandom function family |
| 安全參數 | security parameter |
| 反轉換取樣 | inverse transform sampling |
| 向量化實作 | vectorized implementation |
| 真陽性率／偽陽性率 | true-positive rate (TPR) / false-positive rate (FPR) |
| 選擇性預測、棄權 | selective prediction, abstention |
| 推測取樣 | speculative sampling |
| 草稿模型／目標模型 | draft model / target model |
| 接受率 | acceptance rate |
| 前瞻 token | lookahead tokens |
| 事後偵測 | post hoc detection |
| 模式崩塌 | mode collapse |
| 竊取／偽造／清除攻擊 | stealing / spoofing / scrubbing attacks |
