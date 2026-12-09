# Paper & Experiment Brief: Millisecond Interactive Codebook Refinement in Calibrated Question Space

**Date:** December 9, 2026 (Updated with Trilogy Framing & `BERT`/`ModernBERT` Cross-Encoder Ladder)  
**Working Title:** *Listen Without Breaking Neighboring Topics: Millisecond Interactive Codebook Refinement in Calibrated Question Space*

---

## 1. Big-Picture Framing (Across Our Three-Paper Arc) & Overall Idea

Across our broader research program on neural interpretable document representations, each project isolates a successively richer level of editable structure:
1. **Word-Prior Space (`ARCHIVIST`):** Pretrained encoders supply fixed semantic–frequency Dirichlet pseudocounts for collapsed Gibbs LDA (`15,680` runs + `BERT-B` cross-corpus iteration convergence), improving small-corpus coherence while keeping Markov-chain stationarity intact — yet remaining bound by word-level polysemy and static unsupervised slots.
2. **Topic-Embedding Space (`I-NTM`):** Post-hoc continuous neural topic edits (`0.1–0.2 ms`) are algebraically identical to classical positive Rocchio feedback (`norm-preserving` on ETM `+0.089` AP, `+0.018` over convex; `cosine bump` on ProdLDA `+0.050` AP) — fast and undoable when anchored, yet fragile under noisy lexical clicks (`-0.16` to `-0.25` AP) and unable to express compositional exclusions.
3. **Explicit Calibrated Question Space (This Paper):** Lifting the representation to calibrated log-odds over natural-language yes/no questions and `0–3` centrality rubrics preserves millisecond CPU belief updates and exact mathematical sibling isolation (`SafeFork`) while resolving polysemy and compositional exclusions across encoders ranging from `0.40B` `ModernBERT-large` NLI to `4B`/`12B` `Jeff-1.0` cross-encoders.

When social scientists, policy analysts, or domain experts organize a text corpus into a multi-topic codebook, they refine topics **interactively**: they inspect documents, click yes/no on borderline cases, split overly broad topics, merge redundant ones, and exclude near-misses. Today's methods force an uncomfortable three-way tradeoff between **accuracy**, **interactive speed**, and **codebook stability**:

1. **Embedding + keyword classifiers (`BGE-large + BM25`) are fast, but shallow.** Updating a logistic classifier on embeddings takes milliseconds, *but* static vectors struggle to express compositional rules (*"include health insurance coverage mandates, but exclude hospital construction grants"*), stalling at **`0.621` Macro-AP** after 15 user clicks.
2. **LLM prompt-rewriting loops (`LLooM`, Lam et al. CHI 2024) are expressive, but far too slow and brittle on small click budgets.** When a user gives feedback, `LLooM` asks an LLM to rewrite the topic prompt and then **re-runs an LLM over every document in the corpus**. That costs **`32 seconds` per edit on `367` docs** and **`22.3 minutes` per edit on `18,643` Congressional bills** — and empirically *lowers* test accuracy (`0.726` $\to$ `0.678` AP) because free-form prompt rewrites overfit a handful of false-positive clicks.
3. **Coupled topic updates silently break neighboring topics.** In multi-topic systems (`Smith et al., IUI 2020`; `Fang et al., EdTM EMNLP 2023`), editing shared features or re-running global Sinkhorn Optimal Transport causes **`1%–2%` of documents to flip between other, already-curated topics** that the user never touched.

### Our Solution in One Paragraph
We **decouple offline cross-encoder reading (done once) from interactive belief updating (done in milliseconds on CPU)**. During a one-time offline indexing pass, a calibrated cross-encoder — ranging from off-the-shelf `0.40B` `ModernBERT-large` NLI (`258 ms/doc`) to single-forward-pass shared-prefix `Jeff-1.0` (`4B` or `12B`, `28.8x` faster than uncached scoring) — scores each document against a domain bank of $M \approx 40\text{–}90$ simple yes/no questions and `0–3` centrality rubrics. At interaction time, **zero neural forward passes occur**: each topic is represented as a sparse, covariance-calibrated logistic model over `4–8` interpretable questions. As the user clicks documents:
- **Weights update in `2–18 ms` on CPU** with calibrated probabilities (`0.029` ECE).
- **Missing distinctions are added automatically** by selecting unused questions with highest Conditional Mutual Information (`CMI`), allowing vague starting topics to climb from **`0.330` $\to$ `0.701` Macro-AP**.
- **Neighboring topics are provably protected** via copy-on-write isolation (`SafeFork`) and a closed-form margin bound, guaranteeing **zero flips (`0.0000`) between unedited sibling topics**.

![Domain Breakdown and Accuracy vs Interactive Latency](./results/sys1-interactive-extensions-20261119/plots/fig1_core_pareto_and_domains.png)

> **Figure 1 Summary:** Across `36` fine-grained topics spanning Congressional Bills, 20 Newsgroups, and OHSUMED clinical abstracts (`15` user clicks per topic), our method (**blue**) achieves the highest accuracy (**`0.770` Macro-AP**, **`0.755` Coupled Partition F1**) while staying well inside the **`< 100 ms` real-time interactive zone (`18.0 ms`)** — **`+0.150` AP** ahead of `BGE-large + BM25` (`35/36` topics won) and **`1,783x` faster** than `LLooM` (`+0.092` AP, `34/36` topics won).

---

## 2. Method & Mathematical Formulation

### Step 1: One-Time Shared-Prefix Question Bank Indexing
From unlabeled training texts $\mathcal{D}_{\text{fit}}$ and coarse domain names (using **zero ground-truth labels**), an offline LLM proposes a bank of $M$ domain questions of two types:
- **Binary yes/no questions** yielding calibrated probabilities $p_m(d) \in (0,1)$ (e.g., macro domain membership, specific policy/clinical mechanisms, and near-miss exclusions).
- **4-level ordinal centrality rubrics** $S_m(d) \in \{0,1,2,3\}$ (*0 = absent*, *1 = brief mention*, *2 = secondary component*, *3 = primary focus*), converted into cumulative threshold features $P(S_m(d) \ge 2)$ and $P(S_m(d) \ge 3)$.

Every feature is stored in log-odds form:

$$x_m(d) = \log \frac{p_m(d)}{1 - p_m(d)}, \qquad x(d) \in \mathbb{R}^M.$$

| Question Role (Example: U.S. Congress *Health* Cluster) | Type | Question Answered Once per Document via Shared Prefix Cache |
|---|---|---|
| **Coarse Macro Seed** | Yes / No | *"Does this bill fall within the broad domain of Health?"* |
| **Inclusion Mechanism** | Yes / No | *"Does the bill establish or amend a health insurance program or coverage benefits?"* |
| **Sibling Exclusion** | Yes / No | *"Is the bill primarily focused on hospital facilities, pharmaceuticals, or delivery reform?"* |
| **Centrality Rubric** | `0–3` Scale | *"How central is healthcare access and insurance regulation to this bill?"* (`0`: Absent $\dots$ `3`: Primary focus) |

---

### Step 2: Covariance-Calibrated Weight Update (`2–18 ms` on CPU)
Suppose topic $t$ currently uses a small active set of questions $A \subseteq \{1,\dots,M\}$ ($|A| \le 8$), and the user has clicked $n$ documents $\{(d_i, y_i)\}_{i=1}^n$ with $y_i \in \{0, 1\}$. Updating weights naively fails for two statistical reasons:
1. **Correlated questions double-count evidence:** If two active questions are near-paraphrases, naive linear/Rocchio summation doubles their log-odds and destroys probability calibration.
2. **User clicks are not uniform random samples:** Analysts inspect top-ranked and boundary documents (stratified sampling with inclusion probabilities $\pi_i$), creating Berkson selection bias.

To fix both without any labeled tuning data, we first compute the shrinkage-regularized feature mean $\hat{\mu}_0$ and covariance $\hat{\Sigma}$ on the unlabeled split $\mathcal{D}_{\text{fit}}$ (`24 ms` once):

$$\hat{\Sigma} = (1 - \gamma) S_{\text{fit}} + \gamma \operatorname{diag}(S_{\text{fit}}) + \tau I, \qquad \tilde{x}_A(d) = x_A(d) - \hat{\mu}_{0,A}.$$

Given user clicks with normalized inverse-propensity (Horvitz–Thompson) weights $\tilde{\omega}_i \propto 1/\pi_i$, we solve a tiny $|A|$-dimensional convex Newton problem (`< 5 ms` on CPU):

$$\min_{w \in \mathbb{R}^{|A|},\, b \in \mathbb{R}} \; \eta \sum_{i=1}^{n} \tilde{\omega}_i \, \ell_{\text{BCE}}\!\Big(y_i,\, \sigma\big(b + w^\top \tilde{x}_A(d_i)\big)\Big) + \frac{\lambda}{2} (w - w_0)^\top \hat{\Sigma}_{AA} (w - w_0) + \frac{\lambda_b}{2} (b - b_{\text{HT}})^2$$

where $\ell_{\text{BCE}}$ is binary cross-entropy, $w_0$ is the zero-shot prior weight on the seed questions, and $b_{\text{HT}}$ matches the Horvitz–Thompson corpus prevalence estimate $\hat{\rho}_{\text{HT}}$. Finally, we apply **MacKay Laplace uncertainty moderation** using the Hessian $H_{ww}$ at the optimum $(\hat{w}, \hat{b})$ so uncertain topics do not produce overconfident probabilities:

$$\hat{p}_t(d) = \sigma\!\left(\frac{\hat{b}_{\text{cal}} + \hat{w}^\top \tilde{x}_A(d)}{\sqrt{1 + \frac{\pi}{8} \, \tilde{x}_A(d)^\top H_{ww}^{-1} \tilde{x}_A(d)}}\right).$$

- **Why the $\hat{\Sigma}_{AA}$ penalty matters (Duplicate Invariance):** Because $(w - w_0)^\top \hat{\Sigma}_{AA} (w - w_0)$ penalizes variance in *prediction space* rather than Euclidean weight space, duplicating an active question splits its weight cleanly in half without changing predictions or inflating confidence.

---

### Step 3: Active Question Birth via Conditional Mutual Information (`CMI`)
If the current active questions $A$ cannot separate the user's clicks (specifically, at least two clicked documents have residual error $|y_i - \hat{p}_t(d_i)| > 0.30$), the model scans the unused questions $q \in \mathcal{B}_t \setminus A$ on CPU and selects the question that adds the most **new** information given $A$:

$$q^* = \arg\max_{q \in \mathcal{B}_t \setminus A} \widehat{I}(q;\, y \mid A),$$

estimated via Approximate Leave-One-Out (`ALO`) cross-entropy reduction. To prevent overfitting when clicks are few or noisy, $q^*$ is added only if its likelihood-ratio improvement passes a Wilks multiple-testing threshold ($2\Delta \ell > c_{\text{Wilks}} \log |\mathcal{B}_t|$).

---

### Step 4: Safe Topic Surgery (`SafeFork`) & Analytical Blast-Radius Bound
To assign every document across a coupled $T$-topic codebook plus an `Other` category, we use calibrated Bayes decision assignment:

$$\hat{y}(d) = \arg\max_{t \in \{1, \dots, T, \text{Other}\}} \hat{p}_t(d).$$

When an analyst refines a single target topic $t^*$, we apply **Copy-on-Write Safe Surgery (`SafeFork`)**:
1. **Zero Inter-Sibling Flips ($t_1 \to t_2$):** Topic $t^*$ updates its own private parameter vector $(w_{t^*}, b_{t^*})$, leaving $\hat{p}_{t'}(d)$ **exact and unchanged** for every other topic $t' \neq t^*$. Consequently, **no document can ever flip from one unedited topic $t_1$ to another unedited topic $t_2$** (unlike global Sinkhorn Optimal Transport in `EdTM`, where re-normalizing column capacities shifts assignments everywhere).
2. **Exact Margin Blast-Radius Bound:** For any damped update $\Delta w_\alpha = \alpha(\hat{w}_{\text{new}} - \hat{w}_{\text{old}})$ with $\alpha \in (0, 1]$, Cauchy–Schwarz in the $\hat{\Sigma}$ metric bounds the logit change on **every** document $d$:

$$|\Delta z_{t^*}(d)| \;\le\; |\Delta b_\alpha| + \big\|\hat{\Sigma}^{1/2} \Delta w_\alpha\big\|_2 \cdot \big\|\hat{\Sigma}^{-1/2}\big(x(d) - \hat{\mu}_0\big)\big\|_2.$$

A document assigned to a sibling topic $t' \neq t^*$ can only be pulled into $t^*$ if this upper bound exceeds its current logit margin over $t^*$. If the predicted sibling flip rate on $\mathcal{D}_{\text{fit}}$ exceeds budget $\beta = 2.5\%$, we decrease $\alpha$ automatically. Across **`1,248` single-topic edits** in our experiments, this bound held with **`0` violations**.

---

## 3. Core Benchmark & Confirmatory Results

### Datasets & Zero-Leakage Chronological Splits (`36` Fine-Grained Topics, `1,100` Held-Out Test Docs)
All question banks and $\hat{\Sigma}$ matrices were built strictly on unlabeled `fit` documents, hyperparameters were locked on `dev` (`PROTOCOL_FROZEN.md`), and `test` was evaluated once:
- **U.S. Congressional Bills (`20` CAP subtopics in `5` confusable clusters):** *Health*, *Domestic Commerce*, *Energy*, *Law & Crime*, and *Environment* (`fit`: 110th–111th Congress; `dev`: 112th; `test`: 113th–114th Congress, `520` bills — scaled to `1,200` and `18,643` bills in Section 4.4).
- **20 Newsgroups (`10` stripped sibling topics in `3` clusters):** Headers, footers, and quotes removed across *Computing* (`ibm.pc.hw`, `mac.hw`, `ms-windows`, `windows.x`), *Science* (`electronics`, `med`, `space`), and *Politics/Religion* (`christian`, `atheism`, `guns`) (`340` held-out `bydate` test docs).
- **OHSUMED Clinical Abstracts (`6` MeSH near-miss topics in `3` pairs):** *Myocardial Infarction* vs. *Angina Pectoris*, *Breast* vs. *Lung Neoplasms*, and *Type 1* vs. *Type 2 Diabetes* (`fit/dev`: 1987; `test`: 1988–1991, `240` clinical abstracts).

### Table 1: Overall Held-Out Test Performance at Round 3 (`15` Clicks = `3` Rounds $\times$ `5` Docs)

| Method | Macro-AP `[95% CI]` (↑) | Coupled Partition F1 (↑) | Calibration Error ECE (↓) | Sibling Churn (↓) | Update Latency per Round (↓) |
|---|---|---|---|---|---|
| **Proposed (`Cov-Laplace + CMI + SafeFork`)** | **`0.7700`** `[0.713, 0.821]` | **`0.7547`** | **`0.0286`** | **`0.0015`** (`0.0000` $t_1\!\to\!t_2$) | **`18.0 ms` (CPU, `0` LLM calls)** |
| Ablation: `Weight-Update-Only` (No CMI Birth) | `0.7680` `[0.710, 0.820]` | `0.7543` | `0.0283` | `0.0015` | `3.9 ms` (CPU) |
| `RankSteer` (`Qwen2.5-7B` Activation Steering) | `0.7271` `[0.665, 0.785]` | `0.6996` | `0.0374` | — | `1.5 ms` (CPU cached) |
| `Sys1 Naive Rocchio + Marginal MI` (No $\hat{\Sigma}$/HT) | `0.6935` `[0.626, 0.757]` | `0.6550` | `0.2462` *(collapses)* | `0.0141` (`0.0112` $t_1\!\to\!t_2$) | `4.8 ms` (CPU) |
| `LLooM` Prompt-Rewrite Loop (`Lam et al. 2024`) | `0.6784` `[0.615, 0.736]` | `0.6498` | `0.0459` | `0.0041` | **`32,145 ms` (`1,783x` slower)** |
| `BGE-large + BM25` L2-Logistic Classifier | `0.6205` `[0.556, 0.685]` | `0.6199` | `0.0360` | — | `33.4 ms` (CPU) |
| `BGE-large + BM25` Rocchio Prototype | `0.6014` `[0.536, 0.667]` | `0.6126` | `0.0357` | — | `11.2 ms` (CPU) |

### Table 2: Per-Domain Held-Out Breakdown (`15` Clicks)

| Domain Corpus | Proposed Macro-AP | `BGE+BM25` L2-LR | `Sys1 Naive` | `RankSteer` | `LLooM` Rewrite | Proposed Coupled F1 (vs. `BGE+BM25`) |
|---|---|---|---|---|---|---|
| **Congressional Bills (`20` subtopics)** | **`0.7436`** | `0.5974` (`+0.146`) | `0.6368` | `0.6844` | `0.6393` (`+0.104`) | **`0.7119`** (vs. `0.5363`) |
| **20 Newsgroups (`10` sibling topics)** | **`0.7466`** | `0.5352` (`+0.211`) | `0.6972` | `0.7015` | `0.6568` (`+0.090`) | **`0.7113`** (vs. `0.5081`) |
| **OHSUMED Clinical (`6` MeSH topics)** | **`0.8973`** | `0.8400` (`+0.057`) | `0.8765` | `0.9120` | `0.8448` (`+0.053`) | **`0.8407`** (vs. `0.8154`) |

- **Key Statistical Findings (`10,000` cluster bootstraps, Holm–Bonferroni corrected):**
  - Beats `BGE-large + BM25 L2-LogReg` by **`+0.150` Macro-AP** ($p_{\text{Holm}} = 0.0003$, **winning `35 / 36` topics**), with the biggest gains on sibling-confounded topics like *Medical Facilities* (`0.876` vs. `0.374`), *Domestic & Family Law* (`0.747` vs. `0.331`), and *Mac Hardware* (`0.756` vs. `0.301`).
  - Beats `LLooM` by **`+0.092` Macro-AP** ($p_{\text{Holm}} = 0.0003$, **winning `34 / 36` topics**) at **`1,783x` lower latency**. As seen in Figure 2 below, `LLooM` drops from `0.726` (`0` clicks) to `0.678` (`15` clicks) because rewriting a text prompt from a few top-band false positives causes topic drift.
  - Reduces calibration error by **`-0.218` ECE** over `Sys1 Naive Rocchio` (`0.029` vs. `0.246`, **winning `36 / 36` topics**) and reduces collateral sibling churn **`9.4x`** (`0.0015` vs. `0.0141`, **`0 / 1,080` bound violations**).

![Learning Curves Across Interactive Rounds](./results/sys1-interactive-extensions-20261119/plots/learning_curves_test.png)

> **Figure 2 Summary:** On clean topic seeds, our method maintains high accuracy across rounds (`0.768` $\to$ `0.772` AP), whereas `Sys1 Naive Rocchio` dips sharply at Round 1 due to uncalibrated top-band selection bias and `LLooM` degrades due to prompt-rewrite drift. *(Section 4.1 next tests what happens when starting seeds are vague and inaccurate.)*

![Calibration Error and Collateral Sibling Churn](./results/sys1-interactive-extensions-20261119/plots/calibration_and_collateral_test.png)

> **Figure 3 Summary:** *Left:* Without $\hat{\Sigma}$ regularization and Horvitz–Thompson click debiasing, `Sys1 Naive` suffers severe miscalibration (`ECE > 0.24`), while our Laplace combiner stays below `0.031` ECE across all rounds. *Right:* `SafeFork` eliminates inter-sibling flips (`0.0000`) and keeps total sibling churn `9.4x` lower than unconstrained updates, staying strictly underneath the theoretical bound (`0` violations).

---

## 4. Four Stress Tests for Realistic Analyst Workflows

In Table 1, topics started from clean subtopic descriptions (`R0 = 0.768` AP), so `Proposed` (`0.770`) and `Weight-Update-Only` (`0.768`) performed similarly. We ran four follow-up experiments to test **vague starting codebooks**, **noisy human clicks**, **structural codebook edits (`Split / Merge / Exclude`)**, and **full-Congress scaling**.

![Imperfect Macro Seeds, Click Noise, and Codebook Surgery](./results/sys1-interactive-extensions-20261119/plots/fig2_imperfect_seeds_and_noise_robustness.png)

> **Figure 4 Summary:** *(A)* When starting from vague macro labels (`R0 = 0.33` AP), Active `CMI` question birth drives a **`+0.272` AP jump** over weight-only updates (`0.677` vs. `0.405` at 25 clicks; `0.701` at 30 clicks) — even when **all subtopic title questions are deleted from the bank** (`0.688` AP, dashed blue). *(B)* Accuracy drops by only `-0.023` AP across `0%–30%` sibling click-noise rates. *(C)* `Split`, `Merge`, and `Exclude` substantially outperform `BGE + BM25` while avoiding `EdTM` Sinkhorn OT's collateral flips.

---

### 4.1 Experiment 1: Starting from Vague, Over-Broad Macro Seeds (`R0 = 0.330` AP)
- **Scenario:** Instead of starting with clean subtopic definitions, **every subtopic in a cluster starts from the exact same broad domain seed** (`"Is this about Health?"`, `"Is this about Energy?"`, `"Is this about Computing?"` plus two broad centrality rubrics), giving poor initial accuracy (`0.330` AP).
- **Strict Non-Oracle Check (`No Title Questions`):** We also test deleting **all 36 fine-grained topic-title questions** from the candidate bank, forcing `CMI` to build each subtopic purely out of general policy mechanisms and exclusion questions proposed from unlabeled `fit` texts.

#### Table 3: Learning from Coarse Macro Seeds (`36` Topics $\times$ `5` Seeds, `0` to `30` Clicks)

| Method (Initialized Only with Coarse Domain Seed) | `0` Clicks | `10` Clicks | `15` Clicks | `25` Clicks | `30` Clicks | `25`-Click ECE (↓) |
|---|---|---|---|---|---|---|
| **Proposed `Cov-Laplace + CMI` (Full Bank)** | `0.330` | `0.576` | **`0.640`** | **`0.677`** | **`0.701`** | **`0.045`** |
| **Proposed `Cov-Laplace + CMI` (No Subtopic Title Questions!)** | `0.330` | `0.559` | **`0.621`** | **`0.669`** | **`0.688`** | **`0.044`** |
| Ablation: `Sys1 Weight-Only` (No Question Birth) | `0.330` | `0.385` | `0.400` | `0.405` | `0.408` | `0.041` |
| `Sys1 Naive Rocchio + Marginal MI` (Unforked) | `0.315` | `0.556` | `0.644` | `0.698` | `0.711` | `0.250` *(uncalibrated)* |
| `BGE-large + BM25` L2-Logistic (Macro Seed) | `0.281` | `0.302` | `0.319` | `0.349` | `0.364` | `0.042` |

- **Takeaway:** Reweighting the initial macro questions plateaus at `0.408` AP, and `BGE-large + BM25` reaches only `0.364` AP after 30 clicks. **Active `CMI` question birth is essential when starting codebooks are underspecified**, adding **`+0.272` Macro-AP** at 25 clicks ($p = 0.0001$, winning `32/36` topics) and reaching **`0.688` AP** even without a single subtopic-title question in the bank.

---

### 4.2 Experiment 2: Noisy Human Clicks & Borderline Sibling Confusion (`0%` to `30%` Error)
- **Scenario:** Real annotators frequently misclick borderline documents belonging to neighboring sibling topics (`Smith et al., IUI 2020`). We sweep base error $\eta \in \{0\%, 5\%, 10\%, 15\%, 20\%, 30\%\}$ under two error models:
  1. **Sibling-Boundary Confusion:** Documents from sibling subtopics in the same macro cluster suffer **$2\eta$ false-positive clicks** (up to **`60%` false-positive misclicks** on sibling near-misses at $\eta = 30\%$).
  2. **Symmetric Random Flips:** Every click flips independently with probability $\eta$.

#### Table 4: Held-Out Macro-AP Under Annotator Click Noise (`15` Clicks, `36` Topics $\times$ `9` Runs)

| Method | `0%` Noise | `10%` Sibling FP | `20%` Sibling FP | `30%` Sibling FP (`60%` on Sibs) | `20%` Random Flip | `30%` Random Flip |
|---|---|---|---|---|---|---|
| **Proposed (`Cov-Laplace + CMI`)** | **`0.770`** | **`0.759`** | **`0.751`** | **`0.747`** (`-0.023` drop) | **`0.750`** | **`0.740`** (`-0.030` drop) |
| `RankSteer` (`Qwen2.5-7B`) | `0.727` | `0.727` | `0.727` | `0.727` | `0.727` | `0.727` |
| `Sys1 Naive Rocchio + MargMI` | `0.694` | `0.660` | `0.637` | `0.607` (`-0.086` drop) | `0.602` | `0.558` (`-0.136` drop) |
| `BGE-large + BM25` L2-Logistic | `0.621` | `0.595` | `0.566` | `0.557` (`-0.063` drop) | `0.516` | `0.483` (`-0.138` drop) |

- **Takeaway:** Because our model fits `4–8` structured questions under $\hat{\Sigma}_{AA}$ regularization and Wilks `CMI` gating, it barely degrades under heavy click noise (`0.770` $\to$ `0.747`), whereas `3,072`-dimensional `BGE-large + BM25` overfits false-positive clicks (`0.483` AP at `30%` random flips — widening our lead to **`+0.257` AP**).

---

### 4.3 Experiment 3: Rich Codebook Operations (`Split`, `Merge`, `Exclude`, `Tighten Rubric`) vs. `EdTM`
- **Scenario:** Beyond yes/no clicks on a single topic, qualitative coders routinely **split** broad topics, **merge** overlapping ones, **exclude** specific confounders, and **tighten** centrality criteria (`Kumar et al., ACL 2019`; `Fang et al., EdTM EMNLP 2023`). We test all four operations across all `11` coupled macro clusters while measuring collateral flips on the remaining $T-1$ (or $T-2$) untouched topics.

#### Table 5: Codebook Surgery Quality & Collateral Stability Across `11` Macro Clusters

| Operation | Method | Target Held-Out Quality | Total Untouched Churn (↓) | Unedited Topic Flips $t_1 \!\to\! t_2$ (↓) | CPU Latency |
|---|---|---|---|---|---|
| **`SPLIT`** (`15` clicks splitting 1 parent into 2 subtopics) | **Proposed `CMI + SafeFork`** | **`0.641` Pair AP** (`0.409` F1) | `1.40%` | **`0.00%`** | `86.0 ms` |
| `SPLIT` | `Sys1 Weight-Only` (No Birth) | `0.384` Pair AP (`0.186` F1) | `0.85%` | `0.00%` | `3.0 ms` |
| `SPLIT` | `EdTM` Sinkhorn OT (`Fang et al. 2023`) | `0.641` Pair AP (`0.492` F1) | `2.13%` | **`1.06%`** *(silent flips)* | `86.8 ms` |
| `SPLIT` | `BGE-large + BM25` Macro Split | `0.414` Pair AP (`0.282` F1) | `3.01%` | `0.00%` | `28.0 ms` |
| **`MERGE`** (`0` clicks, calibrated union $1 - (1-p_a)(1-p_b)$) | **Proposed Calibrated Disjunction** | **`0.829` AP** (`0.751` F1, **`0.040` ECE**) | `1.00%` | **`0.00%`** | **`1.5 ms`** |
| `MERGE` | Naive Score Average | `0.786` AP (`0.737` F1, `0.064` ECE) | `0.00%` | `0.00%` | `0.1 ms` |
| `MERGE` | `BGE-large + BM25` Merged Probe | `0.659` AP (`0.591` F1, `0.086` ECE) | `5.26%` | `0.00%` | `191.1 ms` |
| **`EXCLUDE NEAR-MISS`** (`10` boundary clicks vs. worst confounder) | **Proposed `SafeFork` + Trust Region** | **`0.766` AP** (confounder FP `28.8%` $\to$ `19.4%`) | **`0.02%`** (`0/108` viol.) | **`0.00%`** | **`17.7 ms`** |
| `EXCLUDE NEAR-MISS` | Unconstrained Shared-Question Edit | `0.766` AP (confounder FP `28.8%` $\to$ `19.4%`) | `2.07%` (**`107x` worse**) | `1.93%` | `17.7 ms` |
| `EXCLUDE NEAR-MISS` | `EdTM` Sinkhorn OT | `0.766` AP (confounder FP `28.8%` $\to$ `19.4%`) | `0.71%` (**`36x` worse**) | `0.63%` | `18.8 ms` |
| `EXCLUDE NEAR-MISS` | `BGE-large + BM25` L2-Logistic | `0.580` AP (confounder FP `27.6%` $\to$ `12.8%`) | `0.41%` | `0.00%` | `95.6 ms` |
| **`TIGHTEN RUBRIC`** (`0` clicks, shift weight to `score >= 3`) | **Ordinal Centrality Reweighting** | **Top-15 Precision `0.770` $\to$ `0.861` (`+9.1` pp)** | **`0.00%`** | **`0.00%`** | **`1.1 ms`** |

---

### 4.4 Experiments 4 & 5: Cross-Encoder Sensor Ladder (`0.4B BERT` NLI $\to$ `4B` $\to$ `12B`) & Full U.S. Congress Scale-Up (`18,643` Bills)

![Cross-Encoder Sensor Ladder and Congressional Scale-Up](./results/sys1-interactive-extensions-20261119/plots/fig3_backbone_portability_and_bills_scaleup.png)

> **Figure 5 Summary:** *(A)* Evaluating the exact frozen `Cov-Laplace + CMI + SafeFork` pipeline across a four-encoder ladder (`DeBERTa-v3-large` `0.44B`, `ModernBERT-large` `0.40B`, `Jeff-4B`, and `Jeff-12B`) shows two clean results: (1) even a **`0.40B` `ModernBERT-large` NLI encoder significantly beats `BGE-large + BM25` across all `36` topics (`0.672` vs. `0.621` AP, $p = 0.0028$, `0.035` ECE, `0/108` bound violations)** and matches `14B` `LLooM` (`0.678` AP) at **`24,000x` lower interactive latency (`1.3 ms`)**; and (2) scaling the cross-encoder from `0.40B` to `4.0B` unlocks **`+0.114` AP** ($p = 0.0001$, `15/16` topics) on multi-clause compositional exclusions and saturates between `4B` and `12B` (`0.799` vs. `0.803`, $p = 0.29$). *(B)* Interactive CPU updates scale across the **entire two-term U.S. Congress (`18,643` bills) in `4.47 ms`** — `298,900x` faster than `LLooM` (`22.3 minutes`).

#### Table 6a: Cross-Encoder Sensor Ladder (`DeBERTa-v3` $\to$ `ModernBERT` $\to$ `Jeff-4B` $\to$ `Jeff-12B`, `15` Clicks)

| Offline Question Scorer (Frozen `SafeFork` Pipeline) | Params | Offline GPU / Doc | All `36` Topics Macro-AP | `16`-Topic Ladder AP | `36`-Topic ECE (vs. Naive) | Bound Viol. / CPU Latency |
|---|---|---|---|---|---|---|
| `BGE-large + BM25` L2-LogReg *(No Question Basis)* | `0.34B` | `< 15 ms` | `0.6205` `[0.555, 0.684]` | `0.6495` `[0.549, 0.748]` | `0.0360` | — / `33.4 ms` |
| `DeBERTa-v3-large` Zero-Shot NLI (`512`-tok) | `0.44B` | `380 ms` | `0.5822` `[0.516, 0.644]` | `0.5799` `[0.478, 0.677]` | `0.0376` *(vs. `0.210`)* | **`0 / 108`** / `1.4 ms` |
| **`ModernBERT-large` Zero-Shot NLI (`1024`-tok)** | **`0.40B`** | **`258 ms`** | **`0.6720`** `[0.613, 0.727]` | **`0.6845`** `[0.590, 0.772]` | **`0.0345`** *(vs. `0.184`)* | **`0 / 108`** / **`1.3 ms`** |
| **`Jeff-1.0-Qwen-4B` Shared-Prefix Cross-Encoder** | **`4.0B`** | `560–710 ms` | — | **`0.7985`** `[0.713, 0.874]` | `0.0405*` *(vs. `0.227*`)* | **`0 / 48`** / **`1.2 ms`** |
| **`Jeff-1.0-Medium` Shared-Prefix Cross-Encoder** | **`12.0B`** | `920–1,350 ms` | **`0.7700`** `[0.714, 0.822]` | **`0.8031`** `[0.719, 0.879]` | **`0.0286`** *(vs. `0.246`)* | **`0 / 108`** / **`1.3 ms`** *(med.)* |

*(Notes: Held-out log-odds Pearson correlation with `Jeff-12B` is **$r = 0.703$** for `ModernBERT-large` and $r = 0.539$ for `DeBERTa-v3-large`, which is handicapped by `512`-token truncation on long Congressional bills yet still gains `+0.056` AP from Round 0 via active `CMI` birth. On chronological `Bills-1200`, `SafeFork` reaches **`0.7115` AP** and **`0.6845` Coupled F1** vs. `0.5677` / `0.5081` for `BGE+BM25` with `0/60` bound violations.)*

#### Table 6b: Interactive Single-Topic Update Latency Across Corpus Size $N$

| Held-Out Corpus Size $N$ (113th–114th Congress Bills) | Proposed CPU Round Update (`0` LLM Calls) | `LLooM` 1-Topic Rewrite + GPU Re-Score (`A100`) | Interactive Speedup | Under `100 ms` Real-Time Threshold? |
|---|---|---|---|---|
| `N = 520` Bills (Confirmatory Test Split) | **`1.44 ms`** | `37.4 seconds` | `26,000x` | Yes (`69x` under budget) |
| `N = 1,200` Bills (Natural-Prevalence Split) | **`1.48 ms`** | `86.2 seconds` | `58,000x` | Yes (`67x` under budget) |
| `N = 5,000` Bills | **`2.13 ms`** | `6.0 minutes` | `168,100x` | Yes (`47x` under budget) |
| `N = 10,000` Bills | **`2.71 ms`** | `12.0 minutes` | `264,300x` | Yes (`37x` under budget) |
| **`N = 18,643` Bills (Entire 113th–114th Congress)** | **`4.47 ms`** | **`22.3 minutes`** | **`298,900x`** | **Yes (`22x` under budget)** |

---

## 5. Limitations & Planned Next Steps

1. **Human-Subject User Study (`ACL / EMNLP` Evaluation):**  
   All clicks above are simulated from ground-truth labels (with controlled `0%–30%` noise in Exp 2). Following `Smith et al. (IUI 2020)` and `BASS (ACL 2025)`, the next step is a **`12–16` participant within-subjects user study** (`20 minutes` per condition) where policy/social-science coders refine an imperfect Congressional macro codebook (`Exp 1` setup) using `Proposed SafeFork` vs. `BGE+BM25 Interactive Classifier` vs. `LLooM Criteria-Rewrite`, measuring held-out F1 over wall-clock time, perceived adherence (*"did it listen?"*), and frustration from collateral topic flips.
2. **When Users Write a Brand-New Question Mid-Session (Two-Tier Live Fallback):**  
   `Exp 1` (`No Subtopic Title Questions`, `0.688` AP) shows that pre-indexed domain banks already cover most subtopic refinements. When an analyst explicitly types a brand-new question outside the bank, `Jeff-4B` can score the top-100 boundary documents in **`~0.8 seconds`** for immediate feedback while backfilling the remaining corpus cache asynchronously in the background.
3. **Unifying Clean-Seed and Weak-Seed Priors Automatically:**  
   Clean seeds benefit from stronger initial prior trust ($w_0 = 0.80$), whereas vague macro seeds benefit from weaker prior trust ($w_0 = 0.15$) so newly birthed questions take over quickly. We can set $w_0$ automatically from Round-1 click accuracy on the initial seed (Empirical Bayes) so there is zero manual mode switching.
