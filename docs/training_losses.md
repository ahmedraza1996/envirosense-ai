# Training losses of the Siamese U-Net

How the deployed damage model (M9, `unet_paired_mis`) is trained: what goes in, what it is compared with, and the exact loss it minimises.
The equations match `loss_fn` and `dice_loss` in [`src/seg_benchmark.py`](../src/seg_benchmark.py) term for term.

## 1. What the network sees and what it is compared with

| Item | Shape (training crop) | Source | Used for |
|---|---|---|---|
| Before image | 3 × 512 × 512 | `images/<tile>_pre_disaster.png` | Input to the network |
| After image | 3 × 512 × 512 | `images/<tile>_post_disaster.png` | Input to the network |
| Building mask $b$ | 512 × 512, values $\{0,1\}$ | Building outlines of the **before** label file, rasterised by [`src/make_targets.py`](../src/make_targets.py) | Target of the building output |
| Damage mask $d$ | 512 × 512, values $\{0,\dots,4\}$ | Building outlines of the **after** label file with their damage grade (1 no damage, 2 minor, 3 major, 4 destroyed; 0 background or ungraded) | Target of the damage output |

The same random 512 × 512 crop, flip and quarter turn are applied to all four, so every label stays on its pixel.
In the final stage, 60% of the before images are also shifted, rotated or zoomed slightly; the masks stay with the after image.

The **same U-Net** (ResNet-34 encoder, ImageNet start) reads the before and the after image separately. Its two 16-channel feature maps are concatenated (32 channels), and a 1 × 1 convolution gives five numbers per pixel $i$:

- one building logit $z_i$, turned into a building probability by the sigmoid,

$$
p_i = \sigma(z_i) = \frac{1}{1+e^{-z_i}}
$$

- four damage logits $u_{i,1},\dots,u_{i,4}$, turned into grade probabilities by the softmax,

$$
q_{i,c} = \frac{e^{u_{i,c}}}{\sum_{k=1}^{4} e^{u_{i,k}}}, \qquad c = 1,\dots,4
$$

The masks are used **only in training**, to grade these outputs. In use there are no masks: the building map marks building pixels, connected pixels become buildings, and each building takes the grade the model rates most likely there.

## 2. Total loss

$$
\mathcal{L} \;=\; \mathcal{L}_{\text{building}} \;+\; \mathcal{L}_{\text{damage}}
$$

The two parts are added with equal weight. Because both branches share one set of weights, the gradient of $\mathcal{L}$ updates the same U-Net for the before and the after image.

## 3. Building loss

$$
\mathcal{L}_{\text{building}} \;=\; -\frac{1}{N}\sum_{i=1}^{N}\Big[\,b_i\log p_i + (1-b_i)\log(1-p_i)\Big] \;+\; \mathrm{Dice}(p,\,b)
$$

- The first term is **binary cross-entropy** averaged over all $N$ pixels of the batch. It pushes $p_i$ towards 1 on building pixels and towards 0 elsewhere, pixel by pixel.
- The second term is the **Dice loss** (section 5). Buildings cover a small share of each image, so cross-entropy alone could score well by predicting "no building" almost everywhere; Dice measures the overlap of the predicted and true building area as a whole and is not swamped by the background.
- It is computed on **every pixel**, because every pixel is either building or not.

## 4. Damage loss

$$
\mathcal{L}_{\text{damage}} \;=\; \frac{\sum_{i} m_i\, w_{d_i}\,\big(-\log q_{i,d_i}\big)}{\sum_i m_i} \;+\; \frac{1}{4}\sum_{c=1}^{4}\mathrm{Dice}\big(q_c\odot m,\; y_c\odot m\big)
$$

with the mask of graded pixels

$$
m_i = \begin{cases} 1 & \text{if } d_i \ge 1 \ \text{(a building with a damage grade)}\\ 0 & \text{otherwise (background or ungraded building)} \end{cases}
$$

and $y_{i,c} = 1$ when $d_i = c$, else 0 (the one-hot form of the damage mask).

- The first term is **weighted cross-entropy** over graded pixels only. For each graded pixel it takes the negative log-probability the model gave to the true grade $d_i$, multiplies it by that grade's weight $w_{d_i}$, adds these up and divides by the **number** of graded pixels $\sum_i m_i$ (not by the sum of the weights).
- The second term is the **Dice loss of each grade**, averaged over all four grades. It is computed for all four grades in every batch, even a grade absent from that batch. This matters: in our first run (M1) Dice was taken only over the grades present in each batch, rare grades were pushed down, and *destroyed* collapsed to an F1 of 0.03. Taking Dice over all four grades with a cosine schedule (M2) added 0.10 to the score.
- The element-wise product $\odot m$ removes background and ungraded pixels, so the damage output is judged only where a grade is known. Where there is no building, only the building loss applies.

## 5. Dice loss

$$
\mathrm{Dice}(p,\,y) \;=\; 1-\frac{2\sum_i p_i\,y_i+\varepsilon}{\sum_i p_i+\sum_i y_i+\varepsilon}, \qquad \varepsilon = 1
$$

- The fraction is the soft Dice coefficient: twice the overlap divided by the total predicted plus true area. It is 1 for a perfect match and 0 for no overlap, so the loss runs from 0 (perfect) to 1.
- The sums run over **all pixels of the whole batch** at once, not image by image.
- $\varepsilon = 1$ keeps the value defined when a batch holds no pixel of a grade (both sums zero): the fraction is then 1 and the loss 0.

## 6. Grade weights

$$
w_c \;=\; \frac{N_{\text{graded}}}{4\,N_c}\cdot \beta_c, \qquad \beta = (1,\;1.5,\;1,\;1) \ \text{for (no damage, minor, major, destroyed)}
$$

- $N_c$ is the number of **buildings** of grade $c$ in the xBD training labels (from the data audit) and $N_{\text{graded}}$ their total:

| Grade | Buildings $N_c$ | $\dfrac{N_{\text{graded}}}{4N_c}$ | $\beta_c$ | $w_c$ |
|---|---:|---:|---:|---:|
| No damage | 313,033 | 0.33 | 1 | 0.33 |
| Minor | 36,860 | 2.79 | 1.5 | 4.18 |
| Major | 29,904 | 3.44 | 1 | 3.44 |
| Destroyed | 31,560 | 3.26 | 1 | 3.26 |

- The inverse-frequency part makes each grade count equally on average: three in four graded buildings are undamaged, and without the weights the model would learn to call almost everything "no damage".
- $\beta$ is an extra boost on **minor** damage, the hardest grade, used only in the final stage (M7 and M9). On its own it lowered the score (M7: 0.606 against the control's 0.622); combined with misaligned training pairs it gave the deployed model the best minor-damage F1 (0.371).

## 7. Evaluation score (not a loss)

$$
S \;=\; 0.3\,F1_{\text{loc}} \;+\; 0.7\cdot\frac{4}{\sum_{c=1}^{4} 1/F1_c}
$$

- $F1_{\text{loc}}$ is the F1 of the building map; $F1_c$ is the F1 of grade $c$ on building pixels, scored exactly as the official xView2 scoring code.
- The second term is the **harmonic mean** of the four grade F1s, so one weak grade pulls the whole score down. A model cannot score well while ignoring a rare grade.
- $S$ is computed on the 916 held-aside training pairs every 2 epochs to keep the best checkpoint, and on the `test` and `hold` splits (never used in training) to report results. The deployed model scores 0.625 on test and 0.644 on hold.

## 8. Optimisation settings of the final model

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay $10^{-4}$ |
| Learning rate | Cosine schedule; three stages $2\cdot10^{-4}$ (40 epochs) → $10^{-4}$ (+40) → $8\cdot10^{-5}$ (+30) |
| Batch | 4 crops of 512 × 512 (2 per GPU on two Tesla P40s), GPU memory capped at 60% |
| Training data | 8,252 pairs from xBD `train` and `tier3`; 916 pairs held aside for checkpoint choice |
| Augmentation | Same crop, flip and quarter turn on images and masks; independent brightness and contrast on each image; in the final stage the before image is misaligned in 60% of pairs (±24 px, ±4°, ±4% zoom) |
| Inference | Full 1024 × 1024 images, no masks, no flip averaging |
