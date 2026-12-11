# Does BERT need a better summary vector?

To classify a sentence pair, BERT reads off one vector: the final state of the `[CLS]` token, passed through a small
pretrained "pooler". That vector was trained for next-sentence prediction, not for deciding whether two sentences
mean the same thing. Sentence-embedding work has moved on to mean pooling, attention pooling and explicit comparison
features, so it seems likely that a better summary vector would make a better paraphrase classifier.

**Does the choice of pair representation matter, or is it the training settings that decide accuracy?**

I fine-tuned `bert-base-uncased` on the Microsoft Research Paraphrase Corpus (MRPC) with six different heads,
including one of my own design, and tuned each with Optuna. The head barely mattered. The learning rate, the input
length and the random seed mattered far more.

## What I found

| Model | Test accuracy | Test F1 |
|---|---|---|
| Always predict "paraphrase" | 68.4% | 81.2% |
| Standard `[CLS]` + pooler, Optuna-tuned (3 seeds) | **85.8 ± 1.1%** | **90.0 ± 0.8%** |
| Segment-interaction head, Optuna-tuned (3 seeds) | 84.7 ± 1.7% | 89.2 ± 1.0% |
| Majority vote over the three `[CLS]` runs | 87.5% | |

**The head I designed did not beat `[CLS]`.** The segment-interaction head pools each sentence separately and feeds
the classifier `[u; v; |u − v|; u ⊙ v]`, the comparison features that make Sentence-BERT work. Optuna liked it: it
picked this head in 21 of 30 trials and in all of its top five. On held-out data it scored the same as the plain
`[CLS]` model. The two selected models disagree on 38 test pairs, each is right on exactly 19 of them (McNemar
p = 1.0), and they even end up with identical confusion matrices. The likely reason: Sentence-BERT encodes the two
sentences separately, so the comparison features are the only place they meet. BERT as used here sees both sentences
at once and has already compared them through cross-attention in all 12 layers before any head is applied.

**Six heads, one training recipe, a 2-point spread.** Trained with identical hyperparameters and seeds, mean pooling
came first on test accuracy (86.2%) and max pooling last (84.0%). On the dev set the order was different, and single
seeds of one head spread across up to 5 points. With 367 dev and 408 test pairs, these heads cannot be told apart.

![Dev and test accuracy of six heads](figures/heads.png)

**Learning rate and input length mattered roughly ten times as much as the head.** Varying one hyperparameter at a
time around the best configuration:

- Learning rate: dev accuracy climbs from 74.7% at 5e-6 to 82.4% at 1e-4. Below about 3e-5, a 110M-parameter model
  is still underfit after 3 epochs.
- Input length: a 32-token limit costs about 10 points, because it truncates about 95% of sentence pairs. From 64
  tokens up, the curve is flat.
- Dropout on the classifier (0 to 0.5) and mixing the last 1, 2 or 4 encoder layers move accuracy by less than the
  seed noise. The classifier has 1,538 parameters; the overfitting happens in the 110M encoder parameters, which this
  dropout never touches.

![One-factor-at-a-time sweeps](figures/sweeps.png)

**The models overfit while dev accuracy kept improving.** Dev loss bottoms out around epoch 1.8 and rises from there
while train loss heads toward zero (97.8% train against 81.7% dev accuracy). Dev accuracy keeps creeping up anyway:
few predictions flip, but the wrong ones become very confident. Choosing epochs by accuracy gives 3; choosing by
loss, which also gives better-calibrated probabilities, gives 2.

![Learning curves, three seeds each](figures/curves.png)

**The random seed is as big as any architecture effect.** Retraining the same configuration with a new seed moves dev
accuracy by 5 to 6 points and test accuracy by 2 to 3. The best Optuna trial scored 84.5% on dev, but the same
configuration averaged 81.7% over three seeds: picking the best of 30 noisy trials picks some luck as well. A plain
majority vote over three seeds beat every single model, which says variance, not representation, is the bottleneck.

## How I tested it, and what could have fooled me

**A test set nothing touched.** MRPC's official test labels are hidden, so the official validation split (408 pairs)
became the test set and was never used for any choice. A stratified 10% of the training data (367 pairs) served as
the dev set for every decision: Optuna trials, sweeps and picking the final seed. Training used the remaining 3,301
pairs.

**No best-checkpoint reloading.** Every model is scored after its last epoch. Reloading the best checkpoint would have
quietly hidden the overfitting above and turned "number of epochs" into a meaningless hyperparameter.

**Search, then isolate.** Optuna's TPE sampler (30 trials per model family, with the textbook recipe of 2e-5, 3
epochs, 128 tokens enqueued as trial 0) finds good regions, but it samples them unevenly, so its trial history says
little about any single hyperparameter. One-factor-at-a-time sweeps with 2 seeds per point gave the clean effect
curves; the selected configurations were then retrained with 3 seeds.

**Ablate the pooler.** Comparing heads is only fair if they share everything else. Every head uses the same encoder,
dropout, linear layer, loss and training loop. Including a `cls` head (the `[CLS]` state without the pretrained
pooler) separates "which token" from "which weights": dropping the pooler cost 2.5 dev and 0.9 test points, a small
head start from next-sentence pretraining.

**Test significance, not just averages.** Paired McNemar tests on the same 408 test pairs compare the models
directly rather than comparing their accuracies across noisy runs.

### The six heads

```mermaid
flowchart LR
    A["[CLS] s1 [SEP] s2 [SEP]"] --> B["bert-base-uncased<br/>12 layers, optional mix of last K"]
    B --> C{"head"}
    C --> D["cls_pooler: tanh(W·h_CLS) (standard)"]
    C --> E["cls: h_CLS, no pooler"]
    C --> F["mean / max over tokens"]
    C --> G["attention-weighted average"]
    C --> H["segment interaction:<br/>[u; v; |u−v|; u⊙v]"]
    D & E & F & G & H --> I["dropout → linear → 2 logits"]
```

Every head adds less than 0.6% to the encoder's 108.9M parameters, so differences in accuracy come from how the pair
vector is formed, not from model size.

## Limits

- One dataset, small evaluation sets: one test pair is 0.25 points, and the standard error of an accuracy near 85% is
  about 1.8 points. Most differences between heads sit below that.
- Three seeds per final model and two per sweep point are enough to show that the seed matters, not to rank models
  1 point apart.
- One-factor sweeps miss interactions; learning rate and number of epochs almost certainly interact. Batch size (32),
  warm-up (10%) and weight decay (0.01) were held fixed.
- The truncation rates quoted above are read off a length histogram, so they are approximate.

## Run it

The notebooks are written for Google Colab with a GPU. With 16-bit mixed precision and dynamic padding, one epoch
takes 15 to 30 seconds on a T4. The full baseline notebook (30 Optuna trials, 36 sweep runs, 3 final seeds) takes
about 1 to 1.5 hours, the pooling notebook about 1.5 to 2.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_cls_baseline.ipynb
```

Set `USE_DRIVE = True` to keep results on Google Drive between sessions; the Optuna study is stored in SQLite, so an
interrupted search resumes. Notebook 01 can push the selected model to the Hugging Face Hub (set `HF_REPO_ID`) and
checks that the reloaded model reproduces its test accuracy. Run notebook 01 before 02, which loads the baseline's
predictions for the paired comparison.

```
notebooks/01_cls_baseline.ipynb   standard [CLS] head: Optuna search, sweeps, final runs, Hub upload
notebooks/02_pooling_heads.ipynb  five alternative heads, layer mixing, head comparison, McNemar tests
results/summary.json              results of the runs reported here (Optuna trials, sweeps, final runs,
                                  per-seed test predictions and training curves)
figures/                          the figures above, plus optuna.png (search history)
```

## Further reading

- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- Dolan & Brockett, *Automatically Constructing a Corpus of Sentential Paraphrases*, IWP 2005.
- Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP-IJCNLP 2019.
- Conneau et al., *Supervised Learning of Universal Sentence Representations from Natural Language Inference Data*,
  EMNLP 2017.
- Lin et al., *A Structured Self-Attentive Sentence Embedding*, ICLR 2017.
- Sun et al., *How to Fine-Tune BERT for Text Classification?*, CCL 2019.
- Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
