# Disaster Tweets: DistilBERT vs TF-IDF

Kaggle's *Real or Not? NLP with Disaster Tweets* competition (`nlp-getting-started`): decide whether a tweet reports a real disaster or only uses disaster words figuratively. A TF-IDF baseline first, then a fine-tuned DistilBERT, with the decision threshold chosen on a held-out split.

**Kaggle notebook:** https://www.kaggle.com/code/elsayedelmandoh/disaster-tweets-distilbert-vs-tf-idf
**Competition:** https://www.kaggle.com/competitions/nlp-getting-started
**On the site:** https://elsayedelmandoh.github.io/#awards

## Table of Contents
* [Overview](#overview)
* [Key Features](#key-features)
* [How it works](#how-it-works)
  - [The baseline](#the-baseline)
  - [The transformer](#the-transformer)
  - [Choosing the threshold](#choosing-the-threshold)
* [Results](#results)
* [Setup](#setup)
* [Project Structure](#project-structure)
* [License](#license)
* [Author](#author)

## Overview
* **Problem:** the label is about intent, not topic. "The building is on fire" and "this song is fire" share almost every word, so a keyword lookup cannot separate them; the model has to read the sentence.
* **Data:** 7,613 labelled tweets in `train.csv` and 3,263 tweets to predict in `test.csv`, each with `text`, `keyword` and `location`. The keyword is missing in 0.8% of both files and the location is missing in about a third of the training rows, so most of the decision comes from the text. Tweets are short: 14.9 words on average, 15 at the median, 157 characters at the longest.
* **Solution:** two models, measured the same way. A TF-IDF pipeline over word and character n-grams with a logistic regression as the baseline, scored by stratified 5-fold cross-validation on F1. Then `distilbert-base-uncased` fine-tuned on an 85/15 stratified split, with the threshold that maximises F1 on the held-out 15% applied to the test predictions.
* **Results:** the baseline reaches 0.7631 F1 across five folds; the fine-tuned DistilBERT reaches 0.8250 F1 on the held-out split at a threshold of 0.52, and the submission scores 0.83634 on the public leaderboard, rank 203 of about 818 teams.
* **Status:** the notebook ran end to end on Kaggle's GPU (Tesla T4), version 3, in 244 seconds. `submission.csv` in this repository is the file that version wrote: 3,263 rows, 38.2% of them predicted as disasters.

## Key Features
* **A real baseline before the transformer:** TF-IDF word (1-2) plus `char_wb` (3-5) n-grams with a logistic regression, so the transformer's gain is measured against something that already works rather than against nothing.
* **Threshold picked on held-out data:** the sweep runs from 0.25 to 0.76 in steps of 0.01 on the validation split, and the test set never touches the choice. At 0.50 the validation F1 is 0.8198; the chosen 0.52 gives 0.8250.
* **The submission in the repository:** `submission.csv` is the exact file version 3 wrote, not a regenerated guess.
* **Numbers from the run itself:** every figure in [Results](#results) is printed by the notebook or read from the leaderboard, including the fold-by-fold F1 scores and the share of validation rows sitting within 0.05 of the threshold.

## How it works
### The baseline
Word TF-IDF (1-2 grams, `min_df=2`, 60,000 features, sublinear term frequency, unicode accent stripping) is joined with character TF-IDF (`char_wb`, 3-5 grams, `min_df=3`, 60,000 features) and fed to a logistic regression (`C=4`, `liblinear`, 2,000 iterations). Scored with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on F1.

### The transformer
`distilbert-base-uncased`, maximum length 96, batch size 32, 3 epochs, learning rate 2e-5 with AdamW (weight decay 0.01) and a linear warmup over 10% of the steps, gradients clipped at 1.0. The split is 15% of the training rows, stratified on the label: 6,471 rows to train on and 1,142 to validate against.

### Choosing the threshold
The validation probabilities are scored at every threshold from 0.25 to 0.76 in steps of 0.01, and the threshold with the best F1 is kept. 19 of the 1,142 validation rows land within 0.05 of the chosen threshold, which is the honest size of the uncertainty around it.

## Results

| model | F1 | measured on |
|---|---|---|
| TF-IDF word + char, logistic regression | 0.7631 ± 0.0112 | stratified 5-fold cross-validation on train |
| DistilBERT, threshold 0.50 | 0.8198 | 1,142-row held-out split |
| DistilBERT, threshold 0.52 | 0.8250 | same held-out split |
| DistilBERT, public leaderboard | 0.83634 | Kaggle, rank 203 of about 818 teams |

The five baseline folds: 0.7744, 0.7682, 0.7496, 0.7496, 0.7736. The submission holds 3,263 predictions, 38.2% of them positive, and version 3 of the notebook took 244 seconds on the GPU.

![F1 by fold for the TF-IDF baseline, against the fine-tuned model's held-out F1 and the public leaderboard score](docs/results/f1-comparison.png)

## Setup
The notebook is written for Kaggle, where the competition data is already mounted:

1. Open the [Kaggle notebook](https://www.kaggle.com/code/elsayedelmandoh/disaster-tweets-distilbert-vs-tf-idf) and add the competition data as a data source.
2. Turn the GPU on (the run used a Tesla T4) and run all cells. The notebook finds `train.csv` under `/kaggle/input` itself.
3. `submission.csv` is written to the working directory at the end.

To run it outside Kaggle, install the packages and point the notebook at a folder holding `train.csv` and `test.csv`:

```
pip install -r requirements.txt
```

## Project Structure
- `disaster-tweets-distilbert-vs-tf-idf.ipynb` - the notebook: data checks, the baseline, the fine-tuned model, the threshold sweep and the submission
- `submission.csv` - the predictions version 3 wrote, in the competition format
- `requirements.txt` - what the notebook imports
- `docs/results/f1-comparison.png` - the results figure
- `LICENSE` - MIT

## License
MIT. See [LICENSE](LICENSE).

## Author
Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
