# Emoji-fused sentiment analysis with MLflow

Re-implementation of **"Sentiment analysis of emoji fused reviews using machine learning and Bert"**
(Khan, Majumdar and Mondal, *Scientific Reports* 15:7538, 2025) for Assignment 2,
MAI608/AIC530 Advanced Programming for Artificial Intelligence, COMSATS University Islamabad.

## What this does
Classifies US airline tweets as negative, neutral or positive, and compares three ways of handling emojis:

| Variant | Emoji handling | Balancing |
|---|---|---|
| I | removed | none |
| II | replaced by official names (e.g. "red heart") | SMOTE |
| III | replaced by sentiment words (e.g. "love"), own dictionary | SMOTE |

Models: SVM, logistic regression, random forest and multinomial Naive Bayes (TF-IDF and Word2Vec features),
plus fine-tuned BERT-base. Experiments are tracked with MLflow.

## Files
- `Sentiment_analysis_of_emoji_fused.pdf`: the selected paper
- `Variant1_*.ipynb`, `Variant2_*.ipynb`, `Variant3_*.ipynb`: one notebook per variant
- `MLflow_AllVariants_CPU.ipynb`: logs parameters, metrics and models for all variants, and registers the best model
- `MLflow_flowchart.png`: how the pipeline feeds MLflow
- `mlflow_screenshot.png`: MLflow dashboard (runs sorted by accuracy)
- `report`: report with results and comparison to the paper

## Run
1. Download `Tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment).
2. Open a notebook in Kaggle or Colab and put `Tweets.csv` beside it.
3. BERT needs a GPU (`Device: cuda`). The MLflow notebook runs on CPU.
4. View MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open http://127.0.0.1:5000.

## Results (accuracy on our test split)
| Model | Variant I | Variant II | Variant III |
|---|---|---|---|
| BERT | 0.834 | 0.842 | 0.840 |
| Best classical | 0.784 | 0.769 | 0.766 |

The paper reports 85%, 91% and 92% for BERT. We reproduced the ranking (BERT above classical models) and
Variant I, but not the large gains in Variants II and III. See the report for why.

## Comparative analysis: my results vs the paper

I expected to land close to the paper. I did for one variant, and not for the other two.

| Model | Variant | Paper | Mine | Difference |
|---|---|---|---|---|
| BERT | I (emojis removed) | 85% | 83.4% | -1.6 |
| BERT | II (emoji names) | 91% | 84.2% | -6.8 |
| BERT | III (sentiment words) | 92% | 84.0% | -8.0 |
| Random forest | I | 73% | 76.9% | +3.9 |
| Random forest | II | 85% | 76.9% | -8.1 |
| Random forest | III | 85% | 76.6% | -8.4 |
| Naive Bayes | I | 67% | 71.0% | +4.0 |
| Naive Bayes | II | 81% | 75.7% | -5.3 |
| Naive Bayes | III | 80% | 75.9% | -4.1 |

(The paper does not say which features its random forest and Naive Bayes rows use, so for those I show my best of TF-IDF and Word2Vec.)

**What lined up.** BERT beat every classical model in all three variants, just like the paper says. My Variant I BERT (83.4%) is within two points of theirs (85%), so my baseline seems sound.

**What did not.** The paper's big story is that keeping emojis lifts BERT from 85% to 91-92%. In my runs it went from 83.4% to 84.2%, a gain of under one point, which is too small to call real from a single run. Variant III was not better than Variant II either, but it only had 3 training epochs against 10, so that comparison is not fair to it.

**Why I think the numbers differ.** I can't prove any of this, because the authors did not release their code, but these are my best guesses:

1. *When the data was balanced.* The paper describes balancing the data before building features and before splitting it. If duplicated or synthetic tweets end up in the test set, the scores look better than they really are. I balanced only the training data, so my test set looks like real tweets. This is my strongest suspicion for the paper's jump in Variants II and III, but the paper does not say, so it stays a guess.
2. *Very few tweets have emojis.* Only about 5% of tweets (794 of 14,640) contain any. Even a perfect emoji dictionary can only change the answer for that small slice.
3. *A different dictionary.* Their EMOJIXT dictionary is not published. Mine covers 87 common emojis and falls back to official names for the rest.
4. *Missing details.* The paper does not give settings for the classical models or for Word2Vec, so I picked reasonable ones myself.
5. *Overfitting.* BERT reached 98-99% accuracy on training data but stayed around 83-85% on validation data, and validation loss rose after the first epoch. Oversampling repeats tweets, which probably made the model memorise.
6. *One run each.* Every number is a single run with one random seed, so small gaps should not be trusted.

**What I would do next.** Repeat each experiment with several seeds, balance only after splitting, and try a dataset where emojis are more common.

## Notes
- The paper's code and EMOJIXT dictionary are not published; Variant III uses our own smaller dictionary.
- SMOTE is applied to training data only. BERT uses random oversampling.
- Variant III BERT was trained for 3 epochs; Variants I and II for 10.
- BERT results are imported into the MLflow notebook as entries tagged `imported_from_gpu_run`, with no saved model.
