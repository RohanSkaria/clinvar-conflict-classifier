# Machine Learning for Classifying Conflicting Genetic Variant Classifications

**CS6140 Machine Learning — Spring 2026**  
Rohan Skaria  
Group ID: 6

## Abstract

Clinical variant databases like ClinVar rely on independent laboratory submissions to classify the pathogenicity of human genetic variants. When different labs submit conflicting classifications for the same variant, it creates uncertainty that complicates clinical decision-making. We build a binary classification pipeline to predict whether a ClinVar variant will receive conflicting significance labels, using a dataset of 65,188 variants with 46 genomic, molecular, and clinical features. We compare Logistic Regression, Random Forest, and XGBoost, finding that XGBoost achieves the best performance with 77.4% accuracy and an F1 score of 0.431 on the minority (conflicting) class. A 12-configuration ablation study reveals that tree-based models substantially outperform the linear baseline, that shallow trees and low learning rates are insufficient for this task, and that the top 20 features alone capture most of the predictive signal. The results suggest that variant-level metadata can moderately predict classification conflicts, though the inherent subjectivity of pathogenicity assessment limits ceiling performance.

## 1. Introduction

ClinVar is a major public database linking human genetic variants to clinical phenotypes. Laboratories submit their own pathogenicity assessments, but these assessments do not always agree. A single variant can be marked as likely benign by one source and uncertain significance by another. These disagreements create downstream risk for clinicians and genetic counselors who depend on these labels.

Predicting which variants are likely to receive conflicting classifications is useful for triage. Conflict-prone variants can be prioritized for expert review, and the model can reveal what attributes are associated with disagreement. We frame this as a binary classification task using variant-level genomic and annotation features.

In the dataset used here, 16,434 out of 65,188 variants (25.2%) carry conflicting classifications. This is a large enough population that building a model capable of flagging them would meaningfully reduce manual review work if deployed as a triage filter. The central question we answer is: using only annotation-level features (allele frequency, molecular consequence, pathogenicity scores, and gene identity), can a standard tabular classifier separate conflicting from non-conflicting variants well enough to be useful as a screening tool? A secondary question is which feature families carry the most signal for this task.

This report focuses on implementation: data processing, model design, evaluation, ablation, and error analysis.

## 2. Model Explanation

### 2.1 Logistic Regression

Logistic Regression is a linear classifier that models the log-odds of the positive class as a weighted sum of input features. The decision rule is a threshold on the sigmoid of that weighted sum, and training minimizes the regularized log-loss. We use L2 regularization (the scikit-learn default) to reduce overfitting and standardize features before training because linear optimization is sensitive to scale.

It is included here for two reasons. First, it is the simplest baseline that provides a calibrated probability and is fast to train on all 123 features. Second, it lets us test whether the classes are linearly separable in this feature space. If a linear model can already recover conflicting variants well, there is no justification for a more expensive tree ensemble. As the results show, this is not the case, which is itself a useful finding.

### 2.2 Random Forest

Random Forest is an ensemble of decision trees trained on bootstrap samples with a random feature subset at each split. Each tree is grown to full depth (in our default configuration), and the final prediction is the majority vote across trees. The bagging step reduces variance, and the random feature selection decorrelates trees so errors cancel on average.

Random Forest is a natural fit for this dataset because the features are a heterogeneous mix of numeric (allele frequencies, position, CADD scores) and one-hot encoded categorical (consequence type, gene symbol, IMPACT level). Tree splits handle this mixture without requiring scaling, are robust to irrelevant features, and can capture nonlinear interactions between columns (for example, a specific gene combined with a specific consequence type driving disagreement). It also provides impurity-based feature importances, which we use both for interpretation and for the ablation's feature-subset experiment.

### 2.3 XGBoost

XGBoost is a gradient boosting algorithm that builds trees sequentially. Each new tree focuses on correcting residual errors from earlier trees by fitting to the gradient of the log-loss. Compared to Random Forest, XGBoost trees are typically shallower and added many at a time, with explicit L1/L2 regularization on leaf weights and a learning rate that controls how aggressively each tree contributes.

XGBoost is the strongest candidate for tabular classification tasks like this one, where interactions between allele frequency, molecular consequence, and gene identity may matter. It also exposes two important knobs we exercise in the ablation: learning rate and number of estimators. Our default configuration uses eval_metric='logloss' so the predicted probabilities remain well-calibrated for downstream threshold tuning.

## 3. Evaluation and Results

### 3.1 Experimental Setup

The dataset has 65,188 rows with target `CLASS` (0 = non-conflicting, 1 = conflicting). Class balance is 74.8% vs 25.2%, so a trivial majority-class classifier scores 74.8% accuracy without learning anything about the problem. We therefore report both accuracy and F1 score on the minority class so that trivial majority-class behavior is visible in the numbers.

Preprocessing is deliberately simple and reproducible:
- drop 23 columns that are identifiers, free-text clinical annotations, or more than 50% missing. This includes `MOTIF_SCORE_CHANGE`, `HIGH_INF_POS`, `MOTIF_POS`, `MOTIF_NAME`, `SSR`, `DISTANCE`, `CLNDISDBINCL`, `CLNDNINCL`, `CLNSIGINCL`, and `INTRON`, all of which are at least 86% null
- coerce position-like columns (`cDNA_position`, `CDS_position`, `Protein_position`, `DISTANCE`) to numeric since they were loaded as strings
- one-hot encode selected low-cardinality categoricals (`CHROM`, `Consequence`, `IMPACT`, `CLNVC`, `BIOTYPE`, `SIFT`, `PolyPhen`)
- keep top-20 `SYMBOL` values and map the rest to `other`, which prevents the feature count from exploding while preserving the most informative genes
- fill numeric nulls with column medians

The raw 46-column dataframe becomes a 124-column dataframe after one-hot encoding (`CLASS` is the target, so 123 features are used for modeling). We use an 80/20 stratified train/test split, giving 52,150 training and 13,038 test rows. Class balance is preserved: 25.2% positive in both splits. Logistic Regression is trained on standard-scaled features; Random Forest and XGBoost are trained on the raw (unscaled) feature matrix, since tree-based splits are scale-invariant.

### 3.2 Main Model Performance

Test-set results after training on the 52,150-row training split:

| Model | Test Accuracy | Test F1 | Class-1 Precision | Class-1 Recall |
|-------|--------------|---------|-------------------|----------------|
| Logistic Regression | 0.7487 | 0.0215 | 0.59 | 0.01 |
| Random Forest | 0.7721 | 0.4010 | 0.59 | 0.30 |
| XGBoost | 0.7741 | 0.4314 | 0.59 | 0.34 |

5-fold stratified cross-validation on the training set confirms the ranking with tight variance:

| Model | CV Accuracy | CV F1 |
|-------|-------------|-------|
| Logistic Regression | 0.7478 ± 0.0004 | 0.0231 ± 0.0056 |
| Random Forest | 0.7639 ± 0.0030 | 0.3778 ± 0.0093 |
| XGBoost | 0.7686 ± 0.0024 | 0.4144 ± 0.0065 |

The Logistic Regression result is the clearest illustration of why accuracy is misleading under class imbalance. It scores 74.87% accuracy, which is nearly identical to the 74.8% majority-class baseline, and its class-1 recall is 0.01, meaning it recovers essentially none of the conflicting variants. In effect, the linear model converges to predicting "not conflicting" for almost every input. This is confirmed across the CV folds, where its F1 standard deviation (±0.006) is the tightest of the three models only because it is consistently collapsed to the majority class.

Random Forest and XGBoost both escape this trap. They achieve similar accuracy (77.2% and 77.4%) but substantially higher F1 (0.401 and 0.431), driven entirely by higher class-1 recall (0.30 and 0.34) while holding class-1 precision constant at 0.59. In other words, all three models agree that about 59% of the samples they flag as conflicting are truly conflicting; the tree-based models just manage to flag more of them. XGBoost's 3.3-point F1 advantage over Random Forest is small but consistent across both the held-out test set and cross-validation.

These results answer the first research question: the task is learnable from annotation-level features, but only by nonlinear models.

### 3.3 Ablation Study

The ablation tests 12 configurations spanning all three model families. Results on the held-out test set:

| Config | Accuracy | F1 |
|--------|----------|-----|
| LR, C=0.01 | 0.7484 | 0.0150 |
| LR, C=1.0 | 0.7487 | 0.0215 |
| LR, C=100 | 0.7486 | 0.0227 |
| RF, n=50, d=5 | 0.7479 | 0.0000 |
| RF, n=100, d=10 | 0.7485 | 0.0138 |
| RF, n=200, d=None | 0.7738 | 0.4068 |
| XGB, lr=0.01, n=100 | 0.7479 | 0.0000 |
| XGB, lr=0.1, n=100 | 0.7686 | 0.3527 |
| XGB, lr=0.1, n=300 | 0.7716 | 0.4149 |
| XGB, lr=0.3, n=100 | 0.7741 | 0.4314 |
| RF, top-20 features | 0.7668 | 0.3975 |
| LR, no scaling | 0.7479 | 0.0000 |

Several clear patterns emerge. Varying the Logistic Regression regularization strength from C=0.01 to C=100 changes F1 by only 0.008 and accuracy by 0.0003. The model is fundamentally bottlenecked by its linear decision boundary, not by regularization.

Random Forest performance is highly sensitive to depth. With max_depth=5 the model collapses entirely (F1=0.000), and even max_depth=10 only reaches F1=0.014. Only the unrestricted-depth configuration with n=200 trees reaches F1=0.407. This tells us that the feature interactions relevant to the task are relatively deep in the tree structure and cannot be captured by shallow ensembles.

XGBoost shows the expected learning-rate / n_estimators tradeoff. lr=0.01 with n=100 trees underfits completely (F1=0.000), since the model does not have enough total gradient updates to learn. Increasing to lr=0.1 with n=100 yields F1=0.353. Either scaling strategy (lr=0.1 with n=300 or lr=0.3 with n=100) lands in a similar regime (F1=0.415 and F1=0.431), with the higher learning rate producing a marginally better result at lower compute cost.

The feature-subset experiment is particularly informative. Retraining Random Forest on only the top 20 features by importance gives F1=0.398, compared to F1=0.401 for the full 123-feature model. The 3-point accuracy drop and essentially tied F1 suggest the discriminative signal is highly concentrated, which has practical value for deployment: a stripped-down 20-feature model performs nearly as well as the full model.

Finally, Logistic Regression without scaling produces F1=0.000, confirming that feature standardization is not optional for gradient-based linear optimization on this data.

### 3.4 Bias-Variance Calibration

Training-set learning curves for the Random Forest (with n=50 estimators for speed) show clear overfitting. At full training size, training accuracy reaches 0.9996 while validation accuracy plateaus at 0.7626, producing a generalization gap of 0.237 (see Figure 5). The training curve is essentially flat at 1.0 from the start of the curve, while the validation curve rises quickly and then flattens around the majority-class-plus-a-bit level. This behavior is consistent with a high-capacity tree ensemble memorizing training rows while extracting only a modest amount of generalizable signal. The gap does not close meaningfully as more data is added, which suggests that simply collecting more samples in the same format is unlikely to help; the feature set itself is the ceiling.

### 3.5 Confusion Matrix and ROC Analysis

The confusion matrices in Figure 1 make the LR failure mode visible directly: its class-1 column is nearly empty, reflecting the 0.01 recall on the minority class. Random Forest and XGBoost both populate the class-1 column meaningfully, with XGBoost correctly recovering a slightly larger fraction of conflicting variants (recall 0.34 vs 0.30 for RF).

ROC curves (Figure 2) give a threshold-independent view. All three models produce ROC AUCs noticeably above 0.5, meaning there is real signal being learned, but the two tree-based models dominate the entire curve rather than simply trading off at one operating point. This matters for deployment: a triage system would likely tune the decision threshold below 0.5 to pull more conflicting variants into the review queue, and the tree-based ROC profile supports doing so without a catastrophic precision loss.

![Figure 1. Confusion matrices for Logistic Regression, Random Forest, and XGBoost.](confusion_matrices.png)

![Figure 2. ROC curve comparison across all three classifiers.](roc_curves.png)

### 3.6 Feature Importance

Impurity-based feature importances from Random Forest and gain-based importances from XGBoost are shown in Figure 3. The two models rank features differently, and the differences are informative.

Random Forest concentrates importance in numeric columns:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | AF_EXAC | 0.1030 |
| 2 | POS | 0.0971 |
| 3 | CADD_RAW | 0.0945 |
| 4 | CADD_PHRED | 0.0881 |
| 5 | cDNA_position | 0.0718 |
| 6 | Protein_position | 0.0699 |
| 7 | CDS_position | 0.0687 |
| 8 | AF_TGP | 0.0666 |
| 9 | AF_ESP | 0.0643 |
| 10 | LoFtool | 0.0632 |

XGBoost distributes importance more across one-hot encoded categoricals:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Consequence_stop_gained | 0.0453 |
| 2 | Consequence_frameshift_variant | 0.0394 |
| 3 | AF_TGP | 0.0381 |
| 4 | Consequence_splice_region_variant&intron_variant | 0.0377 |
| 5 | SYMBOL_LDLR | 0.0357 |
| 6 | Consequence_5_prime_UTR_variant | 0.0352 |
| 7 | AF_EXAC | 0.0309 |
| 8 | SYMBOL_NF1 | 0.0303 |
| 9 | SYMBOL_other | 0.0279 |
| 10 | SYMBOL_BRCA2 | 0.0224 |

This split is consistent with how each algorithm works. Random Forest's impurity-based importance is biased toward high-cardinality continuous features that offer many possible splits, so the numeric columns (allele frequencies across ESP/EXAC/TGP, CADD scores, and the three position columns) dominate its ranking. XGBoost's gain-based importance rewards features that produce high-information splits per tree, and it surfaces specific consequence types (stop_gained, frameshift_variant, splice_region) and specific genes (LDLR, NF1, BRCA2) as strong signals. The two rankings agree that population allele frequencies (AF_TGP, AF_EXAC) and CADD scores carry signal, but XGBoost additionally flags that certain high-impact consequence categories and certain clinically-well-studied genes are particularly predictive.

The practical reading is that whether a variant's labs disagree depends both on its general population frequency and pathogenicity scores (captured in the numeric view) and on whether the variant falls in specific biological categories that historically attract more aggressive clinical interpretation. The top-20-feature ablation (F1 = 0.3975) confirms these features hold nearly all of the discriminative signal.

![Figure 3. Top 20 feature importances for Random Forest and XGBoost.](feature_importance.png)

![Figure 4. Accuracy and F1 across the 12 ablation configurations.](ablation_study.png)

![Figure 5. Learning curve showing training and validation accuracy trends.](learning_curve.png)

### 3.7 Extreme Error Analysis

Of the 13,038 test samples, Random Forest misclassifies 2,972 (22.8%). The errors break down asymmetrically: 2,292 false negatives (conflicting variants the model misses) versus 680 false positives (non-conflicting variants flagged as conflicting), for an FP/FN ratio of 0.30. The model is roughly three times more likely to miss a conflicting variant than to falsely flag a non-conflicting one, which is the predictable consequence of training on an imbalanced dataset without class weighting.

Comparing the mean feature values of misclassified vs correctly classified samples shows a consistent pattern across the allele-frequency and pathogenicity-score columns:

| Feature | Error mean | Correct mean | Difference |
|---------|-----------:|-------------:|-----------:|
| AF_ESP | 0.0019 | 0.0178 | −0.0160 |
| AF_EXAC | 0.0023 | 0.0180 | −0.0157 |
| AF_TGP | 0.0018 | 0.0192 | −0.0174 |
| CADD_PHRED | 14.9164 | 15.8370 | −0.9206 |
| CADD_RAW | 2.2661 | 2.6159 | −0.3497 |
| LoFtool | 0.3259 | 0.3368 | −0.0109 |
| BLOSUM62 | −0.7601 | −0.7527 | −0.0074 |

The signal is clearest on the three allele-frequency columns: misclassified samples have allele frequencies roughly an order of magnitude lower than correctly classified samples. In other words, rare variants (low allele frequency) are substantially harder for the model to classify correctly. This is biologically intuitive, since rare variants have less population-level evidence and less consistent annotation, so labs themselves are more likely to disagree on them and the model has less signal to learn from. CADD scores show the same directional pattern but with much smaller effect sizes, and LoFtool / BLOSUM62 differences are negligible.

Combining this with the false-negative skew, the error pattern can be summarized as: the model systematically fails on rare conflicting variants, exactly the population that would be most useful to flag for expert review.

### 3.8 Limitations

Several limitations should be acknowledged in interpreting these results.

First, class imbalance suppresses minority-class recall and F1, and the current pipeline does not apply class weighting, threshold tuning, or synthetic oversampling (SMOTE). The decision threshold is fixed at 0.5 throughout, which is particularly suboptimal for a downstream triage use case.

Second, the preprocessing step fits the median imputation and one-hot encoding on the full dataframe before the train/test split. This introduces mild data leakage: test-set rows influence the imputed median values and the full dummy-column vocabulary. The effect is expected to be small at this sample size, but strictly clean evaluation would fit preprocessing inside the training fold only.

Third, we report results from a single random seed (170) and a single train/test split. The CV standard deviations indicate stable ranking across folds, but we do not quantify confidence intervals on the headline test-set numbers.

Fourth, no formal hyperparameter search (GridSearchCV, RandomizedSearchCV, Bayesian optimization) was run. The ablation sweep covers 12 hand-picked configurations, which is sufficient to map the sensitivity landscape but not to find an optimal configuration.

Finally, 23 of the original 46 columns were dropped as identifiers, free-text, or heavily null. Some of these (disease names, clinical significance inclusions, transcript identifiers) may carry predictive signal that a more sophisticated encoding scheme could extract.

## 4. Conclusions

The implementation demonstrates that nonlinear ensemble methods are meaningfully better than a linear baseline for this task. XGBoost achieves the best balance of accuracy (0.7741) and minority-class F1 (0.4314), closely followed by Random Forest (0.7721 / 0.4010). Logistic Regression, despite scoring 0.7487 accuracy, functionally collapses to the majority class (class-1 recall of 0.01 and F1 of 0.0215) and is not useful as a standalone classifier here. It remains useful as a baseline precisely because it makes the linear-separability ceiling visible: the gap between LR and the tree models is the gap the nonlinear structure is buying us.

The ablation sweep shows that hyperparameters matter substantially, especially for the tree models. Shallow Random Forests and low-learning-rate XGBoosts both collapse to the same majority-class failure mode as Logistic Regression, so "use a nonlinear model" alone is not the takeaway. The takeaway is "use a nonlinear model with enough depth and enough effective gradient steps."

Feature importance analysis pinpoints allele frequencies (AF_EXAC, AF_TGP, AF_ESP) and CADD scores as the most consistently predictive numeric features across both tree models, with XGBoost additionally surfacing specific consequence types (stop_gained, frameshift_variant) and specific genes (LDLR, NF1, BRCA2). The top-20-feature ablation (F1 = 0.3975) shows that nearly all of the signal is concentrated in these features, which is useful for deployment.

The bias-variance analysis (train 0.9996, validation 0.7626, gap 0.237) shows the best model is overfitting. The error analysis explains what the model fails on: rare variants with low allele frequencies produce the bulk of the false negatives, which is consistent with lower evidence density in the dataset for those rows. Together, these observations suggest that the ceiling on this task from annotation-level features alone is modest and that richer data sources are needed to push further.

## 5. Future Work

- apply class weighting (sklearn `class_weight='balanced'`) and threshold tuning to reduce false negatives, particularly on the low-allele-frequency population identified in error analysis
- test imbalance-aware strategies such as SMOTE and cost-sensitive loss, since error analysis suggests the minority class is systematically under-recovered
- move preprocessing into a train-only `Pipeline` / `ColumnTransformer` so median imputation and one-hot vocabularies are fit exclusively on training folds, eliminating the mild leakage noted in the limitations
- expand feature engineering for richer biological context, for example by reintroducing transcript- or domain-level annotations that were dropped during preprocessing
- run a proper hyperparameter search (grid or Bayesian) over the regions the ablation identified as promising (unrestricted-depth RF ensembles and XGBoost at lr ≈ 0.1 with n_estimators in the 300–500 range)
- report error bars by averaging over multiple random seeds so the headline test-set numbers come with a confidence range

## 6. Reproducibility

- random seed: 170 (applied to NumPy and model constructors)
- environment: Python 3.13.5, scikit-learn 1.8.0, XGBoost 3.2.0, pandas 3.0.0, NumPy 2.4.1
- dataset: `clinvar_conflicting.csv` (65,188 rows), placed next to the notebook
- to run end-to-end: `jupyter nbconvert --to notebook --execute --inplace CourseProject_RohanSkaria.ipynb`
- all figures (`confusion_matrices.png`, `roc_curves.png`, `feature_importance.png`, `ablation_study.png`, `learning_curve.png`) are written to the same directory as output artifacts during notebook execution

## 7. Works Cited

[1] K. Arvai, "ClinVar Conflicting Classifications," Kaggle, 2019. [Online]. Available: https://www.kaggle.com/datasets/kevinarvai/clinvar-conflicting

[2] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.

[3] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD*, pp. 785-794, 2016.
