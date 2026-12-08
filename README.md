# Email Spam Detection & Cross-Dataset Domain Shift Study

End-to-end NLP text classification pipeline comparing **Multinomial Naive Bayes**, **LinearSVC (SVM)**, **Random Forest**, and **XGBoost** across two large-scale email corpora (**Enron-Spam** and **Kaggle 190k Spam/Ham**) to measure cross-domain generalization, error modes, and scaling effects.

## Experiments & Results

1. **In-Domain Enron Validation (33,654 emails, 70/30 split, TF-IDF 3,000 features):**
   - `MultinomialNB`: **98.12% accuracy** (F1: `0.9816`)
2. **Cross-Domain Shift (Trained on Enron → Tested on 10,000 Kaggle emails):**
   - Accuracy drops to **82.19% – 84.22%** (`LinearSVC: 84.22%`, `MultinomialNB: 84.16%`, `Random Forest: 83.95%`, `XGBoost: 82.19%`), demonstrating vocabulary and corporate-vs-general domain shift.
3. **In-Domain Kaggle (Trained on 10k Kaggle_1 → Tested on 10k Kaggle_2):**
   - `LinearSVC`: **95.63% accuracy**
   - `Random Forest`: **95.06% accuracy**
   - `XGBoost`: **94.73% accuracy**
   - `MultinomialNB`: **92.84% accuracy**
4. **Scaled Training (95,000 Kaggle emails → Tested on 10,000 Kaggle_2):**
   - Tuned `LinearSVC` with improved features: **98.44% accuracy** (vs. `LogisticRegression: 97.98%`, `ComplementNB: 95.89%`, `Tuned MultinomialNB: 95.82%`).

## Tech Stack
- Python, scikit-learn (`TfidfVectorizer`, `LinearSVC`, `MultinomialNB`, `ComplementNB`, `RandomForestClassifier`), XGBoost, NLTK, WordCloud, pandas, matplotlib
