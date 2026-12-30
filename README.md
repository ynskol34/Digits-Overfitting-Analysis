# Digits Overfitting Analysis

## 1. Project Description

This project investigates the concepts of **Underfitting** and **Overfitting** in Machine Learning using Decision Tree and Random Forest classification algorithms.

The main objective is to observe how changes in model parameters affect training and test accuracy, and to understand how a model's complexity influences its ability to generalize to unseen data.

## 2. Dataset

The project uses the built-in **Digits Dataset** provided by Scikit-learn.

Dataset information:

- Number of samples: 1797
- Number of features: 64
- Number of classes: 10
- Classes: 0–9
- Image dimensions: 8 × 8 pixels

Dataset source: [Scikit-learn Digits Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

The dataset is loaded directly through Scikit-learn, so no external dataset download is required.

## 3. Algorithms and Methodology

Two classification algorithms are examined.

### Decision Tree

The `max_depth` parameter is changed from 1 to 20.

For each depth:
- The model is trained using the training dataset.
- Training accuracy is calculated.
- Test accuracy is calculated.
- Results are saved in a CSV file.

The purpose is to observe how increasing tree depth affects model performance and whether overfitting occurs.

### Random Forest

The `n_estimators` parameter is tested using the following values:

`1, 5, 10, 25, 50, 100, 150, 200`

Training and test accuracy are calculated for each experiment.

This additional experiment allows comparison between a single Decision Tree and an ensemble of decision trees.

## 4. Dataset Splitting

The dataset is divided into:

- Training set: 80% (1437 samples)
- Test set: 20% (360 samples)

The split uses `random_state=42` and stratification to preserve class distribution.

## 5. Experimental Results

### Decision Tree Results

| Metric | Result |
|---|---:|
| Best tested max_depth | 14 |
| Training Accuracy | 100% |
| Test Accuracy | 82.50% |
| Macro Precision | 82.36% |
| Macro Recall | 82.42% |
| Macro F1-score | 82.30% |

### Random Forest Results

| Metric | Result |
|---|---:|
| Best tested n_estimators | 200 |
| Training Accuracy | 100% |
| Test Accuracy | 96.39% |

### Model Comparison

Random Forest achieved a test accuracy of 96.39%, while Decision Tree achieved 82.50%.

The difference between their test accuracies is **13.89 percentage points**.

In this experiment, Random Forest performed better on the Digits dataset.

## 6. Underfitting and Overfitting Observations

The Decision Tree experiments demonstrate that low `max_depth` values can lead to underfitting because the model cannot learn sufficiently complex patterns.

As the tree depth increases, training accuracy improves and eventually reaches 100%.

However, test accuracy does not increase at the same rate. This difference between training and test performance indicates potential overfitting.

The experiment demonstrates that high training accuracy alone does not guarantee good performance on unseen data.

## 7. Project Structure

```text
Digits-Overfitting-Analysis/
│
├── docs/
│   └── flowcharts.md
│
├── outputs/
│   ├── digits_samples.png
│   ├── decision_tree_results.csv
│   ├── decision_tree_analysis.png
│   ├── decision_tree_metrics.csv
│   ├── confusion_matrix.png
│   ├── random_forest_results.csv
│   ├── random_forest_analysis.png
│   └── model_comparison.csv
│
├── main.py
├── README.md
├── NOTLAR.md
├── requirements.txt
└── .gitignore
```

## 8. Installation and Execution

### Requirements

- Python 3
- pip

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the project

```bash
python main.py
```

The program performs the experiments, displays the results in the terminal, and saves the generated graphs and data files in the `outputs/` directory.

## 9. Limitations

1. The Digits dataset contains only 1797 samples, which is relatively small compared with real-world image datasets.
2. The images have a low resolution of 8 × 8 pixels, limiting the complexity of visual patterns.
3. Similar handwritten digits may be difficult for classification models to distinguish.
4. Results may change depending on the training-test split and random state.
5. Selecting the best model parameters using test accuracy can lead to optimistic performance estimates. A separate validation set or cross-validation would provide a more rigorous model selection process.

## 10. Conclusion

This project demonstrates the effects of model complexity on classification performance.

The Decision Tree experiments illustrate how increasing tree depth can cause overfitting, while the Random Forest experiment provides a comparison with an ensemble learning approach.

The results highlight the importance of evaluating models using unseen test data rather than relying only on training accuracy.

---

**Project:** Digits Overfitting Analysis  
**Language:** Python  
**Libraries:** NumPy, Pandas, Matplotlib, Scikit-learn
