# ML_Assignment_Group_4
Team members: Vraj Purohit, Aditya Mallaya, Hieu Nyugen, Sarth Pitale 
# Human Activity Recognition with Smartphone Sensor Data

For our Statistics and Machine Learning project, we built a model to recognize six everyday activities—walking, walking upstairs, walking downstairs, sitting, standing, and laying—using smartphone accelerometer and gyroscope data from the UCI HAR dataset.

All our exploratory analysis, modeling, and SHAP explanations live in `HAR_Pipeline.ipynb`, complete with short explanations before each cell. To make things easier to reproduce, we also wrapped the entire workflow into a single Python function, `run_pipeline`. You just feed it the dataset zip, and it handles everything from loading the data to tuning the models and saving the final plots, so you don't have to click through the notebook cell by cell.

## The Data

We used the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (CC BY 4.0), where 30 volunteers wore a waist-mounted phone while performing the six activities. The raw signals are split into 2.56-second windows with 561 extracted features each, giving us 10,299 windows total.

The dataset comes pre-split by participant—21 people for training (7,352 windows) and 9 for testing (2,947 windows)—so there's no data leakage across subjects. The data was already clean with no missing values; we only had to rename a few duplicate column names.

## What We Did

We tested Random Forest, SVM, and XGBoost against two simple baselines (majority class and logistic regression). We also checked if PCA helped, then used grid search to tune each model. Because the same person shouldn't appear in both training and validation folds, we grouped our cross-validation by participant. Afterward, we evaluated the models using accuracy and macro-F1, and dug into confusion matrices and SHAP plots to see where our best model struggled.

## Results

Here is how the models performed on the unseen test set, alongside the cross-validated (CV) macro-F1 scores we used to pick our winner:

| Model | Baseline Accuracy | With PCA | Tuned Accuracy | Tuned Macro-F1 | CV Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| **Random Forest** | 0.9257 | 0.8806 | 0.9226 | 0.9206 | 0.9205 |
| **SVM** | 0.9522 | 0.9379 | 0.9549 | 0.9540 | 0.9228 |
| **XGBoost** | 0.9379 | 0.9121 | 0.9511 | 0.9508 | **0.9380** |

We chose **XGBoost** as our final model because it had the highest cross-validation score—meaning the test set had zero influence on our decision. While SVM edged it out slightly on test accuracy (95.49% vs. 95.11%), that difference is only about 11 windows across 9 people, which isn't meaningful enough to override our CV results.

A few other takeaways from our experiments:

* **PCA hurt performance:** Compressing the 561 features into 102 components made every model worse, so we stuck with the original features.
* **Tuning varied by model:** XGBoost benefited the most from grid search, whereas Random Forest actually dipped slightly because cross-validation favored shallower trees.

All generated figures and tables are saved in the `results` folder.

## Running the Project

You'll need Python with `pandas`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, and `seaborn`. Since the dataset zip isn't included in this repository, grab it from the UCI link above first.

To run the whole pipeline at once, place `har_pipeline.py` and the dataset zip in your working directory and run:

```python
from har_pipeline import run_pipeline, predict_activity

result = run_pipeline("UCI HAR Dataset.zip")
predict_activity(result["data"]["X_test"].head(5))

```

Grid search takes a few minutes to finish. Everything gets saved to a `har_run` folder (and bundled into a zip). If you'd rather explore step-by-step, open `HAR_Pipeline.ipynb`, point `DATA_DIR` in the second cell to your extracted dataset folder, and run the cells in order.

## Limitations

* **Narrow generalization:** The data only covers 30 adults (ages 19–48) wearing the exact same phone model on their waist, so real-world performance on different devices or demographics will likely vary.
* **Rigid input format:** Our pipeline expects the exact folder structure of the original UCI HAR zip file.
* **Grid search constraints:** We kept our tuning grids fairly compact to save time. Since XGBoost's best parameters landed right on the edge of our grid, a wider search could probably squeeze out a bit more accuracy.
