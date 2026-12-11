# Fruit Type Sorter

Fruit Type Sorter is an academic **supervised multiclass classification** project. It predicts one of four fruit classes from simple physical measurements and presents the models in a modern hybrid light-and-dark Streamlit dashboard.

The application compares Gaussian Naive Bayes, Decision Tree, and Artificial Neural Network (ANN) classifiers. This project is an educational demonstration, not a production grading or food-safety system.

## Dataset

The project uses the original tab-separated **Fruits with Colors** dataset, stored locally at `data/fruit_data_with_colors.txt`. It contains 59 samples. The model uses the following four features to predict `fruit_name`:

| Input feature | Description |
|---|---|
| `mass` | Fruit mass in grams |
| `width` | Fruit width in centimeters |
| `height` | Fruit height in centimeters |
| `color_score` | Dataset color measurement from 0 to 1 |

The four fruit classes and their sample counts are:

| Fruit class | Samples |
|---|---:|
| Apple | 19 |
| Orange | 19 |
| Lemon | 16 |
| Mandarin | 5 |

The data is split once into **44 training samples and 15 testing samples** using a 75:25 split, `random_state=42`, and stratification by fruit class. Feature imputation medians, if needed, are calculated from the training partition only. The supplied dataset contains no missing or invalid feature values.

**Dataset source:** [Susan Li's Machine-Learning-with-Python repository](https://github.com/susanli2016/Machine-Learning-with-Python/blob/master/fruit_data_with_colors.txt). The project reads the local dataset copy and does not download data at runtime.

## Machine Learning Algorithms

### Gaussian Naive Bayes

`GaussianNB` estimates class probabilities under a conditional independence assumption. It uses the original numerical features without scaling.

### Decision Tree

The Decision Tree uses the Gini criterion, a maximum depth of 4, and `random_state=42`. It uses the original numerical features without scaling.

### Artificial Neural Network (ANN)

The ANN is a scikit-learn `MLPClassifier` in a `Pipeline` with `StandardScaler`. The pipeline learns scaling values from the training data and applies them to prediction inputs automatically.

- **Architecture:** 4 input features → 6 hidden neurons → 4 output classes (4-6-4), configured with `hidden_layer_sizes=(6,)`
- **Hidden activation:** ReLU (`activation="relu"`)
- **Output activation:** Softmax (scikit-learn's four-class MLP output)
- **Optimizer:** Adam (`solver="adam"`)
- **Maximum iterations:** 2,000
- **Random state:** 42

The current ANN run reaches the 2,000-iteration limit without convergence. This warning is reported in the results; parameters have not been tuned using the test data.

## Model Performance

The following are actual results from `model.py` and [RESULTS.md](./RESULTS.md), calculated using the current fixed split. Precision, recall, and F1-score are macro-averaged over the four classes.

| Model | Testing accuracy | Macro precision | Macro recall | Macro F1-score |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 80.0000% | 87.8571% | 85.0000% | 82.3413% |
| Decision Tree | 93.3333% | 95.8333% | 95.0000% | 94.9495% |
| Artificial Neural Network (ANN) | 93.3333% | 95.8333% | 95.0000% | 94.9495% |

On this split, Decision Tree and ANN tie for the highest testing accuracy. These results are based on only 15 held-out samples and should be interpreted with that limitation in mind.

## Application Features

- Dynamic fruit classification from mass, width, height, and color score.
- Three algorithm options using the common prediction function.
- Predicted fruit name, fruit emoji, and estimated prediction probability.
- Model comparison dashboard with accuracy cards, a metric table, and an accuracy chart.
- Three labeled confusion matrices with a consistent class order.
- Visual ANN architecture diagram showing input, hidden, and output layers.
- Dataset view with fruit distribution, original rows, and feature statistics.
- Responsive hybrid light-and-dark frontend with a light page, dark navy sidebar and header, and white content cards.
- Input bounds and validation for positive physical measurements and a color score from 0 to 1.

## System Architecture

```mermaid
flowchart TD
    A[Local Fruits with Colors dataset] --> B[Validate and preprocess features]
    B --> C[Stratified 75:25 train-test split]
    C --> D[Fit imputation medians on training data]
    D --> E[Train Gaussian Naive Bayes]
    D --> F[Train Decision Tree]
    D --> G[StandardScaler and MLPClassifier pipeline]
    E --> H[Evaluate predictions on held-out test data]
    F --> H
    G --> H
    H --> I[Metrics and confusion matrices]
    E --> J[Streamlit prediction interface]
    F --> J
    G --> J
    I --> K[Model comparison dashboard]
    B --> L[Dataset tab and visualizations]
```

## Installation and Execution

Run these commands from the project directory in Windows PowerShell. The example uses Python 3.13, as in the original project setup.

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL, normally `http://localhost:8501`. To stop the running server, press **Ctrl+C** in the PowerShell terminal where it is running.

If PowerShell prevents virtual environment activation, allow scripts for the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

To print the dataset checks and model evaluation output without opening the interface:

```powershell
python model.py
```

## Project Structure

```text
Fruit-Type-Sorter/
├── .streamlit/
│   └── config.toml
├── data/
│   └── fruit_data_with_colors.txt
├── app.py
├── model.py
├── styles.css
├── requirements.txt
├── README.md
├── RESULTS.md
├── .gitignore
└── venv/                         # Local virtual environment
```

## Limitations

- The dataset has only 59 samples, so a small number of predictions can substantially affect evaluation scores.
- The classes are imbalanced: there are 5 mandarins compared with 16 lemons and 19 each of apples and oranges.
- The test set contains 15 samples, including only one mandarin. Per-class metrics and overall accuracy are therefore uncertain.
- Decision Tree and ANN both achieve 100% training accuracy on this split, while each misclassifies one test sample; their generalization should not be inferred from this small evaluation alone.
- The ANN reaches its maximum iteration count without convergence.
- Prediction probabilities are model estimates, not calibrated confidence guarantees.
- The application classifies only the four labels in this dataset. It does not identify fruit from images or classify other fruit types.
- The color score is used as provided by the dataset and is not measured by the application.

## Future Scope

- Evaluate the models with repeated stratified cross-validation and a larger, representative dataset.
- Add fruit samples and categories from a documented source.
- Study probability calibration and compare additional metrics where useful.
- Add automated tests for preprocessing and input validation.
- Explore model persistence if repeated training at application startup becomes unnecessary.
