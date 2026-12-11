from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
	accuracy_score,
	classification_report,
	confusion_matrix,
	f1_score,
	precision_score,
	recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# Find the dataset relative to this file so the script works from any directory.
DATA_PATH = Path(__file__).resolve().parent / "data" / "fruit_data_with_colors.txt"
FEATURE_COLUMNS = ["mass", "width", "height", "color_score"]
TARGET_COLUMN = "fruit_name"

# The dataset is tab-separated, not comma-separated.
fruit_data = pd.read_csv(DATA_PATH, sep="\t")

# Check data quality before cleaning it.
missing_value_counts = fruit_data.isnull().sum()

duplicate_count = int(fruit_data.duplicated().sum())
fruit_data = fruit_data.drop_duplicates().copy()

# Convert features to numbers and mark invalid physical values as missing.
invalid_value_counts = {}
for column in FEATURE_COLUMNS:
	numeric_values = pd.to_numeric(fruit_data[column], errors="coerce")
	invalid_mask = fruit_data[column].notna() & numeric_values.isna()
	invalid_mask |= numeric_values.notna() & ~np.isfinite(numeric_values)

	if column == "color_score":
		invalid_mask |= numeric_values.notna() & ~numeric_values.between(0, 1)
	else:
		invalid_mask |= numeric_values.notna() & (numeric_values <= 0)

	invalid_value_counts[column] = int(invalid_mask.sum())
	fruit_data[column] = numeric_values.mask(invalid_mask)

# Rows without a target cannot be used for training.
fruit_data = fruit_data.dropna(subset=[TARGET_COLUMN]).copy()

X = fruit_data[FEATURE_COLUMNS].copy()
y = fruit_data[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
	X,
	y,
	test_size=0.25,
	random_state=42,
	stratify=y,
)

# Fit imputation values on training data only to avoid data leakage.
feature_medians = X_train.median()
X_train = X_train.fillna(feature_medians)
X_test = X_test.fillna(feature_medians)
fruit_data[FEATURE_COLUMNS] = fruit_data[FEATURE_COLUMNS].fillna(feature_medians)

# Train and evaluate the Gaussian Naive Bayes classifier.
gnb_model = GaussianNB()
gnb_model.fit(X_train, y_train)

y_pred = gnb_model.predict(X_test)
gnb_accuracy = accuracy_score(y_test, y_pred)

# Use one consistent, explicit class order in both evaluation summaries.
class_labels = sorted(y.unique())
gnb_confusion_matrix = confusion_matrix(
	y_test,
	y_pred,
	labels=class_labels,
)
gnb_classification_report = classification_report(
	y_test,
	y_pred,
	labels=class_labels,
	target_names=class_labels,
	zero_division=0,
)

def predict_gnb(mass, width, height, color_score):
	"""Predict a fruit name and its estimated probability with GaussianNB."""
	input_features = pd.DataFrame(
		[[mass, width, height, color_score]],
		columns=FEATURE_COLUMNS,
	)
	predicted_fruit = gnb_model.predict(input_features)[0]
	prediction_probabilities = gnb_model.predict_proba(input_features)[0]
	predicted_probability = float(prediction_probabilities.max())
	return predicted_fruit, predicted_probability


# Demonstrate the prediction function with a held-out test sample.
sample_features = X_test.iloc[0]
sample_actual_fruit = y_test.iloc[0]
sample_predicted_fruit, sample_probability = predict_gnb(
	sample_features["mass"],
	sample_features["width"],
	sample_features["height"],
	sample_features["color_score"],
)

# Train and evaluate the Decision Tree using the same data split.
dt_model = DecisionTreeClassifier(
	criterion="gini",
	max_depth=4,
	random_state=42,
)
dt_model.fit(X_train, y_train)

dt_y_pred = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_y_pred)
dt_confusion_matrix = confusion_matrix(
	y_test,
	dt_y_pred,
	labels=class_labels,
)
dt_classification_report = classification_report(
	y_test,
	dt_y_pred,
	labels=class_labels,
	target_names=class_labels,
	zero_division=0,
)

def predict_dt(mass, width, height, color_score):
	"""Predict a fruit name and its estimated probability with Decision Tree."""
	input_features = pd.DataFrame(
		[[mass, width, height, color_score]],
		columns=FEATURE_COLUMNS,
	)
	predicted_fruit = dt_model.predict(input_features)[0]
	prediction_probabilities = dt_model.predict_proba(input_features)[0]
	predicted_probability = float(prediction_probabilities.max())
	return predicted_fruit, predicted_probability


# Use the same held-out sample as the Gaussian Naive Bayes demonstration.
dt_sample_predicted_fruit, dt_sample_probability = predict_dt(
	sample_features["mass"],
	sample_features["width"],
	sample_features["height"],
	sample_features["color_score"],
)

# Train and evaluate the ANN on the same split. The pipeline scales the
# original features during fitting and prediction.
ann_model = Pipeline(
	[
		("scaler", StandardScaler()),
		(
			"mlp",
			MLPClassifier(
				hidden_layer_sizes=(6,),
				activation="relu",
				solver="adam",
				max_iter=2000,
				random_state=42,
			),
		),
	]
)
with warnings.catch_warnings(record=True) as ann_fit_warnings:
	warnings.simplefilter("always")
	ann_model.fit(X_train, y_train)

ann_training_warnings = [
	f"{warning.category.__name__}: {warning.message}"
	for warning in ann_fit_warnings
]
ann_convergence_warnings = [
	f"{warning.category.__name__}: {warning.message}"
	for warning in ann_fit_warnings
	if issubclass(warning.category, ConvergenceWarning)
]
ann_training_iterations = ann_model.named_steps["mlp"].n_iter_
ann_converged = not ann_convergence_warnings
ann_y_pred = ann_model.predict(X_test)
ann_accuracy = accuracy_score(y_test, ann_y_pred)
ann_confusion_matrix = confusion_matrix(
	y_test,
	ann_y_pred,
	labels=class_labels,
)
ann_classification_report = classification_report(
	y_test,
	ann_y_pred,
	labels=class_labels,
	target_names=class_labels,
	zero_division=0,
)


def predict_ann(mass, width, height, color_score):
	"""Predict a fruit name and its estimated probability with the ANN."""
	input_features = pd.DataFrame(
		[[mass, width, height, color_score]],
		columns=FEATURE_COLUMNS,
	)
	predicted_fruit = ann_model.predict(input_features)[0]
	prediction_probabilities = ann_model.predict_proba(input_features)[0]
	predicted_probability = float(prediction_probabilities.max())
	return predicted_fruit, predicted_probability


ann_sample_predicted_fruit, ann_sample_probability = predict_ann(
	sample_features["mass"],
	sample_features["width"],
	sample_features["height"],
	sample_features["color_score"],
)

evaluation_metrics = pd.DataFrame(
	{
		"Testing accuracy": [gnb_accuracy, dt_accuracy, ann_accuracy],
		"Macro precision": [
			precision_score(y_test, y_pred, labels=class_labels, average="macro", zero_division=0),
			precision_score(y_test, dt_y_pred, labels=class_labels, average="macro", zero_division=0),
			precision_score(y_test, ann_y_pred, labels=class_labels, average="macro", zero_division=0),
		],
		"Macro recall": [
			recall_score(y_test, y_pred, labels=class_labels, average="macro", zero_division=0),
			recall_score(y_test, dt_y_pred, labels=class_labels, average="macro", zero_division=0),
			recall_score(y_test, ann_y_pred, labels=class_labels, average="macro", zero_division=0),
		],
		"Macro F1-score": [
			f1_score(y_test, y_pred, labels=class_labels, average="macro", zero_division=0),
			f1_score(y_test, dt_y_pred, labels=class_labels, average="macro", zero_division=0),
			f1_score(y_test, ann_y_pred, labels=class_labels, average="macro", zero_division=0),
		],
	},
	index=[
		"Gaussian Naive Bayes",
		"Decision Tree",
		"Artificial Neural Network (ANN)",
	],
)

highest_accuracy = evaluation_metrics["Testing accuracy"].max()
best_algorithms = evaluation_metrics.index[
	evaluation_metrics["Testing accuracy"] == highest_accuracy
].tolist()
if len(best_algorithms) == 1:
	accuracy_comparison = f"{best_algorithms[0]} has the highest testing accuracy."
else:
	accuracy_comparison = (
		f"{', '.join(best_algorithms)} have the same highest testing accuracy."
	)


def predict_fruit(mass, width, height, color_score, algorithm):
	"""Predict a fruit using the selected model and return its probability."""
	algorithm_name = algorithm.strip().lower()
	if algorithm_name in {"gaussian naive bayes", "gnb"}:
		return predict_gnb(mass, width, height, color_score)
	if algorithm_name in {"decision tree", "dt"}:
		return predict_dt(mass, width, height, color_score)
	if algorithm_name in {"artificial neural network (ann)", "ann"}:
		return predict_ann(mass, width, height, color_score)
	raise ValueError(
		"algorithm must be 'Gaussian Naive Bayes', 'Decision Tree', "
		"or 'Artificial Neural Network (ANN)'."
	)


def main():
	"""Print dataset details and model comparison when run as a script."""
	print("First five rows:")
	print(fruit_data.head())
	print("\nDataset shape:", fruit_data.shape)
	print("Column names:", fruit_data.columns.tolist())
	print("\nMissing values in each column:")
	print(missing_value_counts)
	print("\nDuplicate records:", duplicate_count)
	print("Invalid values in each feature:", invalid_value_counts)
	print("\nFruit class distribution:")
	print(fruit_data[TARGET_COLUMN].value_counts())
	print("\nTraining samples:", len(X_train))
	print("Testing samples:", len(X_test))

	# Fit scaling on training data only, then apply it to both data sets.
	scaler = StandardScaler()
	X_train_scaled = pd.DataFrame(
		scaler.fit_transform(X_train),
		columns=FEATURE_COLUMNS,
		index=X_train.index,
	)
	X_test_scaled = pd.DataFrame(
		scaler.transform(X_test),
		columns=FEATURE_COLUMNS,
		index=X_test.index,
	)
	print("\nFirst five rows of original training features:")
	print(X_train.head())
	print("\nFirst five rows of standardized training features:")
	print(X_train_scaled.head())

	print("\nANN testing accuracy:", ann_accuracy)
	print("ANN training iterations:", ann_training_iterations)
	print("ANN converged:", ann_converged)
	print("ANN training warnings:")
	if ann_training_warnings:
		for warning in ann_training_warnings:
			print(warning)
	else:
		print("None")
	print("\nANN confusion matrix (class order:", class_labels, "):")
	print(ann_confusion_matrix)
	print("\nANN classification report:")
	print(ann_classification_report)

	print("\nModel performance comparison:")
	print(evaluation_metrics.to_string())
	print("\nAccuracy comparison:", accuracy_comparison)
	print("\nGaussian Naive Bayes confusion matrix (class order:", class_labels, "):")
	print(gnb_confusion_matrix)
	print("\nDecision Tree confusion matrix (class order:", class_labels, "):")
	print(dt_confusion_matrix)
	print("\nGaussian Naive Bayes classification report:")
	print(gnb_classification_report)
	print("\nDecision Tree classification report:")
	print(dt_classification_report)
	print("\nHeld-out sample actual fruit:", sample_actual_fruit)
	print("Gaussian Naive Bayes sample prediction:", sample_predicted_fruit)
	print("Gaussian Naive Bayes estimated probability:", sample_probability)
	print("Decision Tree sample prediction:", dt_sample_predicted_fruit)
	print("Decision Tree estimated probability:", dt_sample_probability)
	print("ANN sample prediction:", ann_sample_predicted_fruit)
	print("ANN estimated probability:", ann_sample_probability)
	print("\nCommon prediction function test using the same sample measurements:")
	for algorithm in [
		"Gaussian Naive Bayes",
		"Decision Tree",
		"Artificial Neural Network (ANN)",
	]:
		predicted_fruit, probability = predict_fruit(
			sample_features["mass"],
			sample_features["width"],
			sample_features["height"],
			sample_features["color_score"],
			algorithm,
		)
		print(f"{algorithm}: {predicted_fruit} ({probability:.4f})")


if __name__ == "__main__":
	main()
