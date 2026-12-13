from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

import model as fruit_model
from modules.batch_prediction import batch_results_csv, classify_batch
from modules.image_classifier import FruitImageClassifier
from modules.explainability import GradCAMExplainer, blend_heatmap_overlay
from modules.history import (
	clear_history,
	get_history,
	list_filter_values,
	record_prediction,
)
from modules.image_preprocessing import preprocess_image
from modules.numerical_evaluation import OUTPUT_DIR as NUMERICAL_EVALUATION_DIR
from training.data_loader import DEFAULT_DATASET_ROOT, IMAGE_SUFFIXES, load_class_names


st.set_page_config(
	page_title="FruitSort AI",
	page_icon="🍎",
	layout="wide",
)

STYLE_PATH = Path(__file__).resolve().parent / "styles.css"
st.markdown(
	f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>",
	unsafe_allow_html=True,
)

FRUIT_EMOJIS = {
	"apple": "🍎",
	"orange": "🍊",
	"lemon": "🍋",
	"mandarin": "🍊",
}
FRUIT_COLORS = {
	"apple": "#EF4444",
	"orange": "#F97316",
	"lemon": "#EAB308",
	"mandarin": "#FDBA74",
}
MODEL_COLORS = {
	"Gaussian Naive Bayes": "#2563EB",
	"Decision Tree": "#16A34A",
	"Artificial Neural Network (ANN)": "#8B5CF6",
}
MODEL_CMAPS = {
	"Gaussian Naive Bayes": "Blues",
	"Decision Tree": "Greens",
	"Artificial Neural Network (ANN)": "Purples",
}
ALGORITHM_OPTIONS = list(MODEL_COLORS)
IMAGE_MODEL_OPTIONS = {
	"MobileNetV2": "mobilenet_v2",
	"Custom CNN": "custom_cnn",
	"Compare Both": "compare",
}


@st.cache_resource
def get_image_classifier():
	"""Cache the image-classifier service and its lazily loaded models."""
	return FruitImageClassifier()


@st.cache_resource
def get_gradcam_explainer():
	"""Cache Grad-CAM helper while sharing Streamlit's cached model service."""
	return GradCAMExplainer(get_image_classifier())


@st.cache_data(show_spinner=False)
def load_numerical_evaluation_artifacts():
	"""Load saved numeric CV outputs without rerunning model evaluation."""
	metrics_path = NUMERICAL_EVALUATION_DIR / "cross_validation_metrics.json"
	folds_path = NUMERICAL_EVALUATION_DIR / "fold_scores.csv"
	if not metrics_path.is_file() or not folds_path.is_file():
		raise FileNotFoundError(
			"Numerical cross-validation artifacts are missing. Run "
			"`python -m modules.numerical_evaluation` from the project directory."
		)
	with metrics_path.open(encoding="utf-8") as metrics_file:
		metrics = json.load(metrics_file)
	return metrics, pd.read_csv(folds_path)


@st.cache_data(show_spinner=False)
def get_image_dataset_summary():
	"""Count prepared image files once for the overview dashboard."""
	counts = {}
	for partition in ("train", "validation", "test"):
		counts[partition] = sum(
			1
			for path in (DEFAULT_DATASET_ROOT / partition).rglob("*")
			if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
		)
	return {
		"partition_counts": counts,
		"total_images": sum(counts.values()),
		"class_names": load_class_names(),
	}


@st.cache_data(show_spinner=False)
def get_image_model_benchmarks():
	"""Read genuine saved test metrics for the trained image models."""
	metrics_path = Path(__file__).resolve().parent / "results" / "model_comparison.json"
	with metrics_path.open(encoding="utf-8") as metrics_file:
		return json.load(metrics_file)


def select_navigation_page(page_name):
	"""Set the sidebar navigation destination from an overview shortcut."""
	st.session_state["main_navigation"] = page_name


@st.cache_data(show_spinner=False)
def preprocess_uploaded_image(image_bytes):
	"""Validate and resize uploaded JPEG/PNG bytes without model normalization."""
	try:
		with Image.open(BytesIO(image_bytes)) as image:
			if image.format not in {"JPEG", "PNG"}:
				raise ValueError("Choose a JPG, JPEG, or PNG image.")
			image.verify()
	except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
		raise ValueError(
			"Unable to read this image. Choose a valid JPG, JPEG, or PNG file."
		) from error
	return preprocess_image(image_bytes)


@st.cache_data(show_spinner=False)
def decode_uploaded_rgb(image_bytes):
	"""Decode a validated upload to original-size RGB pixels."""
	with Image.open(BytesIO(image_bytes)) as image:
		if "A" in image.getbands() or "transparency" in image.info:
			rgba = image.convert("RGBA")
			background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
			image = Image.alpha_composite(background, rgba).convert("RGB")
		else:
			image = image.convert("RGB")
		return image.copy()


def image_png_bytes(pixels):
	"""Encode an RGB/RGBA image for a Streamlit download control."""
	buffer = BytesIO()
	Image.fromarray(pixels).save(buffer, format="PNG")
	return buffer.getvalue()


def render_image_prediction(prediction, heading):
	"""Display one model's image-classification scores and latency."""
	st.markdown(f"#### {escape(heading)}")
	metric_columns = st.columns(3)
	metric_columns[0].metric("Predicted fruit", prediction["predicted_class"])
	metric_columns[1].metric(
		"Model confidence",
		f"{prediction['confidence']:.1%}",
		help="Top softmax score; it is not calibrated and does not guarantee correctness.",
	)
	metric_columns[2].metric(
		"Inference latency",
		f"{prediction['inference_latency_ms']:.2f} ms",
	)
	if prediction["low_confidence"]:
		st.warning(prediction["warning"])
	for rank, item in enumerate(prediction["top_three"], start=1):
		st.progress(
			float(item["probability"]),
			text=(
				f"{rank}. {item['class_name']} — "
				f"{item['probability']:.2%}"
			),
		)
	with st.expander(f"Full {len(prediction['probabilities'])}-class probability distribution"):
		st.bar_chart(
			{
				"Probability": prediction["probabilities"],
			},
			height=300,
		)


def overview_card(icon, title, value, detail):
	"""Build a compact dashboard summary card."""
	return (
		'<div class="summary-card">'
		f'<div class="summary-icon">{icon}</div>'
		'<div class="summary-content">'
		f'<div class="summary-title">{escape(title)}</div>'
		f'<div class="summary-value">{escape(str(value))}</div>'
		f'<div class="summary-detail">{escape(detail)}</div>'
		"</div></div>"
	)


def plot_confusion_matrix(matrix, class_labels, title, cmap):
	"""Create a labeled confusion-matrix figure on a white canvas."""
	figure, axis = plt.subplots(figsize=(4.8, 4.1), dpi=110)
	figure.patch.set_facecolor("#FFFFFF")
	axis.set_facecolor("#FFFFFF")
	image = axis.imshow(matrix, cmap=cmap)
	axis.set_title(title, color="#111827", fontsize=12, fontweight="bold", pad=12)
	axis.set_xlabel("Predicted fruit", color="#475569", labelpad=8)
	axis.set_ylabel("Actual fruit", color="#475569", labelpad=8)
	axis.set_xticks(range(len(class_labels)))
	axis.set_yticks(range(len(class_labels)))
	axis.set_xticklabels(
		[label.title() for label in class_labels],
		rotation=30,
		ha="right",
	)
	axis.set_yticklabels([label.title() for label in class_labels])
	axis.tick_params(colors="#475569")
	threshold = matrix.max() / 2 if matrix.size else 0

	for row_index in range(len(class_labels)):
		for column_index in range(len(class_labels)):
			value = matrix[row_index, column_index]
			axis.text(
				column_index,
				row_index,
				value,
				ha="center",
				va="center",
				color="white" if value > threshold else "#111827",
				fontweight="bold",
			)

	figure.colorbar(image, ax=axis, label="Samples", fraction=0.046, pad=0.04)
	figure.tight_layout()
	return figure


def plot_bar_chart(
	values,
	title,
	y_label,
	colors="#15803D",
	percentage=False,
):
	"""Create a readable bar chart using caller-supplied series colors."""
	figure, axis = plt.subplots(figsize=(8, 4.4), dpi=110)
	figure.patch.set_facecolor("#FFFFFF")
	axis.set_facecolor("#FFFFFF")
	values.plot(kind="bar", ax=axis, color=colors, width=0.66)
	axis.set_title(title, color="#111827", fontsize=13, fontweight="bold", pad=14)
	axis.set_xlabel("")
	axis.set_ylabel(y_label, color="#475569")
	axis.tick_params(axis="x", labelrotation=12, colors="#475569")
	axis.tick_params(axis="y", colors="#475569")
	axis.grid(axis="y", alpha=0.2, color="#94A3B8")
	axis.set_axisbelow(True)
	axis.spines["top"].set_visible(False)
	axis.spines["right"].set_visible(False)
	axis.spines["left"].set_color("#E2E8F0")
	axis.spines["bottom"].set_color("#E2E8F0")

	if percentage:
		axis.set_ylim(0, 1.05)
		axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))

	figure.tight_layout()
	return figure


def neuron_nodes(count, class_name):
	"""Return a row of decorative nodes for the ANN architecture diagram."""
	return "".join(
		f'<span class="neuron-node {class_name}" aria-hidden="true"></span>'
		for _ in range(count)
	)


st.markdown(
	"""
	<section class="hero">
		<div class="hero-copy">
			<div class="hero-eyebrow">FRUITSORT AI 2.0</div>
			<h1>Fruit Intelligence Platform</h1>
			<p class="hero-description">
				Classical machine learning and trained vision models for fruit
				classification, evaluation, and explainability.
			</p>
		</div>
		<div class="hero-badge">Numerical ML <i>·</i> Computer Vision <i>·</i> Grad-CAM</div>
	</section>
	""",
	unsafe_allow_html=True,
)

highest_accuracy = fruit_model.evaluation_metrics["Testing accuracy"].max()

with st.sidebar:
	st.markdown(
		"""
		<div class="sidebar-brand">
			<div class="sidebar-brand-icon">FS</div>
			<div><strong>FruitSort AI</strong><small>AI classification platform</small></div>
		</div>
		""",
		unsafe_allow_html=True,
	)
	st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
	active_section = st.radio(
		"Workspace",
		[
			"Overview Dashboard",
			"Image Recognition",
			"Numerical Classification",
			"Batch Prediction",
			"Model Analytics",
			"Prediction History",
			"Dataset Explorer",
		],
		key="main_navigation",
	)

if active_section == "Overview Dashboard":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">OVERVIEW</span>'
		"<h2>Overview Dashboard</h2>"
		"<p>Fruit image recognition powered by trained deep learning models, "
		"with transparent model analytics and predictions.</p></div>",
		unsafe_allow_html=True,
	)
	image_summary = get_image_dataset_summary()
	numerical_models = list(fruit_model.evaluation_metrics.index)
	image_benchmarks = get_image_model_benchmarks()["models"]
	vision_models = [
		("Custom CNN", Path("models/custom_cnn_best.keras")),
		("MobileNetV2", Path("models/mobilenet_best.keras")),
	]
	available_vision_models = [
		model_name
		for model_name, relative_path in vision_models
		if (Path(__file__).resolve().parent / relative_path).is_file()
	]
	history_overview = get_history()
	image_classes = image_summary["class_names"]

	overview_metrics = st.columns(4)
	overview_metrics[0].metric(
		"Fruit images",
		f"{image_summary['total_images']:,}",
		help=(
			f"Train {image_summary['partition_counts']['train']:,} · "
			f"Validation {image_summary['partition_counts']['validation']:,} · "
			f"Test {image_summary['partition_counts']['test']:,}"
		),
	)
	overview_metrics[1].metric(
		"Supported fruit categories",
		str(len(image_classes)),
		"Image recognition classes",
	)
	overview_metrics[2].metric(
		"Machine learning models",
		str(len(numerical_models) + len(available_vision_models)),
		"3 numerical · 2 image models",
	)
	overview_metrics[3].metric(
		"Deep learning models",
		str(len(available_vision_models)),
		"Custom CNN · MobileNetV2",
	)
	st.info(
		"Image recognition with Custom CNN and MobileNetV2 · "
		"on-demand Grad-CAM visual explanations."
	)
	st.caption(f"Saved prediction history entries: {len(history_overview):,}")

	st.markdown("#### Supported fruit categories")
	st.markdown(
		'<div class="category-list">'
		+ "".join(
			f'<span class="category-chip">{escape(name)}</span>'
			for name in image_classes
		)
		+ "</div>",
		unsafe_allow_html=True,
	)

	st.markdown("#### Model performance")
	performance_columns = st.columns(2)
	with performance_columns[0]:
		st.markdown("##### Numerical models · existing holdout")
		numerical_summary = fruit_model.evaluation_metrics[
			["Testing accuracy", "Macro F1-score"]
		].rename(
			columns={
				"Testing accuracy": "Holdout accuracy",
				"Macro F1-score": "Macro F1",
			}
		)
		st.dataframe(numerical_summary.style.format("{:.1%}"), width="stretch")
	with performance_columns[1]:
		st.markdown("##### Image models · saved test benchmarks")
		available_benchmark_labels = [
			("Custom CNN", "custom_cnn"),
			("MobileNetV2", "mobilenet_v2"),
		]
		available_benchmarks = [
			(label, key)
			for label, key in available_benchmark_labels
			if label in available_vision_models
		]
		image_summary_rows = {
			label: {
				"Test accuracy": image_benchmarks[key]["test_metrics"]["accuracy"],
				"Macro F1": image_benchmarks[key]["test_metrics"]["macro_f1"],
			}
			for label, key in available_benchmarks
		}
		st.dataframe(
			pd.DataFrame.from_dict(image_summary_rows, orient="index").style.format(
				"{:.1%}"
			),
			width="stretch",
		)
	st.caption(
		"Image benchmark accuracies are from the saved test evaluation; they are "
		"not live predictions or guarantees of real-world performance."
	)

	st.markdown("#### Quick access")
	quick_access_columns = st.columns(4)
	for column, page_name, label in zip(
		quick_access_columns,
		(
			"Image Recognition",
			"Numerical Classification",
			"Batch Prediction",
			"Model Analytics",
		),
		(
			"Image Recognition",
			"Numerical Classification",
			"Batch Prediction",
			"Model Analytics",
		),
	):
		with column:
			st.button(
				label,
				key=f"quick_access_{page_name.lower().replace(' ', '_')}",
				on_click=select_navigation_page,
				args=(page_name,),
				width="stretch",
			)

if active_section == "Numerical Classification":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">CLASSIFY</span>'
		"<h2>Numerical Classification</h2>"
		"<p>Use the original measurements and compare its three established classifiers.</p></div>",
		unsafe_allow_html=True,
	)
	default_values = fruit_model.fruit_data[fruit_model.FEATURE_COLUMNS].median()
	with st.container(border=True):
		st.markdown(
			'<div class="card-heading"><span class="card-heading-icon">⌁</span>'
			"<div><strong>Fruit measurements</strong>"
			"<small>Use the fruit's measured values to get a model prediction.</small></div></div>",
			unsafe_allow_html=True,
		)
		input_columns = st.columns(2)
		with input_columns[0]:
			mass = st.number_input(
				"Mass (grams)",
				min_value=0.01,
				value=float(default_values["mass"]),
				step=1.0,
				key="mass_input",
			)
			height = st.number_input(
				"Height (cm)",
				min_value=0.01,
				value=float(default_values["height"]),
				step=0.1,
				key="height_input",
			)
		with input_columns[1]:
			width = st.number_input(
				"Width (cm)",
				min_value=0.01,
				value=float(default_values["width"]),
				step=0.1,
				key="width_input",
			)
			color_score = st.number_input(
				"Color score (0 to 1)",
				min_value=0.0,
				max_value=1.0,
				value=float(default_values["color_score"]),
				step=0.01,
				key="color_score_input",
			)

		algorithm = st.selectbox("Classification model", ALGORITHM_OPTIONS)
		submitted = st.button(
			"Classify fruit",
			type="primary",
			width="stretch",
		)

	st.caption(
		"Enter positive mass, width and height values. Color score is a dataset "
		"measurement, not the model's prediction probability."
	)

	if submitted:
		if mass <= 0 or width <= 0 or height <= 0:
			st.error("Mass, width, and height must all be greater than zero.")
		elif not 0 <= color_score <= 1:
			st.error("Color score must be between 0 and 1.")
		else:
			predicted_fruit, probability = fruit_model.predict_fruit(
				mass,
				width,
				height,
				color_score,
				algorithm,
			)
			record_prediction(
				model_name=algorithm,
				input_type="numerical",
				predicted_fruit=predicted_fruit,
				confidence=probability,
				idempotency_key=uuid4().hex,
			)
			fruit_emoji = FRUIT_EMOJIS.get(predicted_fruit.lower(), "🍏")
			probability_percent = min(max(float(probability), 0.0), 1.0) * 100
			st.markdown(
				f"""
				<section class="result-panel">
					<div class="result-topline">CLASSIFICATION RESULT</div>
					<div class="result-main">
						<div class="result-fruit-icon">{fruit_emoji}</div>
						<div>
							<div class="result-label">Predicted fruit</div>
							<div class="result-fruit">{escape(predicted_fruit.title())}</div>
						</div>
					</div>
					<div class="result-model">Model used: {escape(algorithm)}</div>
					<div class="result-probability-row">
						<span>Estimated prediction probability</span>
						<strong>{probability_percent:.1f}%</strong>
					</div>
					<div class="probability-track" role="progressbar"
						aria-valuenow="{probability_percent:.1f}" aria-valuemin="0" aria-valuemax="100">
						<div class="probability-fill" style="width: {probability_percent:.1f}%"></div>
					</div>
					<div class="result-footnote">Model probability is an estimate, not a guarantee.</div>
				</section>
				""",
				unsafe_allow_html=True,
			)
	else:
		st.markdown(
			'<div class="guidance-note"><span>💡</span><div><strong>Ready to classify?</strong>'
			"<br>Choose a model and enter the fruit measurements above.</div></div>",
			unsafe_allow_html=True,
		)

if active_section == "Model Analytics":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">EVALUATE</span>'
		"<h2>Model Analytics</h2>"
		"<p>Compare numerical holdout and cross-validation results separately from image-model benchmarks.</p></div>",
		unsafe_allow_html=True,
	)

	accuracy_columns = st.columns(3)
	for column, (model_name, color) in zip(accuracy_columns, MODEL_COLORS.items()):
		accuracy = fruit_model.evaluation_metrics.loc[
			model_name,
			"Testing accuracy",
		]
		with column:
			st.markdown(
				f'<div class="model-card" style="--model-color: {color}">'
				f'<div class="model-card-name">{escape(model_name)}</div>'
				f'<div class="model-card-value">{accuracy:.1%}</div>'
				'<div class="model-card-caption">Testing accuracy</div></div>',
				unsafe_allow_html=True,
			)

	with st.container(border=True):
		st.markdown(
			'<div class="card-heading"><span class="card-heading-icon">▤</span>'
			"<div><strong>Evaluation metrics</strong>"
			"<small>Accuracy and macro-averaged precision, recall and F1-score.</small></div></div>",
			unsafe_allow_html=True,
		)
		st.dataframe(
			fruit_model.evaluation_metrics.style.format("{:.1%}"),
			width="stretch",
		)

	accuracy_figure = plot_bar_chart(
		fruit_model.evaluation_metrics["Testing accuracy"],
		"Testing accuracy by model",
		"Accuracy",
		colors=list(MODEL_COLORS.values()),
		percentage=True,
	)
	with st.container(border=True):
		st.pyplot(accuracy_figure, clear_figure=True)
	plt.close(accuracy_figure)

	st.markdown(
		f'<div class="insight-card"><div class="insight-icon">✦</div>'
		'<div><div class="insight-label">PERFORMANCE INSIGHT</div>'
		f'<div class="insight-message">{escape(fruit_model.accuracy_comparison)}</div>'
		f'<div class="insight-detail">Top testing accuracy: {highest_accuracy:.1%}</div>'
		"</div></div>",
		unsafe_allow_html=True,
	)

	count_columns = st.columns(2)
	count_columns[0].metric("Training samples", len(fruit_model.X_train))
	count_columns[1].metric("Testing samples", len(fruit_model.X_test))

	st.markdown(
		'<div class="section-heading compact-heading"><h3>Confusion matrices</h3>'
		"<p>Rows show actual classes; columns show predicted classes.</p></div>",
		unsafe_allow_html=True,
	)
	confusion_matrices = [
		(fruit_model.gnb_confusion_matrix, "Gaussian Naive Bayes"),
		(fruit_model.dt_confusion_matrix, "Decision Tree"),
		(
			fruit_model.ann_confusion_matrix,
			"Artificial Neural Network (ANN)",
		),
	]
	matrix_columns = st.columns(3)
	for column, (matrix, model_name) in zip(matrix_columns, confusion_matrices):
		with column:
			with st.container(border=True):
				matrix_figure = plot_confusion_matrix(
					matrix,
					fruit_model.class_labels,
					model_name,
					MODEL_CMAPS[model_name],
				)
				st.pyplot(matrix_figure, clear_figure=True)
				plt.close(matrix_figure)

	with st.container(border=True):
		st.markdown(
			'<div class="card-heading"><span class="card-heading-icon">◎</span>'
			"<div><strong>ANN architecture</strong>"
			"<small>A compact feed-forward network for four fruit categories.</small></div></div>",
			unsafe_allow_html=True,
		)
		st.markdown(
			f"""
			<div class="architecture-flow">
				<div class="architecture-layer">
					<div class="neuron-grid input-node-grid">{neuron_nodes(4, "input-node")}</div>
					<strong>4 input neurons</strong><small>Mass · width · height · color</small>
				</div>
				<div class="architecture-arrow" aria-hidden="true">→</div>
				<div class="architecture-layer">
					<div class="neuron-grid hidden-node-grid">{neuron_nodes(6, "hidden-node")}</div>
					<strong>6 hidden neurons</strong><small>ReLU activation</small>
				</div>
				<div class="architecture-arrow" aria-hidden="true">→</div>
				<div class="architecture-layer">
					<div class="neuron-grid output-node-grid">{neuron_nodes(4, "output-node")}</div>
					<strong>4 output neurons</strong><small>Softmax · fruit classes</small>
				</div>
			</div>
			""",
			unsafe_allow_html=True,
		)

	st.markdown(
		'<div class="section-heading compact-heading"><h3>Numerical Cross-Validation Analytics</h3>'
		"<p>Five-fold evaluation of the three numerical models; image-model "
		"benchmarks are reported separately.</p></div>",
		unsafe_allow_html=True,
	)
	try:
		cv_metrics, cv_fold_scores = load_numerical_evaluation_artifacts()
	except (OSError, ValueError) as error:
		st.error(f"Could not load numerical evaluation results: {error}")
	else:
		cv_model_metrics = cv_metrics["models"]
		cv_columns = st.columns(3)
		for column, model_name in zip(cv_columns, cv_model_metrics):
			model_metrics = cv_model_metrics[model_name]
			with column:
				st.metric(
					f"{model_name} mean CV accuracy",
					f"{model_metrics['mean_accuracy']:.1%}",
					delta=f"SD ± {model_metrics['standard_deviation_accuracy']:.1%}",
				)

		summary_rows = {
			model_name: {
				"Mean training accuracy": model_metrics["mean_training_accuracy"],
				"Mean validation accuracy": model_metrics["mean_validation_accuracy"],
				"Mean CV accuracy": model_metrics["mean_accuracy"],
				"Accuracy standard deviation": model_metrics[
					"standard_deviation_accuracy"
				],
				"Macro precision": model_metrics["mean_macro_precision"],
				"Macro recall": model_metrics["mean_macro_recall"],
				"Macro F1-score": model_metrics["mean_macro_f1"],
			}
			for model_name, model_metrics in cv_model_metrics.items()
		}
		st.dataframe(
			pd.DataFrame.from_dict(summary_rows, orient="index").style.format(
				"{:.1%}"
			),
			width="stretch",
		)

		st.markdown("#### Fold-by-fold validation accuracy")
		st.image(
			str(NUMERICAL_EVALUATION_DIR / "cross_validation_comparison.png"),
			width="stretch",
		)
		fold_table = cv_fold_scores.pivot(
			index="fold",
			columns="model",
			values="validation_accuracy",
		).sort_index()
		st.dataframe(fold_table.style.format("{:.1%}"), width="stretch")

		st.markdown("#### Numerical feature importance")
		st.caption(
			"Decision Tree uses built-in Gini importance; Gaussian Naive Bayes "
			"and ANN use validation-fold permutation importance. Methods have "
			"different scales, so interpret features within each model."
		)
		st.image(
			str(NUMERICAL_EVALUATION_DIR / "feature_importance.png"),
			width="stretch",
		)

if active_section == "Dataset Explorer":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">EXPLORE</span>'
		"<h2>Fruit Dataset</h2>"
		"<p>Review the source samples, category balance and feature statistics.</p></div>",
		unsafe_allow_html=True,
	)
	dataset_overview = [
		("🧺", "Total samples", len(fruit_model.fruit_data), "Rows in the local dataset"),
		("📐", "Input features", len(fruit_model.FEATURE_COLUMNS), "Measurements per fruit"),
		("🍊", "Fruit categories", len(fruit_model.class_labels), "Prediction classes"),
	]
	dataset_columns = st.columns(3)
	for column, card_data in zip(dataset_columns, dataset_overview):
		with column:
			st.markdown(overview_card(*card_data), unsafe_allow_html=True)

	distribution_column, statistics_column = st.columns([1, 1])
	fruit_counts = fruit_model.fruit_data[
		fruit_model.TARGET_COLUMN
	].value_counts()
	fruit_colors = [
		FRUIT_COLORS.get(fruit.lower(), "#15803D")
		for fruit in fruit_counts.index
	]
	with distribution_column:
		with st.container(border=True):
			st.markdown(
				'<div class="card-heading"><span class="card-heading-icon">◒</span>'
				"<div><strong>Fruit distribution</strong>"
				"<small>Sample counts by category.</small></div></div>",
				unsafe_allow_html=True,
			)
			distribution_figure = plot_bar_chart(
				fruit_counts,
				"Samples by fruit",
				"Samples",
				colors=fruit_colors,
			)
			st.pyplot(distribution_figure, clear_figure=True)
			plt.close(distribution_figure)

	with statistics_column:
		with st.container(border=True):
			st.markdown(
				'<div class="card-heading"><span class="card-heading-icon">∑</span>'
				"<div><strong>Feature statistics</strong>"
				"<small>Descriptive statistics for model inputs.</small></div></div>",
				unsafe_allow_html=True,
			)
			feature_statistics = fruit_model.fruit_data[
				fruit_model.FEATURE_COLUMNS
			].describe().T
			st.dataframe(feature_statistics, width="stretch")

	with st.container(border=True):
		st.markdown(
			'<div class="card-heading"><span class="card-heading-icon">▦</span>'
			"<div><strong>Fruit dataset</strong>"
			"<small>Original dataset values used by the application.</small></div></div>",
			unsafe_allow_html=True,
		)
		st.dataframe(
			fruit_model.fruit_data,
			width="stretch",
			hide_index=True,
		)

if active_section == "Image Recognition":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">RECOGNIZE</span>'
		"<h2>Image Recognition</h2>"
		"<p>Upload or capture a fruit image and classify it with a trained image model.</p></div>",
		unsafe_allow_html=True,
	)
	st.caption(
		"Supports Apple, Banana, Orange, Mango, Lemon, Grape, Strawberry, "
		"Pineapple, Pear, and Kiwi. This model does not detect unsupported fruit "
		"types; softmax scores are not calibrated guarantees of correctness."
	)

	settings_columns = st.columns([1.5, 1])
	with settings_columns[0]:
		selected_image_model = st.selectbox(
			"Image classification model",
			list(IMAGE_MODEL_OPTIONS),
			index=0,
			key="image_model_selection",
		)
	with settings_columns[1]:
		confidence_threshold = st.slider(
			"Low-confidence warning threshold",
			min_value=0.0,
			max_value=1.0,
			value=0.60,
			step=0.05,
			key="image_confidence_threshold",
			help="Warn when the top softmax score is below this value.",
		)

	image_column, result_column = st.columns([1, 1], gap="large")
	with image_column:
		with st.container(border=True):
			st.markdown(
				'<div class="card-heading"><span class="card-heading-icon">▧</span>'
				"<div><strong>Fruit image</strong>"
				"<small>Select a JPG, JPEG, or PNG, or capture a photo.</small></div></div>",
				unsafe_allow_html=True,
			)
			image_source_mode = st.radio(
				"Image source",
				["Upload image", "Camera capture"],
				horizontal=True,
				key="image_source_mode",
			)
			if image_source_mode == "Upload image":
				image_file = st.file_uploader(
					"Choose an image",
					type=["jpg", "jpeg", "png"],
					key="fruit_image_upload",
				)
			else:
				image_file = st.camera_input(
					"Capture a fruit image",
					key="fruit_image_camera",
				)

			image_bytes = image_file.getvalue() if image_file is not None else None
			image_pixels = None
			image_error = None
			image_fingerprint = None
			if image_bytes:
				image_fingerprint = sha256(image_bytes).hexdigest()
				try:
					image_pixels = preprocess_uploaded_image(image_bytes)
				except ValueError as error:
					image_error = str(error)
					st.error(image_error)
				else:
					st.image(
						image_pixels.clip(0, 255).astype("uint8"),
						caption="Validated RGB preview (resized to 128 × 128)",
						width="stretch",
					)

	with result_column:
		with st.container(border=True):
			st.markdown(
				'<div class="card-heading"><span class="card-heading-icon">◎</span>'
				"<div><strong>Prediction</strong>"
				"<small>Results are computed only when you classify the image.</small></div></div>",
				unsafe_allow_html=True,
			)
			classify_image = st.button(
				"Classify Fruit",
				type="primary",
				width="stretch",
				key="classify_uploaded_fruit",
			)
			if classify_image:
				if image_file is None:
					st.error("Upload an image or capture a photo before classifying.")
				elif not image_bytes:
					st.error("The selected image file is empty.")
				elif image_error is not None:
					st.error(image_error)
				elif image_pixels is not None and image_fingerprint is not None:
					classifier = get_image_classifier()
					selected_key = IMAGE_MODEL_OPTIONS[selected_image_model]
					try:
						with st.spinner("Running image classification..."):
							if selected_key == "compare":
								prediction_result = classifier.compare_preprocessed(
									image_pixels,
									low_confidence_threshold=confidence_threshold,
								)
							else:
								prediction_result = classifier.predict_preprocessed(
									image_pixels,
									model_name=selected_key,
									low_confidence_threshold=confidence_threshold,
								).to_dict()
					except FileNotFoundError as error:
						st.error(
							"Required trained model file is missing. Add the trained "
							f"`.keras` model under `models/`. Details: {error}"
						)
					except ValueError as error:
						st.error(f"Could not classify this image: {error}")
					else:
						st.session_state["image_classification_result"] = {
							"image_fingerprint": image_fingerprint,
							"model_selection": selected_image_model,
							"confidence_threshold": confidence_threshold,
							"result": prediction_result,
						}
						image_event_id = uuid4().hex
						if selected_key == "compare":
							for model_key, prediction in prediction_result[
								"predictions"
							].items():
								record_prediction(
									model_name=model_key,
									input_type="image",
									predicted_fruit=prediction["predicted_class"],
									confidence=prediction["confidence"],
									input_digest=image_fingerprint,
									idempotency_key=f"{image_event_id}:{model_key}",
								)
						else:
							record_prediction(
								model_name=selected_key,
								input_type="image",
								predicted_fruit=prediction_result["predicted_class"],
								confidence=prediction_result["confidence"],
								input_digest=image_fingerprint,
								idempotency_key=image_event_id,
							)

			cached_result = st.session_state.get("image_classification_result")
			if (
				cached_result is not None
				and cached_result["image_fingerprint"] == image_fingerprint
				and cached_result["model_selection"] == selected_image_model
				and cached_result["confidence_threshold"] == confidence_threshold
			):
				result = cached_result["result"]
				if selected_image_model == "Compare Both":
					if result["agreement"]:
						st.success("Both models predict the same fruit category.")
					else:
						st.warning("The models disagree. Review both predictions.")
					comparison_columns = st.columns(2)
					for column, model_key, model_title in (
						(comparison_columns[0], "custom_cnn", "Custom CNN"),
						(comparison_columns[1], "mobilenet_v2", "MobileNetV2"),
					):
						with column:
							render_image_prediction(
								result["predictions"][model_key],
								model_title,
							)
				else:
					render_image_prediction(result, selected_image_model)
			elif image_file is None and not classify_image:
				st.info("Choose an image to preview and classify.")

	if (
		cached_result is not None
		and image_fingerprint is not None
		and cached_result["image_fingerprint"] == image_fingerprint
		and cached_result["model_selection"] == selected_image_model
		and cached_result["confidence_threshold"] == confidence_threshold
		and image_pixels is not None
	):
		st.markdown(
			'<div class="section-heading compact-heading"><h3>Explain Prediction</h3>'
			"<p>Grad-CAM highlights image regions associated with the selected class score.</p></div>",
			unsafe_allow_html=True,
		)
		show_explanation = st.checkbox(
			"Show Grad-CAM explanation",
			key="show_gradcam_explanation",
		)
		if show_explanation:
			overlay_opacity = st.slider(
				"Heatmap overlay opacity",
				min_value=0.0,
				max_value=1.0,
				value=0.40,
				step=0.05,
				key="gradcam_overlay_opacity",
			)
			st.caption(
				"Highlighted regions are visual associations in the model's "
				"computation, not a complete causal explanation."
			)
			if st.button(
				"Generate Grad-CAM explanation",
				key="generate_gradcam_explanation",
			):
				classifier = get_image_classifier()
				explainer = get_gradcam_explainer()
				original_rgb = np.asarray(decode_uploaded_rgb(image_bytes))
				prediction_items = (
					cached_result["result"]["predictions"]
					if selected_image_model == "Compare Both"
					else {IMAGE_MODEL_OPTIONS[selected_image_model]: cached_result["result"]}
				)
				explanation_results = {}
				try:
					with st.spinner("Generating Grad-CAM explanation..."):
						for model_key, prediction in prediction_items.items():
							explanation_results[model_key] = explainer.explain(
								image_pixels,
								model_name=model_key,
								class_index=classifier.class_names.index(
									prediction["predicted_class"]
								),
								original_image=original_rgb,
								overlay_opacity=overlay_opacity,
							)
				except (FileNotFoundError, ValueError) as error:
					st.error(f"Could not generate the explanation: {error}")
				else:
					st.session_state["gradcam_explanation_result"] = {
						"image_fingerprint": image_fingerprint,
						"model_selection": selected_image_model,
						"predictions": explanation_results,
					}

			explanation_state = st.session_state.get("gradcam_explanation_result")
			if (
				explanation_state is not None
				and explanation_state["image_fingerprint"] == image_fingerprint
				and explanation_state["model_selection"] == selected_image_model
			):
				explanation_results = explanation_state["predictions"]
				original_rgb = np.asarray(decode_uploaded_rgb(image_bytes))
				st.markdown("#### Original uploaded image")
				st.image(original_rgb, width="stretch")
				if selected_image_model == "Compare Both":
					explanation_columns = st.columns(2, gap="large")
					for column, model_key, model_title in (
						(explanation_columns[0], "custom_cnn", "Custom CNN"),
						(explanation_columns[1], "mobilenet_v2", "MobileNetV2"),
					):
						explanation = explanation_results[model_key]
						overlay = blend_heatmap_overlay(
							original_rgb,
							explanation.colored_heatmap,
							overlay_opacity,
						)
						with column:
							st.markdown(
								f"#### {model_title}: {explanation.predicted_class} "
								f"({explanation.confidence:.1%})"
							)
							st.image(
								overlay,
								caption=(
									f"Grad-CAM overlay · {explanation.latency_ms:.1f} ms · "
									f"conv {explanation.target_layer_name} · "
									f"features {explanation.activation_layer_name}"
								),
								width="stretch",
							)
							if not np.any(explanation.heatmap):
								st.warning("This class produced no positive Grad-CAM signal.")
							with st.expander(f"{model_title} heatmap"):
								st.image(
									explanation.colored_heatmap,
									caption="Colored Grad-CAM heatmap",
									width="stretch",
								)
							st.download_button(
								f"Download {model_title} overlay",
								data=image_png_bytes(overlay),
								file_name=f"{model_key}_gradcam_overlay.png",
								mime="image/png",
								key=f"download_gradcam_{model_key}",
							)
				else:
					model_key = IMAGE_MODEL_OPTIONS[selected_image_model]
					explanation = explanation_results[model_key]
					overlay = blend_heatmap_overlay(
						original_rgb,
						explanation.colored_heatmap,
						overlay_opacity,
					)
					st.markdown(
						f"**Prediction:** {explanation.predicted_class} "
						f"({explanation.confidence:.1%}) · **Model:** {selected_image_model}"
					)
					explanation_columns = st.columns(2, gap="large")
					with explanation_columns[0]:
						st.image(
							explanation.colored_heatmap,
							caption="Grad-CAM heatmap",
							width="stretch",
						)
					with explanation_columns[1]:
						st.image(
							overlay,
							caption=(
								f"Overlay · {explanation.latency_ms:.1f} ms · "
								f"conv {explanation.target_layer_name} · "
								f"features {explanation.activation_layer_name}"
							),
							width="stretch",
						)
					if not np.any(explanation.heatmap):
						st.warning("This class produced no positive Grad-CAM signal.")
					st.download_button(
						"Download heatmap overlay",
						data=image_png_bytes(overlay),
						file_name=f"{model_key}_gradcam_overlay.png",
						mime="image/png",
						key="download_gradcam_overlay",
					)

if active_section == "Batch Prediction":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">BATCH</span>'
		"<h2>Batch Image Prediction</h2>"
		"<p>Classify multiple images independently with one trained image model.</p></div>",
		unsafe_allow_html=True,
	)
	batch_model_label = st.selectbox(
		"Batch classification model",
		["Custom CNN", "MobileNetV2"],
		key="batch_model_selection",
	)
	batch_files = st.file_uploader(
		"Choose multiple fruit images",
		type=["jpg", "jpeg", "png"],
		accept_multiple_files=True,
		key="batch_image_upload",
	)
	if st.button(
		"Classify Batch",
		type="primary",
		key="classify_image_batch",
	):
		if not batch_files:
			st.error("Choose at least one image to classify.")
		else:
			batch_model_key = IMAGE_MODEL_OPTIONS[batch_model_label]
			try:
				with st.spinner("Classifying batch images..."):
					batch_result = classify_batch(
						batch_files,
						model_name=batch_model_key,
						classifier=get_image_classifier(),
					)
			except FileNotFoundError as error:
				st.error(f"Required trained model file is missing: {error}")
			except ValueError as error:
				st.error(f"Could not classify this batch: {error}")
			else:
				batch_event_id = uuid4().hex
				for row_index, row in batch_result["results"].iterrows():
					if row["status"] != "success":
						continue
					record_prediction(
						model_name=batch_model_key,
						input_type="batch_image",
						predicted_fruit=row["predicted_fruit"],
						confidence=row["confidence"],
						input_digest=row["input_digest"],
						idempotency_key=f"{batch_event_id}:{row_index}",
					)
				st.session_state["batch_prediction_result"] = {
					"event_id": batch_event_id,
					"result": batch_result,
				}

	batch_state = st.session_state.get("batch_prediction_result")
	if batch_state is not None:
		batch_result = batch_state["result"]
		batch_columns = st.columns(4)
		batch_columns[0].metric("Images processed", batch_result["total_images"])
		batch_columns[1].metric("Successful", batch_result["successful_images"])
		batch_columns[2].metric("Invalid / failed", batch_result["failed_images"])
		batch_columns[3].metric(
			"Total processing time",
			f"{batch_result['processing_time_seconds']:.2f} s",
		)
		st.dataframe(batch_result["results"], width="stretch", hide_index=True)
		if batch_result["category_distribution"]:
			st.markdown("#### Predicted fruit category distribution")
			st.bar_chart(
				pd.Series(
					batch_result["category_distribution"],
					name="Images",
				),
			)
		st.download_button(
			"Download batch results CSV",
			data=batch_results_csv(batch_result["results"]),
			file_name="fruitsort_batch_predictions.csv",
			mime="text/csv",
			key="download_batch_results",
		)

if active_section == "Prediction History":
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">HISTORY</span>'
		"<h2>Prediction History</h2>"
		"<p>Review saved numerical, single-image, and batch-image predictions.</p></div>",
		unsafe_allow_html=True,
	)
	history_models, history_fruits = list_filter_values()
	filter_columns = st.columns(4)
	with filter_columns[0]:
		history_start = st.date_input(
			"From date",
			value=None,
			key="history_start_date",
		)
	with filter_columns[1]:
		history_end = st.date_input(
			"To date",
			value=None,
			key="history_end_date",
		)
	with filter_columns[2]:
		selected_history_models = st.multiselect(
			"Model",
			history_models,
			key="history_model_filter",
		)
	with filter_columns[3]:
		selected_history_fruits = st.multiselect(
			"Predicted fruit",
			history_fruits,
			key="history_fruit_filter",
		)

	history_frame = get_history(
		start_date=history_start.isoformat() if history_start else None,
		end_date=history_end.isoformat() if history_end else None,
		model_names=selected_history_models,
		fruit_names=selected_history_fruits,
	)
	if history_frame.empty:
		st.info("No prediction history matches these filters.")
	else:
		st.dataframe(history_frame, width="stretch", hide_index=True)
		st.download_button(
			"Download history CSV",
			data=history_frame.to_csv(index=False).encode("utf-8"),
			file_name="fruitsort_prediction_history.csv",
			mime="text/csv",
			key="download_prediction_history",
		)

	st.divider()
	confirm_clear_history = st.checkbox(
		"Confirm permanent deletion of all prediction history",
		key="confirm_clear_history",
	)
	if st.button(
		"Clear History",
		disabled=not confirm_clear_history,
		key="clear_prediction_history",
	):
		deleted_count = clear_history()
		st.success(f"Cleared {deleted_count} prediction history entries.")
		st.rerun()
