from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import streamlit as st

import model as fruit_model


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
			<div class="hero-eyebrow">MACHINE LEARNING DASHBOARD</div>
			<h1>FruitSort AI</h1>
			<p class="hero-subtitle">Intelligent Fruit Classification System</p>
			<p class="hero-description">
				Explore fruit predictions with Gaussian Naive Bayes, Decision Tree,
				and Artificial Neural Network models.
			</p>
		</div>
		<div class="hero-badge"><span>4</span> fruit classes <i>·</i> <span>3</span> ML models</div>
	</section>
	""",
	unsafe_allow_html=True,
)

highest_accuracy = fruit_model.evaluation_metrics["Testing accuracy"].max()
overview_items = [
	(
		"🧠",
		"Machine learning models",
		len(fruit_model.evaluation_metrics),
		"Algorithms ready to compare",
	),
	(
		"🏆",
		"Highest testing accuracy",
		f"{highest_accuracy:.1%}",
		"Measured on the shared test set",
	),
]
overview_columns = st.columns(2)
for column, card_data in zip(overview_columns, overview_items):
	with column:
		st.markdown(overview_card(*card_data), unsafe_allow_html=True)

with st.sidebar:
	st.markdown(
		"""
		<div class="sidebar-brand">
			<div class="sidebar-brand-icon">🍎</div>
			<div><strong>FruitSort AI</strong><small>Fruit classification dashboard</small></div>
		</div>
		""",
		unsafe_allow_html=True,
	)
	st.markdown(
		"Classify a fruit from its physical measurements and compare three "
		"beginner-friendly machine learning models."
	)
	st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
	st.markdown("#### Supported fruits")
	st.markdown("🍎 Apple&nbsp;&nbsp; 🍊 Orange<br>🍋 Lemon&nbsp;&nbsp; 🍊 Mandarin", unsafe_allow_html=True)
	st.markdown("#### Available algorithms")
	st.markdown(
		"• Gaussian Naive Bayes<br>• Decision Tree<br>"
		"• Artificial Neural Network (ANN)",
		unsafe_allow_html=True,
	)
	st.caption("The ANN uses StandardScaler in its model pipeline.")
	st.markdown("#### Technology")
	st.markdown("Python · Pandas · Scikit-learn<br>Matplotlib · Streamlit", unsafe_allow_html=True)
	st.markdown(
		'<div class="sidebar-notice"><strong>Academic demonstration</strong>'
		"<br>Predictions are estimates from a small teaching dataset.</div>",
		unsafe_allow_html=True,
	)

prediction_tab, comparison_tab, dataset_tab = st.tabs(
	["🍎  Fruit Prediction", "📊  Model Comparison", "🗂️  Dataset"]
)

with prediction_tab:
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">PREDICT</span>'
		"<h2>Fruit Prediction</h2>"
		"<p>Enter four measurements and choose the model for classification.</p></div>",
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

with comparison_tab:
	st.markdown(
		'<div class="section-heading"><span class="section-kicker">EVALUATE</span>'
		"<h2>Model Comparison</h2>"
		"<p>Compare the three models using the same stratified test set.</p></div>",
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

with dataset_tab:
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
