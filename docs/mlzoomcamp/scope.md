# Capstone Project Scope

The capstone project applies the full machine learning workflow covered across the course to a self-selected problem and dataset: framing the problem, preparing and exploring the data, training and tuning multiple models with appropriate evaluation metrics, exporting inference into scripts, and packaging the model behind a containerized web service with Docker (with optional cloud deployment).

See `DELIVERABLES.md` for required artifacts and `RUBRIC.md` for grading criteria.

## Course Context & Module Span

The modules below define the core methods, modeling families, evaluation practices, and deployment patterns that inform the capstone:

### Module 1: Introduction to Machine Learning

Core concepts of machine learning, when to apply it, and how to structure a project with the CRISP-DM framework.

Topics covered:

- Comparing machine learning systems with rule-based systems.
- Foundations of supervised learning.
- Organizing a machine learning project with CRISP-DM.
- Basic model-selection process.
- Setting up the development environment.

Outcome: a structured approach to framing machine learning problems and starting a reproducible project.

### Module 2: Machine Learning for Regression

Foundations of regression demonstrated through a car-price prediction model.

Topics covered:

- Exploring and preparing a real dataset.
- Implementing linear regression from scratch and with scikit-learn.
- Creating and selecting useful features.
- Applying regularization.
- Validating and comparing regression models.

Outcome: a regression model built through a repeatable process from exploratory analysis to validation.

### Module 3: Machine Learning for Classification

Binary classification demonstrated through a customer-churn prediction system with logistic regression.

Topics covered:

- Training and using logistic regression models.
- Encoding categorical variables.
- Measuring and interpreting feature importance.
- Selecting useful features.
- Interpreting model predictions.

Outcome: a classification model that estimates customer-churn risk from structured data.

### Module 4: Evaluation Metrics for Classification

Evaluating classification systems and selecting metrics suited to the problem.

Topics covered:

- Accuracy, precision, recall, and F1 score.
- Building and interpreting confusion matrices.
- ROC curves and AUC.
- Validating models with cross-validation.
- Evaluating models under class imbalance.

Outcome: an evaluation workflow supporting informed model selection and reliable performance reporting.

### Module 5: Deploying Machine Learning Models

Turning a trained model into a web service accessible to other applications.

Topics covered:

- Serializing trained models.
- Exposing predictions through a FastAPI service.
- Packaging the service with Docker.
- Deploying the service to a cloud platform.

Outcome: a containerized prediction service available through an API.

### Module 6: Decision Trees and Ensemble Learning

Training tree-based models and combining them into ensemble systems.

Topics covered:

- Training and interpreting decision trees.
- Building random forest models.
- Gradient boosting with XGBoost.
- Tuning model hyperparameters.
- Analyzing feature importance.

Outcome: a tuned tree-based model selected through systematic evaluation.

### Module 8: Neural Networks and Deep Learning

Foundations of neural networks and deep learning applied to image problems.

Topics covered:

- Core components of a neural network.
- Working with PyTorch, TensorFlow, and Keras.
- Training convolutional neural networks.
- Applying transfer learning.
- Improving and optimizing model performance.

Outcome: an image-classification model trained and evaluated with a modern deep learning framework.

### Module 9: Serverless Deep Learning

Deploying machine learning and deep learning models with serverless infrastructure.

Topics covered:

- Understanding the serverless deployment model.
- Deploying scikit-learn models with AWS Lambda.
- Deploying TensorFlow and PyTorch models with AWS Lambda.
- Exposing Lambda functions through API Gateway.

Outcome: a prediction endpoint deployed without managing a persistent application server.

### Module 10: Kubernetes and TensorFlow Serving

Serving and scaling machine learning models with Kubernetes and TensorFlow Serving.

Topics covered:

- Core Kubernetes concepts used in model deployment.
- Serving models with TensorFlow Serving.
- Deploying model-serving components to Kubernetes.
- Scaling services and distributing traffic.

Outcome: a scalable model-serving setup running on Kubernetes.