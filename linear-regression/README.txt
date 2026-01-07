Machine Learning Pipeline – Student Performance Prediction
-----------------------------------------------------------

This project implements a complete machine learning pipeline to predict student performance based on various input features such as study hours, previous scores, extracurricular activities,
sleep hours, and practice with sample question papers.

Only one external library (matplotlib) is required, and it is used inside the evaluator for visualization of model performance.

-----------------------------------------------------------
📁 FILE STRUCTURE
-----------------------------------------------------------

main.py                 → The central controller of the ML pipeline
data_loader.py          → Handles CSV loading, type conversion, and dataset splitting
preprocessor.py         → Scales, encodes, and prepares input data (min-max / z-score)
model.py                → Contains model training functions (Closed-form & Gradient Descent)
evaluator.py            → Evaluates performance (MSE, R²), plots, and tunes hyperparameters
predictor.py            → Applies trained models to predict on new data

-----------------------------------------------------------
⚙️ HOW IT WORKS
-----------------------------------------------------------

1. **Data Loading**
   - The CSV file ("Student_Performance.csv") is read and converted into numeric form.
   - Categorical features are encoded; numeric features are scaled using either:
     - Min-Max scaling, or
     - Z-Score normalization.

2. **Preprocessing**
   - A bias column is added.
   - Data is split into:
       • 70% training
       • 15% validation
       • 15% testing
   - Analyze_feature_correlations finds the best feature for use in Uni-variate Models

3. **Model Training**
   - Two regression methods are supported:
       • Closed-form Linear Regression
       • Gradient Descent (with optional adaptive learning rate)
   - You can choose to use a single feature or all features.

4. **Hyperparameter Tuning**
   - The regularization parameter λ (lambda) is tuned using the **validation set**.
   - Best λ is selected separately for Closed-form and Gradient Descent models.
   - This ensures that model generalization is optimized before testing.

5. **Adaptive Learning Rate**
   - When enabled, the learning rate (LR) reduces by a factor of 0.8 upon overshoot (when gradient sign changes), improving convergence and reducing oscillations.
   - The same model without adaptive learning rate is not converging but when adaptive learning rate is enabled, it is showing convergence.

6. **Evaluation and Testing**
   - The **test set** (unseen data) is used for final performance evaluation. 
   - Note validation set was used for Hyperparameter Tuning.
   - MSE (Mean Squared Error) and R² (Coefficient of Determination) are computed.
   - Convergence history (MSE & R² per epoch) is plotted when enabled.

7. **Prediction**
   - New samples are preprocessed using the same scaling and encoding rules.
   - Predictions are rescaled to the original target range for interpretation.

-----------------------------------------------------------
📊 OUTPUT FILES
-----------------------------------------------------------

After running `main.py`, results for each configuration are saved as text files:
   • Single Feature Min-Max Model (Only Lambda Tuning).txt
   • Single Feature Z-Score Model (Adaptive LR and Lambda Tuning).txt
   • ...
Each file logs key outputs: best λ, model weights, and predictions.
Detail information and interpretations will be printed in terminal in addition to log outputs.

-----------------------------------------------------------
🚀 RUNNING THE CODE
-----------------------------------------------------------

To execute the entire experiment suite and generate result logs:

    python main.py

This will:
  - Run 8 configurations (Min-Max/Z-Score × Single/Multi feature × With/Without Adaptive LR)
  - Display performance plots
  - Save outputs into corresponding `.txt` files

Working of Code:

    main(
	csv_path='Student_Performance.csv',	# Data Path
	return_output=False, 			# Flag to Save Log txt files (True)
	scaling = 'minmax', 			# Scaling Options (minmax or zscore)
	single_feature= True, 			# Flag for Univariate (True) or Multivariate (False) cases
	show_plots=True, 			# Flag to Show Plots (True)
	adaptive_lr=False, 			# Flag to use adaptive learning rate (True) 
	save_plots_prefix="test"		# Flag to Save Plots ("Need String values")
	):


-----------------------------------------------------------
✅ SUMMARY
-----------------------------------------------------------

This modular pipeline demonstrates:
  - Data preprocessing and feature scaling
  - Model training via Closed-form and Gradient Descent
  - Hyperparameter tuning using validation sets
  - Testing for final model generalization
  - Optional adaptive learning rate control

