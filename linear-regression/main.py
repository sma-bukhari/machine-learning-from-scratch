# Only dependency: matplotlib (used inside evaluator)

from data_loader import load_csv, convert_column_types, split_dataset, split_X_y
from preprocessor import preprocess_sample, preprocess_pipeline, analyze_feature_correlations
from model import fit_closed_form, fit_gradient_descent
from evaluator import evaluate_model, compute_mse_history,compute_r2_history, tune_lambda
from predictor import rescale_predictions, predict


def main(csv_path='Student_Performance.csv', return_output=False, scaling = 'minmax', single_feature= True, show_plots=True, adaptive_lr=False, save_plots_prefix=None):
    """
    Orchestrate the ML pipeline:
    1. Load and preprocess data
    2. Analyze feature correlations
    3. Train simple and multi-feature models
    4. Evaluate and compare results
    5. Test predictions on new samples
    """
    output = []
    def log(*args):
        text = " ".join(str(a) for a in args)
        print(text)  # still prints normally
        output.append(text)
    # Load CSV file
    try:
        rows = load_csv(csv_path, delimiter=',', skip_header=True)
    except FileNotFoundError:
        log("CSV file not found:", csv_path)
        return
    except Exception as e:
        log("Failed to load CSV '{}': {}".format(csv_path, e))
        return

    if not rows:
        log("No rows loaded from CSV.")
        return

    # Convert column types (strings to ints/floats where appropriate)
    converted = convert_column_types(rows)
    
    #  Preprocessor File
    # Add bias column to scaled data
    with_bias, cat_maps, encoded_rows, total_numeric_indices = preprocess_pipeline(converted, scaling=scaling)
    # Split data into train/validation/test sets
    train_rows, val_rows, test_rows = split_dataset(with_bias, train_frac=0.7, val_frac=0.15, test_frac=0.15)

    # Separate features (X) and labels (y)
    X_train_raw, y_train_raw = split_X_y(train_rows)
    X_val_raw, y_val_raw     = split_X_y(val_rows)
    X_test_raw, y_test_raw   = split_X_y(test_rows)

    # Feature names for analysis
    feature_names = ['bias', 'hours_studied', 'previous_scores', 'extracurricular_activities', 'sleep_hours', 'sample_question_papers']

    # Model Training and Evaluation
    lambda_values =  [1e-6, 1e-4, 1e-3, 1e-2, 1e-1,0,1e1,1e2]

    # Prepare data based on single_feature flag
    if single_feature:
        X_train = [[r[0], r[2]] for r in X_train_raw]     # Select only specific feature
        y_train = [float(v) for v in y_train_raw]
        X_val = [[r[0], r[2]] for r in X_val_raw]         # Select only specific feature
        y_val = [float(v) for v in y_val_raw]
        X_test = [[r[0], r[2]] for r in X_test_raw]       # Select only specific feature
        y_test = [float(v) for v in y_test_raw]
    else:
        X_train = [r[:] for r in X_train_raw]     # Select only specific feature
        y_train = [float(v) for v in y_train_raw]
        X_val = [r[:] for r in X_val_raw]         # Select only specific feature
        y_val = [float(v) for v in y_val_raw]
        X_test = [r[:] for r in X_test_raw]       # Select only specific feature
        y_test = [float(v) for v in y_test_raw]
        analyze_feature_correlations(X_train, y_train, feature_names=feature_names)

    # Find best lambda using validation set for closed-form solution
    best_lambda_cf, cf_results = tune_lambda(X_train, y_train, X_val, y_val, lambda_values, fit_closed_form)
    log("Best lambda from Validation (closed-form):", best_lambda_cf)

    # Train final closed-form model on train set with best lambda
    w_closed = fit_closed_form(X_train, y_train, l2_lambda=best_lambda_cf, regularize_bias=False)
    log("Closed-form weights:", w_closed)
    # Closed-form Predictions on test set
    y_test_pred_closed = predict(X_test, w_closed)

    log("==== Test results closed form ====")
    if single_feature:
        evaluate_model(y_test,y_test_pred_closed,w_closed, feature_names=feature_names[0:3:2], show_plots=show_plots, save_plots_prefix=save_plots_prefix +" Closed Form")
        Lr = 1            # initial learning rate
    else:
        evaluate_model(y_test,y_test_pred_closed,w_closed, feature_names=feature_names, show_plots=show_plots, save_plots_prefix=save_plots_prefix +" Closed Form")
        Lr = 0.9              # initial learning rate
     
    min_Lr = 1e-6         # minimum allowed learning rate
    factor = 0.8          # reduce factor if overshoot detected
    tolerance = 1e-15

    # Gradient Descent Model
    best_lambda_gd, gd_results = tune_lambda(X_train, y_train, X_val, y_val, lambda_values, fit_gradient_descent,
                                             lr=Lr, epochs=1000, init_method='random', seed=42, verbose=False,
                                             track_history=False, adaptive_lr=adaptive_lr, min_lr=min_Lr,
                                             lr_reduce_factor=factor, tolerance=tolerance)
    log("Best lambda from Validation (gradient descent):", best_lambda_gd)
    # Train final GD model on combined train with best lambda
    w_gd, w_history = fit_gradient_descent(X_train, y_train, lr=Lr, epochs=20000, l2_lambda=best_lambda_gd, init_method='random', seed=42, verbose=True, track_history = True, adaptive_lr=adaptive_lr, min_lr=min_Lr, lr_reduce_factor=factor, tolerance= tolerance)
    log("Gradient Descent weights:", w_gd)
    # GD Predictions on test set
    y_test_pred_gd = predict(X_test, w_gd)

    # Compute MSE and R2 history 
    mse_hist = compute_mse_history(X_test, y_test, w_history)
    r2_hist = compute_r2_history(X_test, y_test, w_history)

    log("==== Test results gradient descent ====")
    if single_feature:
        evaluate_model(y_test,y_test_pred_gd,w_gd, feature_names=feature_names[0:3:2], show_plots=show_plots, save_plots_prefix=save_plots_prefix + " Gradient Descent",mse_history=mse_hist, r2s_history = r2_hist)
    else:
        evaluate_model(y_test,y_test_pred_gd,w_gd, feature_names=feature_names, show_plots=show_plots, save_plots_prefix=save_plots_prefix + " Gradient Descent",mse_history=mse_hist, r2s_history = r2_hist)

    # Predictions on new sample
    log("\n=== SAMPLE PREDICTIONS ===")
    if single_feature:
        sample_single = [[85],[90]]  # previous_scores 
        
    else:
        sample_single = [[7, 85, 'No', 8, 5],
                         [10, 90, 'Yes', 7, 8]
                         
                ]  # full feature set
        
    
    # Preprocessor File
    log("Preprocessing sample:", sample_single)
    x_standardized_sample, param1, param2 = preprocess_sample(sample_single, encoded_rows, total_numeric_indices, scaling=scaling, single_feature=single_feature)
    # Predict using both models
    preds_closed_standardized = predict(x_standardized_sample, w_closed)
    preds_gd_standardized = predict(x_standardized_sample, w_gd)
    # Rescale predictions back to original target scale
    pred_closed_original = rescale_predictions(preds_closed_standardized, scaling, param1, param2)
    pred_gd_original = rescale_predictions(preds_gd_standardized, scaling, param1, param2)
    log("Predictions rescaled to original target scale Closed Form:", pred_closed_original)
    log("Predictions rescaled to original target scale GD:", pred_gd_original)
    

    log("\nPipeline complete.")

    if return_output:
        return "\n".join(output)




def run_and_save(show_plots=False, return_output=False):
    # Define different configurations to run
    configs = [
        ("Single Feature Min-Max Model (Only Lambda Tuning)", dict(scaling='minmax', single_feature=True, adaptive_lr=False)),
        ("Single Feature Z-Score Model (Only Lambda Tuning)", dict(scaling='zscore', single_feature=True, adaptive_lr=False)),
        ("Single Feature Min-Max Model (Adaptive LR and Lambda Tuning)", dict(scaling='minmax', single_feature=True, adaptive_lr=True)),
        ("Single Feature Z-Score Model (Adaptive LR and Lambda Tuning)", dict(scaling='zscore', single_feature=True, adaptive_lr=True)),
        ("Multi Feature Min-Max Model (Only Lambda Tuning)", dict(scaling='minmax', single_feature=False, adaptive_lr=False)),
        ("Multi Feature Z-Score Model (Only Lambda Tuning)", dict(scaling='zscore', single_feature=False, adaptive_lr=False)),
        ("Multi Feature Min-Max Model (Adaptive LR and Lambda Tuning)", dict(scaling='minmax', single_feature=False, adaptive_lr=True)),
        ("Multi Feature Z-Score Model (Adaptive LR and Lambda Tuning)", dict(scaling='zscore', single_feature=False, adaptive_lr=True)),
    ]

    for title, kwargs in configs:
        filename = title + ".txt"
        # run main and request its output logs
        result = main(return_output=return_output, show_plots=show_plots, save_plots_prefix=title, **kwargs)

        # If result is None (shouldn't be if return_output=True), coerce to empty string
        if result is None:
            result = ""

        with open(filename, "w") as f:
            f.write("=" * 80 + "\n")
            f.write(title + "\n")
            f.write("=" * 80 + "\n")
            if result:
                f.write(result + "\n")
            else:
                f.write("(no logged output)\n")
            f.write("\n\n")



if __name__ == '__main__':
    # Run all configurations and save outputs
    run_and_save(show_plots=True, return_output=True)

    # Test Single Run
    # main(csv_path='Student_Performance.csv', return_output=False, scaling = 'minmax', single_feature= True, show_plots=False, adaptive_lr=False, save_plots_prefix="")
