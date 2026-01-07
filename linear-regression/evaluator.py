import matplotlib.pyplot as plt
from model import matvec
from predictor import predict



def _check_lengths(y_true, y_pred):
    if y_true is None or y_pred is None:
        raise ValueError('y_true and y_pred must not be None')
    if len(y_true) != len(y_pred):
        raise ValueError('y_true and y_pred must have the same length')


def mse(y_true, y_pred):
    """Compute Mean Squared Error manually using loops.

    Returns float MSE. If lists are empty returns 0.0.
    """
    _check_lengths(y_true, y_pred)
    n = len(y_true)
    if n == 0:
        return 0.0
    s = 0.0
    for i in range(n):
        diff = float(y_true[i]) - float(y_pred[i])
        s += diff * diff
    return s / n


def r_squared(y_true, y_pred):
    """Compute coefficient of determination (R^2) manually.

    Handles edge case where variance of y_true is zero by returning 0.0.
    """
    _check_lengths(y_true, y_pred)
    n = len(y_true)
    if n == 0:
        return 0.0
    # compute mean of y_true using sum/len
    mean_y = 0.0
    for v in y_true:
        mean_y += float(v)
    mean_y = mean_y / n

    ss_res = 0.0
    ss_tot = 0.0
    for i in range(n):
        yt = float(y_true[i])
        yp = float(y_pred[i])
        diff_res = yt - yp
        diff_tot = yt - mean_y
        ss_res += diff_res * diff_res
        ss_tot += diff_tot * diff_tot

    if ss_tot == 0.0:
        # no variance in true values; R^2 undefined/zero in this implementation
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def print_weights(weights, feature_names=None, negligible_threshold=1e-8):
    """Print model weights with simple interpretations.

    - If feature_names provided, use them; otherwise name features x0, x1, ...
    - Treat index 0 as bias/intercept (if present) and print separately.
    - Mark very small weights as negligible.
    """
    if weights is None:
        print('No weights to print (weights is None)')
        return
    n = len(weights)
    # build names
    names = []
    if feature_names is None:
        for i in range(n):
            if i == 0:
                names.append('bias')
            else:
                names.append('x{}'.format(i))
    else:
        # copy provided names but pad if shorter
        for i in range(n):
            if i < len(feature_names):
                names.append(str(feature_names[i]))
            else:
                names.append('x{}'.format(i))

    print('Model weights (index: name = value):')
    for i in range(n):
        w = float(weights[i])
        name = names[i]
        if abs(w) <= negligible_threshold:
            tag = ' (negligible)'
        else:
            tag = ''
        # interpretation
        if i == 0:
            interp = 'Intercept'  # bias
        else:
            if w > 0:
                interp = 'Positive effect: increase {} increases prediction'.format(name)
            elif w < 0:
                interp = 'Negative effect: increase {} decreases prediction'.format(name)
            else:
                interp = 'No linear effect detected'
        print('  {}: {} = {:.6g}{}  -- {}'.format(i, name, w, tag, interp))


def plot_actual_vs_predicted(y_true, y_pred, title='Actual vs Predicted',
                             xlabel='Actual', ylabel='Predicted',
                             figsize=(6, 6), save_path=None, show=True):
    """Scatter plot of actual vs predicted values with y=x reference line.

    Annotates plot with MSE and R^2 (computed using the manual functions above).
    If save_path is provided, the plot is saved to that path. If show is True,
    plt.show() is called (useful during interactive runs).
    """
    _check_lengths(y_true, y_pred)
    n = len(y_true)
    if n == 0:
        print('No data to plot (empty lists)')
        return

    # compute stats
    val_mse = mse(y_true, y_pred)
    val_r2 = r_squared(y_true, y_pred)

    # determine plotting range (min,max) using loops
    all_vals = []
    for v in y_true:
        all_vals.append(float(v))
    for v in y_pred:
        all_vals.append(float(v))
    minv = all_vals[0]
    maxv = all_vals[0]
    for v in all_vals:
        if v < minv:
            minv = v
        if v > maxv:
            maxv = v
    # add a tiny margin
    span = maxv - minv
    if span == 0.0:
        # degenerate case: all values equal
        min_plot = minv - 1.0
        max_plot = maxv + 1.0
    else:
        min_plot = minv - 0.05 * span
        max_plot = maxv + 0.05 * span

    plt.figure(figsize=figsize)
    # scatter
    plt.scatter(y_true, y_pred)
    # reference line y=x
    xs = [min_plot, max_plot]
    ys = [min_plot, max_plot]
    plt.plot(xs, ys, linestyle='--', linewidth=1)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title('{}\nMSE={:.6g}, R^2={:.6g}'.format(title, val_mse, val_r2))
    plt.xlim(min_plot, max_plot)
    plt.ylim(min_plot, max_plot)
    plt.grid(True)

    if save_path is not None:
        try:
            plt.savefig(save_path, bbox_inches='tight')
            print('Saved plot to', save_path)
        except Exception as e:
            print('Failed to save plot to', save_path, '->', e)
    if show:
        plt.show()
    plt.close()


def plot_metric_over_iterations(values, metric_name='Metric', title=None,
                                xlabel='Iteration', ylabel=None,
                                figsize=(8, 4), save_path=None, show=True,
                                non_negative=True):
    """
    Plot a generic metric vs iteration number.

    - values: single numeric value or list/tuple of numeric values (one per epoch / logging point)
    - metric_name: string used in title/annotation (e.g. 'MSE', 'R^2', 'Loss')
    - non_negative: if True, warn about negative values (useful for MSE). If False, skip that check (useful for R^2).
    """
    # Accept scalar numeric input by wrapping it into a list
    if values is None:
        print('No {} history to plot'.format(metric_name))
        return

    # If the user passed a single numeric value, wrap it into a list
    if not isinstance(values, (list, tuple)):
        # treat strings specially: don't treat as iterable of characters
        if isinstance(values, str):
            print('Invalid input: string provided for {} history'.format(metric_name))
            return
        values = [values]

    if len(values) == 0:
        print('No {} history to plot'.format(metric_name))
        return

    # validate and coerce into floats
    clean = []
    for i, v in enumerate(values):
        try:
            fv = float(v)
        except Exception:
            print('Warning: non-numeric {} at index {} -> treating as 0.0'.format(metric_name, i))
            fv = 0.0
        clean.append(fv)

    # warn if negative values when metric is expected non-negative
    if non_negative:
        has_negative = False
        for v in clean:
            if v < 0.0:
                has_negative = True
                break
        if has_negative:
            print('Warning: negative {} values encountered. Check your computations or numerical stability.'.format(metric_name))

    iters = list(range(1, len(clean) + 1))

    plt.figure(figsize=figsize)
    plt.plot(iters, clean, marker='o', linewidth=1)
    plt.xlabel(xlabel)
    plt.ylabel(metric_name if ylabel is None else ylabel)

    if title is None:
        plt.title('{} over Iterations'.format(metric_name))
    else:
        plt.title(title)
    plt.grid(True)

    final_val = clean[-1]
    try:
        text = 'Final {}={:.6g}'.format(metric_name, final_val)
    except Exception:
        text = 'Final {}={}'.format(metric_name, final_val)

    # annotate - place annotation near the last point (works even for single point)
    plt.annotate(text, xy=(iters[-1], clean[-1]),
                 xytext=(max(1, iters[-1] - len(clean)//4), clean[-1]),
                 arrowprops=dict(arrowstyle='->', lw=0.8))

    if save_path is not None:
        try:
            plt.savefig(save_path, bbox_inches='tight')
            print('Saved {} plot to {}'.format(metric_name, save_path))
        except Exception as e:
            print('Failed to save {} plot to {} -> {}'.format(metric_name, save_path, e))
    if show:
        plt.show()
    plt.close()


def plot_mse_over_iterations(mses, title='MSE over Iterations', xlabel='Iteration', ylabel='MSE',
                             figsize=(8, 4), save_path=None, show=True):
    """Backward-compatible wrapper for plotting MSE history (MSE is non-negative)."""
    plot_metric_over_iterations(mses, metric_name='MSE', title=title,
                                xlabel=xlabel, ylabel=ylabel,
                                figsize=figsize, save_path=save_path, show=show,
                                non_negative=True)


def plot_r2_over_iterations(r2s, title='R^2 over Iterations', xlabel='Iteration', ylabel='R^2',
                            figsize=(8, 4), save_path=None, show=True):
    """Backward-compatible wrapper for plotting R^2 history (R^2 can be negative)."""
    plot_metric_over_iterations(r2s, metric_name='R^2', title=title,
                                xlabel=xlabel, ylabel=ylabel,
                                figsize=figsize, save_path=save_path, show=show,
                                non_negative=False)


def evaluate_model(y_true, y_pred, weights=None, feature_names=None, show_plots=True,
                   save_plots_prefix=None, mse_history=None, r2s_history = None):
    """Convenience wrapper: compute metrics, print weights, and produce plots.

    - save_plots_prefix: if provided, plots are saved as <prefix>_actual_vs_pred.png and <prefix>_mse.png
    - mse_history: optional list of MSE values to plot (over epochs)
    - r2s_history: optional list of R2 values to plot (over epochs)
    """
    _check_lengths(y_true, y_pred)
    val_mse = mse(y_true, y_pred)
    val_r2 = r_squared(y_true, y_pred)
    print('Evaluation results:')
    print('  Samples:', len(y_true))
    print('  MSE: {:.8g}'.format(val_mse))
    print('  R^2: {:.8g}'.format(val_r2))
    # print weights
    print_weights(weights, feature_names)

    # plotting
    if show_plots:
        save1 = None
        save2 = None
        save3 = None
        if save_plots_prefix is not None:
            save1 = str(save_plots_prefix) + '_actual_vs_pred.png'
            save2 = str(save_plots_prefix) + '_mse.png'
            save3 = str(save_plots_prefix) + '_r2.png'
        plot_actual_vs_predicted(y_true, y_pred, save_path=save1, show=True)
        if mse_history is not None:
            plot_mse_over_iterations(mse_history, save_path=save2, show=True)
        if r2s_history is not None:
            plot_r2_over_iterations(r2s_history,save_path=save3, show=True)



def compute_mse_history(X, y, weights_history):
    """Compute MSE at each training iteration.
    
    Parameters:
    - X: design matrix (m x n)
    - y: target values (list of m)
    - weights_history: list of weight vectors at each iteration
    
    Returns: list of MSE values (one per iteration)
    """
    mse_history = []
    for w in weights_history:
        preds = matvec(X, w)  # compute predictions with current weights
        mse_val = mse(y, preds)
        mse_history.append(mse_val)
    return mse_history


def compute_r2_history(X, y, weights_history):
    """Compute R² at each training iteration.
    
    Parameters:
    - X: design matrix (m x n)
    - y: target values (list of m)
    - weights_history: list of weight vectors at each iteration
    
    Returns: list of R² values (one per iteration)
    """
    r2_history = []
    for w in weights_history:
        preds = matvec(X, w)
        r2_val = r_squared(y, preds)
        r2_history.append(r2_val)
    return r2_history


# Tuning lambda
def tune_lambda(X_train, y_train, X_val, y_val, lambda_values, fit_func, **fit_kwargs):
    """Tune lambda parameter and return best lambda and all results."""
    results = []
    for lv in lambda_values:
        w = fit_func(X_train, y_train, l2_lambda=lv, **fit_kwargs)
        y_pred = predict(X_val, w)
        mse_val = mse(y_val, y_pred)
        r2_val = r_squared(y_val, y_pred)
        results.append((lv, mse_val, r2_val))

    best_param = max(results, key=lambda x: (x[2], -x[1]))[0]
    return best_param, results



if __name__ == '__main__':
    # small demo
    # ground truth y = 4 + 2*x
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y_true = [4.0 + 2.0 * xi for xi in x]
    # pretend predictions
    y_pred = [3.9, 5.0, 8.1, 9.8, 12.0]
    weights = [4.0, 2.0]  # bias, slope

    print('MSE:', mse(y_true, y_pred))
    print('R^2:', r_squared(y_true, y_pred))

    # plot
    try:
        evaluate_model(y_true,y_pred,weights, feature_names=None, show_plots=True, save_plots_prefix=None,mse_history=True)
        evaluate_model(y_true,y_pred,weights, feature_names=None, show_plots=True, save_plots_prefix=None,r2s_history=True)
    except Exception as e:
        print('Plotting failed (matplotlib may not be available in this environment) ->', e)

