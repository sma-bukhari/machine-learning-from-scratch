# -------------------------
# Simple built-in RNG (Linear Congruential Generator)
# -------------------------
# We implement our own tiny PRNG so the module has no dependency on the
# standard library's random module. This provides `random()` returning a
# float in [0,1) and `uniform(a,b)` for convenience.

class SimpleRNG:
    def __init__(self, seed=1):
        # keep state within 32-bit
        self._state = int(seed) & 0xFFFFFFFF

    def seed(self, s):
        self._state = int(s) & 0xFFFFFFFF

    def random(self):
        # Numerical Recipes LCG parameters
        self._state = (1664525 * self._state + 1013904223) & 0xFFFFFFFF
        return float(self._state) / float(2 ** 32)

    def uniform(self, a, b):
        return a + (b - a) * self.random()


# global RNG instance
_GLOBAL_RNG = SimpleRNG(1)

def rng_seed(s):
    _GLOBAL_RNG.seed(s)


# -------------------------
# Basic matrix / vector ops
# -------------------------

def transpose(mat):
    if not mat:
        return []
    rows = len(mat)
    cols = len(mat[0])
    t = [[0.0] * rows for _ in range(cols)]
    for i in range(rows):
        for j in range(cols):
            t[j][i] = mat[i][j]
    return t


def matmul(A, B):
    # A: m x p, B: p x n -> returns m x n matrix
    if not A or not B:
        return []
    m = len(A)
    p = len(A[0])
    if p != len(B):
        raise ValueError('Incompatible dimensions for matmul')
    n = len(B[0])
    C = [[0.0 for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for k in range(p):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


def matvec(A, v):
    # A: m x n, v: length n x 1 -> returns vector length m x 1
    if not A:
        return []
    m = len(A)
    n = len(A[0])
    if n != len(v):
        raise ValueError('Incompatible dimensions for matvec')
    res = [0.0] * m
    for i in range(m):
        s = 0.0
        for j in range(n):
            s += A[i][j] * v[j]
        res[i] = s
    return res


def identity_matrix(n):
    I = [[0.0] * n for _ in range(n)]
    for i in range(n):
        I[i][i] = 1.0
    return I


# -------------------------
# Gaussian elimination
# -------------------------

def gaussian_elimination_solve(A, b, eps=1e-12):
    """Solve Ax = b using Gaussian elimination with partial pivoting.
    A is a square matrix (list of lists), b is a vector (list).
    Returns vector x.
    """
    n = len(A)
    # make copies
    M = [row[:] for row in A]
    y = [val for val in b]

    for k in range(n):
        # partial pivoting
        pivot = k
        maxval = abs(M[k][k])
        for i in range(k + 1, n):
            if abs(M[i][k]) > maxval:
                maxval = abs(M[i][k])
                pivot = i
        if maxval < eps:
            raise ValueError('Matrix is singular or nearly singular')
        if pivot != k:
            M[k], M[pivot] = M[pivot], M[k]
            y[k], y[pivot] = y[pivot], y[k]
        # eliminate
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            # update row
            for j in range(k, n):
                M[i][j] -= factor * M[k][j]
            y[i] -= factor * y[k]

    # back substitution
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= M[i][j] * x[j]
        x[i] = s / M[i][i]
    return x


def invert_matrix(A):
    n = len(A)
    inv = [[0.0] * n for _ in range(n)]
    for i in range(n):
        e = [0.0] * n
        e[i] = 1.0
        col = gaussian_elimination_solve(A, e)
        for r in range(n):
            inv[r][i] = col[r]
    return inv


# -------------------------
# Closed-form normal equation
# -------------------------

def add_regularization_to_xtx(XtX, l2_lambda, regularize_bias=False):
    # Adds l2_lambda to diagonal entries; if regularize_bias is False, skip first diagonal element (assume bias at index 0)
    n = len(XtX)
    R = [row[:] for row in XtX]
    for i in range(n):
        if not regularize_bias and i == 0:
            continue
        R[i][i] += l2_lambda
    return R


def normal_equation(X, y, l2_lambda=0.0, regularize_bias=False):
    """Compute weights w = (X^T X + lambda I)^{-1} X^T y using pure Python.
    X: m x n, y: length m
    l2_lambda: regularization strength
    regularize_bias: if False, will not regularize the first weight (common when first column is bias 1s)
    """
    if not X:
        return []
    Xt = transpose(X)  # n x m
    XtX = matmul(Xt, X)  # n x n
    # add regularization
    XtX_reg = add_regularization_to_xtx(XtX, l2_lambda, regularize_bias)
    # compute X^T y
    Xty = matvec(Xt, y)  # length n
    # solve (XtX_reg) w = Xty
    w = gaussian_elimination_solve(XtX_reg, Xty)
    return w

# -------------------------
# Gradient descent
# -------------------------

def init_weights(n, method='zeros', seed=None):
    if method == 'zeros':
        return [0.0] * n
    elif method == 'random':
        if seed is not None:
            _GLOBAL_RNG.seed(seed)
        return [_GLOBAL_RNG.random() * 0.01 for _ in range(n)]
    else:
        raise ValueError('Unknown init method')
def gradient_descent(X, y, lr=0.01, epochs=1000, l2_lambda=0.0, regularize_bias=False, 
                     init_method='zeros', verbose=False, seed=None, track_history=False, 
                     adaptive_lr=False, lr_reduce_factor=0.8, min_lr=1e-6, tolerance=1e-8):
    """Gradient descent for linear regression with L2 regularization and optional adaptive learning rate.

    X: m x n, y: length m
    lr: learning rate
    epochs: iterations
    l2_lambda: regularization strength
    regularize_bias: whether to apply regularization to bias term (assumed index 0)
    init_method: 'zeros' or 'random'
    seed: numeric seed for the internal PRNG when init_method=='random'
    adaptive_lr: if True, flip sign and reduce lr when gradient sign changes
    lr_reduce_factor: factor to multiply lr by when sign flip detected
    min_lr: minimum learning rate threshold
    tolerance: stop if max gradient magnitude falls below this
    """
    m = len(X)
    if m == 0:
        return []
    n = len(X[0])
    w = init_weights(n, method=init_method, seed=seed)

    weights_history = [] if track_history else None
    prev_grads = None

    for epoch in range(epochs):
        if track_history:
            weights_history.append(w[:])

        # Compute predictions
        preds = [0.0] * m
        for i in range(m):
            s = 0.0
            for j in range(n):
                s += X[i][j] * w[j]
            preds[i] = s

        # Compute gradients: (2/m) * X^T (preds - y) + 2*lambda*w
        grads = [0.0] * n
        for j in range(n):
            g = 0.0
            for i in range(m):
                g += (preds[i] - y[i]) * X[i][j]
            g = (2.0 / m) * g
            # L2 regularization gradient
            if (not regularize_bias) and j == 0:
                pass  # skip regularization for bias
            else:
                g += 2.0 * l2_lambda * w[j]
            grads[j] = g

        # Check convergence: if max gradient magnitude is tiny, stop
        max_grad = 0.0
        for g in grads:
            if abs(g) > max_grad:
                max_grad = abs(g)
        
        if max_grad < tolerance:
            if verbose:
                print('Converged at epoch {} (max gradient: {:.2e})'.format(epoch, max_grad))
            if track_history:
                return w, weights_history
            return w

        # Adaptive learning rate: detect sign flips
        if adaptive_lr and prev_grads is not None:
            sign_flip_detected = False
            for j in range(n):
                curr_sign = 1 if grads[j] >= 0 else -1
                prev_sign = 1 if prev_grads[j] >= 0 else -1
                if curr_sign != prev_sign and grads[j] != 0 and prev_grads[j] != 0:
                    sign_flip_detected = True
                    break
            
            if sign_flip_detected:
                lr = max(lr * lr_reduce_factor, min_lr)
                if verbose:
                    print('epoch {} - sign flip detected, lr reduced to {:.2e}'.format(epoch, lr))

        # Update weights
        for j in range(n):
            w[j] -= lr * grads[j]

        # Store current gradients for next iteration
        prev_grads = grads[:]

        if verbose and (epoch % max(1, epochs // 10) == 0):
            print('epoch {} - max gradient: {:.6g}, lr: {:.2e}'.format(epoch, max_grad, lr))

    if track_history:
        return w, weights_history
    return w


# -------------------------
# Convenience: fit wrappers
# -------------------------

def fit_closed_form(X, y, l2_lambda=0.0, regularize_bias=False):
    return normal_equation(X, y, l2_lambda=l2_lambda, regularize_bias=regularize_bias)


def fit_gradient_descent(X, y, lr=0.01, epochs=1000, l2_lambda=0.0, regularize_bias=False, init_method='zeros', verbose=False, seed=None, track_history = False, adaptive_lr=False, min_lr=1e-6, lr_reduce_factor=0.8, tolerance=1e-8):
    return gradient_descent(X, y, lr=lr, epochs=epochs, l2_lambda=l2_lambda, regularize_bias=regularize_bias, init_method=init_method, verbose=verbose, seed=seed, track_history = track_history, adaptive_lr=adaptive_lr, min_lr=min_lr, lr_reduce_factor=lr_reduce_factor, tolerance=tolerance)



if __name__ == '__main__':
    # tiny synthetic test: y = 2 + 3*x
    # x = [0.0, 1.0, 2.0, 3.0, 4.0]
    x = [   [2.5, 0.0, 85.0],
            [3.2, 1.0, 90.0],
            [1.7, 0.0, 70.0],
    ]
    # y = [2.0 + 3.0 * xi for xi in x]
    y = [78.0, 92.0, 65.0]
    # build X with bias
    # X = [[1.0, float(xi)] for xi in x]
    from preprocessor import z_score_scale,infer_numeric_feature_indices, add_bias_column
    indices = infer_numeric_feature_indices(x)
    scale = z_score_scale(x,indices)
    final = add_bias_column(scale)

    X = final
    print(X)

    print('Closed-form solution:')
    w_closed = fit_closed_form(X, y, l2_lambda=1e-6, regularize_bias=False)
    print('w_closed =', w_closed)
    
    print('Gradient descent solution:')
    w_gd = fit_gradient_descent(X, y, lr=0.0001, epochs=50000, l2_lambda=1e-6, init_method='random', seed=42, verbose=True)
    print('w_gd =', w_gd)
   