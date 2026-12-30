"""Baselines and a small, auditable LSTM with NumPy BPTT and Adam."""
import numpy as np
from sklearn.linear_model import Ridge


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


class NumpyLSTM:
    """Single recurrent layer, standard tanh cell, linear scalar output."""
    def __init__(self, units=10, seed=42):
        self.units = units
        self.rng = np.random.default_rng(seed)
        self.p = {
            "W": self.rng.normal(0, 1 / np.sqrt(units + 1), (units + 1, 4 * units)),
            "b": np.zeros(4 * units),
            "V": self.rng.normal(0, 1 / np.sqrt(units), (units, 1)),
            "a": np.zeros(1),
        }
        self.p["b"][units:2*units] = 1.0  # forget bias

    def forward(self, x):
        m, steps, _ = x.shape
        h = np.zeros((m, self.units))
        c = np.zeros_like(h)
        cache = []
        for t in range(steps):
            q = np.concatenate([x[:, t, :], h], axis=1)
            ai, af, ag, ao = np.split(q @ self.p["W"] + self.p["b"], 4, axis=1)
            i, f, g, o = sigmoid(ai), sigmoid(af), np.tanh(ag), sigmoid(ao)
            prev = c
            c = f * c + i * g
            h = o * np.tanh(c)
            cache.append((q, i, f, g, o, prev, c))
        return h @ self.p["V"] + self.p["a"], h, cache

    def predict(self, x):
        return self.forward(x)[0]

    def loss_grad(self, x, y):
        pred, h, cache = self.forward(x)
        delta = 2 * (pred - y) / len(y)
        grad = {k: np.zeros_like(v) for k, v in self.p.items()}
        grad["V"] = h.T @ delta
        grad["a"] = delta.sum(axis=0)
        dh = delta @ self.p["V"].T
        dc = np.zeros_like(dh)
        for q, i, f, g, o, prev, c in reversed(cache):
            tc = np.tanh(c)
            do = dh * tc
            dc = dc + dh * o * (1 - tc**2)
            di, df, dg = dc * g, dc * prev, dc * i
            da = np.concatenate([di*i*(1-i), df*f*(1-f),
                                 dg*(1-g**2), do*o*(1-o)], axis=1)
            grad["W"] += q.T @ da
            grad["b"] += da.sum(axis=0)
            dh = (da @ self.p["W"].T)[:, 1:]
            dc = dc * f
        return float(np.mean((pred-y)**2)), grad

    def fit(self, x, y, xv, yv, epochs=100, batch_size=10, patience=12, lr=.001):
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(a) for k, a in self.p.items()}
        step, stale, best = 0, 0, float("inf")
        best_params = None
        history = []
        for epoch in range(1, epochs+1):
            for start in range(0, len(x), batch_size):
                # Chronological mini-batches; no test data.
                _, grads = self.loss_grad(x[start:start+batch_size], y[start:start+batch_size])
                norm = np.sqrt(sum(np.sum(g*g) for g in grads.values()))
                if not np.isfinite(norm):
                    raise FloatingPointError("Non-finite gradient.")
                step += 1
                for k in self.p:
                    g = grads[k] * min(1., 5. / max(norm, 1e-12))
                    m[k] = .9*m[k] + .1*g
                    v[k] = .999*v[k] + .001*g*g
                    self.p[k] -= lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
            train = float(np.mean((self.predict(x)-y)**2))
            val = float(np.mean((self.predict(xv)-yv)**2))
            if not np.isfinite([train,val]).all():
                raise FloatingPointError("Non-finite training loss.")
            history.append({"epoch": epoch, "train_mse_scaled": train, "validation_mse_scaled": val})
            if val < best:
                best, stale = val, 0
                best_params = {k: a.copy() for k, a in self.p.items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        self.p = best_params
        return history


class KerasLSTM:
    """Optional TensorFlow equivalent of the modernized thesis model."""
    def __init__(self, units=10, seed=42):
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("Install requirements-keras.txt for the Keras backend.") from exc
        self.tf = tf
        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
        self.model = tf.keras.Sequential([
            tf.keras.Input(shape=(None, 1)),
            tf.keras.layers.LSTM(units, activation="tanh"),
            tf.keras.layers.Dense(1),
        ])
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001, global_clipnorm=5.),
                           loss="mse")

    def predict(self, x):
        return self.model(x.astype("float32"), training=False).numpy()

    def fit(self, x, y, xv, yv, epochs=100, batch_size=10, patience=12):
        callback = self.tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                         min_delta=0.0, restore_best_weights=True)
        h = self.model.fit(x, y, validation_data=(xv, yv), epochs=epochs,
                           batch_size=batch_size, shuffle=False, verbose=0, callbacks=[callback])
        return [{"epoch": i+1, "train_mse_scaled": float(a), "validation_mse_scaled": float(b)}
                for i, (a,b) in enumerate(zip(h.history["loss"],h.history["val_loss"]))]


class RidgeAR:
    def fit(self, x, y):
        self.model = Ridge(alpha=1.0).fit(x[:, :, 0], y.ravel())
        return self

    def predict(self, x):
        return self.model.predict(x[:, :, 0]).reshape(-1, 1)


def recursive_path(model, history, lookback, horizon, scaler):
    """Freeze model; recursively feed its own predictions (scaled log prices)."""
    z = scaler.transform(np.log(history[-lookback:]).reshape(-1, 1)).ravel()
    output = []
    for _ in range(horizon):
        next_z = float(model.predict(z.reshape(1, lookback, 1))[0, 0])
        if not np.isfinite(next_z):
            raise FloatingPointError("Non-finite forecast.")
        output.append(next_z)
        z = np.append(z[1:], next_z)
    with np.errstate(over="raise", invalid="raise"):
        prices = np.exp(scaler.inverse_transform(np.array(output).reshape(-1,1)).ravel())
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise FloatingPointError("Invalid price forecast.")
    return prices


def baseline_paths(history, horizon, lookback):
    """Random walk, trailing-window mean, and local log-price drift."""
    h = np.arange(1, horizon+1)
    last = history[-1]
    log_drift = (np.log(last)-np.log(history[-lookback])) / (lookback-1)
    return {
        "RandomWalk": np.repeat(last, horizon),
        "MovingAverage": np.repeat(np.mean(history[-lookback:]), horizon),
        "LocalDrift": last * np.exp(log_drift*h),
    }
