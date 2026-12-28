"""Smooth in game time, monotone in the network score, regularized toward identity."""
import numpy as np


class SplineCalibration:
    """Time-varying piecewise linear log odds with positive slopes.

    Interpolate slopes and intercepts between minute anchors. Shrink slopes toward
    one and neighbouring curves toward one another, especially useful in the tails.
    """

    reads_minute = True
    shared_slopes = False
    strength = 1.0

    def _design(self, raw, minute):
        z = np.asarray(raw, dtype=float).clip(1e-4, 1 - 1e-4)
        z = np.log(z / (1 - z))
        # Signed distance travelled in each interval, measured from even odds.
        length = np.clip(z[:, None], self.edges[:-1], self.edges[1:]) - np.clip(
            0.0, self.edges[:-1], self.edges[1:])
        if self.shared_slopes:
            # Mirror intervals share a slope, while each phase keeps its blue-side intercept.
            length = length[:, 3:] + length[:, 2::-1]
        time = np.broadcast_to(minute, z.shape)
        eye = np.eye(len(self.times))
        phase = np.column_stack([np.interp(time, self.times, row) for row in eye])
        terms = np.column_stack([np.ones(len(z)), length])
        return (phase[:, :, None] * terms[:, None, :]).reshape(len(z), -1)

    def fit(self, raw, y, minute, group=None):
        from scipy.optimize import minimize
        from scipy.special import expit

        self.times = np.array([0., 2., 5., 10., 20., 30., 45.])
        self.edges = np.array([-10., -2.5, -1., 0., 1., 2.5, 10.])
        design = self._design(raw, minute)
        target = np.asarray(y, dtype=float)
        prior = np.ones((len(self.times), design.shape[1] // len(self.times)))
        prior[:, 0] = 0
        bounds = [(None, None)] + [(0.025, None)] * (prior.shape[1] - 1)

        def objective(w):
            logits = design @ w
            diff = w.reshape(prior.shape) - prior
            jumps = np.diff(diff, axis=0)
            loss = np.sum(np.logaddexp(0, logits) - target * logits)
            penalty = 20 * np.sum(diff**2) + 60 * np.sum(jumps**2)
            grad = 40 * diff
            grad[1:] += 120 * jumps
            grad[:-1] -= 120 * jumps
            return (loss + self.strength * penalty,
                    design.T @ (expit(logits) - target) + self.strength * grad.ravel())

        fit = minimize(objective, prior.ravel(), jac=True, method="L-BFGS-B",
                       bounds=bounds * len(self.times), options={"maxiter": 400, "ftol": 1e-11})
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError("Spline calibration did not converge")
        self.weights = fit.x
        return self

    def predict(self, raw, minute, group=None):
        from scipy.special import expit

        return expit(self._design(raw, minute) @ self.weights)


class SharedSpline(SplineCalibration):
    """Pool evidence from equally strong leads on either side of even odds."""

    shared_slopes = True



class SmoothSpline(SplineCalibration):
    """Increase shrinkage for noisy, short calibration histories."""

    strength = 4.0
