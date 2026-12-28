import numpy as np


class Kalman:
    """Durum: [x, y, vx, vy]. Birimler metre ve metre/saniye."""

    def __init__(self, z, pos_std=10.0, vel_std=0.3, q=0.001):
        self.R = np.diag([pos_std**2, pos_std**2, vel_std**2, vel_std**2])
        self.q = q
        self.x = np.array(z, dtype=float)
        self.P = self.R.copy()

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt

        a, b, c = dt**3 / 3, dt**2 / 2, dt
        Q = self.q * np.array(
            [
                [a, 0, b, 0],
                [0, a, 0, b],
                [b, 0, c, 0],
                [0, b, 0, c],
            ]
        )

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        z = np.array(z, dtype=float)
        n = len(z)
        H = np.eye(4)[:n]
        R = self.R[:n, :n]

        surprise = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ surprise
        self.P = (np.eye(4) - K @ H) @ self.P

    def radius95(self):
        """Geminin %95 ihtimalle içinde olduğu dairenin yarıçapı (metre)."""
        return float(np.sqrt(5.991 * np.linalg.eigvalsh(self.P[:2, :2]).max()))
