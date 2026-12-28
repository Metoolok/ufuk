import numpy as np

from ufuk.kalman import Kalman

DT = 10
Q = 0.001


def simulate(rng, gap_minutes):
    """10 dakika AIS'li, sonra gap_minutes kadar sessiz giden sahte bir gemi."""
    truth = np.array([0.0, 0.0, 6.0, 2.0])
    noise = np.array([10, 10, 0.3, 0.3])
    kf = Kalman(truth + rng.normal(0, noise), q=Q)

    for step in range(1, 60 + gap_minutes * 6 + 1):
        push = rng.normal(0, np.sqrt(Q * DT), 2)
        truth[:2] += truth[2:] * DT + push * DT / 2
        truth[2:] += push
        kf.predict(DT)
        if step <= 60:
            kf.update(truth + rng.normal(0, noise))

    error = np.hypot(*(kf.x[:2] - truth[:2]))
    return error, kf.radius95()


def main():
    rng = np.random.default_rng(42)
    print("sessizlik   ort. hata   %95 yarıçap   daire içinde")
    for gap in [0, 5, 15, 30]:
        runs = np.array([simulate(rng, gap) for _ in range(500)])
        error, radius = runs[:, 0], runs[:, 1]
        inside = 100 * np.mean(error < radius)
        print(f"{gap:>5} dk {error.mean():>10.0f} m {radius.mean():>11.0f} m {inside:>12.1f}%")


if __name__ == "__main__":
    main()
