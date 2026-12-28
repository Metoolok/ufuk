// ufuk/tracker.py ve ufuk/kalman.py dosyalarindaki takip motorunun C++ hali.
//
// Python surumu 4x4 matrislerle calisir. Burada x ve y eksenleri birbirinden bagimsiz ve
// belirsizlikleri ayni oldugu icin 4x4 matris yerine uc sayi yeter: konumun varyansi (a),
// konum-hiz kovaryansi (b), hizin varyansi (c).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

constexpr double POS_VAR = 10.0 * 10.0;
constexpr double VEL_VAR = 0.3 * 0.3;
constexpr double UNKNOWN_VEL_VAR = 100.0;
constexpr double MAX_SPEED = 30.0;  // m/s
constexpr double MIN_JUMP = 500.0;  // metre
constexpr int CONFIRM = 3;
constexpr std::int64_t MAX_SILENCE = 3600;  // saniye

enum Kind { OFF_MAP = 0, JUMP = 1, RELOCATED = 2, LONG_SILENCE = 3 };

struct Track {
    std::int64_t t;
    double last_x, last_y;      // son kabul edilen mesajin yeri
    double x, y, vx, vy;        // Kalman tahmini
    double a, b, c;             // belirsizlik
    double q;
    int rejected;
};

using Event = std::tuple<std::int64_t, std::int64_t, int, double>;

Track start(std::int64_t t, double x, double y, double vx, double vy) {
    const bool still = std::isnan(vx);
    return {t, x, y, x, y, still ? 0.0 : vx, still ? 0.0 : vy,
            POS_VAR, 0.0, still ? UNKNOWN_VEL_VAR : VEL_VAR, 0.001, 0};
}

void add(Track& k, std::int64_t t, double x, double y, double vx, double vy, double q) {
    const double dt = static_cast<double>(t - k.t);
    k.q = q;

    // Tahmin: gemi ayni hizla gider, belirsizlik zamanla buyur.
    k.x += dt * k.vx;
    k.y += dt * k.vy;
    const double a = k.a + 2 * dt * k.b + dt * dt * k.c + q * dt * dt * dt / 3;
    const double b = k.b + dt * k.c + q * dt * dt / 2;
    const double c = k.c + q * dt;

    const double ex = x - k.x, ey = y - k.y;
    if (std::isnan(vx)) {  // yalnizca konum olculdu
        const double s = a + POS_VAR;
        const double k0 = a / s, k1 = b / s;
        k.x += k0 * ex;
        k.y += k0 * ey;
        k.vx += k1 * ex;
        k.vy += k1 * ey;
        k.a = (1 - k0) * a;
        k.b = (1 - k0) * b;
        k.c = c - k1 * b;
    } else {  // konum ve hiz olculdu
        const double s00 = a + POS_VAR, s11 = c + VEL_VAR;
        const double det = s00 * s11 - b * b;
        const double k00 = (a * s11 - b * b) / det, k01 = (b * s00 - a * b) / det;
        const double k10 = (b * s11 - c * b) / det, k11 = (c * s00 - b * b) / det;
        const double evx = vx - k.vx, evy = vy - k.vy;
        k.x += k00 * ex + k01 * evx;
        k.y += k00 * ey + k01 * evy;
        k.vx += k10 * ex + k11 * evx;
        k.vy += k10 * ey + k11 * evy;
        k.a = (1 - k00) * a - k01 * b;
        k.b = (1 - k00) * b - k01 * c;
        k.c = (1 - k11) * c - k10 * b;
    }
    k.t = t;
    k.last_x = x;
    k.last_y = y;
    k.rejected = 0;
}

class Tracker {
public:
    bool feed(std::int64_t mmsi, std::int64_t t, double x, double y, double vx, double vy,
              double q) {
        if (!std::isfinite(x) || !std::isfinite(y)) {
            events.emplace_back(t, mmsi, OFF_MAP, 0.0);
            return false;
        }
        const auto found = tracks.find(mmsi);
        if (found == tracks.end()) {
            tracks.emplace(mmsi, start(t, x, y, vx, vy));
            return true;
        }
        Track& track = found->second;
        const std::int64_t dt = t - track.t;
        if (dt <= 0) return false;

        const double distance = std::hypot(x - track.last_x, y - track.last_y);
        if (distance > MIN_JUMP && distance / static_cast<double>(dt) > MAX_SPEED) {
            if (++track.rejected < CONFIRM) {
                events.emplace_back(t, mmsi, JUMP, distance);
                return false;
            }
            events.emplace_back(t, mmsi, RELOCATED, distance);
            track = start(t, x, y, vx, vy);
            return true;
        }
        if (dt > MAX_SILENCE) {
            events.emplace_back(t, mmsi, LONG_SILENCE, distance);
            track = start(t, x, y, vx, vy);
            return true;
        }
        add(track, t, x, y, vx, vy, q);
        return true;
    }

    template <typename T>
    using Column = py::array_t<T, py::array::c_style | py::array::forcecast>;

    std::int64_t feed_many(const Column<std::int64_t>& mmsi, const Column<std::int64_t>& t,
                           const Column<double>& x, const Column<double>& y,
                           const Column<double>& vx, const Column<double>& vy,
                           const Column<double>& q) {
        const py::ssize_t n = mmsi.size();
        for (const py::ssize_t size : {t.size(), x.size(), y.size(), vx.size(), vy.size(), q.size()})
            if (size != n) throw std::invalid_argument("Sutunlarin boyu ayni olmali");
        const auto *m = mmsi.data(), *ts = t.data();
        const auto *px = x.data(), *py_ = y.data(), *pvx = vx.data(), *pvy = vy.data();
        const auto* pq = q.data();
        std::int64_t accepted = 0;
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i)
            accepted += feed(m[i], ts[i], px[i], py_[i], pvx[i], pvy[i], pq[i]);
        return accepted;
    }

    // {mmsi: (t, x, y, vx, vy, a, b, c)}
    py::dict states() const {
        py::dict out;
        for (const auto& [mmsi, k] : tracks)
            out[py::int_(mmsi)] = py::make_tuple(k.t, k.x, k.y, k.vx, k.vy, k.a, k.b, k.c);
        return out;
    }

    std::vector<Event> events;

private:
    std::unordered_map<std::int64_t, Track> tracks;
};

PYBIND11_MODULE(_tracker, m) {
    py::class_<Tracker>(m, "Tracker")
        .def(py::init<>())
        .def("feed", &Tracker::feed)
        .def("feed_many", &Tracker::feed_many)
        .def("states", &Tracker::states)
        .def_readonly("events", &Tracker::events);
}
