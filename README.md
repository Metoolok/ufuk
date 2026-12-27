# UFUK: Deniz Gözetleme ve Karanlık Gemi Tespiti

> **Work in progress.** This project is still being built. Some parts are missing and the results below will change.

UFUK ("horizon" in Turkish) is a maritime surveillance project. Ships broadcast their position over AIS, but a ship that switches it off disappears from the map. UFUK compares AIS tracks with Sentinel-1 radar images and looks for ships that appear on radar but not on AIS.

The system never calls a ship guilty. When it is not sure it says "uncertain", and the decision stays with a human.

![Live map with 1,950 ships around Denmark](docs/live-map.png)

*The live map replaying real AIS data from 10 February 2025. Arrows are moving ships, dots are stopped ones, orange marks a lost signal.*

![A cargo ship whose signal was lost 19 minutes ago](docs/silent-ship.png)

*A cargo ship lost its signal while sailing. After 19 minutes the filter puts it, with 95% probability, within 3.5 km of the estimated position. A lost signal can also be weak reception, so the system draws no conclusion from it alone.*

The interface, console output and code comments are in Turkish.

## Roadmap

| Stage | What it covers | Status |
|---|---|---|
| 0 | Downloading and cleaning AIS data | Done |
| 1 | Tracking ships with a Kalman filter | Done |
| 2 | Live map | Done |
| 3 | Detecting ships on radar images | Working, model to be improved |
| 4 | Matching radar detections with AIS | Working, not on the map yet |
| 5 | Behaviour anomalies and a 0-100 risk score | Planned |
| 6 | Local assistant that shows its evidence | Planned |
| 7 | C++ speed-up, ONNX/TensorRT, demo video | Planned |

## How it works

**1. AIS data.** One day of data is downloaded from the open Danish AIS archive, cleaned with Polars and stored as Parquet. Meaningless records are deleted. Suspicious ones are kept, because they may matter later.

**2. Tracking.** Each ship is followed by a constant-velocity Kalman filter written from scratch and checked against the Stone Soup library. When a ship goes silent, the filter estimates where it could be and draws a 95% circle that grows with time. The tracker also records long silences and physically impossible jumps.

**3. Live map.** Recorded data is replayed as if it were live. A FastAPI server sends positions over WebSocket, and a React and MapLibre page draws them. Clicking a ship shows its details and its last hour of track.

**4. Ship detection.** A YOLO26s model trained on SSDD scans Sentinel-1 scenes tile by tile. Land is masked out. Objects that were in the same place 12 days earlier, such as turbines and platforms, are removed.

**5. Matching.** The position where each ship should appear on radar is computed from its track. Moving ships shift in radar images, so a Doppler correction is applied. Detections and tracks are then paired with Mahalanobis distance and the Hungarian algorithm. Each detection gets one of three labels:

- **Matched:** an AIS track explains it.
- **Uncertain:** no track explains it, but AIS reception there is too weak to draw a conclusion.
- **Dark candidate:** no track explains it, and AIS is normally heard well in that area.

**Next (stages 5 and 6).** Rules, a Transformer autoencoder and XGBoost will feed a risk score, with SHAP explaining each score. A local language model running on Ollama will answer questions about ships and point to the records behind each answer.

## Results so far

All measurements use data from 10 February 2025.

**AIS and tracking**

- 14.9 million raw rows cleaned to 8.65 million, covering 2,632 ships
- About 29,800 messages per second in Python

| Time ahead | Kalman filter, median error | Straight line, median error |
|---|---|---|
| 5 min | 48 m | 53 m |
| 15 min | 232 m | 261 m |
| 30 min | 680 m | 683 m |

The gain over a straight line is small. The main benefit of the filter is that it also says how uncertain the position is.

**Ship detection on the SSDD test split**

- Precision 97.4%, recall 97.4%, mAP50 0.986
- 12 images repeated across the splits were found and removed

**Real Sentinel-1 scenes**

| | Scene used for tuning | Scene with no tuning |
|---|---|---|
| Ships of 50 m or longer found on radar | 25/28 | 10/14 |
| Detections matched with AIS | 36/51 | 15/31 |
| Uncertain | 14 | 15 |
| Dark candidates | 1 | 1 |
| Median distance of matched pairs | 66 m | 93 m |

**Deleting AIS on purpose.** There is no list of real dark ships to test against, so the AIS of matched ships was removed to see whether the system would flag them. Where AIS reception is good, it flagged 25 out of 25. Over all ships in the first scene the rate drops to 55%, because the system answers "uncertain" where reception is weak.

## Known limits

- Only two radar scenes have been tested, so the number of ships is small.
- Most ships under 50 m are missed: 3 out of 20 were found across both scenes.
- The high SSDD score does not carry over to real scenes, which look different from the training images.
- A dark candidate is not proof that a ship is hiding. The one in the second scene was most likely a ship that appeared on AIS 17 minutes after the image was taken.
- Two ships working side by side can be confused with each other.

## Tech stack

- **Data:** Polars, DuckDB, Parquet
- **Tracking and matching:** NumPy, SciPy, PyProj, Stone Soup (tests only)
- **Radar and detection:** Rasterio, PyTorch, Ultralytics YOLO26
- **Map:** FastAPI, WebSocket, React, Vite, MapLibre
- **Code quality:** pytest, Ruff

## Project layout

```
ufuk/       Python package: data, tracking, detection, matching, map server
tests/      pytest tests
web/        React map interface, with a ready build in web/dist
```

## Running it

Developed on Windows with Python 3.11 and an RTX 4060 Laptop GPU. Data folders are set in `ufuk/config.py`, under `C:\Veri` by default.

```powershell
pip install -r requirements.txt
python -m ufuk.prepare 2025-02-10
python -m ufuk.server 2025-02-10
```

The map opens at `http://127.0.0.1:8000`.

To train the detector:

```powershell
python -m ufuk.look_ssdd
python -m ufuk.split_ssdd
python -m ufuk.train_detector
python -m ufuk.evaluate_detector
```

To download a radar scene and match it with AIS:

```powershell
python -m ufuk.download_scene 9C34
python -m ufuk.moving_targets 9C34
python -m ufuk.fusion 9C34
python -m ufuk.evaluate_fusion 9C34
```

Run the tests with `pytest`.

`train_sentinel.py` and `download_holdout.py` belong to the next step and have not been run on real data yet.

## Data sources

- AIS: Danish Maritime Authority
- Radar: Copernicus Sentinel-1, via Microsoft Planetary Computer
- Training images: SSDD
- Coastline: Natural Earth