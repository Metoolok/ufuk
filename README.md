# UFUK: Deniz Gözetleme ve Karanlık Gemi Tespiti

![tests](https://github.com/Metoolok/ufuk/actions/workflows/tests.yml/badge.svg)

> **Work in progress.** All main parts are working. The demo video is still to come.

UFUK ("horizon" in Turkish) is a maritime surveillance project. Ships broadcast their position over AIS, but a ship that switches it off disappears from the map. UFUK compares AIS tracks with Sentinel-1 radar images and looks for ships that appear on radar but not on AIS.

The system never calls a ship guilty. When it is not sure it says "uncertain", and the decision stays with a human.

![Live map with radar targets around Denmark](docs/radar-map.png)

*The live map replaying real AIS data from 10 February 2025. Arrows are moving ships, dots are stopped ones, orange marks a lost signal. Green squares are radar targets matched with AIS, grey circles are uncertain, and red diamonds are dark ship candidates.*

![A cargo ship whose signal was lost 19 minutes ago](docs/silent-ship.png)

*A cargo ship lost its signal while sailing. After 19 minutes the filter puts it, with 95% probability, within 3.5 km of the estimated position. A lost signal can also be weak reception, so the system draws no conclusion from it alone.*

![The assistant answering a question about a ship](docs/assistant.png)

*The assistant is asked why the ship MARFAAM has its risk score. It answers from the records and lists the evidence it used.*

The interface, console output and code comments are in Turkish.

## Roadmap

| Stage | What it covers | Status |
|---|---|---|
| 0 | Downloading and cleaning AIS data | Done |
| 1 | Tracking ships with a Kalman filter | Done |
| 2 | Live map | Done |
| 3 | Detecting ships on radar images | Done |
| 4 | Matching radar detections with AIS | Done |
| 5 | Behaviour anomalies and a 0-100 risk score | Done |
| 6 | Local assistant that shows its evidence | Done |
| 7 | C++ speed-up, ONNX/TensorRT, demo video | Demo video left |

## How it works

**1. AIS data.** One day of data is downloaded from the open Danish AIS archive, cleaned with Polars and stored as Parquet. Meaningless records are deleted. Suspicious ones are kept, because they may matter later.

**2. Tracking.** Each ship is followed by a constant-velocity Kalman filter written from scratch and checked against the Stone Soup library. When a ship goes silent, the filter estimates where it could be and draws a 95% circle that grows with time. The tracker also records long silences and physically impossible jumps.

**3. Live map.** Recorded data is replayed as if it were live. A FastAPI server sends positions over WebSocket, and a React and MapLibre page draws them. Clicking a ship shows its details and its last hour of track.

**4. Ship detection.** Two YOLO26s models scan Sentinel-1 scenes tile by tile, and their detections are merged. One was trained on SSDD, the other was trained further on real Sentinel-1 images from OSSDD. Land is masked out. Objects that were in the same place 12 days earlier, such as turbines and platforms, are removed.

**5. Matching.** The position where each ship should appear on radar is computed from its track. Moving ships shift in radar images, so a Doppler correction is applied. Detections and tracks are then paired with Mahalanobis distance and the Hungarian algorithm. Each detection gets one of three labels:

- **Matched:** an AIS track explains it.
- **Uncertain:** no track explains it, but AIS reception there is weak or the radar echo is too faint to draw a conclusion.
- **Dark candidate:** no track explains it, and AIS is normally heard well in that area.

**6. Risk score.** Rules look for long silences where reception is normally good, sudden shifts in position, the same ship number in two places, and long drifting or meetings offshore. Next to the rules, a Transformer trained on a normal week of traffic predicts hidden parts of each track, and XGBoost turns its errors into a decision. Everything is combined into a score from 0 to 100. Every score comes with its reasons, and the model alone can add at most 40 points.

**7. Assistant.** A local language model (Qwen 3.5 9B on Ollama) answers questions in Turkish by calling tools that read the records. Before an answer is shown, code checks that every number in it appears in the cited evidence, that no ship is accused, and that it does not guess about the future. If the answer fails twice, only the records are shown.

**8. C++ tracker.** The tracker was rewritten in C++ with pybind11 and gives the same events as the Python version. So far only the speed comparison uses it. The live map still runs the Python version.

## Results

**AIS and tracking** (10 February 2025)

- 14.9 million raw rows cleaned to 8.65 million, covering 2,632 ships

| Time ahead | Kalman filter, median error | Straight line, median error |
|---|---|---|
| 5 min | 48 m | 53 m |
| 15 min | 232 m | 261 m |
| 30 min | 680 m | 683 m |

The gain over a straight line is small. The main benefit of the filter is that it also says how uncertain the position is.

| Tracker, whole day | Time | Messages per second |
|---|---|---|
| Python | 266 s | 32,479 |
| C++ | 0.26 s | 33.3 million |

All 1,682 events are identical. The time to convert messages into columns for C++ is not included.

**Ship detection on public test images**

| Test set | Model | Precision | Recall |
|---|---|---|---|
| SSDD | SSDD only | 97.4% | 97.4% |
| OSSDD, VH | SSDD only | 87.7% | 79.8% |
| OSSDD, VH | trained further on OSSDD | 92.1% | 90.1% |

**Detector speed** (RTX 4060 Laptop GPU, one 640 x 640 image, model time only)

| Runtime | Time per image | mAP50 | mAP50-95 |
|---|---|---|---|
| PyTorch, CPU | 75.5 ms | 0.986 | 0.733 |
| ONNX Runtime, CPU | 55.6 ms | 0.986 | 0.734 |
| PyTorch, GPU | 8.4 ms | 0.986 | 0.733 |
| PyTorch FP16, GPU | 10.7 ms | 0.986 | 0.729 |
| TensorRT, GPU | **3.6 ms** | 0.986 | 0.734 |

TensorRT is about 2.3 times faster than PyTorch on the same GPU, with the same accuracy on the SSDD test split. The PyTorch times vary between runs on this laptop (an earlier run gave 10.5 and 9.9 ms), while TensorRT stayed at 3.6 ms. Scene scanning still runs on PyTorch.

**Real Sentinel-1 scenes**

Settings were chosen on two North Sea scenes. They were then locked, and the Kattegat scene was run once.

| | Two North Sea scenes (tuning) | Kattegat (exam) |
|---|---|---|
| Ships of 50 m or longer found on radar | 37/42 | **55/58** |
| Detections matched with AIS | 56 | 63 |
| Uncertain | 43 | 5 |
| Dark candidates | 2 | 1 |

**Deleting AIS on purpose.** There is no list of real dark ships to test against, so the AIS of matched ships was deleted to see whether the system would flag them. On the Kattegat scene, over 300 trials:

- 94.2% of the deleted ships were flagged where AIS reception is good
- no ship that kept its AIS was flagged
- 9.8% of the deleted ships were paired with a nearby ship by mistake
- when the signal stops 45 minutes before the image, 96.7% are still paired with the right ship

**Strange behaviour.** Four kinds of fake behaviour were added to real tracks from a day the models had not seen. The table shows how many were caught while 1% of normal tracks raised a false alarm.

| Behaviour | Transformer only | With XGBoost | XGBoost that never saw this kind |
|---|---|---|---|
| Zigzag | 90% | 92% | 20% |
| Circling | 52% | 88% | 41% |
| Sudden stop | 0% | 80% | 8% |
| False speed | 1% | 91% | 15% |

The last column is the honest estimate for a trick nobody has thought of yet. It is much lower. The Transformer was redesigned once after its first version did badly on this same day, so these numbers may be slightly optimistic.

**Assistant.** It was tested on four different sets of 50 questions and fixed after each of the first three: 44, 44, 46 and finally **48** correct, with a median time of 2.6 seconds. No answer accused a ship. In the second set it fell for 2 of 10 trap questions: it guessed where a ship would be tomorrow, and gave today's score when asked about last week. Both kinds are now blocked by code, and no later answer guessed about another day. In the third set the model twice made up a ship length (145 m for a 42 m ship). The evidence check caught both, so they were never shown.

## Known limits

- Only three radar scenes have been tested.
- Most ships under 50 m are missed: 8 out of 20 were found in the North Sea scenes.
- A dark candidate is not proof that a ship is hiding. One of them was most likely a ship that appeared on AIS 17 minutes after the image was taken. The Kattegat candidate is a faint echo and may not be a ship.
- Two ships close to each other can be confused.
- The weights of the rules were chosen by hand. There are no confirmed cases to learn them from.
- A long silence can have an innocent reason, such as sailing out of reception range.

## Tech stack

- **Data:** Polars, DuckDB, Parquet
- **Tracking and matching:** NumPy, SciPy, PyProj, Stone Soup (tests only)
- **Radar and detection:** Rasterio, PyTorch, Ultralytics YOLO26
- **Behaviour and risk:** PyTorch, XGBoost with SHAP values
- **Assistant:** Ollama, Qwen 3.5 9B
- **Speed:** C++17, pybind11
- **Map:** FastAPI, WebSocket, React, Vite, MapLibre
- **Code quality:** pytest, Ruff, GitHub Actions

## Project layout

```
ufuk/       Python package: data, tracking, detection, matching, risk, assistant, map server
cpp/        C++ tracker
tests/      pytest tests
web/        React map interface, with a ready build in web/dist
```

## Running it

Developed on Windows with Python 3.11 and an RTX 4060 Laptop GPU. Data folders are set in `ufuk/config.py`, under `C:\Veri` by default.

```powershell
pip install -r requirements.txt
python setup.py build_ext --inplace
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

To train the behaviour model and compute risk scores, prepare 3 to 10 February first:

```powershell
$week = 3..9 | ForEach-Object { "2025-02-0$_" }
python -m ufuk.habits $week
python -m ufuk.train_behaviour $week 2025-02-10
python -m ufuk.train_risk 2025-02-09 2025-02-10
python -m ufuk.risk 2025-02-10
```

The assistant needs [Ollama](https://ollama.com) with `ollama pull qwen3.5:9b`. Its 50-question test is `python -m ufuk.evaluate_assistant 2025-02-10`.

Run the tests with `pytest`.

## Data sources

- AIS: Danish Maritime Authority
- Radar: Copernicus Sentinel-1, via Microsoft Planetary Computer
- Training images: SSDD, and [OSSDD](https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset), which is licensed CC BY-NC-SA 4.0 and may not be used commercially
- Coastline: Natural Earth
