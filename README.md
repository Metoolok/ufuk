# UFUK: Deniz Gözetleme ve Karanlık Gemi Tespiti

![tests](https://github.com/Metoolok/ufuk/actions/workflows/tests.yml/badge.svg)

**UFUK finds ships that show up on satellite radar but send no signal.** Ships broadcast their position over AIS, and a ship that switches it off disappears from the map. UFUK ("horizon" in Turkish) compares AIS tracks with Sentinel-1 radar images, flags what no track can explain, and gives its reasons.

It never calls a ship guilty. When it is not sure it says "uncertain", and the decision stays with a human.

![UFUK demo: the live map, radar targets, a dark ship candidate, a risk score and the assistant](docs/demo.gif)

*Real AIS and Sentinel-1 data from 10 February 2025, 48 seconds. Green squares are radar targets matched with AIS, grey circles are uncertain, red diamonds are dark ship candidates. The wait for the assistant's answer is cut. [Watch it as a video](docs/ufuk-demo.mp4).*

## Results

| What was measured | Result |
|---|---|
| Ships of 50 m or longer found in a radar scene never used for tuning | **55 of 58** |
| Ships flagged after their AIS was deleted, where reception is good | **94.2%** |
| Deleted ships paired with a nearby ship by mistake | 9.8% |
| Ships under 50 m found, in the two scenes used for tuning | 8 of 20 |
| One day of AIS (8.65 million messages) through the tracker | 266 s in Python, **0.26 s in C++** |
| Detector on an RTX 4060 Laptop GPU | 8.4 ms in PyTorch, **3.6 ms in TensorRT** |
| Assistant, last of four sets of 50 questions | **48 correct** |

The full measurements, including the ones that went badly, are in [docs/results.md](docs/results.md).

## How it works

1. **AIS data.** Raw data from the open Danish archive is cleaned with Polars. Meaningless records are deleted, suspicious ones are kept.
2. **Tracking.** A Kalman filter written from scratch follows each ship. When a ship goes silent, it draws the circle the ship is inside with 95% probability. There is a Python version and a C++ version that gives the same events.
3. **Radar.** Two YOLO26s models scan Sentinel-1 scenes. Land is masked out, and objects that stood in the same place 12 days earlier, such as turbines, are removed.
4. **Matching.** Detections and tracks are paired with a Doppler correction, Mahalanobis distance and the Hungarian algorithm. Each detection becomes matched, uncertain or a dark candidate. It is uncertain when AIS reception there is weak or the echo is too faint.
5. **Risk score.** Rules look for long silences, sudden shifts in position and one ship number in two places. A Transformer learns normal movement, and XGBoost turns its errors into a decision. The score runs from 0 to 100 and always comes with its reasons.
6. **Assistant.** A local language model answers questions in Turkish by calling tools that read the records. Code then checks every number against the cited evidence. An answer that fails twice is not shown.

![The assistant answering a question about a ship](docs/assistant.png)

*The assistant is asked why the ship MARFAAM has its risk score. It answers from the records and lists the evidence it used.*

The interface, console output and code comments are in Turkish.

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

Developed on Windows with Python 3.11. Data folders are set in `ufuk/config.py`, under `C:\Veri` by default.

The live map needs no GPU and no trained model:

```powershell
pip install -r requirements.txt
python setup.py build_ext --inplace
python -m ufuk.prepare 2025-02-10
python -m ufuk.server 2025-02-10
```

Then open `http://127.0.0.1:8000`. `http://127.0.0.1:8000/?demo` plays the tour above by itself. Run the tests with `pytest`.

<details>
<summary>Train the ship detectors and match a radar scene</summary>

SSDD has to be downloaded by hand into the folder set in `ufuk/config.py`. `train_sentinel` downloads OSSDD itself.

```powershell
python -m ufuk.split_ssdd
python -m ufuk.train_detector
python -m ufuk.train_sentinel

python -m ufuk.download_scene 9C34
python -m ufuk.moving_targets 9C34
python -m ufuk.fusion 9C34
python -m ufuk.evaluate_fusion 9C34
```

</details>

<details>
<summary>Train the behaviour model and compute risk scores</summary>

Prepare 3 to 10 February with `ufuk.prepare` first.

```powershell
$week = 3..9 | ForEach-Object { "2025-02-0$_" }
python -m ufuk.habits $week
python -m ufuk.train_behaviour $week 2025-02-10
python -m ufuk.train_risk 2025-02-09 2025-02-10
python -m ufuk.risk 2025-02-10
```

</details>

<details>
<summary>Use the assistant</summary>

Install [Ollama](https://ollama.com) and run `ollama pull qwen3.5:9b`. The question box is next to the map. The 50-question test is `python -m ufuk.evaluate_assistant 2025-02-10`.

</details>

## Data sources

- AIS: Danish Maritime Authority
- Radar: Copernicus Sentinel-1, via Microsoft Planetary Computer
- Training images: SSDD, and [OSSDD](https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset), which is licensed CC BY-NC-SA 4.0 and may not be used commercially
- Coastline: Natural Earth
