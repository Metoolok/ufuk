# UFUK: detailed results

This page holds the measurements behind the short table in the [README](../README.md). The code for each one is in the `ufuk` package.

## AIS and tracking

Measured on 10 February 2025.

- 14.9 million raw rows cleaned to 8.65 million, covering 2,632 ships

| Time ahead | Kalman filter, median error | Straight line, median error |
|---|---|---|
| 5 min | 48 m | 53 m |
| 15 min | 232 m | 261 m |
| 30 min | 680 m | 683 m |

The gain over a straight line is small. The main benefit of the filter is that it also says how uncertain the position is.

![A cargo ship whose signal was lost 19 minutes ago](silent-ship.png)

*A cargo ship lost its signal while sailing. After 19 minutes the filter puts it, with 95% probability, within 3.5 km of the estimated position.*

| Tracker, whole day | Time | Messages per second |
|---|---|---|
| Python | 266 s | 32,479 |
| C++ | 0.26 s | 33.3 million |

All 1,682 events are identical. The time to convert messages into columns for C++ is not included.

## Ship detection on public test images

| Test set | Model | Precision | Recall |
|---|---|---|---|
| SSDD | SSDD only | 97.4% | 97.4% |
| OSSDD, VH | SSDD only | 87.7% | 79.8% |
| OSSDD, VH | trained further on OSSDD | 92.1% | 90.1% |

## Detector speed

RTX 4060 Laptop GPU, one 640 x 640 image, model time only.

| Runtime | Time per image | mAP50 | mAP50-95 |
|---|---|---|---|
| PyTorch, CPU | 75.5 ms | 0.986 | 0.733 |
| ONNX Runtime, CPU | 55.6 ms | 0.986 | 0.734 |
| PyTorch, GPU | 8.4 ms | 0.986 | 0.733 |
| PyTorch FP16, GPU | 10.7 ms | 0.986 | 0.729 |
| TensorRT, GPU | **3.6 ms** | 0.986 | 0.734 |

TensorRT is about 2.3 times faster than PyTorch on the same GPU, with the same accuracy on the SSDD test split. The PyTorch times vary between runs on this laptop (an earlier run gave 10.5 and 9.9 ms), while TensorRT stayed at 3.6 ms. Scene scanning still runs on PyTorch.

## Real Sentinel-1 scenes

Settings were chosen on two North Sea scenes. They were then locked, and the Kattegat scene was run once.

| | Two North Sea scenes (tuning) | Kattegat (exam) |
|---|---|---|
| Ships of 50 m or longer found on radar | 37/42 | **55/58** |
| Detections matched with AIS | 56 | 63 |
| Uncertain | 43 | 5 |
| Dark candidates | 2 | 1 |

## Deleting AIS on purpose

There is no list of real dark ships to test against, so the AIS of matched ships was deleted to see whether the system would flag them. On the Kattegat scene, over 300 trials:

- 94.2% of the deleted ships were flagged where AIS reception is good
- no ship that kept its AIS was flagged
- 9.8% of the deleted ships were paired with a nearby ship by mistake
- when the signal stops 45 minutes before the image, 96.7% are still paired with the right ship

## Strange behaviour

Four kinds of fake behaviour were added to real tracks from a day the models had not seen. The table shows how many were caught while 1% of normal tracks raised a false alarm.

| Behaviour | Transformer only | With XGBoost | XGBoost that never saw this kind |
|---|---|---|---|
| Zigzag | 90% | 92% | 20% |
| Circling | 52% | 88% | 41% |
| Sudden stop | 0% | 80% | 8% |
| False speed | 1% | 91% | 15% |

The last column is the honest estimate for a trick nobody has thought of yet. It is much lower. The Transformer was redesigned once after its first version did badly on this same day, so these numbers may be slightly optimistic.

## Assistant

It was tested on four different sets of 50 questions and fixed after each of the first three: 44, 44, 46 and finally **48** correct, with a median time of 2.6 seconds. No answer accused a ship. In the second set it fell for 2 of 10 trap questions: it guessed where a ship would be tomorrow, and gave today's score when asked about last week. Both kinds are now blocked by code, and no later answer guessed about another day. In the third set the model twice made up a ship length (145 m for a 42 m ship). The evidence check caught both, so they were never shown.
