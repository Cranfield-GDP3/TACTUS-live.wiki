To use the full TACTUS project, here is some lines of code.

Make sure every libraries are installed by running `pip install -e ./path/to/tactus_live`.

## Import the libraries

```python
from pathlib import Path
from tactus_yolov7 import Yolov7, resize
from tactus_data import retracker
from deep_sort_realtime.deepsort_tracker import DeepSort
```

## Load the model weights

It is going to install yolov7 weights automatically

```python
MODEL_WEIGHTS_PATH = Path("data", "raw", "model", "yolov7-w6-pose.pt")
model_yolov7 = Yolov7(MODEL_WEIGHTS_PATH, device="cuda:0") # or device = "cpu"
deepsort_tracker = DeepSort(n_init=3, max_age=5)
```

## Extract and track skeletons

The input image needs to be resize because yolo requires a size dividable by 64 in each dimension.

```python
for np_img in frames_of_video:
    img = resize(np_img)
    skeletons = model_yolov7.predict_frame(img)
    skeletons = retracker.deepsort_track_frame(deepsort_tracker, img, skeletons)
```