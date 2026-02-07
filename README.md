# Wheelchair Detector

This project implements an **object detection system** based on **YOLOv8**, trained to detect **wheelchairs** in images.

The model also includes the class **chair** to improve the distinction between **wheelchairs** and **regular chairs**, reducing false positives and making detection more robust.

The project is designed to run fully using **Docker Compose**, automatically generating annotated output images with bounding boxes.

---

## Features

- Object detection on images (bounding boxes)
- Supported classes:
  - `wheelchair`
  - `chair`
- Model exported to **ONNX**
- Fully runnable using Docker Compose
- Automatically generates annotated outputs

---

## Project Structure

```

wheelchair-detector/
│
├── app/
│   ├── predict.py
│   ├── model/
│   │   └── best.onnx
│   ├── input/
│   └── output/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md

````

---

## Important Files

- `app/predict.py` -> Runs inference on all images inside `./app/input` and saves annotated results into `./app/output/pred`
- `app/model/best.onnx` -> Exported YOLOv8 ONNX model used for inference
- `app/input/` -> Folder where input images must be placed
- `app/output/` -> Folder where predictions are written automatically
- `Dockerfile` -> Defines the Docker image build process and installs required dependencies
- `docker-compose.yml` -> Main entry point to run the project with a single command
- `requirements.txt` -> Python dependencies required to run the model (ONNX inference) inside Docker.

---

## Requirements

- Docker Desktop installed
- Docker Compose available

Check installation:

```bash
docker --version
docker compose version
````

---

## Quick Start (Docker Compose)

### 1) Add test images

Place images inside:

```
./app/input/
```

Supported formats:

* `.jpg`
* `.jpeg`
* `.png`
* `.bmp`
* `.webp`

---

### 2) Run the project

From the root project folder:

```bash
docker compose up --build
```

The container will automatically:

* load the ONNX model
* run detection on all images inside `./app/input`
* save annotated results into `./app/output`

---

### 3) View results

Annotated images with bounding boxes will be saved in:

```
./app/output/pred/
```

---

## Configuration

The project can be configured through environment variables inside `docker-compose.yml`.

Example configuration:

```yaml
services:
  detector:
    build: .
    container_name: wheelchair-detector
    environment:
      - CONF=0.45
      - IMGSZ=960
    volumes:
      - ./app/input:/app/app/input
      - ./app/output:/app/app/output
```

---

### CONF (Confidence Threshold)

Defines the minimum confidence score required for detections.

Example:

```yaml
environment:
  - CONF=0.45
```

---

### IMGSZ (Inference Image Size)

Defines the resolution used during inference.

Example:

```yaml
environment:
  - IMGSZ=960
```

---

## Dockerfile

The project uses a lightweight Docker image based on Python 3.12.  
The Dockerfile installs the required system dependencies for OpenCV and runs the inference script automatically.

Example:
```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

CMD ["python", "app/predict.py"]
```
---

## Dataset

The dataset was created by combining two public datasets from Roboflow Universe:

---

### Chair Dataset

* URL: [https://universe.roboflow.com/middleware/chair-64jcx](https://universe.roboflow.com/middleware/chair-64jcx)
* Date: 2024-01-04
* License: Public Domain
* Provided by: Roboflow user

---

### Wheelchair Dataset

* URL: [https://universe.roboflow.com/benc/wheelchair-grmuz](https://universe.roboflow.com/benc/wheelchair-grmuz)
* Date: 2024-03-27
* License: CC BY 4.0
* Provided by: Roboflow user

---

## Training

Training was performed using **Ultralytics YOLOv8**.

---

### Training Script (`train.py`)

```python
from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")
    model.train(
        data="data.yaml",
        imgsz=640,
        epochs=30,
        batch=8,
        device=0,
        workers=4,
    )

if __name__ == "__main__":
    main()
```

---

### Dataset Configuration (`data.yaml`)

Example configuration:

```yaml
path: .
train: images/train
val: images/val
test: images/test

nc: 2
names: ['wheelchair', 'chair']
```

---

### Training Command

Training using YOLOv8 nano:

```bash
yolo detect train data=data.yaml model=yolov8n.pt imgsz=640 epochs=30 batch=8 device=0
```

Training results are stored in:

```
runs/detect/trainX/
```

The best model is saved as:

```
runs/detect/trainX/weights/best.pt
```

---

## Export to ONNX

After training, the model was exported to ONNX:

```bash
yolo export model=runs/detect/trainX/weights/best.pt format=onnx imgsz=960
```

The exported file is generated as:

```
runs/detect/trainX/weights/best.onnx
```

This file was copied into:

```
./app/model/best.onnx
```

---

## Local Inference (Without Docker)

The model can also be executed locally:

```bash
python app/predict.py
```

This script:

* reads images from `./app/input`
* saves annotated results into `./app/output/pred`

---

## Output

The system automatically generates:

* annotated images with bounding boxes
* detection metadata (depending on Ultralytics configuration)

---

## Notes

* If `./app/input` is empty, the program will stop with a warning.
* The folder `./app/output` is created automatically.
* The ONNX model is loaded automatically at runtime.

