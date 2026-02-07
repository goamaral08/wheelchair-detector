import os
from pathlib import Path
from ultralytics import YOLO

WHEELCHAIR_CLASS_ID = 0  # names: ['wheelchair', 'chair']

def main():
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "model" / "best.onnx"
    input_dir = base_dir / "input"
    output_dir = base_dir / "output"

    conf = float(os.environ.get("CONF", "0.50"))
    imgsz = int(os.environ.get("IMGSZ", "960"))
    print("[DEBUG] CONF LIDO =", conf)

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in input_dir.rglob("*") if p.suffix.lower() in exts]
    if not images:
        print(f"[WARN] Sem imagens em {input_dir}. Coloca imagens em ./app/input e volta a correr.")
        return

    print(f"[INFO] Modelo: {model_path}")
    print(f"[INFO] Imagens: {len(images)} | conf={conf} imgsz={imgsz}")
    print(f"[INFO] A filtrar apenas classe wheelchair (id={WHEELCHAIR_CLASS_ID})")

    model = YOLO(str(model_path))

    model.predict(
        source=str(input_dir),
        imgsz=imgsz,
        conf=conf,
        classes=[WHEELCHAIR_CLASS_ID],
        save=True,
        project=str(output_dir),
        name="pred",
        exist_ok=True,
        verbose=False,
    )

    print("[OK] Terminado. Resultados em ./app/output/pred")

if __name__ == "__main__":
    main()
