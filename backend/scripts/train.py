from pathlib import Path
import os

import yaml
from roboflow import Roboflow
from ultralytics import YOLO


def main() -> None:
    api_key = os.environ["ROBOFLOW_API_KEY"]
    workspace = os.environ["ROBOFLOW_WORKSPACE"]
    project_name = os.environ["ROBOFLOW_PROJECT"]
    version_number = int(os.getenv("ROBOFLOW_VERSION", "5"))
    dataset_format = os.getenv("ROBOFLOW_FORMAT", "yolov8")
    epochs = int(os.getenv("EPOCHS", "10"))
    image_size = int(os.getenv("IMGSZ", "640"))
    batch_size = int(os.getenv("BATCH", "16"))
    device = os.getenv("DEVICE", "0")
    workers = int(os.getenv("WORKERS", "2"))
    project_dir = os.getenv("TRAIN_PROJECT", "RoadGuard")
    run_name = os.getenv("RUN_NAME", "PotholeDetection")
    output_dir = Path(os.getenv("ROBOFLOW_OUTPUT_DIR", "data")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = (
        Roboflow(api_key=api_key)
        .workspace(workspace)
        .project(project_name)
        .version(version_number)
        .download(dataset_format, location=str(output_dir))
    )

    data_yaml_path = Path(dataset.location) / "data.yaml"
    config = yaml.safe_load(data_yaml_path.read_text())
    config["path"] = dataset.location
    data_yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=device,
        workers=workers,
        project=project_dir,
        name=run_name,
    )


if __name__ == "__main__":
    main()
