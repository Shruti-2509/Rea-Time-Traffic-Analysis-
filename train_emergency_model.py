from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, List

from ultralytics import YOLO


def write_dataset_yaml(
    yaml_path: Path,
    train_images: Path,
    val_images: Path,
    class_names: List[str],
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        """
        train: %s
        val: %s

        nc: %d
        names: %s
        """
        % (
            train_images.as_posix(),
            val_images.as_posix(),
            len(class_names),
            class_names,
        )
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an emergency vehicle detection model for ambulance, fire truck, and police vehicle."
    )
    parser.add_argument(
        "--train-images",
        type=Path,
        default=Path("data/emergency_dataset/train/images"),
        help="Path to training images directory.",
    )
    parser.add_argument(
        "--val-images",
        type=Path,
        default=Path("data/emergency_dataset/val/images"),
        help="Path to validation images directory.",
    )
    parser.add_argument(
        "--train-labels",
        type=Path,
        default=Path("data/emergency_dataset/train/labels"),
        help="Path to training labels directory.",
    )
    parser.add_argument(
        "--val-labels",
        type=Path,
        default=Path("data/emergency_dataset/val/labels"),
        help="Path to validation labels directory.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLO model to fine-tune.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for training.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/train_emergency"),
        help="Output directory for training results.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="emergency_yolo",
        help="Name for the training experiment.",
    )
    parser.add_argument(
        "--export-path",
        type=Path,
        default=Path("emergency_model.pt"),
        help="Path to copy the best trained weights for dashboard use.",
    )
    return parser.parse_args()


def build_data_config(train_images: Path, val_images: Path, class_names: List[str]) -> Dict[str, object]:
    return {
        "train": train_images.as_posix(),
        "val": val_images.as_posix(),
        "nc": len(class_names),
        "names": class_names,
    }


def main() -> None:
    args = parse_arguments()

    if not args.train_images.exists() or not args.val_images.exists():
        raise FileNotFoundError(
            "Training and validation image directories must exist before training. "
            "Create them with YOLO-format labels in parallel label directories."
        )

    if not args.train_labels.exists() or not args.val_labels.exists():
        raise FileNotFoundError(
            "Training and validation label directories must exist before training. "
            "Each image should have a corresponding .txt label file."
        )

    data_config = build_data_config(args.train_images, args.val_images, [
        "ambulance",
        "fire_truck",
        "police_vehicle",
    ])

    yaml_path = Path("data/emergency_data.yaml")
    yaml_path.write_text(
        f"train: {data_config['train']}\nval: {data_config['val']}\nnc: {data_config['nc']}\nnames: {data_config['names']}\n"
    )

    print(f"Starting emergency YOLO training with config: {yaml_path}")
    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project),
        name=args.name,
    )

    best_weights = args.project / args.name / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy(best_weights, args.export_path)
        print(f"Training finished. Copied best weights to {args.export_path} for dashboard use.")
    else:
        print("Training finished, but the best weights file could not be located.")
        print(f"Check the training output directory and copy the desired weights to {args.export_path}.")
        if os.name == "nt":
            print(
                f"Example: copy \"{best_weights}\" \"{args.export_path}\""
            )
        else:
            print(
                f"Example: cp \"{best_weights}\" \"{args.export_path}\""
            )


if __name__ == "__main__":
    main()
