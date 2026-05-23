"""CLI: Demo en vivo usando la webcam e inferencia en tiempo real con YOLOv8.

Lee los frames de tu cámara local, los pasa por tu modelo entrenado de YOLOv8
y dibuja en directo las cajas (bounding boxes), las etiquetas de tus 20 clases
y el porcentaje de confianza.

Uso:
    python scripts/run_webcam_demo.py --weights data/processed/yolo_best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

print("[boot] entrypoint reached")
print("[boot] importing project modules (cv2 + ultralytics)...")

# Alinear paths con el ecosistema del proyecto para importar utils
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
from rich.console import Console  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from grocery_detection.utils.config import repo_root  # noqa: E402

console = Console()


def main() -> int:
    parser = argparse.ArgumentParser(description="Demo en vivo con Webcam usando tu modelo YOLOv8.")
    parser.add_argument(
        "--weights",
        default="data/processed/yolo_best.pt",
        help="Ruta relativa o absoluta al archivo .pt de tus pesos entrenados.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Umbral mínimo de confianza (0.0 a 1.0) para mostrar un objeto.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Dispositivo de ejecución ('cpu' para tu procesador o 'cuda' si tienes GPU dedicada).",
    )
    parser.add_argument(
        "--cam-id",
        type=int,
        default=0,
        help="ID de la cámara de tu ordenador (0 suele ser la integrada por defecto).",
    )
    args = parser.parse_args()

    root = repo_root()
    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = root / weights_path

    console.print(f"[setup] Buscando pesos en: [cyan]{weights_path}[/cyan]")
    if not weights_path.exists():
        console.print(f"[red]Error: No se encuentra el archivo de pesos en {weights_path}[/red]")
        console.print(
            "[yellow]Consejo: Descarga el 'best.pt' de tu Google Drive de Colab y "
            "guárdalo en tu ordenador local en 'data/processed/yolo_best.pt' o usa "
            "el parámetro --weights para decirle al script dónde está.[/yellow]"
        )
        return 1

    # 1. Cargar el cerebro (Pesos del .pt)
    console.print("[setup] Cargando modelo en memoria...")
    model = YOLO(str(weights_path))
    console.print("[setup] ¡Modelo YOLO listo!")

    # 2. Conectar la Webcam
    console.print(f"[setup] Inicializando webcam (ID: {args.cam_id})...")
    cap = cv2.VideoCapture(args.cam_id)

    if not cap.isOpened():
        console.print(f"[red]Error: No se puede acceder a la cámara con ID {args.cam_id}.[/red]")
        return 1

    console.print("\n[bold green]¡Demo en vivo activada![/bold green]")
    console.print("[info] Se abrirá una ventana flotante. Para cerrarla, haz clic en ella y pulsa la tecla [bold]'q'[/bold].\n")

    try:
        while True:
            # Capturar el frame actual de la cámara
            ret, frame = cap.read()
            if not ret:
                console.print("[red]Error: Se ha perdido la señal de la cámara.[/red]")
                break

            # Pasar la imagen por el modelo de Deep Learning
            # verbose=False evita que la terminal se sature con texto por cada frame
            results = model.predict(frame, conf=args.conf, device=args.device, verbose=False)

            # Dibujar las bboxes y etiquetas en caliente usando la función integrada de YOLOv8
            annotated_frame = results[0].plot()

            # Mostrar el resultado final en la ventana
            cv2.imshow("GroceryTracker - YOLOv8 Live Demo (ABP)", annotated_frame)

            # Escuchar el teclado. Si el usuario pulsa la tecla 'q', rompemos el bucle.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                console.print("[info] Saliendo por petición del usuario...")
                break
    finally:
        # 3. Limpieza de recursos al cerrar (Súper importante en OpenCV)
        cap.release()
        cv2.destroyAllWindows()
        console.print("[info] Recursos de la cámara liberados correctamente.")
        console.print("[bold green]Demo finalizada con éxito.[/bold green]")

    return 0


if __name__ == "__main__":
    sys.exit(main())