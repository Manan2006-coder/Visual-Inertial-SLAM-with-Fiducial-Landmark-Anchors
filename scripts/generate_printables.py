"""Generate ready-to-print A4 calibration checkerboard and ArUco marker sheets."""

from pathlib import Path
import cv2
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt


OUT_DIR = Path(__file__).resolve().parent.parent / "printables"
MARKERS_DIR = OUT_DIR / "markers"

# A4 at 300 DPI
A4_W_IN, A4_H_IN = 8.27, 11.69
DPI = 300


def generate_checkerboard(cols_inner: int = 9, rows_inner: int = 6, square_mm: float = 24.0) -> Path:
    """Create a 9x6 inner-corner (10x7 squares) landscape A4 calibration checkerboard PDF."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    squares_x = cols_inner + 1  # 10
    squares_y = rows_inner + 1  # 7

    px_per_mm = DPI / 25.4
    sq_px = int(round(square_mm * px_per_mm))
    board_w = squares_x * sq_px
    board_h = squares_y * sq_px

    board = np.full((board_h, board_w), 255, dtype=np.uint8)
    for r in range(squares_y):
        for c in range(squares_x):
            if (r + c) % 2 == 0:
                y0, y1 = r * sq_px, (r + 1) * sq_px
                x0, x1 = c * sq_px, (c + 1) * sq_px
                board[y0:y1, x0:x1] = 0

    png_path = OUT_DIR / "checkerboard_9x6.png"
    cv2.imwrite(str(png_path), board)

    pdf_path = OUT_DIR / "checkerboard_9x6_A4.pdf"
    fig = plt.figure(figsize=(A4_H_IN, A4_W_IN), dpi=DPI)  # Landscape A4
    ax = fig.add_axes([0.08, 0.10, 0.84, 0.78])
    ax.imshow(board, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
    fig.suptitle(
        f"IE415 Camera Calibration Checkerboard ({cols_inner}x{rows_inner} inner corners) | "
        f"Print at 100% Actual Size & measure square side with ruler (target ~{square_mm:.0f} mm)",
        fontsize=10,
        y=0.95,
    )
    fig.savefig(pdf_path, dpi=DPI)
    plt.close(fig)
    return pdf_path


def generate_aruco_markers(num_markers: int = 10, marker_mm: float = 115.0) -> Path:
    """Create DICT_4X4_50 markers ID 0..9 as individual PNGs and a 2-per-page A4 PDF."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MARKERS_DIR.mkdir(parents=True, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px_per_mm = DPI / 25.4
    marker_px = int(round(marker_mm * px_per_mm))
    quiet_px = int(round(12.0 * px_per_mm))  # 12 mm clean white border

    marker_imgs = []
    for marker_id in range(num_markers):
        raw = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
        bordered = cv2.copyMakeBorder(
            raw, quiet_px, quiet_px, quiet_px, quiet_px,
            cv2.BORDER_CONSTANT, value=255,
        )
        png_path = MARKERS_DIR / f"aruco_4x4_id_{marker_id:02d}.png"
        cv2.imwrite(str(png_path), bordered)
        marker_imgs.append((marker_id, bordered))

    pdf_path = OUT_DIR / "aruco_markers_0_to_9_A4.pdf"
    with PdfPages(pdf_path) as pdf:
        for i in range(0, len(marker_imgs), 2):
            fig = plt.figure(figsize=(A4_W_IN, A4_H_IN), dpi=DPI)
            fig.text(
                0.5,
                0.97,
                "IE415 ArUco Landmarks (DICT_4X4_50) — Print at 100% Scale & Measure Black Square Side",
                ha="center",
                va="top",
                fontsize=9.5,
            )

            for slot, (m_id, img) in enumerate(marker_imgs[i : i + 2]):
                # Two vertical slots with clean spacing
                bottom = 0.51 if slot == 0 else 0.06
                ax = fig.add_axes([0.16, bottom, 0.68, 0.41])
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
                ax.set_title(
                    f"Marker ID: {m_id}  (DICT_4X4_50 | target black-square side ~{marker_mm:.0f} mm)",
                    fontsize=10,
                    pad=4,
                )

            pdf.savefig(fig, dpi=DPI)
            plt.close(fig)

    return pdf_path


if __name__ == "__main__":
    cb_pdf = generate_checkerboard()
    ar_pdf = generate_aruco_markers()
    print(f"Generated checkerboard: {cb_pdf}")
    print(f"Generated ArUco markers: {ar_pdf}")
