from PyQt5 import QtWidgets, QtGui, uic
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap
import cv2
import numpy as np
import sys

# Load UI class dynamically from design.ui
qtcreator_file = "design.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)

        # Internal state
        self.image_path = None  # Path to the selected image file
        self.gray_image = None  # Grayscale image as NumPy array
        self.gradient_magnitude = None  # Last computed gradient magnitude (uint8)

        # ── Connect buttons to their functions ──
        self.btn_parcourir.clicked.connect(self.get_image)
        self.btn_validate_filter.clicked.connect(self.apply_first_derivative)
        self.btn_validate_seuil.clicked.connect(self.compute_gradient_edges)
        self.btn_laplacian.clicked.connect(self.apply_laplacian)
        self.btn_log.clicked.connect(self.apply_log)
        self.btn_canny.clicked.connect(self.apply_canny)

    # ─────────────────────────────────────────────────────────────
    # Utility: Convert OpenCV image → QPixmap
    # ─────────────────────────────────────────────────────────────
    def cvToPixmap(self, img_opencv):
        """Convertit une image OpenCV (niveaux de gris ou BGR) en QPixmap."""
        if img_opencv is None:
            return QPixmap()
        if len(img_opencv.shape) == 2:
            # Grayscale image
            h, w = img_opencv.shape
            q_img = QtGui.QImage(
                img_opencv.data, w, h, w,
                QtGui.QImage.Format_Grayscale8
            )
        else:
            # Color image: convert BGR → RGB
            img_rgb = cv2.cvtColor(img_opencv, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            q_img = QtGui.QImage(
                img_rgb.data, w, h, w * ch,
                QtGui.QImage.Format_RGB888
            )
        return QPixmap.fromImage(q_img)

    # ─────────────────────────────────────────────────────────────
    # Utility: Display an OpenCV image inside a QLabel widget
    # ─────────────────────────────────────────────────────────────
    def makeFigure(self, widget_label, img_opencv):
        """Affiche une image OpenCV dans un QLabel en conservant le ratio."""
        pixmap = self.cvToPixmap(img_opencv)
        widget_label.setPixmap(
            pixmap.scaled(
                widget_label.width(),
                widget_label.height(),
                QtCore.Qt.KeepAspectRatio  # type: ignore
            )
        )

    # ─────────────────────────────────────────────────────────────
    # 1. Browse & load image → display grayscale
    # ─────────────────────────────────────────────────────────────
    def get_image(self):
        """Parcourir les fichiers, charger l'image et l'afficher en niveaux de gris."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Sélectionner une image",
            "",
            "Images (*.jpg *.jpeg *.png)"
        )
        if not file_path:
            return

        self.image_path = file_path
        img = cv2.imread(file_path)

        if img is None:
            QMessageBox.critical(self, "Erreur", "Impossible de charger l'image sélectionnée.")
            return

        # Convert to grayscale and store
        self.gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.gradient_magnitude = None  # Reset previous gradient

        # Display in GrayImg widget
        pixmap = self.cvToPixmap(self.gray_image)
        self.GrayImg.setPixmap(
            pixmap.scaled(self.GrayImg.width(), self.GrayImg.height(), 1)
        )
        self.statusBar().showMessage(f"Image chargée : {file_path}")

    # ─────────────────────────────────────────────────────────────
    # 2. First derivative: Prewitt or Sobel gradient
    # ─────────────────────────────────────────────────────────────
    def apply_first_derivative(self):
        """Calcule le gradient (Prewitt ou Sobel) et affiche la magnitude dans FilteredImg."""
        if self.gray_image is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger une image.")
            return

        if self.radio_prewitt.isChecked():
            # Prewitt kernels
            Hx = np.array([[-1, 0, 1],
                           [-1, 0, 1],
                           [-1, 0, 1]], dtype=np.float64)
            Hy = np.array([[-1, -1, -1],
                           [0, 0, 0],
                           [1, 1, 1]], dtype=np.float64)
            filter_name = "Prewitt"
        else:
            # Sobel kernels
            Hx = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float64)
            Hy = np.array([[-1, -2, -1],
                           [0, 0, 0],
                           [1, 2, 1]], dtype=np.float64)
            filter_name = "Sobel"

        # Apply convolution using CV_64F to capture negative gradient values
        gx = cv2.filter2D(self.gray_image, cv2.CV_64F, Hx)
        gy = cv2.filter2D(self.gray_image, cv2.CV_64F, Hy)

        # Gradient magnitude G = sqrt(Gx² + Gy²)
        mag = np.sqrt(gx ** 2 + gy ** 2)

        # Normalize to [0, 255] and convert to uint8
        mag_res = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Store for use in thresholding step
        self.gradient_magnitude = mag_res

        # Display in FilteredImg widget
        pixmap = self.cvToPixmap(mag_res)
        self.FilteredImg.setPixmap(
            pixmap.scaled(self.FilteredImg.width(), self.FilteredImg.height(), 1)
        )
        self.statusBar().showMessage(f"Filtre {filter_name} appliqué.")

    # ─────────────────────────────────────────────────────────────
    # 3. Gradient thresholding → binary edge image
    # ─────────────────────────────────────────────────────────────
    def compute_gradient_edges(self):
        """Applique un seuillage sur la magnitude du gradient et affiche dans SegmentedImg."""
        if self.gray_image is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger une image.")
            return

        # If gradient hasn't been computed yet, compute it with default Sobel
        if self.gradient_magnitude is None:
            QMessageBox.warning(
                self, "Attention",
                "Veuillez d'abord appliquer un filtre (Prewitt ou Sobel)."
            )
            return

        # Read threshold values from text fields (handle empty input)
        try:
            seuil_bas = int(self.Threshold_1.text()) if self.Threshold_1.text() else 50
        except ValueError:
            seuil_bas = 50

        try:
            seuil_haut = int(self.Threshold_2.text()) if self.Threshold_2.text() else 255
        except ValueError:
            seuil_haut = 255

        # Clamp values to valid range [0, 255]
        seuil_bas = max(0, min(255, seuil_bas))
        seuil_haut = max(0, min(255, seuil_haut))

        # Apply binary thresholding on the gradient magnitude
        _, contours_binaires = cv2.threshold(
            self.gradient_magnitude, seuil_bas, seuil_haut, cv2.THRESH_BINARY
        )

        # Display in SegmentedImg widget
        pixmap = self.cvToPixmap(contours_binaires)
        self.SegmentedImg.setPixmap(
            pixmap.scaled(self.SegmentedImg.width(), self.SegmentedImg.height(), 1)
        )
        self.statusBar().showMessage(
            f"Seuillage appliqué — Seuil bas: {seuil_bas}, Seuil haut: {seuil_haut}"
        )

    # ─────────────────────────────────────────────────────────────
    # 4. Second derivative: Laplacian
    # ─────────────────────────────────────────────────────────────
    def apply_laplacian(self):
        """Applique l'opérateur Laplacien et affiche le résultat dans LaplacienImg."""
        if self.gray_image is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger une image.")
            return

        # Apply Laplacian (CV_64F to capture both positive and negative values)
        laplacian_raw = cv2.Laplacian(self.gray_image, cv2.CV_64F)

        # Convert negative values to positive and cast to uint8 for display
        laplacian = cv2.convertScaleAbs(laplacian_raw)

        # Display in LaplacienImg widget
        pixmap = self.cvToPixmap(laplacian)
        self.LaplacienImg.setPixmap(
            pixmap.scaled(self.LaplacienImg.width(), self.LaplacienImg.height(), 1)
        )
        self.statusBar().showMessage("Laplacien appliqué.")

    # ─────────────────────────────────────────────────────────────
    # 5. Laplacian of Gaussian (LoG)
    # ─────────────────────────────────────────────────────────────
    def apply_log(self):
        """Applique le filtre LoG (Gaussian blur + Laplacien) et affiche dans LoGImg."""
        if self.gray_image is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger une image.")
            return

        # Step 1: Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(self.gray_image, (5, 5), 0)

        # Step 2: Apply Laplacian on the blurred image
        log_raw = cv2.Laplacian(blurred, cv2.CV_64F)
        log_res = cv2.convertScaleAbs(log_raw)

        # Display in LoGImg widget
        pixmap = self.cvToPixmap(log_res)
        self.LoGImg.setPixmap(
            pixmap.scaled(self.LoGImg.width(), self.LoGImg.height(), 1)
        )
        self.statusBar().showMessage("Laplacien of Gaussian (LoG) appliqué.")

    # ─────────────────────────────────────────────────────────────
    # 6. Canny edge detection
    # ─────────────────────────────────────────────────────────────
    def apply_canny(self):
        """Applique l'algorithme de Canny et affiche le résultat dans CannyImg."""
        if self.gray_image is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger une image.")
            return

        # Apply Canny with lower threshold=100, upper threshold=200
        canny_result = cv2.Canny(self.gray_image, 100, 200)

        # Display in CannyImg widget
        pixmap = self.cvToPixmap(canny_result)
        self.CannyImg.setPixmap(
            pixmap.scaled(self.CannyImg.width(), self.CannyImg.height(), 1)
        )
        self.statusBar().showMessage("Détection de contours Canny appliquée (seuils: 100 / 200).")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from PyQt5 import QtCore

    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())
