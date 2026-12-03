"""
Sumber gambar untuk deteksi: file video, kamera USB, atau Raspberry Pi Camera Module 3 Wide (picamera2).
Semua sumber dibungkus jadi objek dengan read() -> (ret, frame_BGR) dan release(), sama seperti
cv2.VideoCapture, jadi detect.py tidak perlu tahu kamera apa yang dipakai.

config.SUMBER_VIDEO:
    "picamera"      -> Camera Module 3 / 3 Wide lewat picamera2 (hanya di Raspberry Pi)
    0, 1, ...       -> kamera USB / dashcam mode UVC
    "path/file.mp4" -> file video
"""
import subprocess
import sys
import time

import cv2

import config


class KameraPi:
    """Camera Module 3 Wide (sensor IMX708, 120 derajat) lewat picamera2.

    Catatan:
    - picamera2 dipasang lewat apt (python3-picamera2), bukan pip, jadi venv harus dibuat dengan
      --system-site-packages (lihat raspi/setup_raspi.sh).
    - Format "RGB888" di picamera2 urutan byte-nya B,G,R -> langsung cocok untuk OpenCV/YOLO.
    - Mode HDR sensor IMX708 hanya jalan di resolusi 2304x1296 atau lebih kecil; diaktifkan lewat
      v4l2-ctl SEBELUM kamera dibuka (dipakai untuk mengurangi silau matahari, arahan dospem).
    """

    def __init__(self):
        if config.KAMERA_HDR:
            self._atur_hdr(True)
        from picamera2 import Picamera2
        try:
            from libcamera import controls
        except ImportError:
            controls = None

        self.cam = Picamera2()
        lebar, tinggi = config.KAMERA_RESOLUSI
        konf = self.cam.create_video_configuration(
            main={"size": (lebar, tinggi), "format": "RGB888"},
            # Mode sensor 2304x1296 = seluruh sensor di-binning 2x2 -> sudut pandang 120 derajat penuh
            # (mode 1536x864 memotong tepi gambar) dan satu-satunya mode yang mendukung HDR.
            sensor={"output_size": config.KAMERA_MODE_SENSOR},
            controls={"FrameRate": config.KAMERA_FPS},
            buffer_count=4,
            **self._transform(),
        )
        self.cam.configure(konf)
        self.cam.start()
        if controls is not None:
            try:
                # Fokus otomatis terus-menerus (jarak ke aspal berubah saat motor bergoyang)
                self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous,
                                       "AfSpeed": controls.AfSpeedEnum.Fast})
            except Exception as e:   # kamera tanpa autofocus (mis. CM3 versi NoIR lama)
                print(f"⚠️  Autofocus tidak diatur: {e}")
        time.sleep(1.0)   # beri waktu auto-exposure menyesuaikan cahaya
        print(f"📷 Camera Module 3 aktif {lebar}x{tinggi} @ {config.KAMERA_FPS} fps, "
              f"HDR {'ON' if config.KAMERA_HDR else 'OFF'}")

    @staticmethod
    def _transform():
        """Putar 180 derajat kalau kamera terpasang terbalik di bracket (KAMERA_PUTAR_180)."""
        if not config.KAMERA_PUTAR_180:
            return {}
        from libcamera import Transform
        return {"transform": Transform(hflip=1, vflip=1)}

    @staticmethod
    def _atur_hdr(nyala):
        """HDR IMX708 diatur lewat kontrol v4l2 di sub-device sensor (biasanya v4l-subdev0)."""
        for dev in ("/dev/v4l-subdev0", "/dev/v4l-subdev1", "/dev/v4l-subdev2"):
            hasil = subprocess.run(["v4l2-ctl", "--set-ctrl", f"wide_dynamic_range={int(nyala)}",
                                    "-d", dev], capture_output=True, text=True)
            if hasil.returncode == 0:
                return True
        print("⚠️  HDR tidak bisa diaktifkan (v4l2-ctl tidak ada / kamera bukan IMX708). Lanjut tanpa HDR.")
        return False

    def read(self):
        try:
            return True, self.cam.capture_array("main")
        except Exception as e:
            print(f"❌ Gagal ambil gambar kamera: {e}")
            return False, None

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return float(config.KAMERA_FPS)
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(config.KAMERA_RESOLUSI[0])
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(config.KAMERA_RESOLUSI[1])
        return 0.0

    def release(self):
        try:
            self.cam.stop()
            self.cam.close()
        finally:
            if config.KAMERA_HDR:
                self._atur_hdr(False)


def buka_sumber(sumber=None):
    """Buka sumber gambar sesuai config.SUMBER_VIDEO (atau argumen `sumber`)."""
    sumber = config.SUMBER_VIDEO if sumber is None else sumber
    if isinstance(sumber, str) and sumber.isdigit():
        sumber = int(sumber)

    if sumber == "picamera":
        try:
            return KameraPi()
        except ImportError:
            print("❌ picamera2 tidak ditemukan. Di Raspberry Pi: sudo apt install python3-picamera2, "
                  "lalu buat venv dengan --system-site-packages (raspi/setup_raspi.sh).")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Camera Module tidak bisa dibuka: {e}\n"
                  f"   Cek kabel FFC (sisi biru menghadap klip), lalu: rpicam-hello --list-cameras")
            sys.exit(1)

    cap = cv2.VideoCapture(sumber)
    if isinstance(sumber, int):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # ambil frame terbaru, bukan antrean lama (inferensi lambat)
        lebar, tinggi = config.KAMERA_RESOLUSI
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
        cap.set(cv2.CAP_PROP_FPS, config.KAMERA_FPS)
    if not cap.isOpened():
        print(f"❌ Sumber video tidak bisa dibuka: {sumber}")
        sys.exit(1)
    return cap


def adalah_kamera(sumber=None):
    """True kalau sumbernya kamera langsung (bukan file), artinya frame datang secara real-time."""
    sumber = config.SUMBER_VIDEO if sumber is None else sumber
    return sumber == "picamera" or isinstance(sumber, int) or (isinstance(sumber, str) and sumber.isdigit())
