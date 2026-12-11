"""Make a QR code PNG for a link (uses OpenCV, already installed for the app) and check it decodes.

Usage: python -m src.reporting.make_qr "https://youtu.be/XXXX" report/figures/qr_video.png
Then rebuild the poster with --video "https://youtu.be/XXXX".
"""
import sys

import cv2


def main():
    url, out = sys.argv[1], sys.argv[2]
    q = cv2.QRCodeEncoder.create().encode(url)
    img = cv2.resize(q, (q.shape[1] * 20, q.shape[0] * 20), interpolation=cv2.INTER_NEAREST)
    img = cv2.copyMakeBorder(img, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(out, img)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.imread(out))
    print("saved", out, "| decodes correctly:", decoded == url)


if __name__ == "__main__":
    main()
