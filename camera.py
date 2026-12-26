import cv2


def preview():
    camera = cv2.VideoCapture(0)  # 0 selects the default camera.
    try:
        if not camera.isOpened():
            raise SystemExit("Check camera permissions and close other camera apps.")
        while True:
            ok, frame = camera.read()  # Read one image from the live feed.
            if not ok:
                raise SystemExit("Could not read a frame. Restart the preview.")
            cv2.imshow("Camera - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    preview()
