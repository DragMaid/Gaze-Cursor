import cv2


def get_lm_points(lm, head_extractor):
    """Capture a frame and extract landmark points."""
    frame = head_extractor.read()
    lm_result = lm.detect(frame)
    points = head_extractor.get_points(frame, lm_result)
    if head_extractor.view:
        head_extractor.show(frame)
    return points


def calibrate(calibrator, lm, head_extractor):
    """Run calibration UI until complete or quit."""
    while True:
        points = get_lm_points(lm, head_extractor)

        calibrator.run(points)

        if not calibrator.is_calibrating:
            break

        if cv2.waitKey(1) == ord("q"):
            break
