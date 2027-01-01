"""Offline calibration of the bench-width output in the five-region YOLO model.

Use a separate base model and the original 1920x1080, 90% UI training recording.
See docs/v2.12.0/备战/五区标定微调.md for the split and validation protocol.
Nothing in the runtime path imports this module or requires onnx.
"""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from regions import REFERENCE


def samples(video, selected):
    """Decode sequentially. Column 'frame' is one-based, as in the video tool."""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        for frame in range(1, max(selected) + 1):
            if not cap.grab():
                raise ValueError(f'Cannot decode frame {frame}')
            if frame not in selected:
                continue
            ok, bgr = cap.retrieve()
            if not ok or bgr.shape != (1080, 1920, 3):
                raise ValueError(f'Expected a 1920x1080 frame at {frame}')
            yield cv2.resize(bgr[440:], (384, 128), interpolation=cv2.INTER_AREA)
    finally:
        cap.release()


def views(images):
    rng = np.random.default_rng(513)
    for image in images:
        yield image, 1., 0., 0., 1.
        # Eight synthetic views together have the weight of one real frame.
        for _ in range(8):
            scale = rng.uniform(.935, 1.035)
            tx = 192 * (1-scale) + rng.uniform(-7, 7)
            ty = 64 * (1-scale) + rng.uniform(-4, 4)
            transform = np.float32([[scale, 0, tx], [0, scale, ty]])
            augmented = cv2.warpAffine(image, transform, (384, 128),
                                       borderMode=cv2.BORDER_REPLICATE)
            augmented = cv2.convertScaleAbs(augmented, alpha=rng.uniform(.6, 1.2),
                                             beta=rng.uniform(-12, 12))
            yield augmented, scale, tx, ty, .125


def solve(rows):
    """Constrain the log-width correction to the segment from prediction to prior."""
    if not rows:
        raise ValueError('No aligned bench detections in training data')
    predicted, target, weight = np.asarray(rows, dtype=np.float64).T
    denominator = np.sum(weight * predicted * predicted)
    if denominator <= 0:
        raise ValueError('No width variation in training data')
    gain = np.sum(weight * predicted * target) / denominator
    if not math.isfinite(gain):
        raise ValueError('Invalid observations')
    return float(np.clip(gain, 0., 1.))


def fit(model, images):
    net = cv2.dnn.readNetFromONNX(np.fromfile(model, np.uint8))
    left, top, right, bottom = REFERENCE[1]
    rows = []
    for image, scale, tx, ty, weight in views(images):
        net.setInput(cv2.dnn.blobFromImage(image, 1/255.))
        grid = net.forward().reshape(5, 5, 8, 24)[1]
        y, x = np.unravel_index(np.argmax(grid[0]), grid[0].shape)
        if grid[0, y, x] < math.log(.52/.48):
            continue
        u, v = 1/(1+np.exp(-grid[1:3, y, x]))
        expected_x = (left + right) / 2 * scale + tx * 5
        expected_y = (top + bottom - 880) / 2 * scale + ty * 5 + 440
        if (abs((x+u)*80 - expected_x) <= 35
                and abs((y+v)*80+440 - expected_y) <= 18):
            rows.append((grid[3, y, x], np.log(scale), weight))
    return solve(rows), len(rows)


def export(source, dest, gain):
    import onnx
    from onnx import numpy_helper
    if not 0 <= gain <= 1:
        raise ValueError('Invalid calibration gain')
    model = onnx.load(source)
    head = model.graph.node[-1]
    if head.op_type != 'Conv' or len(head.input) != 3:
        raise ValueError('Unexpected output layer')
    params = {p.name: p for p in model.graph.initializer}
    for key, shape in zip(head.input[1:], ((25, 48, 1, 1), (25,))):
        param = params[key]
        array = numpy_helper.to_array(param).copy()
        if array.shape != shape:
            raise ValueError(f'Unexpected shape for {key}')
        # Output 5 * class 1 + channel 3 is solely the bench log-width.
        array[8] *= np.float64(gain)
        param.CopyFrom(numpy_helper.from_array(array, key))
    onnx.checker.check_model(model)
    payload = model.SerializeToString()
    with Path(dest).open('xb') as out:
        out.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest', type=Path, default=(
        Path(__file__).parent / 'docs/v2.12.0/备战/五区标定样本.csv'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path. Existing models will not be overwritten.')
    with args.manifest.open(encoding='utf-8-sig', newline='') as fp:
        selected = {int(row['frame']) for row in csv.DictReader(fp)
                    if row['split'] == 'train' and row['state'] == '普通商店'}
    if not selected or min(selected) < 1:
        parser.error('Missing valid training frames')
    cv2.setNumThreads(1)
    gain, count = fit(args.base, samples(args.video, selected))
    export(args.base, args.output, gain)
    print(f'{len(selected)} training frames, {count} aligned views, gain={gain:.12f}')


if __name__ == '__main__':
    main()
