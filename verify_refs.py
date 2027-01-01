"""用解压后的模型库自检索引。仅验证参考图可检索性，不评估实战准确率。"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import front_library


def verify(root,extra=()):
    rows = json.loads((root / "full.json").read_bytes())
    lib = front_library.load()
    if not lib or len(lib) != len(rows):
        raise ValueError("模型清单与索引不一致")
    cv2.setNumThreads(2)
    errors = []
    if extra and len(extra)+1!=len(lib.views):
        raise ValueError("传入目录数与索引姿态数不同")
    poses = [0] * (4 if lib.gameplay else len(lib.views))
    for folder, i, row in ((f,i,r) for f in (root/"refs",*extra) for i,r in enumerate(rows)):
        if row['operator'] != lib.names[i] or lib.labels[i] != row['name']+' · '+row['skin']:
            raise ValueError(f"条目顺序不一致 {i}")
        file = folder / (row['id'] + ".png")
        if file.resolve().parent != (folder).resolve():
            raise ValueError(row['id'])
        image = cv2.imdecode(np.fromfile(file, np.uint8), -1)
        alpha = image[:, :, 3] / 255.
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        frame = (gray * alpha + 185 * (1-alpha)).astype(np.uint8)
        tile = cv2.resize(frame, (194,175), interpolation=cv2.INTER_AREA)[:,37:158]
        result = lib.match(tile)
        if result: poses[result.pose] += 1
        if not result or result.id != lib.groups[i]:
            errors.append((str(folder)+" "+lib.labels[i], result.label if result else "无结果"))
        if i == len(rows)-1:
            print(folder, poses, "累计未通过",len(errors), flush=True)
    count = len(rows)*(len(extra)+1)
    print(f"参考图匹配到预期外观组 {count-len(errors)}/{count}")
    for expected, actual in errors:
        print(expected, "->", actual)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(verify(Path(sys.argv[1]), [Path(f) for f in sys.argv[2:]]))
