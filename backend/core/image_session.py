"""Disk persistence for image results so they survive an engine restart or crash.

Each analysed image is kept under ``<root>/<key>/``:

* ``image.png`` - the source image (written once);
* ``result.json`` - every colony with its mask as COCO RLE (lossless), labels and
  confidences, plus the health summary and scene evaluation.

``session.json`` lists the images of the most recent batch (or single analyses) in
order, so the engine can offer that session again after a restart. Files are written
to a temporary name and renamed, so a crash never leaves a half-written result.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

_MASK_KEYS = ("mask", "segmentation")


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def _atomic_write(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def encode_mask(mask: np.ndarray) -> Dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(rle["size"]), "counts": rle["counts"].decode("ascii")}


def decode_mask(rle: Dict[str, Any]) -> np.ndarray:
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}).astype(bool)


class ImageSessionStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._lock = threading.Lock()
        self._session_path = os.path.join(root, "session.json")

    # ---------------------------------------------------------------- paths
    def _key(self, image_name: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", image_name)[:80]
        digest = hashlib.sha1(image_name.encode("utf-8")).hexdigest()[:10]
        return f"{safe}-{digest}"

    def _dir(self, image_name: str) -> str:
        return os.path.join(self.root, self._key(image_name))

    def image_path(self, image_name: str) -> str:
        return os.path.join(self._dir(image_name), "image.png")

    def has(self, image_name: str) -> bool:
        return os.path.isfile(os.path.join(self._dir(image_name), "result.json")) and os.path.isfile(
            self.image_path(image_name)
        )

    # -------------------------------------------------------------- session
    def session_names(self) -> List[str]:
        try:
            with open(self._session_path, "r", encoding="utf-8") as f:
                names = json.load(f).get("images", [])
        except (OSError, ValueError):
            return []
        return [n for n in names if self.has(n)]

    def start_session(self, image_names: List[str]) -> None:
        with self._lock:
            _atomic_write(self._session_path, json.dumps({"started_at": time.time(), "images": list(image_names)}).encode())

    def _add_to_session(self, image_name: str) -> None:
        try:
            with open(self._session_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {"started_at": time.time(), "images": []}
        if image_name not in data["images"]:
            data["images"].append(image_name)
            _atomic_write(self._session_path, json.dumps(data).encode())

    # ----------------------------------------------------------------- save
    def save(
        self,
        image_name: str,
        pil_img: Image.Image,
        masks_info: List[Dict[str, Any]],
        health_summary: Optional[Dict[str, Any]] = None,
        scene_eval: Optional[Dict[str, Any]] = None,
        human_edited: bool = False,
    ) -> None:
        colonies = []
        for m in masks_info:
            mask = next((m[k] for k in _MASK_KEYS if isinstance(m.get(k), np.ndarray)), None)
            entry = {k: _to_jsonable(v) for k, v in m.items() if k not in _MASK_KEYS and not isinstance(v, np.ndarray)}
            entry["mask_rle"] = encode_mask(mask) if mask is not None else None
            colonies.append(entry)
        payload = {
            "image_name": image_name,
            "saved_at": time.time(),
            "human_edited": bool(human_edited),
            "width": pil_img.width,
            "height": pil_img.height,
            "health_summary": _to_jsonable(health_summary or {}),
            "scene_eval": _to_jsonable(scene_eval or {}),
            "colonies": colonies,
        }
        with self._lock:
            d = self._dir(image_name)
            os.makedirs(d, exist_ok=True)
            if not os.path.isfile(self.image_path(image_name)):
                import io

                buf = io.BytesIO()
                pil_img.convert("RGB").save(buf, format="PNG")
                _atomic_write(self.image_path(image_name), buf.getvalue())
            _atomic_write(os.path.join(d, "result.json"), json.dumps(payload).encode())
            self._add_to_session(image_name)

    # ----------------------------------------------------------------- load
    def load(self, image_name: str) -> Optional[Tuple[Image.Image, List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], bool]]:
        if not self.has(image_name):
            return None
        with open(os.path.join(self._dir(image_name), "result.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        pil_img = Image.open(self.image_path(image_name)).convert("RGB")
        masks_info = []
        for c in data.get("colonies", []):
            m = dict(c)
            rle = m.pop("mask_rle", None)
            if rle:
                mask = decode_mask(rle)
                m["mask"] = mask
                m["segmentation"] = mask
            for key in ("color_rgb", "instance_color_rgb"):
                if isinstance(m.get(key), list):
                    m[key] = tuple(m[key])
            masks_info.append(m)
        return pil_img, masks_info, data.get("health_summary") or {}, data.get("scene_eval") or {}, bool(data.get("human_edited"))
