"""
Shared state, in-memory caches, synchronization primitives, and processor singletons
for ReefVision FastAPI application.
"""

import os
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any
from PIL import Image

# Ensure backend root is on sys.path so 'core' can be imported cleanly
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.models import (
    load_coralscop_model,
    load_bioclip_model,
    load_bleaching_model,
    unload_all_models_from_ram,
    are_models_loaded_in_ram,
)
from core.batch_processor import BatchProcessor
from core.image_session import ImageSessionStore
from core.schema import BaseSegCache, EnrichCache
from core.video import VideoProcessor

# In-memory storage for images and segmentation session cache
_IMAGE_STORE: Dict[str, Image.Image] = {}
_BASE_SEG_CACHE: BaseSegCache = {}
_ENRICH_CACHE: EnrichCache = {}
_OVERLAY_CACHE: Dict[str, str] = {}
_ACTIVE_DEVICE_PREF: str = "auto"
_DEFAULT_CONCURRENCY: int = 1
_SEG_LOCKS: Dict[str, threading.Lock] = {}
_SEG_LOCKS_MUTEX = threading.Lock()


def _get_seg_lock(cache_key: str) -> threading.Lock:
    """Retrieves or creates a thread lock for a given segmentation cache key."""
    with _SEG_LOCKS_MUTEX:
        if cache_key not in _SEG_LOCKS:
            _SEG_LOCKS[cache_key] = threading.Lock()
        return _SEG_LOCKS[cache_key]


# Download progress tracker
_DOWNLOAD_PROGRESS: Dict[str, Any] = {
    "is_downloading": False,
    "overall_pct": 0,
    "current_file": "",
    "detail": "",
}

# Video storage directories
VIDEO_STORAGE_DIR = os.path.join(BACKEND_DIR, "uploads", "videos")
VIDEO_EXPORTS_DIR = os.path.join(BACKEND_DIR, "exports", "video")
os.makedirs(VIDEO_STORAGE_DIR, exist_ok=True)
os.makedirs(VIDEO_EXPORTS_DIR, exist_ok=True)

# Image results saved to disk so they survive an engine restart or crash
IMAGE_EXPORTS_DIR = os.path.join(BACKEND_DIR, "exports", "images")
image_session = ImageSessionStore(IMAGE_EXPORTS_DIR)
DEFAULT_BASE_KEY_SUFFIX = "16_0.5_0.5"


def persist_image_result(image_name: str, human_edited: bool = False) -> None:
    """Writes the latest results for an image to disk (never raises)."""
    try:
        keys = [k for k in _ENRICH_CACHE.keys() if k.startswith(f"{image_name}_")]
        pil_img = _IMAGE_STORE.get(image_name)
        if not keys or pil_img is None:
            return
        masks_info, scene_eval, health_summary = _ENRICH_CACHE[keys[-1]]
        image_session.save(image_name, pil_img, masks_info, health_summary, scene_eval, human_edited=human_edited)
    except Exception:
        import traceback
        traceback.print_exc()


def restore_image_result(image_name: str) -> bool:
    """Loads saved results for an image back into the in-memory caches if they are missing."""
    if image_name in _IMAGE_STORE and any(k.startswith(f"{image_name}_") for k in _ENRICH_CACHE.keys()):
        return True
    loaded = image_session.load(image_name)
    if loaded is None:
        return False
    pil_img, masks_info, health_summary, scene_eval, _human = loaded
    from core.visualization import create_segmentation_overlay
    import base64
    import io

    _IMAGE_STORE[image_name] = pil_img
    _BASE_SEG_CACHE[f"{image_name}_{DEFAULT_BASE_KEY_SUFFIX}"] = masks_info
    _ENRICH_CACHE[f"{image_name}_{DEFAULT_BASE_KEY_SUFFIX}_100"] = (masks_info, scene_eval, health_summary)
    overlay = create_segmentation_overlay(
        image=pil_img, masks_info=masks_info, alpha=0.45, draw_contours=True, draw_labels=True,
        draw_boxes=False, selected_mask_id=None, color_mode="instance",
    )
    overlay_pil = overlay if isinstance(overlay, Image.Image) else Image.fromarray(overlay)
    buf = io.BytesIO()
    overlay_pil.save(buf, format="PNG")
    _OVERLAY_CACHE[f"{image_name}_default"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    return True


def _resolve_demo_dirs() -> List[str]:
    """Finds demo_images directories relative to repo or backend."""
    candidates = [
        str(BACKEND_DIR.parent / "demo_images"),
        str(BACKEND_DIR / "demo_images"),
        str(Path.cwd() / "demo_images"),
    ]
    res = []
    for c in candidates:
        if os.path.isdir(c):
            res.append(c)
            sub = os.path.join(c, "unlabeled_samples")
            if os.path.isdir(sub):
                res.append(sub)
    return res


# Processor singletons
batch_processor: Optional[BatchProcessor] = None
video_processor: Optional[VideoProcessor] = None


def init_processors() -> tuple[BatchProcessor, VideoProcessor]:
    """Initializes global BatchProcessor and VideoProcessor singletons."""
    global batch_processor, video_processor
    # Idempotent: app.main calls this again at startup after the import-time call below.
    # A second VideoProcessor would run crash recovery twice and race on export files.
    if batch_processor is not None and video_processor is not None:
        return batch_processor, video_processor

    batch_processor = BatchProcessor(
        image_store=_IMAGE_STORE,
        base_seg_cache=_BASE_SEG_CACHE,
        enrich_cache=_ENRICH_CACHE,
        overlay_cache=_OVERLAY_CACHE,
        model_loader_sam=load_coralscop_model,
        model_loader_bioclip=load_bioclip_model,
        model_loader_bleaching=load_bleaching_model,
        get_active_device=lambda: _ACTIVE_DEVICE_PREF,
        model_unloader=unload_all_models_from_ram,
        models_loaded_checker=are_models_loaded_in_ram,
        on_image_done=persist_image_result,
    )
    # Offer the previous image session again after a restart or crash
    batch_processor.restore_session(image_session.session_names())

    video_processor = VideoProcessor(
        sam_loader=lambda: load_coralscop_model(device=_ACTIVE_DEVICE_PREF),
        bioclip_loader=lambda: load_bioclip_model(device=_ACTIVE_DEVICE_PREF),
        bleaching_loader=lambda: load_bleaching_model(device=_ACTIVE_DEVICE_PREF),
        cache_dir=VIDEO_EXPORTS_DIR,
    )

    return batch_processor, video_processor


# Initialize processors on module import
init_processors()
