"""
Lõi suy luận OCR Hóa đơn Tiếng Việt End-to-End v2 (100% Offline ONNXRuntime).
Tách nguyên bản từ CRNN_Stage2_Inference_v2.ipynb:
  PP-OCRv5_SERVER + Global Table-Grid Clean + Text-Guided ROI Re-detect + CRNN v2 ONNX + CTC Prefix Beam Search.
"""

from __future__ import annotations

import base64
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

from kie_extractor import extract_receipt_kie
from vi_lm import VietnameseOCR_LM

# ==============================================================================
# CẤU HÌNH SIÊU THAM SỐ SUY LUẬN v2 (ĐỒNG BỘ 100% VỚI NOTEBOOK v2)
# ==============================================================================
PAD_X_RATIO = 0.08
PAD_Y_RATIO = 0.10
SAME_COL_GAP_RATIO = 0.38
VERT_BOX_RATIO = 2.6
MIN_CONF_THRESH = 0.38
PAPER_PAD_PX = 0
CTC_BEAM_WIDTH = 10

ENABLE_TEXT_ROI_REDETECT = True
ENABLE_TABLE_GRID_CLEAN = True
ENABLE_MULTILINE_SPLIT = True
ENABLE_RED_STAMP_SUPPRESSION = True
ENABLE_CRISP_CANDIDATE = True
ENABLE_LM_RESCORING = True
ENABLE_SELECTIVE_WIDTH_TTA = True


# ==============================================================================
# 1. HÌNH HỌC CƠ SỞ, BIẾN ĐỔI TỌA ĐỘ & CẮT DÒNG PERSPECTIVE
# ==============================================================================
def order_points(pts: Any) -> np.ndarray:
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts_arr.mean(axis=0)
    angles = np.arctan2(pts_arr[:, 1] - center[1], pts_arr[:, 0] - center[0])
    ordered = pts_arr[np.argsort(angles)]
    sums = ordered[:, 0] + ordered[:, 1]
    start_idx = int(np.lexsort((ordered[:, 0], sums))[0])
    return np.roll(ordered, -start_idx, axis=0).astype(np.float32)


def box_wh(rect: np.ndarray) -> tuple[float, float]:
    w_mean = float(0.5 * (np.linalg.norm(rect[1] - rect[0]) + np.linalg.norm(rect[2] - rect[3])))
    h_mean = float(0.5 * (np.linalg.norm(rect[3] - rect[0]) + np.linalg.norm(rect[2] - rect[1])))
    return w_mean, h_mean


def estimate_median_line_h(boxes: list[np.ndarray], default_h: float = 28.0) -> float:
    hs = []
    all_hs = []
    for b in boxes:
        bw, bh = box_wh(order_points(b))
        if bh >= 6.0:
            all_hs.append(bh)
            if bw >= 1.4 * bh:
                hs.append(bh)
    if len(hs) >= 2:
        return float(np.median(hs))
    if all_hs:
        return float(np.median(all_hs))
    return float(default_h)


def transform_boxes_rot(boxes: list[np.ndarray], orig_h: int, orig_w: int, rot_deg: int) -> list[np.ndarray]:
    out = []
    for b in boxes:
        pts = np.asarray(b, dtype=np.float32).reshape(4, 2)
        x, y = pts[:, 0], pts[:, 1]
        if rot_deg == 90:
            nb = np.stack([orig_h - 1.0 - y, x], axis=1)
        elif rot_deg == 180:
            nb = np.stack([orig_w - 1.0 - x, orig_h - 1.0 - y], axis=1)
        elif rot_deg == 270:
            nb = np.stack([y, orig_w - 1.0 - x], axis=1)
        else:
            nb = pts.copy()
        out.append(nb.astype(np.float32))
    return out


def transform_boxes_affine(boxes: list[np.ndarray], M: np.ndarray) -> list[np.ndarray]:
    M_f = np.asarray(M, dtype=np.float32)
    out = []
    ones = np.ones((4, 1), dtype=np.float32)
    for b in boxes:
        pts = np.asarray(b, dtype=np.float32).reshape(4, 2)
        pts_h = np.hstack([pts, ones])
        out.append((pts_h @ M_f.T).astype(np.float32))
    return out


def rotate_bound_affine(img_bgr: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_v, sin_v = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(round((h * sin_v) + (w * cos_v)))
    new_h = int(round((h * cos_v) + (w * sin_v)))
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(
        img_bgr, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, M


def is_true_vertical_line(bw: float, bh: float, med_h: float) -> bool:
    return (bh > VERT_BOX_RATIO * max(1.0, bw)) and (bh > 1.85 * max(12.0, med_h))


def perspective_crop_line(
    img_bgr: np.ndarray,
    pts: np.ndarray,
    pad_x_ratio: float = PAD_X_RATIO,
    pad_y_ratio: float = PAD_Y_RATIO,
    med_h: float = 28.0,
    v_mask: np.ndarray | None = None,
    h_mask: np.ndarray | None = None,
    dy_t_max: float | None = None,
    dy_b_max: float | None = None,
) -> tuple[np.ndarray | None, np.ndarray, float, float]:
    rect = order_points(pts)
    tl, tr, br, bl = rect
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    w_mean = 0.5 * (w_top + w_bot)
    h_mean = 0.5 * (h_left + h_right)
    if max(w_top, w_bot) < 2.5 or max(h_left, h_right) < 4.0:
        return None, rect, w_mean, h_mean

    u_w = (tr - tl) / max(1e-6, w_top)
    u_h = (bl - tl) / max(1e-6, h_left)
    is_vert = is_true_vertical_line(w_mean, h_mean, med_h)
    if is_vert:
        dx_l = dx_r = pad_y_ratio * w_mean
        dy_t = dy_b = pad_x_ratio * w_mean
    else:
        if w_mean < 0.85 * h_mean:
            dx_l = dx_r = max(pad_x_ratio * h_mean, 0.22 * h_mean)
        else:
            dx_l = dx_r = pad_x_ratio * h_mean
        dy_t = dy_b = pad_y_ratio * h_mean

        # Ngăn đệm ngang lấn vào vạch chia cột dọc V_mask
        if v_mask is not None and np.any(v_mask) and dx_l > 1.0:
            Hm, Wm = v_mask.shape[:2]
            y0 = max(0, int(round(min(tl[1], tr[1]))))
            y1 = min(Hm, int(round(max(bl[1], br[1]))) + 1)
            if y1 - y0 >= 4:
                x_l = int(round(min(tl[0], bl[0])))
                for step in range(1, int(math.ceil(dx_l)) + 3):
                    cx = x_l - step
                    if cx < 0:
                        break
                    if float((v_mask[y0:y1, cx] > 0).mean()) >= 0.35:
                        dx_l = min(dx_l, max(0.0, float(step - 2)))
                        break
                x_r = int(round(max(tr[0], br[0])))
                for step in range(1, int(math.ceil(dx_r)) + 3):
                    cx = x_r + step
                    if cx >= Wm:
                        break
                    if float((v_mask[y0:y1, cx] > 0).mean()) >= 0.35:
                        dx_r = min(dx_r, max(0.0, float(step - 2)))
                        break

        # Ngăn đệm dọc chạm vào vạch bảng ngang H_mask hoặc hàng chữ kế cận
        if h_mask is not None and np.any(h_mask) and dy_t > 1.0:
            Hm, Wm = h_mask.shape[:2]
            x0 = max(0, int(round(min(tl[0], bl[0]))))
            x1 = min(Wm, int(round(max(tr[0], br[0]))) + 1)
            if x1 - x0 >= 6:
                y_t = int(round(min(tl[1], tr[1])))
                for step in range(1, int(math.ceil(dy_t)) + 3):
                    cy = y_t - step
                    if cy < 0:
                        break
                    if float((h_mask[cy, x0:x1] > 0).mean()) >= 0.40:
                        dy_t = min(dy_t, max(0.0, float(step - 2)))
                        break
                y_b = int(round(max(bl[1], br[1])))
                for step in range(1, int(math.ceil(dy_b)) + 3):
                    cy = y_b + step
                    if cy >= Hm:
                        break
                    if float((h_mask[cy, x0:x1] > 0).mean()) >= 0.40:
                        dy_b = min(dy_b, max(0.0, float(step - 2)))
                        break

        if dy_t_max is not None:
            dy_t = min(dy_t, max(0.0, float(dy_t_max)))
        if dy_b_max is not None:
            dy_b = min(dy_b, max(0.0, float(dy_b_max)))

    exp_rect = np.array(
        [
            tl - dx_l * u_w - dy_t * u_h,
            tr + dx_r * u_w - dy_t * u_h,
            br + dx_r * u_w + dy_b * u_h,
            bl - dx_l * u_w + dy_b * u_h,
        ],
        dtype=np.float32,
    )
    max_w = int(round(max(np.linalg.norm(exp_rect[1] - exp_rect[0]), np.linalg.norm(exp_rect[2] - exp_rect[3]))))
    max_h = int(round(max(np.linalg.norm(exp_rect[3] - exp_rect[0]), np.linalg.norm(exp_rect[2] - exp_rect[1]))))
    if max_w < 4 or max_h < 6:
        return None, rect, w_mean, h_mean

    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(exp_rect, dst)
    crop = cv2.warpPerspective(
        img_bgr, M, (max_w, max_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return crop, rect, w_mean, h_mean


def crop_curved_line(
    img_bgr: np.ndarray, item: dict[str, Any], med_h: float = 28.0
) -> tuple[np.ndarray | None, np.ndarray, float, float]:
    rect = order_points(item["rect"])
    bw, bh = box_wh(rect)
    curved_bot = item.get("curved_bot")
    curved_top = item.get("curved_top")
    if curved_bot is None and curved_top is None:
        return perspective_crop_line(
            img_bgr,
            rect,
            med_h=med_h,
            dy_t_max=item.get("dy_t_max"),
            dy_b_max=item.get("dy_b_max"),
        )

    def _eval_seam(seam: tuple[float, ...], x_vals: np.ndarray) -> np.ndarray:
        xc, c2, c1, c0 = seam[:4]
        dx = x_vals - xc
        return c2 * (dx * dx) + c1 * dx + c0

    x0_f = float(rect[:, 0].min())
    x1_f = float(rect[:, 0].max())
    if x1_f - x0_f < 4.0:
        return None, rect, bw, bh

    if curved_bot is not None and curved_top is not None:
        xs_sample = np.linspace(x0_f, x1_f, 9, dtype=np.float64)
        dists = _eval_seam(curved_bot, xs_sample) - _eval_seam(curved_top, xs_sample)
        line_h = float(np.clip(np.median(dists), max(12.0, 0.72 * med_h), max(18.0, 1.45 * med_h)))
    else:
        seam_ref = curved_bot if curved_bot is not None else curved_top
        if seam_ref is not None and len(seam_ref) >= 5:
            line_h = float(np.clip(float(seam_ref[4]), max(12.0, 0.72 * med_h), max(18.0, 1.45 * med_h)))
        else:
            xs_sample = np.linspace(x0_f, x1_f, 9, dtype=np.float64)
            if curved_bot is not None:
                ys_seam = _eval_seam(curved_bot, xs_sample)
                dists = np.array(
                    [ys_seam[i] - _quad_y_bounds_at_x(rect, float(xs_sample[i]))[0] for i in range(len(xs_sample))]
                )
            else:
                ys_seam = _eval_seam(curved_top, xs_sample)
                dists = np.array(
                    [_quad_y_bounds_at_x(rect, float(xs_sample[i]))[1] - ys_seam[i] for i in range(len(xs_sample))]
                )
            line_h = float(np.clip(np.median(dists), max(12.0, 0.72 * med_h), max(18.0, 1.45 * med_h)))

    pad_x = max(2.0, PAD_X_RATIO * line_h)
    x_start = max(0.0, x0_f - pad_x)
    x_end = min(float(img_bgr.shape[1] - 1), x1_f + pad_x)
    out_w = max(8, int(round(x_end - x_start)))
    pad_outer = 0.16 * line_h
    out_h = max(8, int(round(line_h + (0.0 if (curved_bot is not None and curved_top is not None) else pad_outer))))
    if out_w < 6 or out_h < 6:
        return None, rect, bw, bh

    xs_col = np.linspace(x_start, x_end, out_w, dtype=np.float32)
    if curved_bot is not None and curved_top is not None:
        y_top_col = _eval_seam(curved_top, xs_col).astype(np.float32)
        y_bot_col = np.maximum(y_top_col + 4.0, _eval_seam(curved_bot, xs_col).astype(np.float32))
    elif curved_bot is not None:
        y_bot_col = _eval_seam(curved_bot, xs_col).astype(np.float32)
        y_top_col = y_bot_col - float(line_h + pad_outer)
    else:
        y_top_col = _eval_seam(curved_top, xs_col).astype(np.float32)
        y_bot_col = y_top_col + float(line_h + pad_outer)

    v_lin = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    map_x = np.broadcast_to(xs_col[None, :], (out_h, out_w)).astype(np.float32)
    map_y = (y_top_col[None, :] + v_lin * (y_bot_col - y_top_col)[None, :]).astype(np.float32)
    crop = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return crop, rect, bw, line_h


# ==============================================================================
# 2. TIỀN XỬ LÝ DÒNG CHỮ, ĐỆM BIÊN GIẤY & GIẢI MÃ CTC PREFIX BEAM SEARCH
# ==============================================================================
def _stretch_inverted(inv_gray: np.ndarray) -> np.ndarray:
    p5, p95 = np.percentile(inv_gray, [5, 95])
    if 10.0 <= (p95 - p5) < 95.0:
        scale = 192.0 / (p95 - p5)
        inv_gray = np.clip((inv_gray.astype(np.float32) - p5) * scale + 40.0, 0, 255).astype(np.uint8)
    return inv_gray


def analyze_bg_polarity(crop_bgr: np.ndarray) -> tuple[str, np.ndarray, np.ndarray | None]:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr.copy()
    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return "normal_light_bg", gray, None

    by = max(1, min(int(round(0.14 * h)), max(1, h // 6)))
    bx = max(1, min(int(round(0.10 * h)), max(1, w // 8)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:by, :] = True
    border_mask[-by:, :] = True
    border_mask[:, :bx] = True
    border_mask[:, -bx:] = True

    border_px = gray[border_mask]
    core_px = gray[~border_mask] if (~border_mask).any() else gray.ravel()

    otsu_t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_med = float(np.median(border_px))
    core_p90 = float(np.percentile(core_px, 90))
    core_p10 = float(np.percentile(core_px, 10))
    up_contrast = core_p90 - bg_med
    down_contrast = bg_med - core_p10
    border_dark_ratio = float((border_px <= otsu_t).mean())

    if (
        border_dark_ratio > 0.58
        and bg_med < float(otsu_t)
        and up_contrast >= 12.0
        and up_contrast > down_contrast * 1.30
    ):
        return "definitely_inverted", _stretch_inverted(255 - gray), None

    if bg_med < 138.0 and up_contrast >= 8.0:
        return "ambiguous_dark_bg", gray, _stretch_inverted(255 - gray)

    return "normal_light_bg", gray, None


def gentle_brighten_dark_line(gray: np.ndarray) -> np.ndarray:
    h = gray.shape[0]
    k_sz = max(7, min(31, int(round(h * 0.38)) | 1))
    dil = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
    bg = cv2.GaussianBlur(
        dil, (0, 0), sigmaX=max(9.0, h * 0.45), sigmaY=max(9.0, h * 0.45)
    ).astype(np.float32)
    leveled = np.clip((gray.astype(np.float32) / np.maximum(bg, 50.0)) * 234.0, 0, 255)
    p5, p90 = np.percentile(leveled, [5, 90])
    span = p90 - p5
    if 10.0 <= span < 95.0:
        target_dark = max(68.0, p5 - 1.15 * (95.0 - span))
        leveled = np.clip(
            (leveled - p5) * ((234.0 - target_dark) / max(span, 10.0)) + target_dark, 0, 255
        )
    return leveled.astype(np.uint8)


def enhance_crisp_line(gray: np.ndarray) -> np.ndarray:
    leveled = gentle_brighten_dark_line(gray).astype(np.float32)
    blur = cv2.GaussianBlur(leveled, (0, 0), sigmaX=0.95)
    sharp = np.clip(leveled + 0.32 * (leveled - blur), 0, 255)
    return sharp.astype(np.uint8)


def suppress_red_stamp_gray(crop_bgr: np.ndarray) -> np.ndarray | None:
    if crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
        return None
    b = crop_bgr[:, :, 0].astype(np.int16)
    g = crop_bgr[:, :, 1].astype(np.int16)
    r = crop_bgr[:, :, 2].astype(np.int16)
    red_mask = (r >= 90) & ((r - np.maximum(b, g)) >= 28)
    if float(red_mask.mean()) < 0.015:
        return None
    return crop_bgr[:, :, 2].copy()


def pad_crop_with_paper_bg(rsz_gray: np.ndarray, pad_px: int = PAPER_PAD_PX, stride: int = 4) -> np.ndarray:
    h, w = rsz_gray.shape[:2]
    if pad_px <= 0:
        rem = w % stride
        if rem == 0:
            return rsz_gray
        pad_r = stride - rem
        return cv2.copyMakeBorder(rsz_gray, 0, 0, 0, pad_r, cv2.BORDER_REPLICATE)

    edge_w = min(4, w)
    bg_all = float(np.percentile(rsz_gray, 88))
    bg_l = int(np.clip(max(bg_all - 8.0, float(np.percentile(rsz_gray[:, :edge_w], 85))), 175, 255))
    bg_r = int(np.clip(max(bg_all - 8.0, float(np.percentile(rsz_gray[:, -edge_w:], 85))), 175, 255))

    total_w = w + 2 * pad_px
    rem = total_w % stride
    extra_r = (stride - rem) if rem != 0 else 0

    out = np.empty((h, total_w + extra_r), dtype=np.uint8)
    out[:, :pad_px] = bg_l
    out[:, pad_px : pad_px + w] = rsz_gray
    out[:, pad_px + w :] = bg_r
    return out


def decode_ctc_beam_search(
    logits_np: np.ndarray,
    blank_idx: int,
    idx2char: dict[int, str],
    beam_width: int = CTC_BEAM_WIDTH,
    top_k: int = 8,
    return_char_stats: bool = False,
    lm: VietnameseOCR_LM | None = None,
) -> list[Any]:
    logits_f = logits_np.astype(np.float32)
    max_l = np.max(logits_f, axis=-1, keepdims=True)
    shifted = logits_f - max_l
    exp_l = np.exp(shifted)
    sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
    probs_all = exp_l / sum_exp
    log_probs_all = shifted - np.log(sum_exp)

    T, B, V = log_probs_all.shape
    neg_inf = -1e30
    k_eff = min(V, max(2, top_k))
    results = []

    for b in range(B):
        lp_seq = log_probs_all[:, b, :]
        pr_seq = probs_all[:, b, :]

        pred_ids = np.argmax(pr_seq, axis=-1)
        frame_max_probs = np.take_along_axis(pr_seq, pred_ids[:, None], axis=-1)[:, 0]
        non_blank_mask = pred_ids != blank_idx
        greedy_conf = float(frame_max_probs[non_blank_mask].mean()) if int(non_blank_mask.sum()) > 0 else 0.0

        seg_probs = []
        cur_id = blank_idx
        cur_seg_max = 0.0
        for pid, fprob in zip(pred_ids.tolist(), frame_max_probs.tolist()):
            if pid == blank_idx:
                if cur_id != blank_idx:
                    seg_probs.append(cur_seg_max)
                    cur_id = blank_idx
                    cur_seg_max = 0.0
            elif pid == cur_id:
                if fprob > cur_seg_max:
                    cur_seg_max = fprob
            else:
                if cur_id != blank_idx:
                    seg_probs.append(cur_seg_max)
                cur_id = pid
                cur_seg_max = fprob
        if cur_id != blank_idx:
            seg_probs.append(cur_seg_max)
        min_char_conf = float(min(seg_probs)) if seg_probs else 0.0

        # Đường nhanh khi tất cả ký tự đều rất rõ (greedy ~ beam 99.9%), giảm đáng kể vòng lặp Python trên CPU
        if beam_width <= 1 or (greedy_conf >= 0.965 and min_char_conf >= 0.88):
            chars, prev = [], blank_idx
            for p in pred_ids.tolist():
                if p != blank_idx and p != prev:
                    chars.append(idx2char.get(p, ""))
                prev = p
            greedy_txt = "".join(chars).strip()
            if beam_width <= 1 or (lm is None) or (lm.orthography_penalty(greedy_txt) == 0.0):
                item = (greedy_txt, greedy_conf)
                results.append((*item, min_char_conf) if return_char_stats else item)
                continue

        eff_bw = beam_width if (greedy_conf < 0.90 or min_char_conf < 0.72) else min(4, beam_width)
        eff_topk = k_eff if (greedy_conf < 0.90 or min_char_conf < 0.72) else min(5, k_eff)

        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

        for t in range(T):
            lp_t = lp_seq[t]
            lp_blank = float(lp_t[blank_idx])

            if pr_seq[t, blank_idx] > 0.996:
                beams = {
                    pref: (float(np.logaddexp(pb, pnb)) + lp_blank, neg_inf)
                    for pref, (pb, pnb) in beams.items()
                }
                continue

            top_ids = np.argpartition(lp_t, -eff_topk)[-eff_topk:].tolist()
            if blank_idx not in top_ids:
                top_ids.append(blank_idx)

            next_beams: dict[tuple[int, ...], tuple[float, float]] = {}
            for pref, (pb, pnb) in beams.items():
                p_tot = float(np.logaddexp(pb, pnb))

                cur_pb, cur_pnb = next_beams.get(pref, (neg_inf, neg_inf))
                next_beams[pref] = (float(np.logaddexp(cur_pb, p_tot + lp_blank)), cur_pnb)

                end_c = pref[-1] if pref else -1
                for c in top_ids:
                    if c == blank_idx:
                        continue
                    lp_c = float(lp_t[c])
                    new_pref = pref + (c,)
                    if c == end_c:
                        c_pb, c_pnb = next_beams.get(pref, (neg_inf, neg_inf))
                        next_beams[pref] = (c_pb, float(np.logaddexp(c_pnb, pnb + lp_c)))
                        if pb > neg_inf * 0.5:
                            n_pb, n_pnb = next_beams.get(new_pref, (neg_inf, neg_inf))
                            next_beams[new_pref] = (n_pb, float(np.logaddexp(n_pnb, pb + lp_c)))
                    else:
                        n_pb, n_pnb = next_beams.get(new_pref, (neg_inf, neg_inf))
                        next_beams[new_pref] = (n_pb, float(np.logaddexp(n_pnb, p_tot + lp_c)))

            if len(next_beams) > eff_bw:
                ranked = sorted(
                    next_beams.items(),
                    key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1])),
                    reverse=True,
                )[:eff_bw]
                beams = dict(ranked)
            else:
                beams = next_beams

        if lm is not None and ENABLE_LM_RESCORING and len(beams) > 1:
            def _beam_total_score(kv: tuple[tuple[int, ...], tuple[float, float]]) -> float:
                pref, (pb, pnb) = kv
                ac_lp = float(np.logaddexp(pb, pnb))
                cand_t = "".join(idx2char.get(c, "") for c in pref).strip()
                return lm.rescore_beam(cand_t, ac_lp)

            best_pref, (best_pb, best_pnb) = max(beams.items(), key=_beam_total_score)
        else:
            best_pref, (best_pb, best_pnb) = max(
                beams.items(), key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1]))
            )
        best_logp = float(np.logaddexp(best_pb, best_pnb))
        text = "".join(idx2char.get(c, "") for c in best_pref).strip()

        if not best_pref:
            conf = 0.0
            eff_min_c = 0.0
        else:
            seq_prob = float(np.exp(max(-30.0, best_logp / max(1, len(best_pref)))))
            conf = float(0.55 * max(greedy_conf, seq_prob) + 0.45 * greedy_conf) if greedy_conf > 0 else seq_prob
            eff_min_c = min_char_conf

        item = (text, min(1.0, conf))
        results.append((*item, eff_min_c) if return_char_stats else item)

    return results


# ==============================================================================
# 3. LỌC NHIỄU NGOẠI LAI, ĐỊNH VỊ ROI VÙNG CHỮ & LÀM SẠCH KHUNG BẢNG 2D
# ==============================================================================
def filter_isolated_bg_outliers(img_bgr: np.ndarray, boxes: list[np.ndarray], med_h: float) -> list[np.ndarray]:
    """
    Lọc hộp giả ngoài tờ hóa đơn (vân đá/nền bàn tối, watermark điện thoại ngoài lề, đốm nhiễu nhỏ)
    dựa trên đồ thị cụm văn bản liên thông chính và độ sáng mặt giấy cục bộ.
    Bảo toàn 100% ảnh hóa đơn nền tối hoặc ảnh scan tràn viền.
    """
    n = len(boxes)
    if n < 4 or img_bgr is None or img_bgr.size == 0:
        return boxes

    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bounds: list[tuple[float, float, float, float]] = []
    sizes: list[tuple[float, float]] = []
    patch_grays: list[float] = []
    ring_grays: list[float] = []

    ring_pad = max(4, int(round(0.25 * max(12.0, float(med_h)))))
    for b in boxes:
        rect = order_points(b)
        bw, bh = box_wh(rect)
        sizes.append((bw, bh))
        fx0, fy0 = float(rect[:, 0].min()), float(rect[:, 1].min())
        fx1, fy1 = float(rect[:, 0].max()), float(rect[:, 1].max())
        bounds.append((fx0, fy0, fx1, fy1))

        x0 = max(0, min(W - 1, int(math.floor(fx0))))
        x1 = max(x0 + 1, min(W, int(math.ceil(fx1))))
        y0 = max(0, min(H - 1, int(math.floor(fy0))))
        y1 = max(y0 + 1, min(H, int(math.ceil(fy1))))
        patch = gray[y0:y1, x0:x1]
        pg = float(np.median(patch)) if patch.size > 0 else 255.0
        patch_grays.append(pg)

        ox0, oy0 = max(0, x0 - ring_pad), max(0, y0 - ring_pad)
        ox1, oy1 = min(W, x1 + ring_pad), min(H, y1 + ring_pad)
        outer = gray[oy0:oy1, ox0:ox1]
        if outer.size > patch.size:
            mask = np.ones(outer.shape, dtype=bool)
            mask[y0 - oy0 : y1 - oy0, x0 - ox0 : x1 - ox0] = False
            ring_vals = outer[mask]
            ring_grays.append(float(np.median(ring_vals)) if ring_vals.size > 0 else pg)
        else:
            ring_grays.append(pg)

    receipt_med_gray = float(np.median(patch_grays))
    if receipt_med_gray < 140.0:
        return boxes

    def _box_gap(i: int, j: int) -> float:
        xi0, yi0, xi1, yi1 = bounds[i]
        xj0, yj0, xj1, yj1 = bounds[j]
        dx = max(0.0, max(xi0, xj0) - min(xi1, xj1))
        dy = max(0.0, max(yi0, yj0) - min(yi1, yj1))
        return math.hypot(dx, dy)

    m_h = max(12.0, float(med_h))
    is_giant_blob = [(bh > 2.8 * m_h and bw < 3.0 * bh) for bw, bh in sizes]
    dark_thresh = min(135.0, receipt_med_gray - 30.0)
    is_dark_box = [(patch_grays[i] < dark_thresh) or (ring_grays[i] < dark_thresh) for i in range(n)]
    link_thresh = 4.0 * m_h

    # Tìm các cụm liên thông (không cho hộp khổng lồ hoặc hộp khác cực sáng/tối làm cầu nối xa)
    visited = [False] * n
    clusters: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        if is_giant_blob[i]:
            visited[i] = True
            clusters.append([i])
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(n):
                if visited[v] or is_giant_blob[v]:
                    continue
                g_uv = _box_gap(u, v)
                if (g_uv <= link_thresh and is_dark_box[u] == is_dark_box[v]) or (g_uv <= 1.1 * m_h):
                    visited[v] = True
                    stack.append(v)
        clusters.append(comp)

    clusters.sort(key=len, reverse=True)
    largest_len = len(clusters[0]) if clusters else 0
    if largest_len < 3:
        return boxes

    main_indices: set[int] = set()
    for idx_c, comp in enumerate(clusters):
        comp_med_gray = float(np.median([patch_grays[u] for u in comp]))
        if idx_c == 0 or (
            len(comp) >= max(4, int(round(0.15 * n))) and comp_med_gray >= dark_thresh + 10.0
        ):
            main_indices.update(comp)

    cluster_size_of = {}
    for comp in clusters:
        for u in comp:
            cluster_size_of[u] = len(comp)

    kept = []
    for i, b in enumerate(boxes):
        bw, bh = sizes[i]
        bg_dark = is_dark_box[i]

        if i not in main_indices:
            dist_to_main = min((_box_gap(i, m) for m in main_indices), default=0.0)
            is_small_satellite = cluster_size_of[i] <= 4 and cluster_size_of[i] < max(2, int(0.15 * n))
            if is_small_satellite and ((dist_to_main > 2.0 * m_h and bg_dark) or (dist_to_main > 3.5 * m_h and is_giant_blob[i])):
                continue

        # Lọc hạt nhiễu siêu nhỏ đứng tách biệt trên nền tối
        min_gap_any = min((_box_gap(i, j) for j in range(n) if j != i), default=0.0)
        if max(bw, bh) < 0.42 * m_h and min_gap_any > 1.8 * m_h and bg_dark:
            continue

        kept.append(b)

    if len(kept) >= max(3, int(0.65 * n)):
        return kept
    return boxes


def compute_robust_text_roi(
    img_shape: tuple[int, ...], boxes: list[np.ndarray], med_h: float
) -> tuple[int, int, int, int, float]:
    wh_h, wh_w = img_shape[:2]
    if not boxes:
        return 0, 0, wh_w, wh_h, 1.0

    valid_centers = []
    valid_boxes = []
    for b in boxes:
        rect = order_points(b)
        bw, bh = box_wh(rect)
        if max(bw, bh) >= max(8.0, 0.35 * med_h) and min(bw, bh) >= 5.0:
            valid_boxes.append(rect)
            valid_centers.append(rect.mean(axis=0))

    if len(valid_boxes) < 3:
        valid_boxes = [order_points(b) for b in boxes]
    elif len(valid_boxes) >= 6:
        centers = np.asarray(valid_centers, dtype=np.float32)
        med_cx, med_cy = np.median(centers, axis=0)
        iqr_x = max(4.0 * med_h, float(np.percentile(centers[:, 0], 85) - np.percentile(centers[:, 0], 15)))
        iqr_y = max(6.0 * med_h, float(np.percentile(centers[:, 1], 85) - np.percentile(centers[:, 1], 15)))
        filtered = [
            rect
            for rect, (cx, cy) in zip(valid_boxes, centers)
            if abs(cx - med_cx) <= 2.4 * iqr_x and abs(cy - med_cy) <= 2.4 * iqr_y
        ]
        if len(filtered) >= max(3, int(0.75 * len(valid_boxes))):
            valid_boxes = filtered

    all_pts = np.vstack(valid_boxes)
    x0, y0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    x1, y1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    span_w, span_h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    span_ratio = (span_w * span_h) / float(max(1, wh_h * wh_w))

    pad_x = 0.14 * span_w + max(80.0, 3.2 * med_h)
    pad_y = 0.14 * span_h + max(110.0, 4.2 * med_h)
    rx0 = max(0, int(round(x0 - pad_x)))
    ry0 = max(0, int(round(y0 - pad_y)))
    rx1 = min(wh_w, int(round(x1 + pad_x)))
    ry1 = min(wh_h, int(round(y1 + pad_y)))
    return rx0, ry0, rx1, ry1, span_ratio


def _filter_closed_2d_grid(hv_pairs: set[tuple[int, int]]) -> tuple[set[int], set[int], int, bool]:
    pairs = {(int(h_id), int(v_id)) for h_id, v_id in hv_pairs}
    while pairs:
        h_to_vs: dict[int, set[int]] = {}
        v_to_hs: dict[int, set[int]] = {}
        for h_id, v_id in pairs:
            h_to_vs.setdefault(h_id, set()).add(v_id)
            v_to_hs.setdefault(v_id, set()).add(h_id)
        keep_h = {h_id for h_id, vs in h_to_vs.items() if len(vs) >= 2}
        keep_v = {v_id for v_id, hs in v_to_hs.items() if len(hs) >= 2}
        next_pairs = {(h_id, v_id) for h_id, v_id in pairs if h_id in keep_h and v_id in keep_v}
        if len(next_pairs) == len(pairs):
            break
        pairs = next_pairs

    keep_h = {h_id for h_id, _ in pairs}
    keep_v = {v_id for _, v_id in pairs}
    n_intersections = len(pairs)
    is_closed = (len(keep_h) >= 2) and (len(keep_v) >= 3) and (n_intersections >= 6)
    return keep_h, keep_v, n_intersections, is_closed


def detect_and_clean_table_grid(
    full_img_bgr: np.ndarray, roi_bounds: tuple[int, int, int, int], med_h: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    H_full, W_full = full_img_bgr.shape[:2]
    full_v_mask = np.zeros((H_full, W_full), dtype=np.uint8)
    full_h_mask = np.zeros((H_full, W_full), dtype=np.uint8)
    rx0, ry0, rx1, ry1 = roi_bounds
    roi = full_img_bgr[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape[:2]
    empty_info = {"has_table": False, "h_lines": 0, "v_lines": 0}

    if not ENABLE_TABLE_GRID_CLEAN or rh < 40 or rw < 40:
        return full_img_bgr, full_v_mask, full_h_mask, empty_info

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blk = max(15, (int(round(med_h * 1.15)) // 2) * 2 + 1)
    ink_bin = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 14
    )

    max_line_thick = max(7.0, 0.26 * med_h)

    # Dung sai co giãn tuyến tính theo med_h để bắt trọn vạch kẻ hơi cong trên ảnh 12MP
    tol_y = max(2, min(10, int(round(0.11 * med_h))))
    h_open_len = max(48, min(rw // 2, int(round(3.4 * med_h))))
    h_min_span = max(3.8 * med_h, 0.25 * rw)

    h_dil = cv2.dilate(ink_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * tol_y + 1)))
    h_seed = cv2.morphologyEx(
        h_dil, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_open_len, 1))
    )
    h_raw = cv2.bitwise_and(
        ink_bin, cv2.dilate(h_seed, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * tol_y + 3)))
    )

    if not np.any(h_raw):
        return full_img_bgr, full_v_mask, full_h_mask, empty_info

    h_grp = cv2.dilate(h_raw, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    n_h_lbl, h_lbls, h_stats, _ = cv2.connectedComponentsWithStats(h_grp, connectivity=8)
    valid_h = np.zeros(n_h_lbl, dtype=bool)
    h_cand_cnt = 0
    for idx in range(1, n_h_lbl):
        cw = float(h_stats[idx, cv2.CC_STAT_WIDTH])
        ch = float(h_stats[idx, cv2.CC_STAT_HEIGHT])
        if cw < h_min_span or cw < 7.0 * max(1.0, min(ch, med_h)):
            continue
        x_c, y_c, w_c, h_c = (
            h_stats[idx, cv2.CC_STAT_LEFT],
            h_stats[idx, cv2.CC_STAT_TOP],
            h_stats[idx, cv2.CC_STAT_WIDTH],
            h_stats[idx, cv2.CC_STAT_HEIGHT],
        )
        sub_raw = h_raw[y_c : y_c + h_c, x_c : x_c + w_c]
        sub_lbl = h_lbls[y_c : y_c + h_c, x_c : x_c + w_c] == idx
        ink_px = float(np.count_nonzero(sub_raw & (sub_lbl.astype(np.uint8) * 255)))
        if (ink_px / max(1.0, cw)) <= max_line_thick:
            valid_h[idx] = True
            h_cand_cnt += 1

    if h_cand_cnt < 2:
        return full_img_bgr, full_v_mask, full_h_mask, empty_info

    tol_x = max(2, min(8, int(round(0.09 * med_h))))
    v_open_len = max(32, min(rh // 2, int(round(1.60 * med_h))))
    v_dil = cv2.dilate(ink_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * tol_x + 1, 1)))
    v_seed = cv2.morphologyEx(
        v_dil, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_open_len))
    )
    v_raw = cv2.bitwise_and(
        ink_bin, cv2.dilate(v_seed, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * tol_x + 3, 1)))
    )

    if not np.any(v_raw):
        return full_img_bgr, full_v_mask, full_h_mask, empty_info

    anchor_r = max(4, int(round(0.20 * med_h)))
    anchor_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * anchor_r + 1, 2 * anchor_r + 1))
    v_grp = cv2.dilate(v_raw, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)))
    n_v_lbl, v_lbls, v_stats, _ = cv2.connectedComponentsWithStats(v_grp, connectivity=8)

    hv_pairs: set[tuple[int, int]] = set()
    h_ink_lbls = np.where((h_raw > 0) & valid_h[h_lbls], h_lbls, 0)

    for idx in range(1, n_v_lbl):
        cw = float(v_stats[idx, cv2.CC_STAT_WIDTH])
        ch = float(v_stats[idx, cv2.CC_STAT_HEIGHT])
        if ch < 1.65 * med_h or ch < 5.0 * max(1.0, min(cw, med_h)):
            continue
        x_c, y_c, w_c, h_c = (
            int(v_stats[idx, cv2.CC_STAT_LEFT]),
            int(v_stats[idx, cv2.CC_STAT_TOP]),
            int(v_stats[idx, cv2.CC_STAT_WIDTH]),
            int(v_stats[idx, cv2.CC_STAT_HEIGHT]),
        )
        sub_raw = v_raw[y_c : y_c + h_c, x_c : x_c + w_c]
        sub_lbl = v_lbls[y_c : y_c + h_c, x_c : x_c + w_c] == idx
        ink_px = float(np.count_nonzero(sub_raw & (sub_lbl.astype(np.uint8) * 255)))
        if (ink_px / max(1.0, ch)) > max_line_thick:
            continue

        px0, py0 = max(0, x_c - anchor_r), max(0, y_c - anchor_r)
        px1, py1 = min(rw, x_c + w_c + anchor_r), min(rh, y_c + h_c + anchor_r)
        v_patch = ((v_raw[py0:py1, px0:px1] > 0) & (v_lbls[py0:py1, px0:px1] == idx)).astype(np.uint8) * 255
        v_patch_dil = cv2.dilate(v_patch, anchor_ker)
        h_hits = np.unique(h_ink_lbls[py0:py1, px0:px1][v_patch_dil > 0])
        for hid in h_hits.tolist():
            if hid > 0:
                hv_pairs.add((int(hid), int(idx)))

    keep_h, keep_v, _, is_closed_grid = _filter_closed_2d_grid(hv_pairs)
    if not is_closed_grid:
        return full_img_bgr, full_v_mask, full_h_mask, empty_info

    keep_h_lut = np.zeros(n_h_lbl, dtype=bool)
    for hid in keep_h:
        keep_h_lut[hid] = True
    keep_v_lut = np.zeros(n_v_lbl, dtype=bool)
    for vid in keep_v:
        keep_v_lut[vid] = True

    H_mask = np.zeros((rh, rw), dtype=np.uint8)
    H_mask[(h_raw > 0) & keep_h_lut[h_lbls]] = 255
    V_mask = np.zeros((rh, rw), dtype=np.uint8)
    V_mask[(v_raw > 0) & keep_v_lut[v_lbls]] = 255
    h_cnt = len(keep_h)
    v_cnt = len(keep_v)

    halo = max(1, min(5, int(round(0.045 * med_h))))
    H_erase = (
        cv2.dilate(H_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2 * halo + 1)))
        if h_cnt > 0
        else H_mask
    )
    V_erase = (
        cv2.dilate(V_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * halo + 1, 3)))
        if v_cnt > 0
        else V_mask
    )
    grid_union = cv2.bitwise_or(H_erase, V_erase)

    char_ink = cv2.bitwise_and(ink_bin, cv2.bitwise_not(grid_union))
    char_ink = cv2.morphologyEx(char_ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    protect_span = max(3, min(7, int(round(0.12 * med_h)) | 1))
    if h_cnt > 0:
        near_char_v = cv2.dilate(char_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (1, protect_span)))
        H_safe = cv2.bitwise_and(H_erase, cv2.bitwise_not(near_char_v))
    else:
        H_safe = H_erase

    if v_cnt > 0:
        near_char_h = cv2.dilate(char_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (protect_span, 1)))
        V_safe = cv2.bitwise_and(V_erase, cv2.bitwise_not(near_char_h))
    else:
        V_safe = V_erase

    erase_mask = cv2.bitwise_or(H_safe, V_safe)

    bg_k = max(11, min(31, int(round(0.45 * med_h)) | 1))
    ker_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
    local_paper_bg = cv2.GaussianBlur(cv2.dilate(roi, ker_bg), (0, 0), sigmaX=4.0)

    clean_img = full_img_bgr.copy()
    clean_roi = roi.copy()
    m_bool = erase_mask > 0
    clean_roi[m_bool] = local_paper_bg[m_bool]
    clean_img[ry0:ry1, rx0:rx1] = clean_roi

    if v_cnt > 0:
        full_v_mask[ry0:ry1, rx0:rx1] = V_erase
    if h_cnt > 0:
        full_h_mask[ry0:ry1, rx0:rx1] = H_erase

    return (
        clean_img,
        full_v_mask,
        full_h_mask,
        {"has_table": (h_cnt > 0 and v_cnt > 0), "h_lines": h_cnt, "v_lines": v_cnt},
    )


# ==============================================================================
# 4. TÁCH HỘP TRÙM NHIỀU CỘT / NHIỀU DÒNG & GHÉP HÀNG CÓ VÁCH NGĂN CỘT
# ==============================================================================
def split_boxes_by_vertical_grid(
    boxes: list[np.ndarray], full_v_mask: np.ndarray, med_h: float
) -> tuple[list[np.ndarray], int]:
    if full_v_mask is None or not np.any(full_v_mask):
        return boxes, 0

    out_boxes = []
    split_col_cnt = 0
    for b in boxes:
        rect = order_points(b)
        bw, bh = box_wh(rect)
        if is_true_vertical_line(bw, bh, med_h) or bw < 16 or bh < 6:
            out_boxes.append(rect)
            continue

        w_dst = max(8, int(round(bw)))
        h_dst = max(6, int(round(bh)))
        dst = np.array([[0, 0], [w_dst - 1, 0], [w_dst - 1, h_dst - 1], [0, h_dst - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(rect, dst)
        v_patch = cv2.warpPerspective(full_v_mask, M, (w_dst, h_dst), flags=cv2.INTER_NEAREST)
        col_cov = (v_patch > 0).mean(axis=0)

        div_mask = col_cov >= 0.42
        if not np.any(div_mask):
            out_boxes.append(rect)
            continue

        div_spans = []
        in_run = False
        run_s = 0
        for x_i, val in enumerate(div_mask.tolist()):
            if val and not in_run:
                run_s = x_i
                in_run = True
            elif not val and in_run:
                div_spans.append((run_s, x_i - 1))
                in_run = False
        if in_run:
            div_spans.append((run_s, w_dst - 1))

        clean_intervals = []
        cur_x = 0
        pad_trim = max(1, int(round(0.04 * bh)))
        for s_x, e_x in div_spans:
            seg_r = max(cur_x, s_x - pad_trim)
            if seg_r - cur_x >= max(6, int(round(0.22 * bh))):
                clean_intervals.append((cur_x, seg_r))
            cur_x = min(w_dst - 1, e_x + pad_trim + 1)
        if (w_dst - 1) - cur_x >= max(6, int(round(0.22 * bh))):
            clean_intervals.append((cur_x, w_dst - 1))

        if not clean_intervals:
            out_boxes.append(rect)
            continue

        tl, tr, br, bl = rect
        denom = float(max(1, w_dst - 1))
        for sx, ex in clean_intervals:
            t0, t1 = float(sx) / denom, float(ex) / denom
            sub_q = np.stack(
                [
                    tl + t0 * (tr - tl),
                    tl + t1 * (tr - tl),
                    bl + t1 * (br - bl),
                    bl + t0 * (br - bl),
                ],
                axis=0,
            ).astype(np.float32)
            out_boxes.append(sub_q)
        if len(clean_intervals) > 1:
            split_col_cnt += len(clean_intervals) - 1

    return out_boxes, split_col_cnt


def _find_projection_split_y(gray_u8: np.ndarray, strict_valley: bool = False) -> tuple[float, float] | None:
    h, w = int(gray_u8.shape[0]), int(gray_u8.shape[1])
    if h < 12 or w < 12:
        return None
    gray_f = gray_u8.astype(np.float32)
    bg = float(np.percentile(gray_f, 85))
    ink = np.clip(bg - gray_f, 0.0, 255.0)
    noise_thr = max(12.0, 0.15 * float(np.percentile(ink, 95)))
    ink[ink < noise_thr] = 0.0
    ker = np.array([0.25, 0.5, 0.25], dtype=np.float32)

    if w >= 2.6 * h:
        n_strips = min(8, max(4, int(round(w / max(1.0, 1.4 * h)))))
        edges = np.linspace(0, w, n_strips + 1, dtype=int)
        y_lo = int(0.30 * h)
        y_hi = int(0.70 * h)
        if y_hi > y_lo:
            active_strips = 0
            valid_pts = []
            for i in range(n_strips):
                x0_s, x1_s = int(edges[i]), int(edges[i + 1])
                if x1_s - x0_s < 4:
                    continue
                row_ink_s = ink[:, x0_s:x1_s].mean(axis=1)
                smooth_s = np.convolve(row_ink_s, ker, mode="same")
                if float(np.max(smooth_s)) < 6.0:
                    continue
                active_strips += 1

                sub_s = smooth_s[y_lo:y_hi]
                valley = float(np.min(sub_s))
                min_idxs = np.where(sub_s <= valley + 0.5)[0]
                y_s = y_lo + int(round(0.5 * (int(min_idxs[0]) + int(min_idxs[-1]))))
                valley = float(smooth_s[y_s])
                peak_top = float(np.max(smooth_s[:y_s])) if y_s > 0 else 0.0
                peak_bot = float(np.max(smooth_s[y_s + 1 :])) if y_s + 1 < h else 0.0
                min_peak = min(peak_top, peak_bot)
                max_peak = max(peak_top, peak_bot)
                mass_top = float(np.sum(smooth_s[:y_s]))
                mass_bot = float(np.sum(smooth_s[y_s + 1 :]))
                min_mass_ratio = min(mass_top, mass_bot) / max(1e-6, mass_top + mass_bot)

                if (
                    min_peak >= 6.0
                    and min_peak >= 0.35 * max_peak
                    and min_mass_ratio >= 0.28
                    and valley <= 0.38 * min_peak
                ):
                    valid_pts.append((0.5 * (x0_s + x1_s - 1), float(y_s)))

            if active_strips > 0 and len(valid_pts) >= max(2, int(math.ceil(0.50 * active_strips))):
                xs = np.array([p[0] for p in valid_pts], dtype=np.float32)
                ys = np.array([p[1] for p in valid_pts], dtype=np.float32)
                if float(np.ptp(xs)) >= 1.0:
                    slope, intercept = np.polyfit(xs, ys, 1)
                    y_left = float(np.clip(intercept, 0.25 * h, 0.75 * h))
                    y_right = float(np.clip(slope * float(w - 1) + intercept, 0.25 * h, 0.75 * h))
                else:
                    y_med = float(np.clip(np.median(ys), 0.25 * h, 0.75 * h))
                    y_left, y_right = y_med, y_med

                y_mid = max(1, min(h - 2, int(round(0.5 * (y_left + y_right)))))
                tot_top = float(np.sum(ink[:y_mid, :]))
                tot_bot = float(np.sum(ink[y_mid + 1 :, :]))
                if (min(tot_top, tot_bot) / max(1e-6, tot_top + tot_bot)) >= 0.22:
                    return y_left, y_right

    row_ink = ink.mean(axis=1)
    smooth = np.convolve(row_ink, ker, mode="same")
    y_lo = int(0.28 * h)
    y_hi = int(0.72 * h)
    if y_hi <= y_lo:
        return None
    sub_all = smooth[y_lo:y_hi]
    valley = float(np.min(sub_all))
    min_idxs = np.where(sub_all <= valley + 0.5)[0]
    y_split = y_lo + int(round(0.5 * (int(min_idxs[0]) + int(min_idxs[-1]))))
    valley = float(smooth[y_split])
    peak_top = float(np.max(smooth[:y_split])) if y_split > 0 else 0.0
    peak_bot = float(np.max(smooth[y_split + 1 :])) if y_split + 1 < h else 0.0
    min_peak = min(peak_top, peak_bot)
    max_peak = max(peak_top, peak_bot)
    mass_top = float(np.sum(smooth[:y_split]))
    mass_bot = float(np.sum(smooth[y_split + 1 :]))
    min_mass_ratio = min(mass_top, mass_bot) / max(1e-6, mass_top + mass_bot)
    mass_req = 0.24 if strict_valley else 0.28
    valley_lim = 0.20 if strict_valley else 0.35
    if (
        min_peak < 6.0
        or min_peak < 0.35 * max_peak
        or min_mass_ratio < mass_req
        or valley > valley_lim * min_peak
    ):
        return None
    return float(y_split), float(y_split)


def _split_quad_by_projection(
    img_bgr: np.ndarray, rect: np.ndarray, med_h: float, depth: int = 0, max_depth: int = 3
) -> list[np.ndarray]:
    rect = order_points(rect)
    bw, bh = box_wh(rect)
    narrow_stack = (
        bh >= 2.0 * med_h
        and bw >= 0.95 * med_h
        and bw < 1.5 * max(1.0, bh)
        and not is_true_vertical_line(bw, bh, med_h)
    )
    cand_split = (
        (bh >= 1.60 * med_h and bw >= 1.5 * max(1.0, bh))
        or (bh >= 1.32 * med_h and bw >= 3.2 * max(1.0, bh))
        or narrow_stack
    )
    if depth >= max_depth or not cand_split:
        return [rect]
    crop, _, _, _ = perspective_crop_line(img_bgr, rect, pad_x_ratio=0.0, pad_y_ratio=0.0, med_h=med_h)
    if crop is None:
        return [rect]
    _, primary_gray, _ = analyze_bg_polarity(crop)
    split_res = _find_projection_split_y(primary_gray, strict_valley=narrow_stack)
    if split_res is None:
        return [rect]

    y_left, y_right = split_res
    tl, tr, br, bl = rect
    denom = float(max(1, primary_gray.shape[0] - 1))
    t_l = float(y_left) / denom
    t_r = float(y_right) / denom
    mid_l = tl + t_l * (bl - tl)
    mid_r = tr + t_r * (br - tr)
    top_quad = np.stack([tl, tr, mid_r, mid_l], axis=0).astype(np.float32)
    bot_quad = np.stack([mid_l, mid_r, br, bl], axis=0).astype(np.float32)
    return _split_quad_by_projection(img_bgr, top_quad, med_h, depth + 1, max_depth) + _split_quad_by_projection(
        img_bgr, bot_quad, med_h, depth + 1, max_depth
    )


def _find_relaxed_projection_split_y(gray_u8: np.ndarray) -> tuple[float, float] | None:
    h, w = int(gray_u8.shape[0]), int(gray_u8.shape[1])
    if h < 12 or w < 12:
        return None
    gray_f = gray_u8.astype(np.float32)
    bg = float(np.percentile(gray_f, 85))
    ink = np.clip(bg - gray_f, 0.0, 255.0)
    noise_thr = max(10.0, 0.12 * float(np.percentile(ink, 95)))
    ink[ink < noise_thr] = 0.0
    ker = np.array([0.25, 0.5, 0.25], dtype=np.float32)

    if w >= 2.2 * h:
        n_strips = min(8, max(4, int(round(w / max(1.0, 1.4 * h)))))
        edges = np.linspace(0, w, n_strips + 1, dtype=int)
        y_lo = int(0.28 * h)
        y_hi = int(0.72 * h)
        if y_hi > y_lo:
            valid_pts = []
            for i in range(n_strips):
                x0_s, x1_s = int(edges[i]), int(edges[i + 1])
                if x1_s - x0_s < 4:
                    continue
                row_ink_s = ink[:, x0_s:x1_s].mean(axis=1)
                smooth_s = np.convolve(row_ink_s, ker, mode="same")
                if float(np.max(smooth_s)) < 4.0:
                    continue

                sub_s = smooth_s[y_lo:y_hi]
                valley = float(np.min(sub_s))
                min_idxs = np.where(sub_s <= valley + 0.5)[0]
                y_s = y_lo + int(round(0.5 * (int(min_idxs[0]) + int(min_idxs[-1]))))
                valley = float(smooth_s[y_s])
                peak_top = float(np.max(smooth_s[:y_s])) if y_s > 0 else 0.0
                peak_bot = float(np.max(smooth_s[y_s + 1 :])) if y_s + 1 < h else 0.0
                min_peak = min(peak_top, peak_bot)
                max_peak = max(peak_top, peak_bot)
                mass_top = float(np.sum(smooth_s[:y_s]))
                mass_bot = float(np.sum(smooth_s[y_s + 1 :]))
                min_mass_ratio = min(mass_top, mass_bot) / max(1e-6, mass_top + mass_bot)

                if (
                    min_peak >= 4.0
                    and min_peak >= 0.25 * max_peak
                    and min_mass_ratio >= 0.16
                    and valley <= 0.52 * min_peak
                ):
                    valid_pts.append((0.5 * (x0_s + x1_s - 1), float(y_s)))

            if len(valid_pts) >= 2:
                xs = np.array([p[0] for p in valid_pts], dtype=np.float32)
                ys = np.array([p[1] for p in valid_pts], dtype=np.float32)
                if float(np.ptp(xs)) >= 1.0:
                    slope, intercept = np.polyfit(xs, ys, 1)
                    y_left = float(np.clip(intercept, 0.22 * h, 0.78 * h))
                    y_right = float(np.clip(slope * float(w - 1) + intercept, 0.22 * h, 0.78 * h))
                else:
                    y_med = float(np.clip(np.median(ys), 0.22 * h, 0.78 * h))
                    y_left, y_right = y_med, y_med

                y_mid = max(1, min(h - 2, int(round(0.5 * (y_left + y_right)))))
                tot_top = float(np.sum(ink[:y_mid, :]))
                tot_bot = float(np.sum(ink[y_mid + 1 :, :]))
                if (min(tot_top, tot_bot) / max(1e-6, tot_top + tot_bot)) >= 0.12:
                    return y_left, y_right

    row_ink = ink.mean(axis=1)
    smooth = np.convolve(row_ink, ker, mode="same")
    y_lo = int(0.28 * h)
    y_hi = int(0.72 * h)
    if y_hi <= y_lo:
        return None
    sub_all = smooth[y_lo:y_hi]
    valley = float(np.min(sub_all))
    min_idxs = np.where(sub_all <= valley + 0.5)[0]
    y_split = y_lo + int(round(0.5 * (int(min_idxs[0]) + int(min_idxs[-1]))))
    valley = float(smooth[y_split])
    peak_top = float(np.max(smooth[:y_split])) if y_split > 0 else 0.0
    peak_bot = float(np.max(smooth[y_split + 1 :])) if y_split + 1 < h else 0.0
    min_peak = min(peak_top, peak_bot)
    max_peak = max(peak_top, peak_bot)
    mass_top = float(np.sum(smooth[:y_split]))
    mass_bot = float(np.sum(smooth[y_split + 1 :]))
    min_mass_ratio = min(mass_top, mass_bot) / max(1e-6, mass_top + mass_bot)
    if (
        min_peak < 4.0
        or min_peak < 0.25 * max_peak
        or min_mass_ratio < 0.16
        or valley > 0.52 * min_peak
    ):
        return None
    return float(y_split), float(y_split)


def _try_crnn_verified_split(
    img_bgr: np.ndarray, rect: np.ndarray, med_h: float, recog_fn: Any
) -> list[np.ndarray]:
    rect = order_points(rect)
    bw, bh = box_wh(rect)
    if bh < 1.40 * med_h or bw < 1.8 * max(1.0, bh):
        return [rect]

    orig_crop, _, _, _ = perspective_crop_line(img_bgr, rect, med_h=med_h)
    if orig_crop is None:
        return [rect]
    _, orig_conf, _, orig_min_c = recog_fn(orig_crop, return_meta=True, return_min_char=True)
    if orig_min_c >= 0.45:
        return [rect]

    tight_crop, _, _, _ = perspective_crop_line(img_bgr, rect, pad_x_ratio=0.0, pad_y_ratio=0.0, med_h=med_h)
    if tight_crop is None:
        return [rect]
    _, tight_gray, _ = analyze_bg_polarity(tight_crop)
    split_res = _find_relaxed_projection_split_y(tight_gray)
    if split_res is None:
        return [rect]

    y_left, y_right = split_res
    tl, tr, br, bl = rect
    denom = float(max(1, tight_gray.shape[0] - 1))
    t_l = float(y_left) / denom
    t_r = float(y_right) / denom
    mid_l = tl + t_l * (bl - tl)
    mid_r = tr + t_r * (br - tr)
    top_quad = np.stack([tl, tr, mid_r, mid_l], axis=0).astype(np.float32)
    bot_quad = np.stack([mid_l, mid_r, br, bl], axis=0).astype(np.float32)

    top_crop, _, _, _ = perspective_crop_line(img_bgr, top_quad, med_h=med_h)
    bot_crop, _, _, _ = perspective_crop_line(img_bgr, bot_quad, med_h=med_h)
    if top_crop is None or bot_crop is None:
        return [rect]

    t_top, c_top, _, min_c_top = recog_fn(top_crop, return_meta=True, return_min_char=True)
    t_bot, c_bot, _, min_c_bot = recog_fn(bot_crop, return_meta=True, return_min_char=True)
    if (
        any(ch.isalnum() for ch in t_top)
        and any(ch.isalnum() for ch in t_bot)
        and c_top >= MIN_CONF_THRESH
        and c_bot >= MIN_CONF_THRESH
        and (
            (0.5 * (c_top + c_bot)) > (orig_conf + 0.04)
            or min(min_c_top, min_c_bot) > (orig_min_c + 0.20)
        )
    ):
        return [top_quad, bot_quad]
    return [rect]


def _has_vertical_divider_between(
    v_mask: np.ndarray | None, prev_grp: list[dict[str, Any]], nxt_item: dict[str, Any]
) -> bool:
    if v_mask is None or not np.any(v_mask):
        return False
    H_m, W_m = v_mask.shape[:2]
    prev_xmax = max(g["xmax"] for g in prev_grp)
    prev_xmin = min(g["xmin"] for g in prev_grp)
    mean_h = 0.5 * (prev_grp[-1]["h"] + nxt_item["h"])
    pad_search = max(4, int(round(0.18 * mean_h)))

    seam_left = min(prev_xmax, nxt_item["xmin"]) - pad_search
    seam_right = max(prev_xmax, nxt_item["xmin"]) + pad_search
    x0 = max(0, int(round(max(prev_xmin, seam_left))))
    x1 = min(W_m, int(round(min(nxt_item["xmax"], seam_right))) + 1)
    if x1 <= x0:
        return False

    y0 = max(0, int(round(min(min(g["ymin"] for g in prev_grp), nxt_item["ymin"]))))
    y1 = min(H_m, int(round(max(max(g["ymax"] for g in prev_grp), nxt_item["ymax"]))) + 1)
    if y1 - y0 < 6:
        return False

    patch = v_mask[y0:y1, x0:x1]
    if not np.any(patch):
        return False
    col_cov = (patch > 0).mean(axis=0)
    return bool(np.max(col_cov) >= 0.35)


def regularize_short_word_quads(boxes: list[np.ndarray], med_h: float) -> list[np.ndarray]:
    """
    Chuẩn hóa các hộp từ ngắn / gần vuông bị DBNet vặn thoi góc lớn (|deg| > 10°)
    về hộp chữ nhật thẳng đứng trên ảnh đã deskew, tránh kéo lệch cả dòng khi gộp từ.
    """
    out = []
    m_h = max(12.0, float(med_h))
    for b in boxes:
        rect = order_points(b)
        bw, bh = box_wh(rect)
        if not is_true_vertical_line(bw, bh, m_h) and bw < 2.2 * bh and bh < 1.8 * m_h:
            ang = abs(math.degrees(math.atan2(float(rect[1, 1] - rect[0, 1]), float(rect[1, 0] - rect[0, 0]))))
            if ang > 10.0:
                x0, x1 = float(rect[:, 0].min()), float(rect[:, 0].max())
                y0, y1 = float(rect[:, 1].min()), float(rect[:, 1].max())
                rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        out.append(rect)
    return out


def deduplicate_overlapping_boxes(
    boxes: list[np.ndarray],
    v_mask: np.ndarray | None = None,
    io_min_thresh: float = 0.68,
    med_h: float = 28.0,
) -> list[np.ndarray]:
    """
    Containment NMS: loại bỏ các hộp mảnh vụn nằm lọt/trùng lặp bên trong hộp đầy đủ
    (ví dụ hộp '7' đè lên hộp '75,000đ'), giữ nguyên 2 hộp tách bởi vạch cột dọc
    và bảo vệ dòng chữ thứ 2 thực sự khỏi bị hộp trùm 2 dòng nuốt mất.
    """
    if len(boxes) < 2:
        return boxes

    m_h = max(12.0, float(med_h))
    items = []
    for b in boxes:
        rect = order_points(b)
        area = max(1.0, float(abs(cv2.contourArea(rect))))
        bw, bh = box_wh(rect)
        items.append(
            {
                "rect": rect,
                "area": area,
                "xmin": float(rect[:, 0].min()),
                "xmax": float(rect[:, 0].max()),
                "ymin": float(rect[:, 1].min()),
                "ymax": float(rect[:, 1].max()),
                "yc": float(rect[:, 1].mean()),
                "w": bw,
                "h": bh,
            }
        )

    items.sort(key=lambda d: d["area"], reverse=True)
    kept: list[dict[str, Any]] = []

    for cand in items:
        is_dup = False
        union_cands: list[dict[str, Any]] = []
        is_tiny_frag = cand["w"] < 1.5 * m_h
        for k in kept:
            if cand["xmax"] <= k["xmin"] or cand["xmin"] >= k["xmax"]:
                continue
            if cand["ymax"] <= k["ymin"] or cand["ymin"] >= k["ymax"]:
                continue

            inter_area, _ = cv2.intersectConvexConvex(k["rect"], cand["rect"])
            if inter_area <= 0:
                continue
            ov_y = max(0.0, min(k["ymax"], cand["ymax"]) - max(k["ymin"], cand["ymin"]))
            y_ov_ratio = ov_y / max(1.0, min(k["h"], cand["h"]))
            y_ov_max = ov_y / max(1.0, max(k["h"], cand["h"]))

            multiline_child = (
                (not is_tiny_frag)
                and k["h"] >= 1.32 * max(1.0, cand["h"])
                and y_ov_max < 0.72
                and abs(cand["yc"] - k["yc"]) >= 0.16 * k["h"]
            )
            protrude_below = (
                (cand["ymax"] - k["ymax"]) >= 0.20 * cand["h"]
                and (cand["ymin"] - k["ymin"]) >= 0.25 * k["h"]
            )
            protrude_above = (
                (k["ymin"] - cand["ymin"]) >= 0.20 * cand["h"]
                and (k["ymax"] - cand["ymax"]) >= 0.25 * k["h"]
            )
            if multiline_child or ((not is_tiny_frag) and (protrude_below or protrude_above)):
                continue

            io_min = float(inter_area) / cand["area"]
            if io_min >= io_min_thresh and y_ov_ratio >= 0.60:
                is_dup = True
                break
            protrude_x = max(0.0, k["xmin"] - cand["xmin"]) + max(0.0, cand["xmax"] - k["xmax"])
            if (
                cand["w"] < 1.2 * m_h
                and cand["h"] < 0.80 * k["h"]
                and cand["area"] <= 0.25 * k["area"]
                and y_ov_ratio >= 0.85
                and io_min >= 0.45
                and protrude_x <= 0.40 * m_h
            ):
                is_dup = True
                break
            if y_ov_ratio >= 0.50 and cand["area"] <= 0.70 * k["area"]:
                union_cands.append(k)

        if not is_dup and union_cands:
            cw = max(8.0, cand["xmax"] - cand["xmin"])
            ch = max(8.0, cand["ymax"] - cand["ymin"])
            grid_w = min(96, max(16, int(round(cw))))
            grid_h = min(96, max(16, int(round(ch))))
            sx = float(grid_w) / cw
            sy = float(grid_h) / ch
            cand_mask = np.zeros((grid_h, grid_w), dtype=np.uint8)
            union_mask = np.zeros((grid_h, grid_w), dtype=np.uint8)

            def _to_grid(rect_arr: np.ndarray) -> np.ndarray:
                pts = np.stack(
                    [(rect_arr[:, 0] - cand["xmin"]) * sx, (rect_arr[:, 1] - cand["ymin"]) * sy], axis=1
                )
                return np.round(pts).astype(np.int32).reshape((-1, 1, 2))

            cv2.fillPoly(cand_mask, [_to_grid(cand["rect"])], 255)
            for k in union_cands:
                cv2.fillPoly(union_mask, [_to_grid(k["rect"])], 255)

            cand_px = int(np.count_nonzero(cand_mask))
            if cand_px > 0:
                cov_px = int(np.count_nonzero(cand_mask & union_mask))
                if (float(cov_px) / float(cand_px)) >= 0.82:
                    is_dup = True

        if not is_dup:
            kept.append(cand)

    return [k["rect"] for k in kept]


def _merge_group_quad(grp: list[dict[str, Any]]) -> dict[str, Any]:
    if len(grp) == 1:
        return grp[0]

    weighted_angs = []
    for g in grp:
        if g["w"] >= 1.6 * g["h"]:
            ang = math.atan2(float(g["rect"][1, 1] - g["rect"][0, 1]), float(g["rect"][1, 0] - g["rect"][0, 0]))
            if abs(math.degrees(ang)) <= 12.0:
                weighted_angs.append((ang, g["w"] ** 2))

    if weighted_angs:
        tot_w = sum(wt for _, wt in weighted_angs)
        theta = float(sum(ang * wt for ang, wt in weighted_angs) / max(1e-6, tot_w))
    else:
        g_sorted = sorted(grp, key=lambda d: d["xmin"])
        c_l = g_sorted[0]["rect"].mean(axis=0)
        c_r = g_sorted[-1]["rect"].mean(axis=0)
        dx = float(c_r[0] - c_l[0])
        dy = float(c_r[1] - c_l[1])
        deg = math.degrees(math.atan2(dy, max(1.0, dx))) if dx > 1.0 else 0.0
        theta = math.radians(max(-8.0, min(8.0, deg)))

    ux = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    uy = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
    pts_all = np.vstack([g["rect"] for g in grp])
    px, py = pts_all @ ux, pts_all @ uy
    x0, x1 = float(px.min()), float(px.max())
    y0, y1 = float(py.min()), float(py.max())
    quad = np.stack(
        [x0 * ux + y0 * uy, x1 * ux + y0 * uy, x1 * ux + y1 * uy, x0 * ux + y1 * uy],
        axis=0,
    ).astype(np.float32)
    bw, bh = box_wh(quad)
    return {
        "rect": quad,
        "xmin": float(quad[:, 0].min()),
        "xmax": float(quad[:, 0].max()),
        "ymin": float(quad[:, 1].min()),
        "ymax": float(quad[:, 1].max()),
        "yc": float(quad[:, 1].mean()),
        "w": bw,
        "h": bh,
        "is_vert": False,
        "join_with_space": bool(grp[0].get("join_with_space", False)),
    }


def sort_and_merge_same_col_rows(
    boxes: list[np.ndarray],
    same_col_gap_ratio: float = SAME_COL_GAP_RATIO,
    v_mask: np.ndarray | None = None,
    med_h: float = 28.0,
) -> tuple[list[list[dict[str, Any]]], int, int]:
    horiz_items, vert_items = [], []
    m_h = max(12.0, float(med_h))
    for box in boxes:
        rect = order_points(box)
        bw, bh = box_wh(rect)
        is_v = is_true_vertical_line(bw, bh, m_h)
        item = {
            "rect": rect,
            "xmin": float(rect[:, 0].min()),
            "xmax": float(rect[:, 0].max()),
            "ymin": float(rect[:, 1].min()),
            "ymax": float(rect[:, 1].max()),
            "yc": float(rect[:, 1].mean()),
            "w": bw,
            "h": bh,
            "is_vert": is_v,
        }
        if is_v:
            vert_items.append(item)
        else:
            horiz_items.append(item)

    def _is_vertically_stacked(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ov_x = max(0.0, min(a["xmax"], b["xmax"]) - max(a["xmin"], b["xmin"]))
        ov_y = max(0.0, min(a["ymax"], b["ymax"]) - max(a["ymin"], b["ymin"]))
        x_ratio = ov_x / max(1.0, min(a["w"], b["w"]))
        y_ratio = ov_y / max(1.0, min(a["h"], b["h"]))
        return (x_ratio > 0.65) or (x_ratio > 0.30 and y_ratio < 0.58)

    def _x_edge_dist(a: dict[str, Any], b: dict[str, Any]) -> float:
        return max(0.0, max(a["xmin"], b["xmin"]) - min(a["xmax"], b["xmax"]))

    horiz_items.sort(key=lambda d: d["yc"])
    rows: list[list[dict[str, Any]]] = []
    for it in horiz_items:
        best_row = None
        best_score = float("inf")
        for row in rows:
            if any(_is_vertically_stacked(x, it) for x in row):
                continue
            # Đối chiếu với láng giềng gần nhất theo trục X thay vì trung bình toàn hàng
            ref = min(
                row,
                key=lambda x: (
                    _x_edge_dist(x, it),
                    abs(0.5 * (x["xmin"] + x["xmax"]) - 0.5 * (it["xmin"] + it["xmax"])),
                ),
            )
            eff_h = max(min(ref["h"], it["h"]), 0.72 * m_h)
            ov_y = max(0.0, min(ref["ymax"], it["ymax"]) - max(ref["ymin"], it["ymin"]))
            y_ov_ratio = ov_y / max(1.0, min(ref["h"], it["h"]))
            dy = abs(it["yc"] - ref["yc"])
            x_dist = _x_edge_dist(ref, it)
            if x_dist <= 1.2 * m_h:
                same_row = (dy <= 0.48 * eff_h) or (y_ov_ratio >= 0.50 and dy <= 0.58 * eff_h)
            else:
                same_row = (dy <= 0.46 * eff_h) or (y_ov_ratio >= 0.65 and dy <= 0.52 * eff_h)
            if same_row:
                score = x_dist + 2.0 * dy
                if score < best_score:
                    best_score = score
                    best_row = row
        if best_row is not None:
            best_row.append(it)
        else:
            rows.append([it])

    rows.sort(key=lambda r: float(np.mean([x["yc"] for x in r])))
    merged_rows = []
    merged_cnt = 0
    blocked_by_grid_cnt = 0

    for row in rows:
        row.sort(key=lambda d: d["xmin"])
        col_groups = [[row[0]]]
        for nxt in row[1:]:
            prev_grp = col_groups[-1]
            prev_last = prev_grp[-1]
            cur_max_x = max(g["xmax"] for g in prev_grp)
            mean_h = 0.5 * (prev_last["h"] + nxt["h"])
            gap = nxt["xmin"] - cur_max_x
            ov_y = max(0.0, min(prev_last["ymax"], nxt["ymax"]) - max(prev_last["ymin"], nxt["ymin"]))
            y_ratio = ov_y / max(1.0, min(prev_last["h"], nxt["h"]))
            min_h_pair = max(1.0, min(prev_last["h"], nxt["h"]))
            max_h_pair = max(prev_last["h"], nxt["h"])
            h_ok = (max_h_pair <= 1.75 * min_h_pair) or (
                y_ratio >= 0.78 and gap <= 0.30 * mean_h and max_h_pair <= 2.25 * min_h_pair
            )
            yc_eff_h = max(min(prev_last["h"], nxt["h"]), 0.72 * m_h)
            yc_ok = abs(prev_last["yc"] - nxt["yc"]) <= 0.48 * yc_eff_h

            ov_x = max(0.0, cur_max_x - nxt["xmin"])
            prev_xc = 0.5 * (prev_last["xmin"] + prev_last["xmax"])
            nxt_xc = 0.5 * (nxt["xmin"] + nxt["xmax"])
            left_to_right = (nxt_xc > prev_xc) and (nxt["xmax"] > cur_max_x + 0.10 * mean_h)
            same_line_seam = (
                y_ratio >= 0.58
                and left_to_right
                and ov_x <= 0.65 * max(1.0, min(prev_last["w"], nxt["w"]))
            )
            min_gap = (-0.75 * mean_h) if same_line_seam else (-0.25 * mean_h)

            if min_gap <= gap <= (same_col_gap_ratio * mean_h) and h_ok and yc_ok:
                if _has_vertical_divider_between(v_mask, prev_grp, nxt):
                    col_groups.append([nxt])
                    blocked_by_grid_cnt += 1
                else:
                    cand_grp = prev_grp + [nxt]
                    cand_merged = _merge_group_quad(cand_grp)
                    member_hs = [g["h"] for g in cand_grp]
                    max_member_h = max(member_hs)
                    med_member_h = float(np.median(member_hs))
                    min_member_h = min(member_hs)
                    bloated = (
                        cand_merged["h"] > max(1.28 * max_member_h, max_member_h + 0.25 * m_h)
                        or (
                            cand_merged["h"] > 1.48 * max(med_member_h, m_h)
                            and cand_merged["h"] > 1.35 * min_member_h
                        )
                    )
                    if bloated:
                        nxt["join_with_space"] = True
                        col_groups.append([nxt])
                    else:
                        prev_grp.append(nxt)
                        merged_cnt += 1
            else:
                col_groups.append([nxt])

        merged_rows.append([_merge_group_quad(grp) for grp in col_groups])

    vert_items.sort(key=lambda d: (d["yc"], d["xmin"]))
    for vit in vert_items:
        merged_rows.append([vit])

    return merged_rows, merged_cnt, blocked_by_grid_cnt


def _eval_edge_y(p0: np.ndarray, p1: np.ndarray, x: float) -> float:
    dx = float(p1[0] - p0[0])
    if abs(dx) < 1.0:
        return 0.5 * float(p0[1] + p1[1])
    t = (float(x) - float(p0[0])) / dx
    return float(p0[1]) + t * float(p1[1] - p0[1])


def _quad_y_bounds_at_x(rect: np.ndarray, x: float) -> tuple[float, float]:
    yt = _eval_edge_y(rect[0], rect[1], x)
    yb = _eval_edge_y(rect[3], rect[2], x)
    return (yt, yb) if yt <= yb else (yb, yt)


def refine_rows_and_crop_bounds(
    rows: list[list[dict[str, Any]]], clean_img: np.ndarray, med_h: float
) -> None:
    """
    Tách ranh giới chồng lấn dọc giữa 2 hộp xếp sát trên/dưới theo khe trắng chiếu mực ngang,
    bảo toàn độ nghiêng/độ cong dòng chữ và ghi nhận giới hạn đệm dọc an toàn (dy_t_max, dy_b_max).
    """
    if not rows or clean_img is None or clean_img.size == 0:
        return

    H, W = clean_img.shape[:2]
    gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY)
    m_h = max(12.0, float(med_h))
    min_kept_h = max(10.0, 0.55 * m_h)

    horiz_flat = [it for row in rows for it in row if not it.get("is_vert", False)]
    horiz_flat.sort(key=lambda d: d["yc"])

    # 1) Cắt ranh giới chung tại thung lũng khe trắng khi 2 hộp trên-dưới bị phình đè lên nhau
    for i in range(len(horiz_flat)):
        a = horiz_flat[i]
        for j in range(i + 1, len(horiz_flat)):
            b = horiz_flat[j]
            if b["ymin"] >= a["ymax"]:
                if b["ymin"] - a["ymax"] > 1.5 * m_h:
                    break
                continue
            ox0 = max(a["xmin"], b["xmin"])
            ox1 = min(a["xmax"], b["xmax"])
            ov_x = ox1 - ox0
            if ov_x < 0.25 * min(a["w"], b["w"]) or ov_x < 6.0:
                continue

            xm = 0.5 * (ox0 + ox1)
            ya_t0, ya_b0 = _quad_y_bounds_at_x(a["rect"], ox0)
            ya_tm, ya_bm = _quad_y_bounds_at_x(a["rect"], xm)
            ya_t1, ya_b1 = _quad_y_bounds_at_x(a["rect"], ox1)
            yb_t0, yb_b0 = _quad_y_bounds_at_x(b["rect"], ox0)
            yb_tm, yb_bm = _quad_y_bounds_at_x(b["rect"], xm)
            yb_t1, yb_b1 = _quad_y_bounds_at_x(b["rect"], ox1)

            ov_0 = ya_b0 - yb_t0
            ov_m = ya_bm - yb_tm
            ov_1 = ya_b1 - yb_t1
            if max(ov_0, ov_m, ov_1) <= 1.0:
                continue

            if not (ya_tm < yb_tm and ya_bm < yb_bm):
                continue
            if 0.5 * (yb_tm + yb_bm) - 0.5 * (ya_tm + ya_bm) < 0.35 * min(a["h"], b["h"]):
                continue

            span_m = yb_bm - ya_tm
            if ov_m >= 0.88 * min(a["h"], b["h"]) or (
                ov_m >= 0.72 * min(a["h"], b["h"]) and span_m < 1.50 * m_h
            ):
                continue

            if ov_x >= 3.0 * m_h:
                n_strips = min(9, max(5, int(round(ov_x / max(1.0, 1.8 * m_h)))))
            elif ov_x >= 1.8 * m_h:
                n_strips = 3
            else:
                n_strips = 1
            strip_xs = np.linspace(ox0, ox1, n_strips + 1)

            seam_pts: list[tuple[float, float]] = []
            two_peak_pts: list[tuple[float, float, float]] = []
            kw = max(5, min(25, int(round(0.28 * m_h)) | 1))
            tri_ker = np.bartlett(kw + 2)[1:-1].astype(np.float32)
            tri_ker /= max(1e-6, float(tri_ker.sum()))
            sep_min = max(6, int(round(0.62 * m_h)))

            for s in range(n_strips):
                sx0_i = max(0, int(math.floor(strip_xs[s])))
                sx1_i = min(W, int(math.ceil(strip_xs[s + 1])))
                if sx1_i - sx0_i < 4:
                    continue
                xm_s = 0.5 * (float(strip_xs[s]) + float(strip_xs[s + 1]))
                ya_ts, ya_bs = _quad_y_bounds_at_x(a["rect"], xm_s)
                yb_ts, yb_bs = _quad_y_bounds_at_x(b["rect"], xm_s)

                y_full0 = max(0, int(math.floor(ya_ts)))
                y_full1 = min(H, int(math.ceil(yb_bs)))
                if y_full1 - y_full0 < 8:
                    continue

                patch_full = gray[y_full0:y_full1, sx0_i:sx1_i].astype(np.float32)
                bg = float(np.percentile(patch_full, 88))
                ink = np.clip(bg - patch_full, 0.0, 255.0)
                n_thr = max(8.0, 0.12 * float(np.percentile(ink, 95)))
                ink[ink < n_thr] = 0.0
                row_ink = ink.mean(axis=1)
                if len(row_ink) >= 3:
                    row_ink = np.convolve(row_ink, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")

                smooth_wide = np.convolve(row_ink, tri_ker, mode="same") if len(row_ink) >= kw else row_ink
                p1 = int(np.argmax(smooth_wide))
                sw_mask = smooth_wide.copy()
                sw_mask[max(0, p1 - sep_min) : min(len(sw_mask), p1 + sep_min + 1)] = -1.0
                valid_two_peaks = False
                p_top, p_bot, pk_top, pk_bot, pitch = 0, 0, 0.0, 0.0, 0.0
                if len(sw_mask) > 0 and float(np.max(sw_mask)) > 0.0:
                    p2 = int(np.argmax(sw_mask))
                    p_top, p_bot = (p1, p2) if p1 < p2 else (p2, p1)
                    pk_top = float(smooth_wide[p_top])
                    pk_bot = float(smooth_wide[p_bot])
                    pitch = float(p_bot - p_top)
                    valid_two_peaks = (
                        min(pk_top, pk_bot) >= 3.5
                        and min(pk_top, pk_bot) >= 0.22 * max(pk_top, pk_bot)
                        and 0.62 * m_h <= pitch <= 2.30 * m_h
                    )

                if valid_two_peaks:
                    sub = row_ink[p_top : p_bot + 1]
                    v_min = float(np.min(sub))
                    idxs = np.where(sub <= v_min + 0.5)[0]
                    k_cut = p_top + int(round(0.5 * (int(idxs[0]) + int(idxs[-1]))))
                    y_cut_s = float(y_full0 + k_cut)
                    if v_min <= 0.60 * min(pk_top, pk_bot):
                        two_peak_pts.append((xm_s, y_cut_s, pitch))
                        seam_pts.append((xm_s, y_cut_s))
                    continue

                y_lo_f = max(ya_ts + 0.45 * min_kept_h, min(yb_ts, ya_bs) - 2.0)
                y_hi_f = min(yb_bs - 0.45 * min_kept_h, max(ya_bs, yb_ts) + 2.0)
                k_lo = max(1, int(math.floor(y_lo_f)) - y_full0)
                k_hi = min(len(row_ink) - 1, int(math.ceil(y_hi_f)) - y_full0)
                if k_hi <= k_lo:
                    continue

                sub = row_ink[k_lo:k_hi]
                v_min = float(np.min(sub))
                idxs = np.where(sub <= v_min + 0.5)[0]
                k_cut = k_lo + int(round(0.5 * (int(idxs[0]) + int(idxs[-1]))))
                y_cut_s = float(y_full0 + k_cut)
                seam_pts.append((xm_s, y_cut_s))

            if not seam_pts:
                continue

            if len(two_peak_pts) >= 5 and ov_x >= 4.0 * m_h:
                xs_arr = np.array([p[0] for p in two_peak_pts], dtype=np.float64)
                ys_arr = np.array([p[1] for p in two_peak_pts], dtype=np.float64)
                pitches = np.array([p[2] for p in two_peak_pts], dtype=np.float64)
                xc = float(0.5 * (ox0 + ox1))
                dx_arr = xs_arr - xc
                quad_c = np.polyfit(dx_arr, ys_arr, 2)
                if len(dx_arr) >= 6:
                    res = np.abs(ys_arr - np.polyval(quad_c, dx_arr))
                    med_res = float(np.median(res))
                    if float(np.max(res)) > max(6.0, 2.5 * med_res):
                        drop_idx = int(np.argmax(res))
                        keep_mask = np.ones(len(dx_arr), dtype=bool)
                        keep_mask[drop_idx] = False
                        dx_arr = dx_arr[keep_mask]
                        ys_arr = ys_arr[keep_mask]
                        quad_c = np.polyfit(dx_arr, ys_arr, 2)
                lin_c = np.polyfit(dx_arr, ys_arr, 1)
                lin_err = float(np.max(np.abs(ys_arr - np.polyval(lin_c, dx_arr))))
                quad_err = float(np.max(np.abs(ys_arr - np.polyval(quad_c, dx_arr))))
                y_q0 = float(np.polyval(quad_c, ox0 - xc))
                y_q1 = float(np.polyval(quad_c, ox1 - xc))
                y_qm = float(quad_c[2])
                arch_sag = abs(y_qm - 0.5 * (y_q0 + y_q1))
                if (
                    lin_err >= max(7.0, 0.14 * m_h)
                    and quad_err <= 0.60 * lin_err
                    and arch_sag >= max(7.0, 0.14 * m_h)
                ):
                    line_pitch = float(np.median(pitches))
                    seam_tuple = (xc, float(quad_c[0]), float(quad_c[1]), float(quad_c[2]), line_pitch)
                    a["curved_bot"] = seam_tuple
                    b["curved_top"] = seam_tuple
                    continue

            sa = (
                float(a["rect"][1, 1] - a["rect"][0, 1]) / max(1.0, float(a["rect"][1, 0] - a["rect"][0, 0]))
                if a["w"] >= 1.8 * a["h"]
                else 0.0
            )
            sb = (
                float(b["rect"][1, 1] - b["rect"][0, 1]) / max(1.0, float(b["rect"][1, 0] - b["rect"][0, 0]))
                if b["w"] >= 1.8 * b["h"]
                else 0.0
            )
            avg_slope = float(np.clip(0.5 * (sa + sb), -0.25, 0.25))

            use_pts = [(p[0], p[1]) for p in two_peak_pts] if len(two_peak_pts) >= 2 else seam_pts
            if len(use_pts) >= 2:
                xs_arr = np.array([p[0] for p in use_pts], dtype=np.float64)
                ys_arr = np.array([p[1] for p in use_pts], dtype=np.float64)
                x_ref = float(np.mean(xs_arr))
                y_ref = float(np.mean(ys_arr))
                if ov_x >= 0.70 * max(a["w"], b["w"]) and float(np.ptp(xs_arr)) >= 1.0:
                    slope_fit = float(np.polyfit(xs_arr - x_ref, ys_arr - y_ref, 1)[0])
                    slope = float(np.clip(slope_fit, avg_slope - 0.045, avg_slope + 0.045))
                else:
                    slope = avg_slope
            else:
                x_ref, y_ref = use_pts[0]
                slope = avg_slope

            def _y_cut_fn(xv: float, xr: float = x_ref, yr: float = y_ref, sl: float = slope) -> float:
                return yr + sl * (xv - xr)

            ra = a["rect"].copy()
            y_a_bl = min(float(ra[3, 1]), _y_cut_fn(float(ra[3, 0])))
            y_a_br = min(float(ra[2, 1]), _y_cut_fn(float(ra[2, 0])))

            rb = b["rect"].copy()
            y_b_tl = max(float(rb[0, 1]), _y_cut_fn(float(rb[0, 0])))
            y_b_tr = max(float(rb[1, 1]), _y_cut_fn(float(rb[1, 0])))

            if (
                min(y_a_bl - float(ra[0, 1]), y_a_br - float(ra[1, 1])) >= min_kept_h
                and min(float(rb[3, 1]) - y_b_tl, float(rb[2, 1]) - y_b_tr) >= min_kept_h
            ):
                ra[3, 1] = y_a_bl
                ra[2, 1] = y_a_br
                a["rect"] = ra
                a["ymin"], a["ymax"] = float(ra[:, 1].min()), float(ra[:, 1].max())
                a["yc"] = float(ra[:, 1].mean())
                a["w"], a["h"] = box_wh(ra)

                rb[0, 1] = y_b_tl
                rb[1, 1] = y_b_tr
                b["rect"] = rb
                b["ymin"], b["ymax"] = float(rb[:, 1].min()), float(rb[:, 1].max())
                b["yc"] = float(rb[:, 1].mean())
                b["w"], b["h"] = box_wh(rb)

    # 2) Tính giới hạn đệm dọc tối đa để không chạm vào dòng ngay trên/dưới
    for idx_i, it in enumerate(horiz_flat):
        dy_t_max = PAD_Y_RATIO * it["h"]
        dy_b_max = PAD_Y_RATIO * it["h"]
        for idx_j, nb in enumerate(horiz_flat):
            if idx_i == idx_j:
                continue
            ox0 = max(it["xmin"], nb["xmin"])
            ox1 = min(it["xmax"], nb["xmax"])
            ov_x = ox1 - ox0
            if ov_x < 0.20 * min(it["w"], nb["w"]) or ov_x < 2.0:
                continue
            xm = 0.5 * (ox0 + ox1)
            if nb["yc"] < it["yc"]:
                gap_t = max(
                    0.0,
                    min(
                        _quad_y_bounds_at_x(it["rect"], x)[0] - _quad_y_bounds_at_x(nb["rect"], x)[1]
                        for x in (ox0, xm, ox1)
                    ),
                )
                dy_t_max = min(dy_t_max, 0.5 * gap_t)
            else:
                gap_b = max(
                    0.0,
                    min(
                        _quad_y_bounds_at_x(nb["rect"], x)[0] - _quad_y_bounds_at_x(it["rect"], x)[1]
                        for x in (ox0, xm, ox1)
                    ),
                )
                dy_b_max = min(dy_b_max, 0.5 * gap_b)
        min_pad = min(1.5, 0.06 * it["h"])
        it["dy_t_max"] = max(min_pad, dy_t_max)
        it["dy_b_max"] = max(min_pad, dy_b_max)


def is_micro_punct_noise(text: str, conf: float, row_len: int, bw: float, bh: float, med_h: float) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    has_alnum = any(ch.isalnum() for ch in t)
    if len(t) <= 2 and not has_alnum and conf < 0.72:
        return True
    if row_len == 1 and len(t) == 1 and (not t.isalnum()) and max(bw, bh) < 0.85 * max(12.0, med_h):
        return True
    return False


def _encode_jpeg_data_uri(img_bgr: np.ndarray, quality: int = 86, max_side: int | None = None) -> str:
    view = img_bgr
    if max_side is not None:
        h, w = view.shape[:2]
        if max(h, w) > max_side:
            sc = float(max_side) / float(max(h, w))
            view = cv2.resize(
                view,
                (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                interpolation=cv2.INTER_AREA,
            )
    ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Không thể mã hóa ảnh JPEG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _encode_crop_thumb_uri(crop_bgr: np.ndarray, max_h: int = 56, quality: int = 86) -> str:
    view = crop_bgr
    h, w = view.shape[:2]
    if h > max_h:
        sc = float(max_h) / float(h)
        view = cv2.resize(
            view,
            (max(1, int(round(w * sc))), max_h),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ==============================================================================
# 5. CLASS ĐÓNG GÓI SINGLETON PIPELINE v2 CHO WEB SERVER
# ==============================================================================
class ReceiptOCREngine:
    def __init__(self, models_dir: Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent
        self.models_dir = Path(models_dir) if models_dir is not None else (base_dir / "models")
        self.det_mode = "accuracy"
        self.det_model_path = self._resolve_det_model_path(self.det_mode)
        self.crnn_onnx_path = self.models_dir / "crnn_v2.onnx"
        self.crnn_meta_path = self.models_dir / "crnn_v2_meta.json"

        for p in (self.det_model_path, self.crnn_onnx_path, self.crnn_meta_path):
            if not p.exists():
                raise FileNotFoundError(f"Thiếu file trọng số bắt buộc: {p}")

        self._lock = threading.Lock()

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            self.ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            self.ort_providers = ["CPUExecutionProvider"]
        self.use_cuda = "CUDAExecutionProvider" in self.ort_providers

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.enable_cpu_mem_arena = True
        self.cpu_threads = max(2, min(12, os.cpu_count() or 4))
        if not self.use_cuda:
            sess_opts.intra_op_num_threads = self.cpu_threads
            sess_opts.inter_op_num_threads = 1

        try:
            self.crnn_sess = ort.InferenceSession(
                str(self.crnn_onnx_path), sess_options=sess_opts, providers=self.ort_providers
            )
        except Exception:
            self.ort_providers = ["CPUExecutionProvider"]
            self.use_cuda = False
            sess_opts.intra_op_num_threads = self.cpu_threads
            sess_opts.inter_op_num_threads = 1
            self.crnn_sess = ort.InferenceSession(
                str(self.crnn_onnx_path), sess_options=sess_opts, providers=self.ort_providers
            )
        self.crnn_input_name = self.crnn_sess.get_inputs()[0].name

        meta_raw = json.loads(self.crnn_meta_path.read_text(encoding="utf-8"))
        vocab_list = meta_raw["vocab"]
        blank_idx = int(meta_raw["blank_idx"])
        self.crnn_meta: dict[str, Any] = {
            "blank_idx": blank_idx,
            "idx2char": {i: c for i, c in enumerate(vocab_list) if i != blank_idx},
            "target_h": int(meta_raw.get("target_h", 64)),
            "stride": int(meta_raw.get("stride", 4)),
            "mean": float(meta_raw.get("mean", 0.5)),
            "std": float(meta_raw.get("std", 0.5)),
            "epoch": meta_raw.get("epoch"),
            "val_cer": float(meta_raw.get("val_cer", 0.0)),
        }

        self.vi_lm = VietnameseOCR_LM.from_models_dir(self.models_dir)
        self.det_engine, self.det_desc = self._build_detector()

    def _resolve_det_model_path(self, mode: str) -> Path:
        p = self.models_dir / "PP-OCRv6_det_medium.onnx"
        if p.exists():
            return p
        raise FileNotFoundError(
            f"Không tìm thấy trọng số detection chế độ accuracy: {p}. "
            "Kiểm tra lại Git LFS (`git lfs pull`) hoặc thư mục models/."
        )

    def _build_detector(self) -> tuple[RapidOCR, str]:
        fname = self.det_model_path.name
        if fname == "PP-OCRv6_det_medium.onnx":
            # Round 2 Blind Holdout Winner (V2_F2_v6m_clean):
            # R50=0.9193, mIoU=0.7913, e2eCER=0.1333, mCER=0.1149, ovlp=0.0179, dash=0.0256, det_ms=4809ms
            ocr_ver, model_type, label = OCRVersion.PPOCRV6, ModelType.MEDIUM, "PP-OCRv6_MEDIUM"
            det_side, det_thresh, det_box_thresh, det_unclip = 1280, 0.45, 0.50, 1.40
        elif fname == "PP-OCRv6_det_small.onnx":
            # Round 2 Balanced Profile (v6_small tuned, <=3.5s CPU):
            ocr_ver, model_type, label = OCRVersion.PPOCRV6, ModelType.SMALL, "PP-OCRv6_SMALL"
            det_side, det_thresh, det_box_thresh, det_unclip = 1280, 0.35, 0.40, 1.40
        else:
            ocr_ver, model_type, label = OCRVersion.PPOCRV5, ModelType.SERVER, "PP-OCRv5_SERVER"
            det_side, det_thresh, det_box_thresh, det_unclip = 1920, 0.30, 0.30, 1.55

        base_params: dict[str, Any] = {
            "Global.use_det": True,
            "Global.use_cls": False,
            "Global.use_rec": False,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": ocr_ver,
            "Det.model_type": model_type,
            "Det.model_path": str(self.det_model_path),
            "Det.limit_side_len": det_side,
            "Det.limit_type": "max",
            "Det.thresh": det_thresh,
            "Det.box_thresh": det_box_thresh,
            "Det.unclip_ratio": det_unclip,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": True,
            "EngineConfig.onnxruntime.cpu_ep_cfg.arena_extend_strategy": "kSameAsRequested",
            "EngineConfig.onnxruntime.intra_op_num_threads": self.cpu_threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }

        def _force_no_dilation(eng: RapidOCR) -> RapidOCR:
            # Ensure DBPostProcess.use_dilation=False (proven to halve overlap & dash bleed)
            for attr in ("det_model", "text_det"):
                dm = getattr(eng, attr, None)
                pp = getattr(dm, "postprocess_op", None) if dm is not None else None
                if pp is not None and hasattr(pp, "use_dilation"):
                    pp.use_dilation = False
            return eng

        if self.use_cuda:
            try:
                eng = RapidOCR(params={**base_params, "EngineConfig.onnxruntime.use_cuda": True})
                return _force_no_dilation(eng), f"{label} (ONNXRuntime CUDA)"
            except Exception:
                pass
        eng = RapidOCR(params=base_params)
        return _force_no_dilation(eng), f"{label} (ONNXRuntime CPU)"

    def detect_boxes(self, img_bgr: np.ndarray) -> list[np.ndarray]:
        det_res = self.det_engine(img_bgr, use_det=True, use_cls=False, use_rec=False)
        if hasattr(det_res, "boxes") and det_res.boxes is not None:
            return [np.asarray(b, dtype=np.float32).reshape(4, 2) for b in det_res.boxes]
        if isinstance(det_res, tuple) and det_res[0] is not None:
            return [np.asarray(b, dtype=np.float32).reshape(4, 2) for b in det_res[0]]
        return []

    def recognize_crop_bgr(
        self,
        crop_bgr: np.ndarray,
        return_meta: bool = False,
        return_min_char: bool = False,
        allow_tta: bool = True,
    ) -> Any:
        meta = self.crnn_meta
        pol_mode, primary_gray, alt_inv_gray = analyze_bg_polarity(crop_bgr)
        h, w = primary_gray.shape
        raw_new_w = max(meta["stride"] * 2, int(round(w * (meta["target_h"] / max(1, h)))))

        interp = (
            cv2.INTER_CUBIC
            if meta["target_h"] > h
            else (cv2.INTER_AREA if raw_new_w < w else cv2.INTER_LINEAR)
        )

        cand_tags: list[tuple[str, np.ndarray]] = [
            ("inv" if pol_mode == "definitely_inverted" else "raw", primary_gray)
        ]
        p10, p85, p90 = np.percentile(primary_gray, [10, 85, 90])

        if pol_mode == "normal_light_bg":
            if float(p85) < 175.0:
                cand_tags.append(("bright", gentle_brighten_dark_line(primary_gray)))
            elif ENABLE_CRISP_CANDIDATE and (h < int(0.88 * meta["target_h"]) or float(p90 - p10) < 145.0):
                cand_tags.append(("crisp", enhance_crisp_line(primary_gray)))
        elif pol_mode == "ambiguous_dark_bg":
            cand_tags.append(("bright", gentle_brighten_dark_line(primary_gray)))
            if alt_inv_gray is not None:
                cand_tags.append(("inv", alt_inv_gray))

        if ENABLE_RED_STAMP_SUPPRESSION and pol_mode != "definitely_inverted":
            red_clean = suppress_red_stamp_gray(crop_bgr)
            if red_clean is not None:
                cand_tags.append(("no_red", red_clean))

        batch_arrs = []
        for _, g_cand in cand_tags:
            rsz = cv2.resize(g_cand, (raw_new_w, meta["target_h"]), interpolation=interp)
            padded = pad_crop_with_paper_bg(rsz, pad_px=PAPER_PAD_PX, stride=meta["stride"])
            arr = ((padded.astype(np.float32) / 255.0) - meta["mean"]) / meta["std"]
            batch_arrs.append(arr)

        inp = np.stack(batch_arrs, axis=0)[:, None, :, :].astype(np.float32)
        logits = self.crnn_sess.run(None, {self.crnn_input_name: inp})[0]
        lm_ref = self.vi_lm if ENABLE_LM_RESCORING else None
        decoded = decode_ctc_beam_search(
            logits,
            meta["blank_idx"],
            meta["idx2char"],
            beam_width=CTC_BEAM_WIDTH,
            return_char_stats=True,
            lm=lm_ref,
        )

        def _score_candidate(txt: str, conf: float, min_c: float) -> float:
            alnum_r = sum(ch.isalnum() for ch in txt) / float(max(1, len(txt)))
            base = 0.60 * conf + 0.40 * min_c + 0.06 * alnum_r
            if lm_ref is not None:
                base += lm_ref.quality_delta(txt)
            return base

        best_tag = cand_tags[0][0]
        best_txt, best_conf, best_min_c = decoded[0]

        for (tag, _), (c_txt, c_conf, c_min_c) in zip(cand_tags[1:], decoded[1:]):
            if not c_txt:
                continue
            if tag == "inv" and pol_mode == "ambiguous_dark_bg":
                best_alnum = sum(ch.isalnum() for ch in best_txt)
                cand_alnum = sum(ch.isalnum() for ch in c_txt)
                if best_conf >= 0.55 and best_alnum >= 3 and cand_alnum < 0.5 * best_alnum:
                    continue
            raw_pen = lm_ref.orthography_penalty(best_txt) if (lm_ref is not None and best_txt) else 0.0
            if (
                best_txt
                and best_tag == "raw"
                and best_conf >= 0.92
                and best_min_c >= 0.72
                and raw_pen == 0.0
                and tag in ("bright", "crisp")
            ):
                continue
            best_score = _score_candidate(best_txt, best_conf, best_min_c) if best_txt else -1.0
            cand_score = _score_candidate(c_txt, c_conf, c_min_c)
            margin = 0.08 if (tag == "inv" and pol_mode == "ambiguous_dark_bg") else (0.018 if tag == "no_red" else 0.025)
            if not best_txt or cand_score > best_score + margin:
                best_txt, best_conf, best_min_c, best_tag = c_txt, c_conf, c_min_c, tag

        # Selective Width-TTA (0.88x, 1.12x) cho các dòng mờ / tin cậy thấp hoặc dính lỗi chính tả CTC
        best_pen = lm_ref.orthography_penalty(best_txt) if (lm_ref is not None and best_txt) else 0.0
        if (
            allow_tta
            and ENABLE_SELECTIVE_WIDTH_TTA
            and pol_mode != "definitely_inverted"
            and raw_new_w >= meta["stride"] * 3
            and (not best_txt or best_conf < 0.84 or best_min_c < 0.55 or best_pen > 0.0)
        ):
            best_score = _score_candidate(best_txt, best_conf, best_min_c) if best_txt else -1.0
            for ws in (0.88, 1.12):
                tta_w = max(meta["stride"] * 2, int(round(raw_new_w * ws)))
                rsz_t = cv2.resize(primary_gray, (tta_w, meta["target_h"]), interpolation=interp)
                pad_t = pad_crop_with_paper_bg(rsz_t, pad_px=PAPER_PAD_PX, stride=meta["stride"])
                arr_t = ((pad_t.astype(np.float32) / 255.0) - meta["mean"]) / meta["std"]
                logits_t = self.crnn_sess.run(None, {self.crnn_input_name: arr_t[None, None, :, :]})[0]
                c_txt, c_conf, c_min_c = decode_ctc_beam_search(
                    logits_t,
                    meta["blank_idx"],
                    meta["idx2char"],
                    beam_width=CTC_BEAM_WIDTH,
                    return_char_stats=True,
                    lm=lm_ref,
                )[0]
                if not c_txt:
                    continue
                cand_score = _score_candidate(c_txt, c_conf, c_min_c)
                if not best_txt or cand_score > best_score + 0.025:
                    best_txt, best_conf, best_min_c, best_tag = c_txt, c_conf, c_min_c, "raw"
                    best_score = cand_score

        if best_txt and lm_ref is not None:
            best_txt = lm_ref.clean_ctc_repeat_artifacts(best_txt)

        if return_min_char:
            return best_txt, best_conf, best_tag, best_min_c
        if return_meta:
            return best_txt, best_conf, best_tag
        return best_txt, best_conf

    def score_orientation(self, cand_img: np.ndarray, cand_boxes: list[np.ndarray], top_k: int = 8) -> float:
        med_h = estimate_median_line_h(cand_boxes)
        std_rects, fallback_rects = [], []
        for b in cand_boxes:
            rect = order_points(b)
            bw, bh = box_wh(rect)
            if bw > 1.3 * bh and bh >= 8:
                ratio = bw / max(1.0, bh)
                if 2.2 <= ratio <= 22.0 and (0.55 * med_h <= bh <= 1.70 * med_h):
                    std_rects.append((bw, rect))
                else:
                    fallback_rects.append((bw * bh, rect))

        std_rects.sort(key=lambda x: x[0], reverse=True)
        fallback_rects.sort(key=lambda x: x[0], reverse=True)
        chosen = [r for _, r in std_rects[:top_k]]
        if len(chosen) < min(4, len(fallback_rects)):
            for _, r in fallback_rects:
                if len(chosen) >= top_k:
                    break
                chosen.append(r)

        scores = []
        for rect in chosen:
            crop, _, _, _ = perspective_crop_line(cand_img, rect, med_h=med_h)
            if crop is None:
                continue
            txt, conf = self.recognize_crop_bgr(crop, allow_tta=False)
            alnum_cnt = sum(c.isalnum() for c in txt)
            if alnum_cnt > 0:
                scores.append(conf + 0.02 * min(alnum_cnt, 12))
        return float(np.mean(scores)) if scores else 0.0

    def auto_orient_and_deskew(
        self, img_bgr: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
        orig_h, orig_w = img_bgr.shape[:2]
        boxes0 = self.detect_boxes(img_bgr)
        if len(boxes0) < 2:
            return img_bgr, boxes0, {"rot_deg": 0, "deskew_deg": 0.0}

        med_h0 = estimate_median_line_h(boxes0)
        score_boxes0 = filter_isolated_bg_outliers(img_bgr, boxes0, med_h0)

        vert_cnt, horiz_cnt = 0, 0
        for b in score_boxes0:
            bw, bh = box_wh(order_points(b))
            if bh > 1.35 * bw:
                vert_cnt += 1
            elif bw > 1.35 * bh:
                horiz_cnt += 1

        rot_deg = 0
        work_img = img_bgr
        work_boxes = boxes0

        if vert_cnt > horiz_cnt and vert_cnt >= 2:
            img_cw = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
            boxes_cw = transform_boxes_rot(score_boxes0, orig_h, orig_w, 90)
            sc_cw = self.score_orientation(img_cw, boxes_cw)

            img_ccw = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            boxes_ccw = transform_boxes_rot(score_boxes0, orig_h, orig_w, 270)
            sc_ccw = self.score_orientation(img_ccw, boxes_ccw)

            if sc_cw >= sc_ccw:
                rot_deg, work_img = 90, img_cw
                work_boxes = transform_boxes_rot(boxes0, orig_h, orig_w, 90)
            else:
                rot_deg, work_img = 270, img_ccw
                work_boxes = transform_boxes_rot(boxes0, orig_h, orig_w, 270)
        else:
            sc_0 = self.score_orientation(img_bgr, score_boxes0)
            if sc_0 < 1.16:
                img_180 = cv2.rotate(img_bgr, cv2.ROTATE_180)
                boxes_180 = transform_boxes_rot(score_boxes0, orig_h, orig_w, 180)
                sc_180 = self.score_orientation(img_180, boxes_180)
                if sc_180 > sc_0 + 0.06:
                    rot_deg, work_img = 180, img_180
                    work_boxes = transform_boxes_rot(boxes0, orig_h, orig_w, 180)

        line_angles = []
        line_weights = []
        for b in work_boxes:
            rect = order_points(b)
            bw, bh = box_wh(rect)
            if bw >= 2.2 * bh and bh >= 8:
                deg = math.degrees(math.atan2(float(rect[1, 1] - rect[0, 1]), float(rect[1, 0] - rect[0, 0])))
                if abs(deg) <= 25.0:
                    line_angles.append(deg)
                    line_weights.append(bw)

        deskew_deg = 0.0
        if len(line_angles) >= 3:
            order_idx = np.argsort(line_angles)
            sorted_angs = np.asarray(line_angles, dtype=np.float32)[order_idx]
            sorted_w = np.asarray(line_weights, dtype=np.float32)[order_idx]
            cum_w = np.cumsum(sorted_w)
            med_deg = float(sorted_angs[np.searchsorted(cum_w, 0.5 * cum_w[-1])])
            if 0.5 <= abs(med_deg) <= 20.0:
                deskew_deg = round(med_deg, 2)
                work_img, M = rotate_bound_affine(work_img, med_deg)
                work_boxes = transform_boxes_affine(work_boxes, M)

        return work_img, work_boxes, {"rot_deg": rot_deg, "deskew_deg": deskew_deg}

    def split_multiline_boxes(
        self, img_bgr: np.ndarray, boxes: list[np.ndarray], med_h: float | None = None
    ) -> tuple[list[np.ndarray], int]:
        if med_h is None:
            med_h = estimate_median_line_h(boxes)
        if len(boxes) < 3:
            return boxes, 0

        m_h = max(12.0, float(med_h))
        metas = []
        for b in boxes:
            rect = order_points(b)
            bw, bh = box_wh(rect)
            metas.append(
                {
                    "rect": rect,
                    "xmin": float(rect[:, 0].min()),
                    "xmax": float(rect[:, 0].max()),
                    "ymin": float(rect[:, 1].min()),
                    "ymax": float(rect[:, 1].max()),
                    "w": bw,
                    "h": bh,
                }
            )

        out_boxes = []
        split_cnt = 0
        for i, bi in enumerate(metas):
            has_adjacent_overlap = False
            for j, bj in enumerate(metas):
                if j == i:
                    continue
                ov_x = min(bi["xmax"], bj["xmax"]) - max(bi["xmin"], bj["xmin"])
                if ov_x < 0.35 * min(bi["w"], bj["w"]):
                    continue
                covers_bot = (
                    bj["ymin"] > bi["ymin"] + 0.18 * bi["h"]
                    and bj["ymax"] > bi["ymax"] + 0.12 * m_h
                    and bj["ymin"] < bi["ymax"]
                )
                covers_top = (
                    bj["ymax"] < bi["ymax"] - 0.18 * bi["h"]
                    and bj["ymin"] < bi["ymin"] - 0.12 * m_h
                    and bj["ymax"] > bi["ymin"]
                )
                if covers_bot or covers_top:
                    has_adjacent_overlap = True
                    break
            if has_adjacent_overlap:
                out_boxes.append(bi["rect"])
                continue

            parts = _split_quad_by_projection(img_bgr, bi["rect"], med_h)
            if len(parts) == 1:
                parts = _try_crnn_verified_split(img_bgr, parts[0], med_h, recog_fn=self.recognize_crop_bgr)
            out_boxes.extend(parts)
            if len(parts) > 1:
                split_cnt += len(parts) - 1
        return out_boxes, split_cnt

    def infer_image_bgr(self, img_bgr: np.ndarray, filename: str = "receipt.jpg") -> dict[str, Any]:
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")

        with self._lock:
            t0 = time.perf_counter()

            # Bước A: Detect lượt 1 + Tự động xoay thẳng (0/90/180/270) + Khử nghiêng tinh (>= 0.5°)
            norm_img, work_boxes, orient_info = self.auto_orient_and_deskew(img_bgr)
            med_h = estimate_median_line_h(work_boxes)

            # Bước B: Lọc hộp nhiễu nền tối đơn độc & định vị ROI vùng chữ
            work_boxes = filter_isolated_bg_outliers(norm_img, work_boxes, med_h)
            med_h = estimate_median_line_h(work_boxes, default_h=med_h)
            rx0, ry0, rx1, ry1, span_ratio = compute_robust_text_roi(norm_img.shape, work_boxes, med_h)

            # Bước C: Phát hiện & làm sạch khung bảng kẻ ô cấp toàn trang
            clean_img, full_v_mask, full_h_mask, grid_info = detect_and_clean_table_grid(
                norm_img, (rx0, ry0, rx1, ry1), med_h
            )

            # Bước D: Re-detect chuẩn độ phân giải cao trên ROI đã đứng thẳng & đã xóa khung bảng
            nh, nw = norm_img.shape[:2]
            need_redetect = (
                ENABLE_TEXT_ROI_REDETECT
                and len(work_boxes) >= 2
                and (
                    orient_info["rot_deg"] != 0
                    or abs(orient_info["deskew_deg"]) >= 0.5
                    or grid_info["has_table"]
                    or grid_info["v_lines"] > 0
                    or span_ratio <= 0.62
                    or max(nh, nw) > 2200
                    or med_h < 28.0
                )
            )
            if need_redetect and (rx1 - rx0) >= 64 and (ry1 - ry0) >= 64:
                roi_crop = clean_img[ry0:ry1, rx0:rx1]
                up_scale = 1.0
                roi_in = roi_crop
                if med_h < 28.0:
                    raw_scale = min(2.6, 44.0 / max(8.0, float(med_h)))
                    max_side_scale = 1920.0 / float(max(1, roi_crop.shape[0], roi_crop.shape[1]))
                    cand_scale = min(raw_scale, max_side_scale)
                    if cand_scale >= 1.15:
                        up_scale = cand_scale
                        roi_in = cv2.resize(
                            roi_crop,
                            (
                                max(1, int(round(roi_crop.shape[1] * up_scale))),
                                max(1, int(round(roi_crop.shape[0] * up_scale))),
                            ),
                            interpolation=cv2.INTER_CUBIC,
                        )
                roi_boxes = self.detect_boxes(roi_in)
                if up_scale > 1.0 and roi_boxes:
                    roi_boxes = [(b / float(up_scale)).astype(np.float32) for b in roi_boxes]
                old_span_sum = sum(max(box_wh(order_points(b))) for b in work_boxes)
                new_span_sum = sum(max(box_wh(order_points(b))) for b in roi_boxes)
                if len(roi_boxes) >= 2 and (
                    len(roi_boxes) >= int(0.50 * len(work_boxes))
                    or new_span_sum >= 0.58 * max(1.0, old_span_sum)
                ):
                    offset = np.array([rx0, ry0], dtype=np.float32)
                    work_boxes = [b + offset for b in roi_boxes]
                    med_h = estimate_median_line_h(work_boxes, default_h=med_h)
                    work_boxes = filter_isolated_bg_outliers(norm_img, work_boxes, med_h)
                    med_h = estimate_median_line_h(work_boxes, default_h=med_h)

            # Bước E: Tách hộp đè vạch cột dọc, tách nhiều dòng, khử hộp trùng lặp, chuẩn hóa hộp ngắn & ghép hàng
            work_boxes, _ = split_boxes_by_vertical_grid(work_boxes, full_v_mask, med_h)
            if ENABLE_MULTILINE_SPLIT and work_boxes:
                work_boxes, _ = self.split_multiline_boxes(clean_img, work_boxes, med_h=med_h)
            work_boxes = deduplicate_overlapping_boxes(work_boxes, v_mask=full_v_mask, med_h=med_h)
            work_boxes = regularize_short_word_quads(work_boxes, med_h)

            rows, _, _ = sort_and_merge_same_col_rows(work_boxes, v_mask=full_v_mask, med_h=med_h)
            refine_rows_and_crop_bounds(rows, clean_img, med_h=med_h)

            # Bước F: Nhận dạng từng ô/dòng trên clean_img bằng CRNN v2 ONNX + CTC Beam Search
            line_num = 0
            items_out: list[dict[str, Any]] = []
            rows_out: list[dict[str, Any]] = []

            for row_raw in rows:
                row_item_ids: list[int] = []
                row_text_parts: list[tuple[str, bool]] = []

                for it in row_raw:
                    if it.get("curved_bot") is not None or it.get("curved_top") is not None:
                        crop, rect, box_w, box_h = crop_curved_line(clean_img, it, med_h=med_h)
                    else:
                        crop, rect, box_w, box_h = perspective_crop_line(
                            clean_img,
                            it["rect"],
                            med_h=med_h,
                            v_mask=full_v_mask,
                            h_mask=full_h_mask,
                            dy_t_max=it.get("dy_t_max"),
                            dy_b_max=it.get("dy_b_max"),
                        )
                    if crop is None:
                        continue

                    oriented_crop = crop
                    if it["is_vert"]:
                        crop_cw = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                        crop_ccw = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        t_cw, c_cw, tag_cw = self.recognize_crop_bgr(crop_cw, return_meta=True)
                        t_ccw, c_ccw, tag_ccw = self.recognize_crop_bgr(crop_ccw, return_meta=True)
                        sc_cw = c_cw + 0.015 * min(sum(ch.isalnum() for ch in t_cw), 10)
                        sc_ccw = c_ccw + 0.015 * min(sum(ch.isalnum() for ch in t_ccw), 10)
                        if sc_cw >= sc_ccw:
                            text, conf, best_tag, oriented_crop = t_cw, c_cw, tag_cw, crop_cw
                        else:
                            text, conf, best_tag, oriented_crop = t_ccw, c_ccw, tag_ccw, crop_ccw

                        if box_h < 2.6 * med_h:
                            t_up, c_up, tag_up = self.recognize_crop_bgr(crop, return_meta=True)
                            if c_up > conf + 0.03 and any(ch.isalnum() for ch in t_up):
                                text, conf, best_tag, oriented_crop = t_up, c_up, tag_up, crop
                    else:
                        text, conf, best_tag = self.recognize_crop_bgr(crop, return_meta=True)

                    if not text or conf < MIN_CONF_THRESH:
                        continue
                    if is_micro_punct_noise(text, conf, len(row_raw), box_w, box_h, med_h):
                        continue

                    line_num += 1
                    mode_tag = "normal" if best_tag == "raw" else best_tag
                    curr_row_idx = len(rows_out)
                    curr_col_idx = len(row_item_ids)

                    poly = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in rect.tolist()]
                    items_out.append(
                        {
                            "id": line_num,
                            "row_index": curr_row_idx,
                            "col_index": curr_col_idx,
                            "polygon": poly,
                            "text": text,
                            "confidence": round(float(conf), 4),
                            "mode": mode_tag,
                            "crop_b64": _encode_crop_thumb_uri(oriented_crop),
                        }
                    )
                    row_item_ids.append(line_num)
                    row_text_parts.append((text, bool(it.get("join_with_space", False))))

                if row_text_parts:
                    joined_row = row_text_parts[0][0]
                    for part_txt, join_sp in row_text_parts[1:]:
                        joined_row += (" " if join_sp else "   |   ") + part_txt
                    rows_out.append(
                        {
                            "row_index": len(rows_out),
                            "item_ids": row_item_ids,
                            "text": joined_row,
                        }
                    )

            elapsed_sec = round(time.perf_counter() - t0, 3)
            avg_conf = (
                float(np.mean([item["confidence"] for item in items_out])) if items_out else 0.0
            )
            full_text = "\n".join(r["text"] for r in rows_out)

            return {
                "filename": filename,
                "image_b64": _encode_jpeg_data_uri(norm_img, quality=86, max_side=2200),
                "image_width": int(nw),
                "image_height": int(nh),
                "items": items_out,
                "rows": rows_out,
                "full_text": full_text,
                "kie": extract_receipt_kie(rows_out, items_out),
                "stats": {
                    "num_boxes": line_num,
                    "avg_conf": round(avg_conf, 4),
                    "elapsed_sec": elapsed_sec,
                },
            }

    def infer_bytes(self, data: bytes, filename: str = "upload.jpg") -> dict[str, Any]:
        if not data:
            raise ValueError("Dữ liệu file ảnh trống.")
        arr = np.frombuffer(data, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Không đọc được định dạng ảnh. Vui lòng chọn file JPG, PNG, WEBP hoặc BMP hợp lệ.")
        return self.infer_image_bgr(img_bgr, filename=filename)

    def infer_path(self, img_path: Path) -> dict[str, Any]:
        p = Path(img_path)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {p}")
        data = p.read_bytes()
        return self.infer_bytes(data, filename=p.name)
