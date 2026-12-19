"""
Trích xuất thông tin hóa đơn có cấu trúc (KIE) và kiểm tra chéo logic kế toán
từ kết quả nhận dạng OCR (rows + items). 100% Pure Python, không phụ thuộc model ngoài.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Regex tiền Việt Nam: cho phép nhóm nghìn cách bởi '.' hoặc ',' (vd 266.000, 1,428,000, 537, 000)
# hoặc số nguyên không dấu nhóm 3-7 chữ số khi đi kèm đơn vị tiền / ở cột tiền
_RE_MONEY_GROUPED = re.compile(
    r"^[+-]?\s*\d{1,3}(?:[.,]\s*\d{3})+(?:\s*[đdĐ])?$"
)
_RE_MONEY_PLAIN = re.compile(r"^[+-]?\s*\d{1,7}(?:\s*[đdĐ])?$")
_RE_DECIMAL_DOT_2 = re.compile(r"^[+-]?\s*\d+[.,]\d{1,2}(?:\s*[đdĐ])?$")
_RE_DATE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
_RE_TIME = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:AM|PM|SA|CH))?)\b", re.IGNORECASE)
_RE_PHONE = re.compile(
    r"(?<!\d)(?:(?:\+?84|0)\s*(?:\d[\s.\-]?){8,10}|1[89]00[\s.\-]?\d{4,6}|\d{6,8}-\d{6,8})(?!\d)"
)
_RE_BARCODE = re.compile(r"^\d{8,14}$")
_RE_QTY_LEADING = re.compile(r"^(\d{1,3}(?:[.,]\d{1,3})?)\s+(.+)$")

_TITLE_KEYWORDS = (
    "hoa don",
    "phieu tinh tien",
    "receipt",
    "tax invoice",
    "tam tinh",
)

_ADDR_RE = re.compile(
    r"(?:^|,|\s)(?:duong\s+|phuong\s+|p\.\s*[a-z0-9]+|quan\s+\d+|q\.\s*[a-z0-9]+|huyen\s+|xa\s+|thon\s+|tp\.?\s*hcm|tphcm|ha noi|nguyen trai|ton dan|hoai duc|thanh xuan|district|apartment|f13q\d+|d4\b)"
)

_TOTAL_SKIP_KEYWORDS = (
    "khach dua",
    "tien mat",
    "tra lai",
    "tien thua",
    "vi dien tu",
    "payoo",
    "pay0o",
    "zalopay",
    "momo",
    "vnpay",
    "chuyen khoan",
    "diem su dung",
    "diem tich luy",
    "da lam tron",
)

_FOOTER_NOISE_KEYWORDS = (
    "cam on",
    "hen gap lai",
    "quy khach vui long",
    "duoc phep doi tra",
    "chi xuat hoa don",
    "tax invoice",
    "hotline",
    "website",
    "follow us",
    "facebook",
    "tra cuu",
    "quet ma",
    "ma cqt",
    "diem tich",
    "id the",
    "so tham chieu",
    "bill ban hang chi co",
    "trong vong 60 phut",
    "xin tu choi",
)


def _strip_accents(s: str) -> str:
    if not s:
        return ""
    s = s.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower().strip()


def _format_vnd(val: int | float | None) -> str:
    if val is None:
        return ""
    v = int(round(val))
    sign = "-" if v < 0 else ""
    return f"{sign}{abs(v):,}".replace(",", ".")


def _format_qty(val: int | float | None) -> str:
    if val is None:
        return ""
    if isinstance(val, int) or abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.3f}".rstrip("0").rstrip(".")


def _looks_partial_money(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    clean = re.sub(r"\s+", "", t)
    if clean.endswith(("đ", "Đ", "d", "D")) and len(clean) >= 2 and clean[-2].isdigit():
        clean = clean[:-1]
    # Chỉ coi là số tiền bị cắt/che khi token thuần số/dấu (không chứa chữ cái như '157.500/kg')
    if any(ch.isalpha() for ch in clean):
        return False
    digits = re.sub(r"\D", "", clean)
    if len(digits) < 2:
        return False
    if "/" in clean and not _RE_DATE.search(clean):
        return True
    if clean.endswith((".", ",")):
        return True
    if re.search(r"^\d+[.,]\d{3}[.,]\d{1,2}$", clean):
        return True
    if re.search(r"^\d{2,3}[.,]\d{1,2}$", clean):
        return True
    return False


def _parse_money(text: str, allow_plain_small: bool = True) -> int | None:
    t = (text or "").strip()
    if not t:
        return None
    if _RE_DATE.search(t) or _RE_TIME.search(t):
        return None
    if _looks_partial_money(t):
        return None

    # Chuẩn hóa ký tự đơn vị cuối và khoảng trắng trong nhóm nghìn ('537, 000')
    clean = re.sub(r"\s+", "", t)
    if clean.endswith(("đ", "Đ", "d", "D")) and len(clean) >= 2 and clean[-2].isdigit():
        clean = clean[:-1]

    if not clean or any(ch.isalpha() for ch in clean):
        return None

    # Tiền VNĐ không bắt đầu bằng '0,332' hay '0.482' (đó là khối lượng < 1 kg)
    if re.match(r"^[+-]?0[.,]\d{3}$", clean):
        return None

    if _RE_BARCODE.match(clean.lstrip("+-")):
        return None

    if _RE_MONEY_GROUPED.match(clean):
        sign = -1 if clean.startswith("-") else 1
        digits = re.sub(r"\D", "", clean)
        if not digits or len(digits) > 12:
            return None
        return sign * int(digits)

    if allow_plain_small and _RE_MONEY_PLAIN.match(clean):
        sign = -1 if clean.startswith("-") else 1
        digits = re.sub(r"\D", "", clean)
        if not digits or len(digits) > 7:
            return None
        return sign * int(digits)

    return None


def _parse_promo_money(text: str) -> int | None:
    """Hỗ trợ ô chứa giá gốc gạch ngang + giá khuyến mãi, vd '46-400 34.800'."""
    t = (text or "").strip()
    if not t or " " not in t:
        return None
    tokens = t.split()
    if len(tokens) < 2:
        return None
    # Bỏ qua nếu có chữ cái khác 'đ'/'d' đứng cuối token
    for tok in tokens:
        stripped = tok.strip()
        if stripped.endswith(("đ", "Đ", "d", "D")) and len(stripped) >= 2 and stripped[-2].isdigit():
            stripped = stripped[:-1]
        if any(ch.isalpha() for ch in stripped):
            return None
    return _parse_money(tokens[-1], allow_plain_small=False)


def _parse_qty(text: str, in_qty_col: bool = False) -> float | None:
    t = (text or "").strip()
    if not t or _RE_DATE.search(t) or _RE_TIME.search(t):
        return None
    clean = re.sub(r"\s+", "", t)
    if clean.endswith(("đ", "Đ")):
        return None
    if _RE_BARCODE.match(clean):
        return None

    # Nếu có dạng hàng nghìn >= 1.000 (vd 25.000, 149.625) thì không phải số lượng
    # trừ khi < 1.000 (0.156, 0.950) hoặc nằm trong cột SL (cân ký như 1,264, 2,102)
    if re.match(r"^\d{1,3}[.,]\d{3}$", clean):
        head, tail = re.split(r"[.,]", clean)
        head_i = int(head)
        if head_i == 0:
            val = float(f"0.{tail}")
            return val if val > 0 else None
        if in_qty_col and head_i <= 50:
            val = float(f"{head}.{tail}")
            return val if val > 0 else None
        return None

    m_dec = re.match(r"^(\d{1,3})[.,](\d{1,3})$", clean)
    if m_dec:
        val = float(f"{m_dec.group(1)}.{m_dec.group(2)}")
        return val if 0 < val <= 1000 else None

    if re.match(r"^\d{1,3}$", clean):
        val_i = int(clean)
        return float(val_i) if 0 <= val_i <= 999 else None

    return None


def _item_bounds(item: dict[str, Any]) -> tuple[float, float, float, float]:
    poly = item.get("polygon") or []
    if not poly:
        return 0.0, 0.0, 0.0, 0.0
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return xmin, xmax, 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)


def _classify_header_cell(norm: str) -> str | None:
    t = norm.strip()
    if not t:
        return None
    if any(k in t for k in ("ten mon", "mat hang", "ten hang", "san pham")) or t in ("sp", "item", "hang hoa"):
        return "name"
    if t in ("sl", "s/l", "8l", "5l", "qty", "so luong") or "so luong" in t:
        return "qty"
    if t in ("dg", "d/g", "don gia", "gia", "price", "gia ban") or "don gia" in t or "gia ban" in t or "gia (co vat)" in t:
        return "unit_price"
    if t in ("ck", "km", "chiet khau", "khuyen mai", "giam"):
        return "discount"
    if t in ("t.tien", "t tien", "t. tiền", "thanh tien", "tong", "amount", "total") or "thanh tien" in t:
        return "amount"
    return None


def _is_total_or_summary_row(norm_row: str) -> bool:
    if any(
        k in norm_row
        for k in (
            "tong cong",
            "tong tien",
            "tong so luong",
            "khach phai tra",
            "phai thanh toan",
            "diem su dung",
            "tien can thanh toan",
            "tien khach tra",
            "tien khach dua",
            "tien tra lai",
            "chiet khau",
            "phi giao hang",
            "phi van chuyen",
            "subtotal",
            "total:",
            "paid:",
            "vat:",
            "thue gtgt",
            "tien mat",
            "sdt khach",
            "diem tich",
        )
    ):
        return True
    norm_compact = re.sub(r"\s+", "", norm_row)
    if "tienmat" in norm_compact:
        return True
    if re.match(r"^(?:tong|torng|total|paid)\s*[:.]?(?:\s|$)", norm_row):
        return True
    return False


def _is_footer_noise(norm_row: str) -> bool:
    return any(k in norm_row for k in _FOOTER_NOISE_KEYWORDS)


def extract_receipt_kie(rows: list[dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    item_by_id: dict[int, dict[str, Any]] = {}
    for it in items or []:
        try:
            iid = int(it["id"])
        except Exception:
            continue
        xmin, xmax, xc, yc = _item_bounds(it)
        item_by_id[iid] = {
            "id": iid,
            "text": (it.get("text") or "").strip(),
            "conf": float(it.get("confidence", 0.0)),
            "xmin": xmin,
            "xmax": xmax,
            "xc": xc,
            "yc": yc,
        }

    rich_rows: list[dict[str, Any]] = []
    for r_idx, r in enumerate(rows or []):
        cells = [item_by_id[iid] for iid in (r.get("item_ids") or []) if iid in item_by_id and item_by_id[iid]["text"]]
        cells.sort(key=lambda c: c["xmin"])
        if not cells:
            txt = (r.get("text") or "").strip()
            if not txt:
                continue
            cells = [{"id": 0, "text": txt, "conf": 1.0, "xmin": 0.0, "xmax": 0.0, "xc": 0.0, "yc": float(r_idx)}]
        full_row_text = " ".join(c["text"] for c in cells)
        rich_rows.append(
            {
                "row_index": int(r.get("row_index", r_idx)),
                "cells": cells,
                "text": full_row_text,
                "norm": _strip_accents(full_row_text),
            }
        )

    # --------------------------------------------------------------------------
    # 1. XÁC ĐỊNH VÙNG BẢNG (HEADER / KẾT THÚC BẢNG)
    # --------------------------------------------------------------------------
    table_header_idx: int | None = None
    col_x: dict[str, float] = {}
    for idx, rr in enumerate(rich_rows):
        matched_cols: dict[str, float] = {}
        for c in rr["cells"]:
            col_name = _classify_header_cell(_strip_accents(c["text"]))
            if col_name and col_name not in matched_cols:
                matched_cols[col_name] = c["xc"]
        if len(matched_cols) >= 2 and ("amount" in matched_cols or "qty" in matched_cols or "name" in matched_cols):
            table_header_idx = idx
            col_x = matched_cols
            break

    # Tìm vị trí kết thúc phần mặt hàng (dòng tổng đầu tiên sau header hoặc sau vùng giữa)
    table_end_idx = len(rich_rows)
    search_start = (table_header_idx + 1) if table_header_idx is not None else 0
    for idx in range(search_start, len(rich_rows)):
        norm = rich_rows[idx]["norm"]
        if _is_total_or_summary_row(norm) or _is_footer_noise(norm):
            table_end_idx = idx
            break

    # --------------------------------------------------------------------------
    # 2. TRÍCH XUẤT THÔNG TIN CHUNG (CỬA HÀNG, ĐỊA CHỈ, ĐIỆN THOẠI, NGÀY GIỜ)
    # --------------------------------------------------------------------------
    meta_limit = table_header_idx if table_header_idx is not None else min(len(rich_rows), table_end_idx)
    store_name: str | None = None
    address_parts: list[str] = []
    phone: str | None = None
    date_str: str | None = None
    time_str: str | None = None
    seen_title = False

    for idx in range(meta_limit):
        rr = rich_rows[idx]
        norm = rr["norm"]
        raw = rr["text"].strip()

        if any(k in norm for k in _TITLE_KEYWORDS):
            seen_title = True

        # Ngày giờ trên hóa đơn
        m_date = _RE_DATE.search(raw)
        if m_date and not date_str:
            date_str = m_date.group(1)
        m_time = _RE_TIME.search(raw)
        if m_time and not time_str:
            time_str = m_time.group(1).strip()

        # Số điện thoại / Hotline
        if not phone:
            m_ph = _RE_PHONE.search(raw)
            if m_ph and not _RE_DATE.search(m_ph.group(0)):
                cand_ph = m_ph.group(0).strip()
                digits_only = re.sub(r"\D", "", cand_ph)
                if 8 <= len(digits_only) <= 15:
                    phone = cand_ph

        # Bỏ qua dòng mã số, nhân viên, khách hàng, quầy, bàn
        is_meta_field = any(
            k in norm
            for k in (
                "ngay ban",
                "date:",
                "print:",
                "nv:",
                "n/v",
                "nvbh",
                "cashier",
                "kh:",
                "bill no",
                "check no",
                "quay:",
                "ban so",
                "banso",
                "pass wifi",
                "restaurant no",
                "number:",
                "ma cqt",
                "ptt:",
                "msch:",
            )
        )
        if is_meta_field or _RE_BARCODE.match(raw):
            # Trích địa chỉ sau 'Đ/C' nếu chưa có địa chỉ
            if ("d/c" in norm or "dia chi" in norm) and not address_parts:
                cleaned_addr = re.sub(r"^(?:Đ/C|D/C|Địa chỉ)\s*[:.]?\s*", "", raw, flags=re.IGNORECASE).strip()
                if len(cleaned_addr) >= 6:
                    address_parts.append(cleaned_addr)
            continue

        # Địa chỉ (tránh nhận nhầm tên cửa hàng ở dòng đầu có chứa tên đường/quận)
        is_explicit_addr = bool(_ADDR_RE.search(norm)) or ("giang vo" in norm and (idx > 0 or "," in raw))
        if not seen_title and is_explicit_addr:
            if not any(k in norm for k in _TITLE_KEYWORDS):
                address_parts.append(raw)
                continue

        # Tên cửa hàng: dòng chữ đầu tiên có nghĩa ở phần đầu hóa đơn
        if (
            store_name is None
            and not seen_title
            and not _RE_DATE.search(raw)
            and not _RE_PHONE.search(raw)
            and not any(k in norm for k in _TITLE_KEYWORDS)
            and sum(ch.isalpha() for ch in raw) >= 3
        ):
            # Tránh bắt dòng dấu sao '***' bị đọc nhầm nếu gần toàn ký tự lặp
            if not re.search(r"^[XKO*\s]{4,}$", raw):
                cleaned_store = raw
                if norm.startswith("phieu thanh toan "):
                    cand_store = re.sub(r"^phiếu\s+thanh\s+toán\s*[:\-]?\s*", "", raw, flags=re.IGNORECASE).strip()
                    if sum(ch.isalpha() for ch in cand_store) >= 3:
                        cleaned_store = cand_store
                store_name = cleaned_store

    if not phone:
        for idx in range(table_end_idx, len(rich_rows)):
            rr = rich_rows[idx]
            norm = rr["norm"]
            raw = rr["text"].strip()
            if any(k in norm for k in ("tong dai", "hotline", "gop y", "khieu nai", "lien he", "dt:", "d/t:")):
                m_ph = _RE_PHONE.search(raw)
                if m_ph and not _RE_DATE.search(m_ph.group(0)):
                    cand_ph = m_ph.group(0).strip()
                    digits_only = re.sub(r"\D", "", cand_ph)
                    if 8 <= len(digits_only) <= 15:
                        phone = cand_ph
                        break

    datetime_val = " ".join(p for p in (date_str, time_str) if p).strip() or None
    address_val = ", ".join(dict.fromkeys(p.strip(", ") for p in address_parts if p.strip(", "))) or None

    # --------------------------------------------------------------------------
    # 3. TRÍCH XUẤT TỔNG TIỀN, CHIẾT KHẤU, PHÍ SHIP, VAT, TỔNG SL
    # --------------------------------------------------------------------------
    totals: dict[str, Any] = {
        "total_qty": None,
        "subtotal": None,
        "discount": None,
        "shipping": None,
        "vat": None,
        "grand_total": None,
        "grand_total_raw": None,
        "grand_total_item_id": None,
    }
    grand_priority = -1

    def _row_money_candidates(rr: dict[str, Any]) -> list[tuple[dict[str, Any], int | None, bool]]:
        out = []
        for c in rr["cells"]:
            m_val = _parse_money(c["text"])
            is_part = _looks_partial_money(c["text"]) if m_val is None else False
            if m_val is not None or is_part:
                out.append((c, m_val, is_part))
        return out

    summary_start = table_end_idx if table_end_idx < len(rich_rows) else (table_header_idx + 1 if table_header_idx is not None else 0)
    for idx in range(summary_start, len(rich_rows)):
        rr = rich_rows[idx]
        norm = rr["norm"]
        if _is_footer_noise(norm):
            continue

        cands = _row_money_candidates(rr)

        # Tổng số lượng
        if "tong so luong" in norm or "tong sl" in norm:
            for c in reversed(rr["cells"]):
                q = _parse_qty(c["text"])
                if q is not None:
                    totals["total_qty"] = q
                    break
            continue

        # Điểm sử dụng (phương thức trừ điểm sau tổng Phải thanh toán, không phải chiết khấu trước tổng)
        if "diem su dung" in norm:
            continue

        # Chiết khấu / Tổng tiền đã giảm
        if "chiet khau" in norm or "tong tien da giam" in norm or "giam gia" in norm or "discount" in norm:
            valid_vals = [v for _, v, _ in cands if v is not None]
            if valid_vals:
                totals["discount"] = abs(valid_vals[-1])
            continue

        # Phí giao hàng
        if "phi giao hang" in norm or "phi van chuyen" in norm or "phi ship" in norm:
            valid_vals = [v for _, v, _ in cands if v is not None]
            if valid_vals:
                totals["shipping"] = abs(valid_vals[-1])
            continue

        # VAT / Thuế GTGT (chỉ nhận khi dòng có ô số/tiền)
        if ("vat" in norm or "thue gtgt" in norm) and cands:
            valid_vals = [v for _, v, _ in cands if v is not None]
            if valid_vals:
                totals["vat"] = abs(valid_vals[-1])
            continue

        # Tạm tính / Tổng tiền hàng / Tổng cộng (trước thuế/phí)
        if (
            "tong tien hang" in norm
            or "tong cong" in norm
            or "tam tinh" in norm
            or "subtotal" in norm
            or "cong tien hang" in norm
        ) and "phai" not in norm:
            valid_vals = [v for _, v, _ in cands if v is not None]
            if valid_vals:
                totals["subtotal"] = valid_vals[-1]
            continue

        # Tổng thanh toán cuối (xếp hạng theo độ ưu tiên nhãn)
        norm_compact = re.sub(r"\s+", "", norm)
        prio = -1
        if any(k in norm for k in ("khach phai tra", "tong tien phai", "tien can thanh toan", "phai thanh toan", "phai tra")):
            prio = 4
        elif re.match(r"^(?:tong|torng|total|paid)\s*[:.]?(?:\s|$)", norm):
            prio = 3
        elif "tong tien" in norm:
            prio = 2
        elif ("tien mat" in norm or "tienmat" in norm_compact) and totals["grand_total"] is None:
            prio = 1

        if prio > grand_priority:
            valid_cands = [(c, v) for c, v, _ in cands if v is not None]
            partial_cands = [c for c, v, is_p in cands if v is None and is_p]
            if valid_cands:
                totals["grand_total"] = valid_cands[-1][1]
                totals["grand_total_raw"] = valid_cands[-1][0]["text"]
                totals["grand_total_item_id"] = valid_cands[-1][0]["id"]
                grand_priority = prio
            elif partial_cands:
                totals["grand_total"] = None
                totals["grand_total_raw"] = partial_cands[-1]["text"]
                totals["grand_total_item_id"] = partial_cands[-1]["id"]
                grand_priority = prio
            elif idx + 1 < len(rich_rows) and len(rich_rows[idx + 1]["cells"]) == 1:
                nxt_cell = rich_rows[idx + 1]["cells"][0]
                nxt_val = _parse_money(nxt_cell["text"])
                if nxt_val is not None:
                    totals["grand_total"] = nxt_val
                    totals["grand_total_raw"] = nxt_cell["text"]
                    totals["grand_total_item_id"] = nxt_cell["id"]
                    grand_priority = prio

    # --------------------------------------------------------------------------
    # 4. TRÍCH XUẤT DANH SÁCH MẶT HÀNG
    # --------------------------------------------------------------------------
    def _classify_numeric_cell(cell: dict[str, Any]) -> tuple[str | None, float | int | None]:
        txt = cell["text"]
        if _RE_BARCODE.match(re.sub(r"\s+", "", txt)):
            return "barcode", None
        m_val = _parse_money(txt, allow_plain_small=False)
        if m_val is None:
            m_val = _parse_promo_money(txt)
        p_val = _parse_money(txt, allow_plain_small=True)
        if p_val is None and m_val is not None:
            p_val = m_val

        # Nếu có header, ưu tiên khớp cột gần nhất theo tọa độ X
        nearest_col: str | None = None
        dist = 1e9
        if col_x:
            numeric_cols = {k: x for k, x in col_x.items() if k in ("qty", "unit_price", "discount", "amount")}
            if numeric_cols:
                nearest_col = min(numeric_cols, key=lambda k: abs(cell["xc"] - numeric_cols[k]))
                dist = abs(cell["xc"] - numeric_cols[nearest_col])

        q_val_col = _parse_qty(txt, in_qty_col=(nearest_col == "qty" and dist <= 180))
        q_val = _parse_qty(txt, in_qty_col=False)

        if nearest_col == "qty" and q_val_col is not None and dist <= 180:
            return "qty", q_val_col
        if nearest_col == "discount" and p_val is not None and dist <= 180:
            return "discount", abs(p_val)
        if nearest_col == "unit_price" and p_val is not None and dist <= 220:
            return "unit_price", p_val
        if nearest_col == "amount" and p_val is not None and dist <= 220:
            return "amount", p_val

        if m_val is not None:
            return "money", m_val
        if q_val is not None and q_val < 1000:
            return "qty_or_small", q_val
        if p_val is not None:
            return "money", p_val
        return None, None

    def _is_numeric_row(rr: dict[str, Any]) -> bool:
        if not rr["cells"]:
            return False
        num_cnt = 0
        long_alpha_cnt = 0
        for c in rr["cells"]:
            txt = c["text"].strip()
            if (
                _parse_money(txt) is not None
                or _parse_promo_money(txt) is not None
                or _parse_qty(txt, in_qty_col=True) is not None
                or _RE_BARCODE.match(txt)
                or _looks_partial_money(txt)
            ):
                num_cnt += 1
            elif sum(ch.isalpha() for ch in txt) >= 5:
                long_alpha_cnt += 1
        return num_cnt >= 1 and long_alpha_cnt == 0 and (len(rr["cells"]) >= 2 or num_cnt >= 1)

    line_items: list[dict[str, Any]] = []
    start_row = (table_header_idx + 1) if table_header_idx is not None else 0
    r_i = start_row

    while r_i < table_end_idx:
        rr = rich_rows[r_i]
        norm = rr["norm"]
        raw = rr["text"].strip()

        if _is_total_or_summary_row(norm) or _is_footer_noise(norm):
            break

        # Bỏ qua dòng khuyến mãi con ngay dưới mặt hàng (gắn extra_discount cho mặt hàng trước)
        if re.match(r"^(?:km|khuyen mai|giam)\b", norm) and line_items:
            km_vals = [_parse_money(c["text"]) for c in rr["cells"]]
            km_vals = [v for v in km_vals if v is not None]
            if km_vals:
                line_items[-1]["extra_discount"] += abs(km_vals[-1])
                line_items[-1]["item_ids"].extend([c["id"] for c in rr["cells"] if c["id"]])
            r_i += 1
            continue

        # Khi chưa có header bảng: bỏ qua phần đầu (tên quán, địa chỉ, ĐT, ngày, bàn...)
        if table_header_idx is None:
            is_header_meta = (
                any(k in norm for k in _TITLE_KEYWORDS)
                or bool(_RE_DATE.search(raw))
                or bool(_RE_PHONE.search(raw))
                or any(k in norm for k in ("banso", "ban so", "ca ", "mc #", "reg ", "ngay ban", "kh:", "nv:"))
                or raw == store_name
                or (address_val and raw in address_val)
                or not any(ch.isalnum() for ch in raw)
            )
            if is_header_meta:
                r_i += 1
                continue

        # Kiểm tra dòng hiện tại có phải dòng 2 bước (Tên ở r_i hoặc r_i..r_i+1, Số liệu ở dòng kế)
        if not _is_numeric_row(rr) and len(rr["cells"]) == 1:
            if (
                r_i + 2 < table_end_idx
                and not _is_numeric_row(rich_rows[r_i + 1])
                and len(rich_rows[r_i + 1]["cells"]) == 1
                and not _is_total_or_summary_row(rich_rows[r_i + 1]["norm"])
                and not _is_footer_noise(rich_rows[r_i + 1]["norm"])
                and _is_numeric_row(rich_rows[r_i + 2])
            ):
                name_1 = rr["cells"][0]
                name_2 = rich_rows[r_i + 1]["cells"][0]
                num_row = rich_rows[r_i + 2]
                parsed = _parse_item_numeric_cells(num_row["cells"], _classify_numeric_cell)
                item_ids = [name_1["id"], name_2["id"]] + [c["id"] for c in num_row["cells"] if c["id"]]
                line_items.append(
                    {
                        "name": f"{name_1['text']} {name_2['text']}".strip(),
                        "qty": parsed["qty"],
                        "unit_price": parsed["unit_price"],
                        "discount": parsed["discount"],
                        "amount": parsed["amount"],
                        "amount_raw": parsed["amount_raw"],
                        "extra_discount": 0,
                        "item_ids": [i for i in item_ids if i],
                    }
                )
                r_i += 3
                continue

            if r_i + 1 < table_end_idx and _is_numeric_row(rich_rows[r_i + 1]):
                name_cell = rr["cells"][0]
                num_row = rich_rows[r_i + 1]
                parsed = _parse_item_numeric_cells(num_row["cells"], _classify_numeric_cell)
                item_ids = [name_cell["id"]] + [c["id"] for c in num_row["cells"] if c["id"]]
                line_items.append(
                    {
                        "name": name_cell["text"],
                        "qty": parsed["qty"],
                        "unit_price": parsed["unit_price"],
                        "discount": parsed["discount"],
                        "amount": parsed["amount"],
                        "amount_raw": parsed["amount_raw"],
                        "extra_discount": 0,
                        "item_ids": [i for i in item_ids if i],
                    }
                )
                r_i += 2
                continue

        # Kiểm tra dòng mặt hàng 1 hàng:
        #   - Dạng chuẩn: Tên hàng | SL | ĐG | T.Tiền (hoặc '1 BUN SING | 42,000')
        #   - Dạng SL đứng đầu tách cột: '1 | SUON CHIEN KDO | 65,000'
        if len(rr["cells"]) >= 2:
            first_txt = rr["cells"][0]["text"].strip()
            has_alpha_name = sum(ch.isalpha() for ch in first_txt) >= 2
            q_first = _parse_qty(first_txt) if not has_alpha_name else None
            qty_first_layout = (
                q_first is not None
                and len(rr["cells"]) >= 3
                and sum(ch.isalpha() for ch in rr["cells"][1]["text"]) >= 2
            )
            if qty_first_layout:
                item_name = rr["cells"][1]["text"].strip()
                tail_cells = rr["cells"][2:]
            else:
                item_name = first_txt
                tail_cells = rr["cells"][1:]

            tail_has_num = any(
                _parse_money(c["text"]) is not None
                or _parse_qty(c["text"]) is not None
                or _looks_partial_money(c["text"])
                for c in tail_cells
            )
            if (has_alpha_name or qty_first_layout) and tail_has_num:
                parsed = _parse_item_numeric_cells(tail_cells, _classify_numeric_cell)
                if qty_first_layout and parsed["qty"] is None:
                    parsed["qty"] = q_first
                # Nếu không có ô SL riêng nhưng tên bắt đầu bằng số lượng: '1 BUN SING' | '42,000'
                if parsed["qty"] is None and table_header_idx is None:
                    m_lead = _RE_QTY_LEADING.match(item_name)
                    if m_lead:
                        q_lead = _parse_qty(m_lead.group(1))
                        if q_lead is not None and any(ch.isalpha() for ch in m_lead.group(2)):
                            parsed["qty"] = q_lead
                            item_name = m_lead.group(2).strip()
                item_ids = [c["id"] for c in rr["cells"] if c["id"]]
                line_items.append(
                    {
                        "name": item_name,
                        "qty": parsed["qty"],
                        "unit_price": parsed["unit_price"],
                        "discount": parsed["discount"],
                        "amount": parsed["amount"],
                        "amount_raw": parsed["amount_raw"],
                        "extra_discount": 0,
                        "item_ids": [i for i in item_ids if i],
                    }
                )
                r_i += 1
                continue

        # Dòng tiếp nối tên sản phẩm bị xuống dòng (vd 'Vinamilk Ít Đường 100g', '(vỉ)', 'IN')
        if line_items and not _is_numeric_row(rr) and len(rr["cells"]) <= 2:
            cont_txt = rr["text"].strip()
            if cont_txt and len(cont_txt) <= 64 and not _is_total_or_summary_row(norm):
                line_items[-1]["name"] = f"{line_items[-1]['name']} {cont_txt}".strip()
                line_items[-1]["item_ids"].extend([c["id"] for c in rr["cells"] if c["id"]])
                r_i += 1
                continue

        r_i += 1

    # --------------------------------------------------------------------------
    # 5. KIỂM TRA CHÉO LOGIC KẾ TOÁN
    # --------------------------------------------------------------------------
    checks: list[dict[str, Any]] = []
    math_warns: list[str] = []
    math_checked_cnt = 0

    for it in line_items:
        q = it["qty"]
        up = it["unit_price"]
        disc = it["discount"] or 0
        amt = it["amount"]

        if q is not None and up is not None and amt is not None:
            math_checked_cnt += 1
            expected_gross = int(round(q * up))
            expected = int(round(q * up - abs(disc))) if disc else expected_gross
            tol = max(100, int(round(0.01 * max(1, abs(expected)))))
            diff = amt - expected
            if abs(diff) <= tol:
                it["check"] = {"status": "ok", "expected": expected, "actual": amt, "diff": diff}
            else:
                it["check"] = {"status": "warn", "expected": expected, "actual": amt, "diff": diff}
                math_warns.append(
                    f"'{it['name']}': {_format_qty(q)} × {_format_vnd(up)}"
                    + (f" - {_format_vnd(disc)}" if disc else "")
                    + f" = {_format_vnd(expected)}, OCR đọc {_format_vnd(amt)}"
                )
        elif it["amount"] is None and it.get("amount_raw"):
            it["check"] = {"status": "warn", "expected": None, "actual": None, "diff": None}
            math_warns.append(f"'{it['name']}': số tiền bị che/không rõ ('{it['amount_raw']}')")
        else:
            it["check"] = {"status": "na", "expected": None, "actual": amt, "diff": None}

    if math_warns:
        checks.append(
            {
                "key": "item_math",
                "label": "Kiểm tra SL × Đơn giá = Thành tiền",
                "status": "warn",
                "message": "Phát hiện chênh lệch hoặc số tiền bị mờ ở dòng hàng: " + "; ".join(math_warns[:3]),
            }
        )
    elif math_checked_cnt > 0:
        checks.append(
            {
                "key": "item_math",
                "label": "Kiểm tra SL × Đơn giá = Thành tiền",
                "status": "ok",
                "message": f"Khớp chính xác trên cả {math_checked_cnt} dòng có đủ SL và Đơn giá.",
            }
        )

    # Tổng cộng các dòng hàng vs Tạm tính / Tổng thanh toán
    items_with_amt = [it for it in line_items if it["amount"] is not None]
    missing_amt_items = [it for it in line_items if it["amount"] is None and it.get("amount_raw")]
    if line_items and items_with_amt:
        sum_gross = sum(int(it["amount"]) for it in items_with_amt)
        sum_net = sum(int(it["amount"]) - int(it.get("extra_discount") or 0) for it in items_with_amt)
        has_extra_km = any((it.get("extra_discount") or 0) > 0 for it in line_items)

        target_label = None
        target_val = None
        sum_used = sum_gross

        if totals["subtotal"] is not None:
            target_label = "Tổng tiền hàng"
            target_val = int(totals["subtotal"])
        elif totals["grand_total"] is not None:
            # Nếu hóa đơn có chiết khấu / phí ship / VAT riêng nhưng không ghi dòng Tạm tính
            adj = (totals["discount"] or 0) - (totals["shipping"] or 0) - (totals["vat"] or 0)
            if has_extra_km and abs(sum_net - int(totals["grand_total"])) <= abs(sum_gross - int(totals["grand_total"])):
                sum_used = sum_net
                target_label = "Tổng thanh toán"
                target_val = int(totals["grand_total"]) + (totals["shipping"] or 0) + (totals["vat"] or 0)
            else:
                target_label = "Tổng thanh toán"
                target_val = int(totals["grand_total"]) + adj

        if target_val is not None:
            tol_sum = max(500, int(round(0.005 * max(1, abs(target_val)))))
            diff_sum = sum_used - target_val
            if missing_amt_items:
                checks.append(
                    {
                        "key": "sum_check",
                        "label": f"Đối chiếu tổng các món vs {target_label}",
                        "status": "warn",
                        "message": (
                            f"Tổng đọc được ({_format_vnd(sum_used)}) đang thiếu {len(missing_amt_items)} món "
                            f"bị mờ/che so với {target_label} ({_format_vnd(target_val)})."
                        ),
                    }
                )
            elif abs(diff_sum) <= tol_sum:
                checks.append(
                    {
                        "key": "sum_check",
                        "label": f"Đối chiếu tổng các món vs {target_label}",
                        "status": "ok",
                        "message": f"∑ Thành tiền ({_format_vnd(sum_used)}) khớp {target_label} ({_format_vnd(target_val)}).",
                    }
                )
            else:
                checks.append(
                    {
                        "key": "sum_check",
                        "label": f"Đối chiếu tổng các món vs {target_label}",
                        "status": "warn",
                        "message": (
                            f"Lệch {_format_vnd(abs(diff_sum))}: Tổng các món là {_format_vnd(sum_used)}, "
                            f"trong khi {target_label} là {_format_vnd(target_val)}."
                        ),
                    }
                )

    # Kiểm tra công thức Tổng cuối = Tạm tính - Chiết khấu + Phí ship + VAT
    if totals["subtotal"] is not None and (
        totals["discount"] is not None or totals["shipping"] is not None or totals["vat"] is not None
    ):
        calc_total = (
            int(totals["subtotal"])
            - int(totals["discount"] or 0)
            + int(totals["shipping"] or 0)
            + int(totals["vat"] or 0)
        )
        if totals["grand_total"] is not None:
            tol_f = max(500, int(round(0.005 * max(1, abs(calc_total)))))
            diff_f = int(totals["grand_total"]) - calc_total
            if abs(diff_f) <= tol_f:
                checks.append(
                    {
                        "key": "total_formula",
                        "label": "Kiểm tra Tổng cuối (Hàng - CK + Ship + VAT)",
                        "status": "ok",
                        "message": f"Khớp đúng {_format_vnd(totals['grand_total'])}.",
                    }
                )
            else:
                checks.append(
                    {
                        "key": "total_formula",
                        "label": "Kiểm tra Tổng cuối (Hàng - CK + Ship + VAT)",
                        "status": "warn",
                        "message": (
                            f"Tính toán ra {_format_vnd(calc_total)}, nhưng dòng Tổng cuối đọc được là "
                            f"{_format_vnd(totals['grand_total'])} (lệch {_format_vnd(abs(diff_f))})."
                        ),
                    }
                )
        elif totals["grand_total_raw"]:
            checks.append(
                {
                    "key": "total_formula",
                    "label": "Kiểm tra Tổng cuối (Hàng - CK + Ship + VAT)",
                    "status": "warn",
                    "message": (
                        f"Tính toán ra {_format_vnd(calc_total)}, nhưng dòng Tổng cuối bị che/lỗi "
                        f"('{totals['grand_total_raw']}')."
                    ),
                }
            )

    # Kiểm tra Tổng số lượng
    if totals["total_qty"] is not None and line_items and all(it["qty"] is not None for it in line_items):
        sum_q = sum(float(it["qty"]) for it in line_items)
        if abs(sum_q - float(totals["total_qty"])) <= 0.05:
            checks.append(
                {
                    "key": "qty_check",
                    "label": "Đối chiếu Tổng số lượng",
                    "status": "ok",
                    "message": f"Tổng SL = {_format_qty(sum_q)} (khớp hóa đơn).",
                }
            )
        else:
            checks.append(
                {
                    "key": "qty_check",
                    "label": "Đối chiếu Tổng số lượng",
                    "status": "warn",
                    "message": (
                        f"∑ SL các món = {_format_qty(sum_q)}, khác với Tổng số lượng ghi trên hóa đơn "
                        f"({_format_qty(totals['total_qty'])})."
                    ),
                }
            )

    if any(c["status"] == "warn" for c in checks):
        summary_status = "warn"
    elif any(c["status"] == "ok" for c in checks):
        summary_status = "ok"
    else:
        summary_status = "na"

    return {
        "store_name": store_name,
        "address": address_val,
        "phone": phone,
        "datetime": datetime_val,
        "line_items": line_items,
        "totals": totals,
        "checks": checks,
        "summary_status": summary_status,
    }


def _parse_item_numeric_cells(
    cells: list[dict[str, Any]],
    classify_fn: Any,
) -> dict[str, Any]:
    qty: float | None = None
    unit_price: int | None = None
    discount: int | None = None
    amount: int | None = None
    amount_raw: str | None = None

    generic_moneys: list[int] = []
    generic_smalls: list[float] = []

    for c in cells:
        txt = c["text"].strip()
        if _looks_partial_money(txt):
            amount_raw = txt
        role, val = classify_fn(c)
        if role == "barcode" or val is None:
            continue
        if role == "qty" and qty is None:
            qty = float(val)
        elif role == "unit_price":
            if unit_price is None:
                unit_price = int(round(val))
            else:
                generic_moneys.append(int(round(val)))
        elif role == "discount":
            if discount is None:
                discount = abs(int(round(val)))
            else:
                generic_moneys.append(int(round(val)))
        elif role == "amount":
            if amount is not None and unit_price is None:
                unit_price = amount
            amount = int(round(val))
            amount_raw = txt
        elif role == "money":
            generic_moneys.append(int(round(val)))
        elif role == "qty_or_small":
            generic_smalls.append(float(val))

    # Fallback nhẹ khi ô đầu tiên là khối lượng cân ký (vd '1,264') trong khi giá/tiền dùng dấu '.'
    if qty is None and len(cells) >= 3:
        first_clean = re.sub(r"\s+", "", cells[0]["text"].strip())
        m_kg = re.match(r"^(\d{1,2}),(\d{3})$", first_clean)
        if m_kg and int(m_kg.group(1)) <= 50:
            has_dot_money = any("." in c["text"] for c in cells[1:])
            if has_dot_money:
                kg_val = float(f"{m_kg.group(1)}.{m_kg.group(2)}")
                qty = kg_val
                if unit_price is not None and len(generic_moneys) >= 1 and unit_price == int(m_kg.group(1) + m_kg.group(2)):
                    if amount is None:
                        amount = generic_moneys[-1]
                        unit_price = generic_moneys[0] if len(generic_moneys) >= 2 else None
                    else:
                        unit_price = generic_moneys[0]

    # Gán fallback theo vị trí khi không khớp được tọa độ header
    if generic_moneys:
        if amount is None:
            amount = generic_moneys[-1]
        if len(generic_moneys) >= 2 and unit_price is None:
            unit_price = generic_moneys[0]
        if len(generic_moneys) >= 3 and discount is None:
            discount = abs(generic_moneys[1])

    if qty is None and generic_smalls:
        qty = generic_smalls[0]

    # Nếu chỉ có 1 số (ví dụ 'Người lớn | 4 | 0' hay '0' là thành tiền)
    if amount is None and len(generic_smalls) >= 2:
        amount = int(round(generic_smalls[-1]))

    return {
        "qty": qty,
        "unit_price": unit_price,
        "discount": discount,
        "amount": amount,
        "amount_raw": amount_raw,
    }
