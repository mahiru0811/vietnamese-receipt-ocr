"""
Mô hình ngôn ngữ n-gram & kiểm tra chính tả âm tiết tiếng Việt siêu nhẹ (100% Pure Python Offline).
Dùng để tái xếp hạng chùm tia CTC (LM-guided CTC Beam Rescoring), chọn ứng viên tiền xử lý / Width-TTA
và khử lỗi lặp ký tự đặc thù của CTC mà không cần GPU hay thư viện C ngoài.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

# Bảng tra nguyên âm có dấu -> (nguyên âm cơ sở, thanh điệu)
# Thanh: 0=ngang, 1=huyền, 2=sắc, 3=hỏi, 4=ngã, 5=nặng
_VI_VOWEL_TONE: dict[str, tuple[str, int]] = {
    "a": ("a", 0), "à": ("a", 1), "á": ("a", 2), "ả": ("a", 3), "ã": ("a", 4), "ạ": ("a", 5),
    "ă": ("ă", 0), "ằ": ("ă", 1), "ắ": ("ă", 2), "ẳ": ("ă", 3), "ẵ": ("ă", 4), "ặ": ("ă", 5),
    "â": ("â", 0), "ầ": ("â", 1), "ấ": ("â", 2), "ẩ": ("â", 3), "ẫ": ("â", 4), "ậ": ("â", 5),
    "e": ("e", 0), "è": ("e", 1), "é": ("e", 2), "ẻ": ("e", 3), "ẽ": ("e", 4), "ẹ": ("e", 5),
    "ê": ("ê", 0), "ề": ("ê", 1), "ế": ("ê", 2), "ể": ("ê", 3), "ễ": ("ê", 4), "ệ": ("ê", 5),
    "i": ("i", 0), "ì": ("i", 1), "í": ("i", 2), "ỉ": ("i", 3), "ĩ": ("i", 4), "ị": ("i", 5),
    "o": ("o", 0), "ò": ("o", 1), "ó": ("o", 2), "ỏ": ("o", 3), "õ": ("o", 4), "ọ": ("o", 5),
    "ô": ("ô", 0), "ồ": ("ô", 1), "ố": ("ô", 2), "ổ": ("ô", 3), "ỗ": ("ô", 4), "ộ": ("ô", 5),
    "ơ": ("ơ", 0), "ờ": ("ơ", 1), "ớ": ("ơ", 2), "ở": ("ơ", 3), "ỡ": ("ơ", 4), "ợ": ("ơ", 5),
    "u": ("u", 0), "ù": ("u", 1), "ú": ("u", 2), "ủ": ("u", 3), "ũ": ("u", 4), "ụ": ("u", 5),
    "ư": ("ư", 0), "ừ": ("ư", 1), "ứ": ("ư", 2), "ử": ("ư", 3), "ữ": ("ư", 4), "ự": ("ư", 5),
    "y": ("y", 0), "ỳ": ("y", 1), "ý": ("y", 2), "ỷ": ("y", 3), "ỹ": ("y", 4), "ỵ": ("y", 5),
}

_VI_SPECIAL_CHARS = set(_VI_VOWEL_TONE.keys()) - set("aeiouy") | {"đ"}

_VALID_ONSETS = (
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
)

# Vần không dấu thanh chuẩn tiếng Việt (chấp nhận cả i/y linh hoạt)
_VALID_RHYMES: set[str] = {
    # Nguyên âm đơn + vần đóng chuẩn
    "a", "ac", "ach", "ai", "am", "an", "ang", "anh", "ao", "ap", "at", "au", "ay",
    "ăc", "ăm", "ăn", "ăng", "ăp", "ăt",
    "âc", "âm", "ân", "âng", "âp", "ât", "âu", "ây",
    "e", "ec", "em", "en", "eng", "eo", "ep", "et", "eu",
    "ê", "êch", "êm", "ên", "ênh", "êp", "êt", "êu",
    "i", "ia", "ich", "iêc", "iêm", "iên", "iêng", "iêp", "iêt", "iêu", "im", "in", "inh", "ip", "it", "iu",
    "o", "oa", "oac", "oach", "oai", "oam", "oan", "oang", "oanh", "oao", "oap", "oat", "oay",
    "oăc", "oăm", "oăn", "oăng", "oăt", "oc", "oe", "oen", "oeo", "oet", "oi", "om", "on", "ong", "op", "ot",
    "ô", "ôc", "ôi", "ôm", "ôn", "ông", "ôp", "ôt",
    "ơ", "ơi", "ơm", "ơn", "ơp", "ơt",
    "u", "ua", "uân", "uâng", "uât", "uây", "uc", "uê", "uêch", "uên", "uênh", "uêt", "uêu",
    "ui", "um", "un", "ung", "uôc", "uôi", "uôm", "uôn", "uông", "uôt",
    "uơ", "up", "ut", "uy", "uya", "uych", "uyên", "uyêt", "uyn", "uynh", "uyp", "uyt", "uyu",
    "ư", "ưa", "ưc", "ưi", "ưm", "ưn", "ưng", "ươc", "ươi", "ươm", "ươn", "ương", "ươp", "ươt", "ươu", "ưt", "ưu",
    "y", "yêc", "yêm", "yên", "yêng", "yêp", "yêt", "yêu",
}

_STOP_CODAS = ("c", "ch", "p", "t")
_FRONT_VOWELS = {"e", "ê", "i", "y"}

_RE_EDGE_PUNCT = re.compile(r"^[\s.,;:!?\"'()\[\]{}<>/\\|+*~`@#$%^&\-_=]+|[\s.,;:!?\"'()\[\]{}<>/\\|+*~`@#$%^&\-_=]+$")
_RE_ALPHA_PAIR_SPLIT = re.compile(r"[^\wÀ-ỹđĐ-]+", re.UNICODE)
_RE_DBL_CAP_SAME = re.compile(r"^([B-DF-HJ-NP-TV-ZĐ])\1([a-zà-ỹ]{1,}.*)$")
_RE_DBL_CAP_DIFF = re.compile(r"^[A-ZĐ]([A-ZĐ][a-zà-ỹ]{2,}.*)$")
_RE_MIX_VI_DIGIT = re.compile(r"(?:[À-ỹđĐ]\d|\d[À-ỹđĐ])")
_RE_VALID_CURRENCY_D = re.compile(r"^\d+(?:[.,]\d{3})*[đĐ]$")
_RE_VALID_UNIT_SUFFIX = re.compile(r"^\d+(?:[.,]\d+)?(?:độ|đ|Đ)$")
_RE_BAD_THOUSANDS_8 = re.compile(r"^\d{1,3}(?:[.,]\d{3})+8$")
_RE_BAD_VI_VOWEL_REPEAT = re.compile(
    r"(?:ii|yy|([ăâêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ])\1)"
)
_RE_VI_LETTERS_ONLY = re.compile(r"^[a-zA-ZÀ-ỹđĐ]+$")


def has_vi_diacritic(s: str) -> bool:
    return any(ch.lower() in _VI_SPECIAL_CHARS for ch in s)


def strip_edge_punct(tok: str) -> str:
    return _RE_EDGE_PUNCT.sub("", tok)


def is_valid_vi_syllable(tok: str) -> bool:
    """
    Kiểm tra một âm tiết (chỉ chứa chữ cái) có đúng quy tắc chính tả âm vị tiếng Việt hay không.
    """
    w = unicodedata.normalize("NFC", tok.strip().lower())
    if not w or not _RE_VI_LETTERS_ONLY.match(w):
        return False

    # Không có nguyên âm đôi y, k, w, f, j, z ở âm tiết thuần Việt
    if any(ch in ("f", "j", "w", "z") for ch in w):
        return False

    # Tách âm đầu
    onset = ""
    rest = w
    # Xử lý đặc biệt 'gi': có thể là 'gi' + vần (giả, giờ, giấy) hoặc 'gi' + 'ê...' (giếng) hoặc 'gì'/'gin'
    if w.startswith("gi"):
        if len(w) == 2:
            return True
        nxt = _VI_VOWEL_TONE.get(w[2], (w[2], 0))[0]
        if w[2] in _VI_VOWEL_TONE and nxt not in ("i", "y"):
            onset = "gi"
            rest = w[2:]
        else:
            # 'gì', 'gìn', 'giết' -> phần vần bắt đầu bằng i/ì
            onset = "g"
            rest = w[1:]
    else:
        for cand_on in _VALID_ONSETS:
            if cand_on == "gi":
                continue
            if w.startswith(cand_on):
                onset = cand_on
                rest = w[len(cand_on) :]
                break

    if not rest:
        return False

    # Không chấp nhận phụ âm kép còn sót ngay sau âm đầu (vd 'kn...' trong 'knhu', 'kndu')
    if rest[0] not in _VI_VOWEL_TONE:
        return False

    # Tách vần: tìm phần nguyên âm + âm cuối, đếm số thanh điệu
    base_chars: list[str] = []
    tones: list[int] = []
    saw_coda = False
    coda_chars: list[str] = []

    for ch in rest:
        if ch in _VI_VOWEL_TONE:
            if saw_coda:
                return False  # Có nguyên âm sau phụ âm cuối -> nhiều hơn 1 âm tiết
            base_v, t_val = _VI_VOWEL_TONE[ch]
            base_chars.append(base_v)
            if t_val != 0:
                tones.append(t_val)
        else:
            saw_coda = True
            coda_chars.append(ch)
            base_chars.append(ch)

    if len(tones) > 1:
        return False
    tone = tones[0] if tones else 0

    rhyme_base = "".join(base_chars)
    coda = "".join(coda_chars)
    if rhyme_base not in _VALID_RHYMES:
        return False

    # Âm tắc cuối (c, ch, p, t) chỉ đi với thanh sắc (2) hoặc nặng (5) nếu là tiếng Việt có dấu,
    # hoặc thanh ngang nếu người viết gõ không dấu (tone == 0 cho text không dấu)
    if coda in _STOP_CODAS and tone not in (0, 2, 5):
        return False

    # Quy tắc chính tả k/gh/ngh và c/g/ng
    first_v = base_chars[0]
    if onset in ("k", "gh", "ngh") and first_v not in _FRONT_VOWELS:
        return False
    if onset == "c" and first_v in _FRONT_VOWELS:
        return False
    if onset == "ng" and first_v in _FRONT_VOWELS:
        return False
    if onset == "g" and first_v in ("e", "ê"):
        return False

    return True


class VietnameseOCR_LM:
    """
    Mô hình ngôn ngữ Unigram + Bigram + Kiểm tra chính tả tiếng Việt cho giải mã CTC.
    """

    def __init__(
        self,
        unigrams: dict[str, float] | None = None,
        bigrams: dict[str, float] | None = None,
        lexicon: set[str] | None = None,
    ) -> None:
        self.unigrams: dict[str, float] = unigrams or {}
        self.bigrams: dict[str, float] = bigrams or {}
        self.lexicon: set[str] = lexicon or set(self.unigrams.keys())

    @classmethod
    def from_models_dir(cls, models_dir: Path) -> "VietnameseOCR_LM":
        lm_path = Path(models_dir) / "vi_lm.json.gz"
        if not lm_path.exists():
            return cls()
        try:
            with gzip.open(lm_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
            return cls(
                unigrams={k: float(v) for k, v in data.get("unigrams", {}).items()},
                bigrams={k: float(v) for k, v in data.get("bigrams", {}).items()},
                lexicon=set(data.get("lexicon", data.get("unigrams", {}).keys())),
            )
        except Exception:
            return cls()

    def _is_known_word(self, low_core: str) -> bool:
        return (low_core in self.lexicon) or (low_core in self.unigrams)

    def orthography_penalty(self, text: str) -> float:
        """
        Tính điểm phạt chính tả / lỗi CTC cho một chuỗi ứng viên.
        Trả về 0.0 cho số, mã, chữ tiếng Anh hoặc từ tiếng Việt hợp lệ.
        """
        t = (text or "").strip()
        if not t:
            return 0.0

        pen = 0.0
        if ",," in t:
            pen += 1.5

        for raw_tok in t.split():
            core = strip_edge_punct(raw_tok)
            if not core:
                continue

            # Lỗi CTC lặp chữ hoa đầu dòng: 'TThành', 'DDu', 'Kket'
            m_same = _RE_DBL_CAP_SAME.match(core)
            if m_same:
                pen += 5.5
                continue

            # Lỗi CTC dư 1 chữ hoa đầu từ trước một âm tiết tiếng Việt: 'PThành'
            m_diff = _RE_DBL_CAP_DIFF.match(core)
            if m_diff:
                tail = m_diff.group(1).lower()
                if self._is_known_word(tail) or (has_vi_diacritic(tail) and is_valid_vi_syllable(tail)):
                    pen += 4.5
                    continue

            # Phạt nhóm hàng nghìn bị nhận nhầm 'đ' -> '8' ở cuối (vd '25,0008', '120,0008')
            if _RE_BAD_THOUSANDS_8.match(core):
                pen += 2.5
                continue

            # Lẫn chữ tiếng Việt có dấu với chữ số trong cùng 1 từ không có gạch nối: 'cộ00', 'đ2'
            # (ngoại trừ đơn vị tiền tệ/nhiệt độ hợp lệ như '120,000đ', '40độ')
            if (
                "/" not in core
                and "-" not in core
                and _RE_MIX_VI_DIGIT.search(core)
                and not _RE_VALID_CURRENCY_D.match(core)
                and not _RE_VALID_UNIT_SUFFIX.match(core)
            ):
                pen += 3.5
                continue

            # Phạt lỗi lặp nguyên âm bất khả thi trong tiếng Việt do CTC (vd 'vuii', 'miini')
            if (
                len(core) >= 3
                and _RE_VI_LETTERS_ONLY.match(core)
                and not core.isupper()
                and _RE_BAD_VI_VOWEL_REPEAT.search(core.lower())
                and not self._is_known_word(core.lower())
            ):
                pen += 2.0
                continue

            # Chỉ kiểm tra âm vị tiếng Việt nếu từ thuần chữ cái, có nguyên âm và có dấu tiếng Việt
            # (bỏ qua viết tắt phụ âm thuần như 'đc', 'vnđ', 'sđt', 'qđ', 'đs' và chữ HOA toàn bộ)
            if (
                len(core) >= 2
                and _RE_VI_LETTERS_ONLY.match(core)
                and has_vi_diacritic(core)
                and not core.isupper()
                and any(ch.lower() in _VI_VOWEL_TONE for ch in core)
            ):
                low = core.lower()
                if not is_valid_vi_syllable(low) and not self._is_known_word(low):
                    pen += 2.2

        return pen

    def _extract_alpha_tokens(self, text: str) -> list[str]:
        toks: list[str] = []
        for raw_tok in (text or "").split():
            core = strip_edge_punct(raw_tok).lower()
            if not core or any(ch.isdigit() for ch in core):
                continue
            if _RE_VI_LETTERS_ONLY.match(core):
                toks.append(core)
        return toks

    def rescore_beam(self, text: str, acoustic_logp: float) -> float:
        """
        Tái xếp hạng log-prob của một chùm tia CTC bằng Unigram + Bigram + Orthography penalty.
        Trọng số được kiểm soát chặt để không bao giờ áp đảo số liệu, mã hiệu hay câu chữ rõ nét.
        """
        t = (text or "").strip()
        if not t:
            return float(acoustic_logp)

        pen = self.orthography_penalty(t)
        toks = self._extract_alpha_tokens(t)
        lm_bonus = 0.0

        for w in toks:
            w_sc = self.unigrams.get(w)
            if w_sc is not None:
                lm_bonus += w_sc

        for i in range(len(toks) - 1):
            bg = f"{toks[i]} {toks[i + 1]}"
            bg_sc = self.bigrams.get(bg)
            if bg_sc is not None:
                lm_bonus += bg_sc

        return float(acoustic_logp) + lm_bonus - pen

    def quality_delta(self, text: str) -> float:
        """
        Điều chỉnh chuẩn hóa [-0.12, +0.05] phục vụ so sánh các ứng viên tiền xử lý / Width-TTA
        trong recognize_crop_bgr.
        """
        t = (text or "").strip()
        if not t:
            return -0.05

        pen = self.orthography_penalty(t)
        toks = self._extract_alpha_tokens(t)
        if not toks:
            return -min(0.12, 0.025 * pen)

        known_hits = sum(1 for w in toks if self._is_known_word(w))
        bg_hits = sum(
            1 for i in range(len(toks) - 1) if f"{toks[i]} {toks[i + 1]}" in self.bigrams
        )
        known_ratio = float(known_hits) / float(max(1, len(toks)))
        bg_ratio = float(bg_hits) / float(max(1, len(toks) - 1)) if len(toks) >= 2 else 0.0

        bonus = min(0.055, 0.025 * known_ratio + 0.030 * bg_ratio)
        penalty = min(0.14, 0.028 * pen)
        return bonus - penalty

    def clean_ctc_repeat_artifacts(self, text: str) -> str:
        """
        Khử bảo thủ các lỗi lặp ký tự đặc trưng của CTC không bao giờ xuất hiện trong tiếng Việt hợp lệ:
          - Dấu phẩy lặp ',,' -> ','
          - Phụ âm đầu lặp dạng 'TThành', 'DDu', 'KKhu' -> 'Thành', 'Du', 'Khu'
          - Chữ hoa lạ ghép sát đầu từ Việt rõ ràng: 'PThành' -> 'Thành' (khi đuôi nằm trong lexicon & hợp lệ)
        Không đụng vào số, mã, chữ viết HOA toàn bộ hay từ tiếng Anh.
        """
        t = (text or "").strip()
        if not t:
            return t

        if ",," in t:
            t = re.sub(r",{2,}", ",", t)

        out_tokens: list[str] = []
        for raw_tok in t.split():
            # Tách dấu câu đầu/cuối để giữ nguyên vị trí dấu câu
            m_lead = re.match(r"^([^\wÀ-ỹđĐ]*)(.+?)([^\wÀ-ỹđĐ]*)$", raw_tok)
            if not m_lead:
                out_tokens.append(raw_tok)
                continue
            lead, core, trail = m_lead.group(1), m_lead.group(2), m_lead.group(3)

            m_same = _RE_DBL_CAP_SAME.match(core)
            if m_same:
                fixed = m_same.group(1) + m_same.group(2)
                if len(fixed) >= 2:
                    core = fixed
            else:
                m_diff = _RE_DBL_CAP_DIFF.match(core)
                if m_diff:
                    tail = m_diff.group(1)
                    tail_low = tail.lower()
                    if self._is_known_word(tail_low) and is_valid_vi_syllable(tail_low):
                        core = tail

            out_tokens.append(f"{lead}{core}{trail}")

        return " ".join(out_tokens)
