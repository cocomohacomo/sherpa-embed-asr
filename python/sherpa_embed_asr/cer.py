"""CER helpers mirrored from whisper-diarization-suite ``text/cer.py``.

Rules (suite @ f62378f):
  - NFKC; strip JA/EN punctuation + whitespace
  - Levenshtein / |ref| with sub/ins/delete ops
  - Optional pure-backchannel turn filter (eval-only)

Product gate remains CER < 0.1 on public JA corpora (JSUT / CV-JA).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Sequence

_PUNCTUATION = re.compile(r"[、。「」『』・\s,.!?！？…　\-ー]")

_BACKCHANNEL_UNIT = (
    r"(?:うん)+|"
    r"(?:はい)+|"
    r"そう(?:だ(?:よね?|ね))?|"
    r"ああ+|あっ|あ+|えー+|ええ+|"
    r"へー+|へえ+|ほー+|ほお+|おー+|おお+|"
    r"うーん+|んー+"
)
_BACKCHANNEL_FULL = re.compile(rf"^(?:{_BACKCHANNEL_UNIT})+$")


@dataclass(frozen=True)
class EditOps:
    """Normalized CER plus edit-op breakdown (suite EditOps)."""

    cer: float
    sub: int
    ins: int
    delete: int
    ref_chars: int
    hyp_chars: int

    @property
    def distance(self) -> int:
        """Edit distance (sub + ins + del)."""
        return self.sub + self.ins + self.delete

    def to_dict(self) -> dict:
        """JSON-serializable summary."""
        return {
            "cer": self.cer,
            "sub": self.sub,
            "ins": self.ins,
            "delete": self.delete,
            "ref_chars": self.ref_chars,
            "hyp_chars": self.hyp_chars,
            "distance": self.distance,
        }


def normalize_for_cer(text: str) -> str:
    """NFKC then strip punctuation/whitespace (suite ``normalize_for_cer``)."""
    normalized = unicodedata.normalize("NFKC", text).replace("\ufeff", "")
    return _PUNCTUATION.sub("", normalized)


def is_pure_backchannel_text(text: str) -> bool:
    """True when normalized text is only backchannel units (eval-only)."""
    normalized = normalize_for_cer(text)
    if not normalized:
        return False
    return _BACKCHANNEL_FULL.match(normalized) is not None


def concatenate_turns(
    turns: Sequence[str],
    *,
    exclude_pure_backchannel: bool = False,
) -> str:
    """Concatenate turn strings; optionally drop pure-backchannel turns."""
    parts: list[str] = []
    for turn in turns:
        if exclude_pure_backchannel and is_pure_backchannel_text(turn):
            continue
        parts.append(turn)
    return "".join(parts)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER after suite normalization."""
    return character_error_ops(reference, hypothesis).cer


def character_error_ops(reference: str, hypothesis: str) -> EditOps:
    """CER with sub/ins/delete breakdown."""
    ref = normalize_for_cer(reference)
    hyp = normalize_for_cer(hypothesis)
    if not ref:
        distance = 0 if not hyp else len(hyp)
        return EditOps(
            cer=0.0 if not hyp else 1.0,
            sub=0,
            ins=distance,
            delete=0,
            ref_chars=0,
            hyp_chars=len(hyp),
        )
    sub, ins, delete = _levenshtein_ops(ref, hyp)
    distance = sub + ins + delete
    return EditOps(
        cer=distance / float(len(ref)),
        sub=sub,
        ins=ins,
        delete=delete,
        ref_chars=len(ref),
        hyp_chars=len(hyp),
    )


def character_error_rate_excluding_backchannel(
    reference_turns: Sequence[str],
    hypothesis: str,
) -> EditOps:
    """CER after dropping pure-backchannel reference turns (suite eval)."""
    reference = concatenate_turns(
        reference_turns,
        exclude_pure_backchannel=True,
    )
    return character_error_ops(reference, hypothesis)


def _levenshtein_ops(left: str, right: str) -> tuple[int, int, int]:
    """sub / ins / del via Wagner–Fischer; tie-break del > ins > sub."""
    rows = len(left)
    cols = len(right)
    if rows == 0:
        return 0, cols, 0
    if cols == 0:
        return 0, 0, rows

    # DP matrix of costs; backpointers encoded as 0=diag, 1=ins, 2=del.
    prev = list(range(cols + 1))
    pointers: list[list[int]] = [[1] * (cols + 1)]
    pointers[0][0] = 0
    for i in range(1, rows + 1):
        cur = [i]
        row_ptr = [2]  # delete from empty hyp
        for j in range(1, cols + 1):
            cost_sub = prev[j - 1] + (0 if left[i - 1] == right[j - 1] else 1)
            cost_ins = cur[j - 1] + 1
            cost_del = prev[j] + 1
            best = cost_del
            ptr = 2
            if cost_ins < best:
                best = cost_ins
                ptr = 1
            if cost_sub <= best:
                best = cost_sub
                ptr = 0
            cur.append(best)
            row_ptr.append(ptr)
        pointers.append(row_ptr)
        prev = cur

    sub = ins = delete = 0
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            ptr = pointers[i][j]
            if ptr == 0:
                if left[i - 1] != right[j - 1]:
                    sub += 1
                i -= 1
                j -= 1
            elif ptr == 1:
                ins += 1
                j -= 1
            else:
                delete += 1
                i -= 1
        elif j > 0:
            ins += 1
            j -= 1
        else:
            delete += 1
            i -= 1
    return sub, ins, delete
