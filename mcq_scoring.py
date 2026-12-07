"""Conservative MCQ label parsing, independent of inference and ground truth."""
import re

SCORING_POLICY = 'leading-option-label-v1'


def parse_strict_prediction(text, letters):
    match = re.fullmatch(r'\s*\(?([A-Z])\)?[.。]?\s*', text.upper())
    return match[1] if match and match[1] in letters else None


def parse_prediction(text, letters):
    """Accept a letter alone or one leading labelled option, e.g. B. Going ahead.

    Score the explicit letter, even when following text describes another choice.
    Never search arbitrary prose for a desired letter or consult the reference.
    Reject multiple labelled options and explicit letter alternatives.
    """
    strict = parse_strict_prediction(text, letters)
    if strict is not None:
        return strict
    match = re.fullmatch(r'\s*(?:\(([A-Z])\)|([A-Z])[.)])\s+(.+?)\s*',
                         text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    label = (match[1] or match[2]).upper()
    if label not in letters:
        return None
    rest = match[3]
    others = re.findall(r'(?<!\w)([A-Z])[.)](?=\s|$)', rest, flags=re.IGNORECASE)
    alternatives = re.findall(r'\b(?:or|and)\s+\(?([A-Z])\)?(?:\s|[.,!?]|$)', rest, flags=re.IGNORECASE)
    if any(candidate.upper() in letters for candidate in others + alternatives):
        return None
    return label

