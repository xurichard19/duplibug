import re

issue_url = r"\b(?:https?://[\w.-]+|bugzilla\.mozilla\.org|bugzil\.la|github\.com)/(?:show_bug\.cgi\?[^\s<>]*?\bid=\d+|(?<=bugzil\.la/)\d+|(?:[\w.-]+/)*issues?/(?:detail\?id=)?\d+)(?:[#&][\w=&%-]+)?"
issue_id = r"\b(?:bugs?|issues?|tickets?)\s*(?:ids?\s*)?[:#-]?\s*\d+\b|(?<!\w)#\d+\b"
ref = rf"(?:{issue_url}|{issue_id}|\d{{5,}}\b|(?:that|this|another) (?:bug|issue|report))"
hint = rf"\b(?:dup(?:e|licate)? (?:of|for|after)|clone of|same (?:bug|issue|problem) as(?: in)?|likely the same as)\s+{ref}"
note = r"\b(?:mark(?:ed)? (?:this |it )?(?:as )?(?:a )?duplicate|resolved as (?:a )?duplicate|(?:this|that) (?:bug |issue |report )?is (?:a )?dupe)\b"
references = re.compile(rf"{hint}|{issue_url}|{issue_id}|{note}", re.I)

def clean_text(text, known_ids):
    text = references.sub("[redacted]", text)
    # catch bare issue ids without removing unrelated numbers
    return re.sub(r"\b\d{5,}\b", lambda m: "[redacted]" if m[0] in known_ids else m[0], text)
