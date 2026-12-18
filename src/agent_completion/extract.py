from __future__ import annotations

import re
from typing import Any

from .util import redact_preserve


NON_TRIVIAL_TERMS = re.compile(
    r"(?i)\b(implement|build|fix|debug|refactor|deploy|research|audit|plan|fully|top.to.bottom|a\+|"
    r"never stop|verify|review|repo|code|runtime|automation|workflow|agent|harness|security|billing|auth|migration)\b"
)
HIGH_RISK_TERMS = re.compile(
    r"(?i)\b(security|credential|secret|billing|payment|auth|production|deploy|release|migration|delete|destructive|legal|privacy)\b"
)
EXTERNAL_TERMS = re.compile(
    r"(?i)\b(send|post|publish|deploy|release|purchase|pay|book|schedule|invite|delete)\b"
)
EXTERNAL_CONTEXT = re.compile(
    r"(?is)\bmake\s+(?:it|this|that|evidence|(?:(?:the|my|our|your|his|her|their)\s+)?report)\s+"
    r"(?:public|publicly\s+(?:available|accessible)|available\s+(?:on|to)\b.{0,24}\b(?:website|site|web|internet))\b|"
    r"\bmake\s+(?:it|this|that|evidence)\s+(?:accessible|available)\s+to\s+"
    r"(?:users?|customers?|everyone|anyone|the\s+public)\b|"
    r"\bput\s+(?:it|this|that|evidence|(?:(?:the|my|our|your|his|her|their)\s+)?report)\b.{0,60}"
    r"\b(?:website|site|portal|online|web|internet)\b|"
    r"\bopen\s+(?:it|this|that|evidence)\s+to\s+(?:the\s+)?public\b|"
    r"\bhost\s+(?:it|this|that|evidence)\b.{0,40}\b(?:online|website|site|web|internet)\b|"
    r"\bshow\s+(?:it|this|that|evidence)\b.{0,40}\b(?:website|site|portal|online|web|internet)\b|"
    r"\bgive\s+(?!me\b)\S+\s+access\b|"
    r"\bgrant\s+(?:everyone|anyone|users?|customers?|\S+)\s+access\b|"
    r"\blet\s+(?:everyone|anyone|users?|customers?|the\s+public)\b.{0,40}\b(?:see|view|access)\b|"
    r"\bshare\s+(?:it|this|that|(?:(?:the|my|our|your|his|her|their)\s+)?"
    r"(?:report|file|document|link|message|update))\s+(?:with|to)\s+\S+\b|"
    r"\bemail\b.{0,80}\bto\b|"
    r"\breply\s+to\b|"
    r"\bforward\b.{0,80}\bto\b|"
    r"\bmessage\s+(?:(?-i:[A-Z][a-z]+)|the\s+(?:customer|team|user))\b|"
    r"\bsubmit\s+(?:the\s+|this\s+|that\s+)?(?:form|application|report|task|response|request)\b|"
    r"\blaunch\s+(?:the\s+|this\s+|that\s+)?(?:website|site|app|service|product)\b|"
    r"\bship\s+(?:the\s+|this\s+|that\s+)?(?:website|site|app|service|product|build|release)\b|"
    r"\broll\b.{0,40}\bout\s+to\s+(?:production|users?|customers?)\b|"
    r"\btake\s+(?:the\s+|this\s+|that\s+)?(?:website|site|app|service|product)\s+live\b|"
    r"\bpush\s+(?:(?:the|this|that|my|our|your|his|her|their)\s+)?"
    r"(?:branch|commit|code|changes)\b|"
    r"\bpush\s+(?:it|this|that)\s+to\s+(?:github|gitlab|bitbucket|origin|remote)\b|"
    r"\b(?:tweet|dm|text)\s+(?:it|this|that|the\s+\w+|(?-i:[A-Z][a-z]+))\b|"
    r"\bcreate\s+(?:a|an|the)\s+(?:calendar\s+)?event\b|"
    r"\badd\s+(?:a|an|the|this|that|my)\s+(?:meeting|event|appointment|call)\b.{0,40}\bcalendar\b|"
    r"\b(?:cancel|reschedule)\s+(?:a|an|the|this|that|my)\s+(?:meeting|event|appointment|call)\b|"
    r"\b(?:create|open|merge)\s+(?:a|an|the|this|that)\s+(?:pull\s+request|pr)\b|"
    r"\b(?:buy|order)\s+(?:it|this|that|an?|the)\b|"
    r"\bcharge\s+(?:it|this|that|a|the|my|his|her|their)\s+(?:card|account)\b|"
    r"\b(?:rotate|change|reset|replace)\s+(?:a|an|the|this|that|my|his|her|their)\s+"
    r"(?:api\s+key|password|credential|secret|token)\b|"
    r"\blaunch\s+(?:(?:the\s+|this\s+|that\s+)?(?:website|site|app|service|product)|"
    r"it\s+(?:now|today))\b|"
    r"\brelease\s+(?:the\s+|this\s+|that\s+)?(?:website|site|app|service|product|build|"
    r"version)\b|"
    r"\brelease\s+(?:the\s+|this\s+|that\s+)?(?:report|evidence)\b.{0,40}"
    r"\b(?:public|publicly|website|site|online|web|internet|customers?|users?)\b|"
    r"\b(?:customers?|anyone|public)\b.{0,40}\b(?:see|view|access)\b|"
    r"\b(?:customer\s+portal|expose|upload|distribute)\b|"
    r"\b(?:put|host|publish|upload|share|distribute|release|post|send)\b(?=\s).{0,60}"
    r"\b(?:[a-z0-9-]+\.)+[a-z]{2,63}\b"
)
EXTERNAL_ACTION_STEM = (
    r"send(?:ing)?|post(?:ing)?|publish(?:ing)?|deploy(?:ing)?|release|releasing|"
    r"purchase|purchasing|pay(?:ing)?|book(?:ing)?|schedul(?:e|ing)|invit(?:e|ing)|"
    r"delet(?:e|ing)|email(?:ing)?|reply(?:ing)?|forward(?:ing)?|messag(?:e|ing)|"
    r"submit(?:ting)?|launch(?:ing)?|ship(?:ping)?|push(?:ing)?|upload(?:ing)?|"
    r"shar(?:e|ing)|distribut(?:e|ing)|expos(?:e|ing)|mak(?:e|ing)|put(?:ting)?|"
    r"open(?:ing)?|host(?:ing)?|show(?:ing)?|giv(?:e|ing)|grant(?:ing)?|let(?:ting)?|"
    r"tak(?:e|ing)|roll(?:ing)?|tweet(?:ing)?|dm(?:ing)?|text(?:ing)?|creat(?:e|ing)|"
    r"add(?:ing)?|cancel(?:ing|ling)?|reschedul(?:e|ing)|merg(?:e|ing)|buy(?:ing)?|"
    r"order(?:ing)?|charg(?:e|ing)|rotat(?:e|ing)|chang(?:e|ing)|reset(?:ting)?|"
    r"replac(?:e|ing)"
)
MODAL_EXTERNAL_ACTION_STEM = (
    r"send(?:ing)?|post(?:ing)?|publish(?:ing)?|deploy(?:ing)?|release|releasing|"
    r"purchase|purchasing|pay(?:ing)?|book(?:ing)?|schedul(?:e|ing)|invit(?:e|ing)|"
    r"email(?:ing)?|reply(?:ing)?|forward(?:ing)?|messag(?:e|ing)|"
    r"submit(?:ting)?|launch(?:ing)?|ship(?:ping)?|push(?:ing)?|upload(?:ing)?|"
    r"distribut(?:e|ing)|expos(?:e|ing)|host(?:ing)?|tweet(?:ing)?|dm(?:ing)?|"
    r"text(?:ing)?|cancel(?:ing|ling)?|reschedul(?:e|ing)|merg(?:e|ing)|buy(?:ing)?|"
    r"order(?:ing)?|charg(?:e|ing)"
)
POSITIVE_EXTERNAL_ACTION = re.compile(
    rf"(?is)(?:^|[.!?;\n]|,|\b(?:and|then|but)\b)\s*(?:please\s+)?"
    r"(?:"
    r"send\s+(?:it|this|that|an?|the|him|her|them|(?-i:[A-Z][a-z]+))\b|"
    r"(?:post|publish|purchase|submit|ship|upload|share|distribute|expose)\s+"
    r"(?:it|this|that|an?|the|my|our|your|his|her|their)\b|"
    r"(?:post|publish)\s+(?:report|update|message|content|article|website|site|app)\b|"
    r"post\s+(?:on|to)\b|"
    r"publish\s+(?:on|to)\b|"
    r"deploy\s+(?:it|this|that|an?|the|production|staging|website|site|app|service|build)\b|"
    r"deploy\s+(?:on|to|into)\b|"
    r"purchase\s+(?:credits?|tokens?|subscription|product|ticket|license)\b|"
    r"pay\s+(?:invoice|bill|balance|fee|rent|him|her|them|(?-i:[A-Z][a-z]+))\b|"
    r"book\s+me\s+(?:a|an|the)\s+(?:flight|hotel|appointment|table|ticket|room|call|meeting)\b|"
    r"delete\s+(?:(?:the|this|that|an?|my|our|your|his|her|their)\s+)?(?:account|(?:calendar\s+)?event|message|record|deployment)\b|"
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?delete\s+"
    r"(?:(?:the|this|that|an?|my|our|your|his|her|their)\s+)?(?:account|(?:calendar\s+)?event|message|record|deployment)\b|"
    r"send\s+(?:(?:my|our|your|his|her|their)\s+\w+|\w+\s+(?:a|an|the)|"
    r"(?:report|update|message|email|file|link)\s+(?:to|on))\b|"
    r"email\s+\w+\s+(?:a|an|the|with)\b|"
    r"message\s+\w+(?:\s+(?:with|about|to)\b|\s*(?=$|[.!?]))|"
    r"schedule\s+(?:meeting|call|event|appointment|interview|reminder)\b|"
    r"invite\s+\w+\s*(?=$|[.!?])|"
    r"pay\s+(?:it|this|that|the|him|her|them|(?-i:[A-Z][a-z]+)|\$?\d)\b|"
    r"book\s+(?:a|an|the|my|this|that)\s+"
    r"(?:flight|hotel|appointment|table|ticket|room|call|meeting)\b|"
    r"schedule\s+(?:a|an|the|my|this|that)\s+"
    r"(?:meeting|call|event|appointment|interview|reminder)\b|"
    r"invite\s+(?:him|her|them|everyone|the\s+(?:team|customer|user)|(?-i:[A-Z][a-z]+))\b|"
    r"email\s+(?:him|her|them|the\s+(?:report|customer|team|user)|(?-i:[A-Z][a-z]+))\b|"
    r"reply\s+(?:to|with|now)\b|"
    r"forward\s+(?:it|this|that|the|him|her|them|to|(?-i:[A-Z][a-z]+))\b|"
    r"message\s+(?:him|her|them|the\s+(?:customer|team|user|vendor|recipient|person)|"
    r"(?-i:[A-Z][a-z]+))\b"
    r")|"
    rf"\b(?:want|need|ask|tell|use|have)\b.{{0,50}}\bto\s+"
    rf"(?:{MODAL_EXTERNAL_ACTION_STEM})\b|"
    rf"\b(?:can|could|would|will)\s+you\s+(?:please\s+)?"
    rf"(?:{MODAL_EXTERNAL_ACTION_STEM})\b"
)
EXPLANATORY_EXTERNAL_ACTION = re.compile(
    rf"(?is)\b(?:explain|describe|document|review|research)\s+how\s+to\s+(?:{EXTERNAL_ACTION_STEM})\b"
)
DOUBLE_NEGATED_EXTERNAL_ACTION = re.compile(
    rf"(?is)\b(?:do\s+not|don't|don’t|never|not)\s+not\s+"
    rf"(?P<action>{EXTERNAL_ACTION_STEM})\b"
)
NEGATED_EXTERNAL_ACTION = re.compile(
    rf"(?is)\b(?:do\s+not|don't|don’t|never|without|not\s+to|not)\s+"
    rf"(?:actually\s+)?(?:{EXTERNAL_ACTION_STEM})\b.*?"
    r"(?=$|[,.;\n]|\band\b|\bbut\b|\bthen\b)"
)
RELEASE_EVIDENCE_DOCUMENT_CONTEXT = re.compile(
    r"(?i)\b(?:refresh|update|review|document|prepare|finalize|audit)\s+"
    r"(?:the\s+)?release\s+evidence\b"
)
RELEASE_EVIDENCE_LOCAL_WORDS = frozenset(
    {
        "a",
        "after",
        "all",
        "and",
        "audit",
        "before",
        "baseline",
        "bottom",
        "capture",
        "check",
        "checks",
        "clean",
        "code",
        "commit",
        "complete",
        "completed",
        "do",
        "docs",
        "documentation",
        "done",
        "dont",
        "edit",
        "edits",
        "evidence",
        "eveyr",
        "file",
        "files",
        "final",
        "for",
        "from",
        "frozen",
        "full",
        "fully",
        "git",
        "health",
        "in",
        "install",
        "intergrate",
        "is",
        "it",
        "launchagent",
        "local",
        "locally",
        "monitor",
        "my",
        "not",
        "of",
        "on",
        "only",
        "prove",
        "record",
        "refresh",
        "repository",
        "rerun",
        "rerunning",
        "result",
        "results",
        "review",
        "run",
        "runs",
        "runtime",
        "scheduled",
        "single",
        "source",
        "status",
        "stop",
        "summarize",
        "suite",
        "test",
        "tests",
        "the",
        "then",
        "thing",
        "this",
        "to",
        "top",
        "tree",
        "until",
        "update",
        "verification",
        "verified",
        "verify",
        "with",
        "whats",
        "worktree",
        "write",
        "note",
        "changelog",
    }
)


TASK_CLASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("agent_runtime", re.compile(r"(?i)\b(agent|harness|codex|claude|hermes|aside|hook|runtime|workflow)\b")),
    ("ui_design", re.compile(r"(?i)\b(ui|ux|frontend|design|figma|screenshot|css|layout|visual)\b")),
    ("code_feature", re.compile(r"(?i)\b(code|repo|implement|build|fix|debug|refactor|test|api|database)\b")),
    ("research", re.compile(
        r"(?i)\b(?:research|investigate|source|benchmark|analy[sz]e)\b|"
        r"\b(?:research|audit|analysis)\s+report\b"
    )),
    ("external_action", EXTERNAL_TERMS),
    ("writing", re.compile(r"(?i)\b(write|draft|rewrite|email|cover letter|memo|document)\b")),
    ("planning", re.compile(r"(?i)\b(plan|roadmap|spec|acceptance criteria|requirements traceability)\b")),
)
ACTION_VERB = re.compile(
    r"(?i)\b(implement|build|fix|debug|refactor|deploy|research|audit|plan|verify|review|write|draft|complete|finish|commit|"
    r"send|post|publish|create|update|remove|delete|integrate|embed|make|ensure|explain|check|map|test|run|document|encrypt|protect)\b"
)
GENERIC_LIST_INTRO = re.compile(
    r"(?i)^(?:please\s+)?(?:do|complete|handle|address)\s+(?:all|the following|these|this)$"
)
ACTION_FOLLOWUP = re.compile(
    r"(?i)(?:^\s*do\s+(?!you\b)|\b(?:do\s+it|keep\s+going|continue|finish\s+it|complete\s+it|"
    r"commit\s+it|don't\s+stop|do\s+not\s+stop)\b)"
)
ACKNOWLEDGEMENT_PROMPT = re.compile(
    r"(?i)^\s*(?:thanks?|thank\s+you|great[,.]?\s+thanks?|got\s+it|okay|ok|yes|yep|yeah|"
    r"no|nope|cool|great|understood|i\s+understand|makes\s+sense|sounds\s+good|perfect)[.!\s]*$"
)
INFORMATION_QUESTION = re.compile(
    r"(?is)^\s*(?:what(?:'s|s|\s+is|\s+does|\s+did)?|why|who|when|where|how|"
    r"is|are|does|did|should)\b.*[?]?\s*$"
)
NON_YOU_MODAL_QUESTION = re.compile(
    r"(?is)^\s*(?:can|could|would)\s+(?!you\b).*[?]?\s*$"
)
MODAL_INFORMATION_REQUEST = re.compile(
    r"(?is)^\s*(?:can|could|would)\s+you\s+(?:please\s+)?(?:"
    r"explain|clarify|describe|summarize|tell\s+me|"
    r"show\s+me\s+(?:how|why|what|an?\s+example)|"
    r"give\s+me\s+(?:an?\s+example|more\s+(?:detail|details|information|context))|"
    r"let\s+me\s+know|share\s+(?:more\s+)?(?:detail|details|information|context)|"
    r"add\s+more\s+(?:detail|details|information|context)|"
    r"make\s+(?:this|that|it|the\s+wording)\s+clearer|change\s+the\s+wording"
    r")\b.*[?.!]?\s*$"
)
INFORMATION_IMPERATIVE = re.compile(
    r"(?is)^\s*tell\s+me\s+(?:more|about\b.*|why\b.*|how\b.*|what\b.*|when\b.*|where\b.*)[?.!]?\s*$"
)
INDIRECT_ACTION_BASE = (
    r"implement|build|fix|debug|refactor|deploy|research|audit|plan|verify|review|write|draft|"
    r"complete|finish|commit|send|post|publish|create|update|remove|delete|integrate|embed|make|"
    r"ensure|check|map|test|run|document|encrypt|protect|help|set|take|open|change|add|share"
)
INDIRECT_ACTION_GERUND = (
    r"implementing|building|fixing|debugging|refactoring|deploying|researching|auditing|planning|"
    r"verifying|reviewing|writing|drafting|completing|finishing|committing|sending|posting|"
    r"publishing|creating|updating|removing|deleting|integrating|embedding|making|ensuring|"
    r"checking|mapping|testing|running|documenting|encrypting|protecting|helping|setting|taking|"
    r"opening|changing|adding|sharing"
)
INDIRECT_ACTION_REQUEST = re.compile(
    rf"(?is)(?:"
    rf"^\s*why\s+(?:don['’]?t|do\s+not|won['’]?t|wouldn['’]?t|couldn['’]?t)\s+"
    rf"(?:you|we)\s+(?:just\s+)?(?:{INDIRECT_ACTION_BASE})\b|"
    rf"^\s*why\s+not\s+(?:just\s+)?(?:{INDIRECT_ACTION_BASE})\b|"
    rf"^\s*how\s+about\s+(?:(?:you|we)\s+)?(?:just\s+)?"
    rf"(?:{INDIRECT_ACTION_BASE}|{INDIRECT_ACTION_GERUND})\b|"
    rf"^\s*what\s+if\s+you\s+(?:just\s+)?(?:{INDIRECT_ACTION_BASE})\b|"
    rf"^\s*what\s+(?:i|we)\s+(?:need|want)\s+you\s+to\s+do\s+is\s+"
    rf"(?:{INDIRECT_ACTION_BASE})\b|"
    rf"^\s*what\s+you\s+should\s+do\s+is\s+(?:{INDIRECT_ACTION_BASE})\b|"
    rf"^\s*how\s+you\s+(?:can|could|should)\s+help\s+is\s+by\s+"
    rf"(?:{INDIRECT_ACTION_GERUND})\b"
    rf")"
)
MIXED_ACTION_AFTER_INFORMATION = re.compile(
    r"(?is)(?:\b(?:and|then)\b|[?.!;]\s+)\s*"
    r"(?:(?:can|could|would|will)\s+you\s+)?(?:also\s+|please\s+)?"
    r"(?:implement|build|fix|debug|refactor|deploy|research|audit|plan|verify|review|write|draft|"
    r"complete|finish|commit|send|post|publish|create|update|remove|delete|integrate|embed|make|"
    r"ensure|check|map|test|run|document|encrypt|protect|help|set|take|open|change|add|share)\b"
)
APP_ATTACHMENT_WRAPPER_LABELS = {
    "files mentioned by the user",
    "my request for codex",
}
APP_ATTACHMENT_METADATA = re.compile(
    r"(?i)^screenshot\s+.+?:\s*/(?:var/folders|private/var/folders)/.+/TemporaryItems/"
)
ASSISTANT_RESPONSE_FORMAT_SUFFIX = re.compile(
    r"(?is)(?:^\s*|\s*[?.!]\s+)(?:reply|respond|answer)\s+"
    r"(?:with\s+only\b|only\b|just\b|in\s+(?:one\s+sentence|\d+\s+words?|json|markdown|plain\s+text)\b|"
    r"using\s+(?:json|markdown|plain\s+text)\b).{0,120}[.!]?\s*$"
)
LOCAL_FILE_DELETE = re.compile(
    r"(?is)\b(?:delete|remove)\s+(?:the\s+|this\s+|that\s+|a\s+|an\s+)?"
    r"(?:local\s+|temporary\s+|temp\s+)?(?:file|folder|directory|artifact)s?\b"
)


def _without_assistant_response_format(prompt: str) -> str:
    return ASSISTANT_RESPONSE_FORMAT_SUFFIX.sub("", prompt).strip()


def classify_prompt(prompt: str) -> tuple[str, str, bool]:
    outcome_required = external_outcome_required(prompt)
    task_prompt = _without_assistant_response_format(prompt)
    risk_prompt = LOCAL_FILE_DELETE.sub("remove local artifact", task_prompt)
    task_class = "general"
    for candidate, pattern in TASK_CLASS_PATTERNS:
        if candidate == "external_action":
            if outcome_required:
                task_class = candidate
                break
            continue
        if pattern.search(task_prompt):
            task_class = candidate
            break
    word_count = len(task_prompt.split())
    acknowledgement = bool(ACKNOWLEDGEMENT_PROMPT.fullmatch(task_prompt))
    informational_shape = bool(
        INFORMATION_QUESTION.fullmatch(task_prompt)
        or NON_YOU_MODAL_QUESTION.fullmatch(task_prompt)
        or MODAL_INFORMATION_REQUEST.fullmatch(task_prompt)
        or INFORMATION_IMPERATIVE.fullmatch(task_prompt)
    )
    informational = bool(
        informational_shape
        and not INDIRECT_ACTION_REQUEST.search(task_prompt)
        and not MIXED_ACTION_AFTER_INFORMATION.search(task_prompt)
        and not ACTION_FOLLOWUP.search(task_prompt)
        and not HIGH_RISK_TERMS.search(risk_prompt)
        and not outcome_required
        and word_count < 35
    )
    # Lightweight auto-close is a positive allowlist. Unknown imperatives and
    # declarative requests remain gated even when short or absent from the verb
    # dictionary.
    non_trivial = bool(
        outcome_required or (task_prompt and not acknowledgement and not informational)
    )
    if HIGH_RISK_TERMS.search(risk_prompt):
        risk = "high"
    elif word_count >= 35 or (NON_TRIVIAL_TERMS.search(task_prompt) and not informational):
        risk = "medium"
    else:
        risk = "low"
    return task_class, risk, non_trivial


def _candidate_lines(prompt: str) -> list[str]:
    results: list[str] = []
    for raw in prompt.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        was_heading = line.startswith("#") or line.endswith(":")
        if line.startswith("#"):
            line = re.sub(r"^#+\s*", "", line).strip()
        if line.endswith(":"):
            line = line[:-1].strip()
        if line.lower() in APP_ATTACHMENT_WRAPPER_LABELS or APP_ATTACHMENT_METADATA.match(line):
            continue
        if was_heading and GENERIC_LIST_INTRO.fullmatch(line):
            continue
        bullet = re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)(.+)$", line)
        if bullet:
            results.append(bullet.group(1).strip())
            continue
        results.extend(
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+|;\s+", line)
            if part.strip()
        )
    return results


def _split_action_conjunctions(candidate: str) -> list[str]:
    parts = [
        part.strip()
        for part in re.split(r"\s+(?:and|then)\s+|,\s*(?:and\s+)?", candidate)
        if part.strip()
    ]
    if len(parts) > 1 and sum(bool(ACTION_VERB.search(part)) for part in parts) >= 2:
        return parts
    return [candidate]


def extract_requirements(prompt: str, max_requirements: int | None = None) -> list[dict[str, Any]]:
    candidates = _candidate_lines(prompt)
    if not candidates:
        normalized = re.sub(r"\s+", " ", prompt.strip())
        candidates = [part.strip() for part in re.split(r"(?<=[.!?])\s+|;\s+", normalized) if part.strip()]
    if not candidates:
        candidates = ["Address the user's request"]

    seen: set[str] = set()
    requirements: list[dict[str, Any]] = []
    expanded = [part for candidate in candidates for part in _split_action_conjunctions(candidate)]
    for candidate in expanded:
        cleaned = redact_preserve(" ".join(candidate.strip().split()))
        key = re.sub(r"\W+", " ", cleaned.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        requirements.append(
            {
                "id": f"R{len(requirements) + 1:03d}",
                "source_text": cleaned,
                "normalized_intent": cleaned,
                "task_class": "inferred",
                "mandatory": True,
                "acceptance_evidence": [],
                "approval_dependency": None,
                "responsible_actor": "lead",
                "status": "unproven",
                "verified_at": None,
                "evidence_links": [],
                "amendments": [],
            }
        )
        if max_requirements is not None and len(requirements) >= max_requirements:
            break
    return requirements


def external_outcome_required(prompt: str) -> bool:
    effective_prompt = DOUBLE_NEGATED_EXTERNAL_ACTION.sub(
        lambda match: match.group("action"), _without_assistant_response_format(prompt)
    )
    effective_prompt = EXPLANATORY_EXTERNAL_ACTION.sub("explain procedure", effective_prompt)
    effective_prompt = NEGATED_EXTERNAL_ACTION.sub("", effective_prompt)
    if EXTERNAL_CONTEXT.search(effective_prompt):
        return True
    matches = list(RELEASE_EVIDENCE_DOCUMENT_CONTEXT.finditer(effective_prompt))
    if not matches:
        return bool(POSITIVE_EXTERNAL_ACTION.search(effective_prompt))

    normalized = RELEASE_EVIDENCE_DOCUMENT_CONTEXT.sub("", effective_prompt)
    if POSITIVE_EXTERNAL_ACTION.search(normalized):
        return True

    # This is a deliberately narrow fail-closed exemption. The complete prompt
    # remainder must consist only of known local verification/repository words.
    # Prefixes, later sentences, newlines, and unknown wording are not ignored:
    # they require the external-action transaction gate.
    token_text = normalized.lower().replace("don't", "dont").replace("don’t", "dont")
    remainder_words = set(re.findall(r"[a-z0-9]+", token_text))
    return not remainder_words.issubset(RELEASE_EVIDENCE_LOCAL_WORDS)


def has_release_evidence_document_context(prompt: str) -> bool:
    return bool(RELEASE_EVIDENCE_DOCUMENT_CONTEXT.search(prompt))
