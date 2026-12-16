"""LLM reader: Llama-3.1-8B-Instruct (4-bit) answering from paragraphs, with versioned prompts in prompts/."""
import hashlib
import html
import re
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
MODEL_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
MODEL_NAME = MODEL_REPO          # name other modules read (e.g. the EmbQA notebook's run summary)
MAX_NEW_TOKENS = 32
DEFAULT_PROMPT_VERSION = "v1"
DEFAULT_CANDIDATE_PROMPT_VERSION = "candidates_v1"

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
PROMPT_KEYS = {
    "version", "system_with_context", "system_closed_book",
    "paragraph_template", "user_template", "user_template_closed_book", "few_shot",
}
CANDIDATE_PROMPT_KEYS = {"version", "template", "passage_template"}

_model = None
_tokenizer = None


# ==== MODEL ====
def load_model():
    """Load the tokenizer and 4-bit model once (on the first call) and reuse them."""
    global _model, _tokenizer
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REVISION, device_map="cuda")
        _model.eval()
        _model.generation_config.max_length = None  # we always pass max_new_tokens
    return _model, _tokenizer


# ==== PROMPTS ====
def load_prompt(version=DEFAULT_PROMPT_VERSION, required_keys=PROMPT_KEYS):
    """Read prompts/<version>.yaml; adds 'sha1' of the file so runs can record exactly which text they used."""
    path = PROMPTS_DIR / f"{version}.yaml"
    raw = path.read_bytes()
    prompt = yaml.safe_load(raw)
    missing = required_keys - set(prompt)
    if missing:
        raise ValueError(f"{path.name} is missing keys: {sorted(missing)}")
    if prompt["version"] != version:
        raise ValueError(f"{path.name} says version {prompt['version']!r}, expected {version!r}")
    prompt["sha1"] = hashlib.sha1(raw).hexdigest()[:12]
    return prompt


def _user_content(question, paragraphs, prompt):
    """User message text: numbered paragraphs then the question, or the question alone (closed-book)."""
    if not paragraphs:
        return prompt["user_template_closed_book"].format(question=question)
    context = "\n\n".join(
        prompt["paragraph_template"].format(i=i, title=html.unescape(p["title"]), text=p["text"])
        for i, p in enumerate(paragraphs, start=1)
    )
    return prompt["user_template"].format(context=context, question=question)


def build_messages(question, paragraphs=None, prompt=None):
    """Chat messages for one question. paragraphs: [{"title", "text"}, ...] in rank order, or None for closed-book."""
    prompt = prompt or load_prompt()
    system = prompt["system_with_context"] if paragraphs else prompt["system_closed_book"]
    messages = [{"role": "system", "content": system}]
    for example in prompt["few_shot"]:            # worked examples as earlier turns of the chat
        messages.append({"role": "user", "content": _user_content(example["question"], example.get("paragraphs"), prompt)})
        messages.append({"role": "assistant", "content": example["answer"]})
    messages.append({"role": "user", "content": _user_content(question, paragraphs, prompt)})
    return messages


def encode_prompt(question, paragraphs=None, prompt=None):
    """Chat prompt as model inputs (input_ids + attention_mask), ending where the answer starts."""
    model, tokenizer = load_model()
    return tokenizer.apply_chat_template(
        build_messages(question, paragraphs, prompt),
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)


# ==== GENERATION ====
@torch.no_grad()
def generate_raw(question, paragraphs=None, prompt=None, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy answer text before any post-processing (only the newly generated tokens)."""
    model, tokenizer = load_model()
    inputs = encode_prompt(question, paragraphs, prompt)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)


_ANSWER_PREFIX = re.compile(r"^\s*(final\s+)?answer\s*:\s*", re.IGNORECASE)
_YES_NO = re.compile(r"^(yes|no)\b(?=\s*(?:[,.;:!]|$))", re.IGNORECASE)


def postprocess(text):
    """Light cleanup: first non-empty line, drop an 'Answer:' prefix, surrounding quotes and a final full stop;
    map a bare 'Yes'/'No' (optionally followed by punctuation) to exactly 'yes'/'no'.
    'No Doubt' or 'Yes Minister' are left alone because a word follows."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    answer = lines[0] if lines else ""
    answer = _ANSWER_PREFIX.sub("", answer).strip()
    answer = answer.strip("\"'“”‘’ ").rstrip(".").strip()
    match = _YES_NO.match(answer)
    if match:
        return match.group(1).lower()
    return answer


def answer(question, paragraphs=None, prompt=None):
    """Final answer string for one question (post-processed)."""
    return postprocess(generate_raw(question, paragraphs, prompt))


# ==== CANDIDATES (EmbQA) ====
# Ported from Jose's embqa/standin_reader.py (same prompt, parsing and entropy definition),
# adapted to this module's 4-bit Llama loader and YAML prompts.
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
LABELS = "abcdefghij"


def load_candidate_prompt(version=DEFAULT_CANDIDATE_PROMPT_VERSION):
    return load_prompt(version, required_keys=CANDIDATE_PROMPT_KEYS)


@torch.no_grad()
def _generate_with_scores(user_content, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy generation from one user message; returns
    (text, per-token character spans in text, per-token entropy, per-token chosen log-probability)."""
    model, tokenizer = load_model()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         output_logits=True, return_dict_in_generate=True,
                         pad_token_id=tokenizer.eos_token_id)

    gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:].cpu()
    logits = torch.stack([step[0].to("cpu", torch.float32) for step in out.logits])   # (T, vocab)
    logp = torch.log_softmax(logits, dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)                                       # (T,)
    chosen = logp.gather(1, gen_ids[:, None]).squeeze(1)                             # (T,)

    # Character span of each generated token in the decoded text (special tokens decode to "")
    ids = gen_ids.tolist()
    spans, prev = [], ""
    for t in range(len(ids)):
        cur = tokenizer.decode(ids[:t + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        spans.append((len(prev), len(cur)))
        prev = cur
    return prev, spans, entropy.tolist(), chosen.tolist()


def _candidate_spans(text, k):
    """Character spans of '(a) xx, (b) yy' candidates in the generated text, trimmed of punctuation.
    Without markers, the first line is the only candidate."""
    markers = sorted((m for m in (re.search(rf"\({label}\)", text) for label in LABELS[:k]) if m),
                     key=lambda m: m.start())
    if markers:
        bounds = [(m.end(), markers[i + 1].start() if i + 1 < len(markers) else len(text))
                  for i, m in enumerate(markers)]
    else:
        newline = text.find("\n")
        bounds = [(0, newline if newline != -1 else len(text))]

    spans, strip_chars = [], " \t\n,;.:\"'"
    for start, end in bounds:
        newline = text.find("\n", start, end)
        if newline != -1:
            end = newline
        segment = text[start:end]
        left = len(segment) - len(segment.lstrip(strip_chars))
        right = len(segment.rstrip(strip_chars))
        if right > left:
            spans.append((start + left, start + right))
    return spans


def generate_candidates(question, paragraphs, k=2, prompt=None):
    """k candidate answers from one prompt (EmbQA A.1). Returns [{"answer", "entropy", "logprob"}, ...]:
    entropy = mean next-token entropy over the candidate's tokens (lower = more confident),
    logprob = sum of the chosen tokens' log-probabilities."""
    prompt = prompt or load_candidate_prompt()
    passages = "\n\n".join(
        prompt["passage_template"].format(i=i, title=html.unescape(p["title"]), text=p["text"])
        for i, p in enumerate(paragraphs, start=1)
    )
    form = ", ".join(f"({LABELS[i]}) {LABELS[i] * 2}" for i in range(k))
    user_content = prompt["template"].format(n=len(paragraphs), k_word=NUMBER_WORDS.get(k, str(k)),
                                             form=form, passages=passages, question=question)
    text, token_spans, entropy, chosen = _generate_with_scores(user_content)

    candidates = []
    for start, end in _candidate_spans(text, k):
        toks = [t for t, (s, e) in enumerate(token_spans) if s < end and e > start and e > s]
        if toks:
            candidates.append({
                "answer": text[start:end],
                "entropy": float(sum(entropy[t] for t in toks) / len(toks)),
                "logprob": float(sum(chosen[t] for t in toks)),
            })
    if not candidates:  # empty generation: keep the contract (a string answer) with maximal uncertainty
        candidates.append({"answer": "", "entropy": float("inf"), "logprob": float("-inf")})
    return candidates[:k]
