"""Paired, closed-loop OCR benchmark on unique generated pages. Requires Pillow."""

import argparse
import base64
import concurrent.futures
import io
import json
import math
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def document(font, index):
    rng = random.Random(index)
    short = index % 4 == 3
    image = Image.new("RGB", (768, 1024) if short else (1536, 2048), "white")
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(font, 23 if short else 32)
    lines = [f"Relatório de estoque {index:06d}"]
    items = ["Caneta azul", "Pasta A4", "Café em pó", "Papel kraft", "Lápis", "Envelope"]
    for row in range(12 if short else 40):
        item = rng.choice(items)
        code, count = rng.randrange(10000, 99999), rng.randrange(10, 99)
        line = f"Lote {code} com {count} caixas de {item}."
        if not short:
            line += f" Entrada registrada em {rng.randrange(1, 29):02d}/11/2026."
        lines.append(line)
    for i, line in enumerate(lines):
        draw.text((32, 35 + i * (65 if short else 48)), line, fill="black", font=face)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    return {
        "index": index, "kind": "short" if short else "long", "reference": "\n".join(lines),
        "url": "data:image/png;base64," + data,
    }


def edits(reference, text):
    # Myers' bit-vector algorithm for Levenshtein distance, using Python's wide ints.
    mask = {}
    for i, c in enumerate(reference):
        mask[c] = mask.get(c, 0) | (1 << i)
    score = len(reference)
    if not score:
        return len(text)
    top = 1 << (score - 1)
    positive, negative = -1, 0
    for c in text:
        eq = mask.get(c, 0)
        union = eq | negative
        change = (((eq & positive) + positive) ^ positive) | eq
        plus, minus = negative | ~(change | positive), positive & change
        score += bool(plus & top) - bool(minus & top)
        plus = (plus << 1) | 1
        positive, negative = (minus << 1) | ~(union | plus), plus & union
    return score


def recognize(endpoint, page, model, limit):
    payload = {
        "model": model, "temperature": 0, "max_tokens": limit, "stream": True,
        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": page["url"]}},
        ]}],
    }
    request = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions",
                                     json.dumps(payload).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    parts, first, usage, finish = [], None, None, None
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    chunk = choice["delta"].get("content")
                    if chunk:
                        if first is None:
                            first = time.perf_counter() - start
                        parts.append(chunk)
                    finish = choice.get("finish_reason") or finish
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read()[:500]) from exc
    elapsed = time.perf_counter() - start
    if not first or not usage or not finish:
        raise RuntimeError(f"incomplete stream: first={first}, usage={usage}, finish={finish}")
    return dict(index=page["index"], kind=page["kind"], text="".join(parts), finish=finish,
                first=first, elapsed=elapsed, prompt=usage["prompt_tokens"], tokens=usage["completion_tokens"])


def measure(args, endpoint, pages, lanes):
    with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
        start = time.perf_counter()
        rows = list(pool.map(lambda page: recognize(endpoint, page, args.model, args.limit), pages))
        duration = time.perf_counter() - start
    for row, page in zip(rows, pages):
        ref = " ".join(page["reference"].split())
        # Keep the literal score too. Suppress only Markdown prefixes absent from the fixture.
        plain = re.sub(r"^(?:#{1,6}|[-*+]) +", "", row["text"], flags=re.MULTILINE)
        row.update(errors=edits(ref, " ".join(row["text"].split())), characters=len(ref),
                   plain_errors=edits(ref, " ".join(plain.split())))
    latencies = sorted(row["elapsed"] for row in rows)
    summary = dict(endpoint=endpoint, concurrency=lanes, count=len(rows), seconds=duration,
                   pages_s=len(rows) / duration, tokens_s=sum(r["tokens"] for r in rows) / duration,
                   mean=statistics.mean(latencies), median=statistics.median(latencies),
                   p95=latencies[math.ceil(0.95 * len(rows)) - 1], worst=max(latencies),
                   first=statistics.median(r["first"] for r in rows),
                   cer=sum(r["errors"] for r in rows) / sum(r["characters"] for r in rows),
                   plain_cer=sum(r["plain_errors"] for r in rows) / sum(r["characters"] for r in rows),
                   truncated=sum(r["finish"] != "stop" for r in rows))
    return dict(summary=summary, requests=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoints", nargs="+", help="HTTP roots, e.g. http://127.0.0.1:8102")
    parser.add_argument("--font", required=True, help="TrueType font with Latin accents")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="lighton-ocr-3-0.8b")
    parser.add_argument("--lanes", type=int, nargs="+", default=[1, 8, 12])
    parser.add_argument("--pages", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--offset", type=int, default=10000)
    parser.add_argument("--limit", type=int, default=2048)
    args = parser.parse_args()
    if min(args.rounds, args.limit, *args.lanes) < 1 or args.pages < max(args.lanes):
        parser.error("use positive sizes and at least one page per client")
    with args.output.open("x", encoding="utf-8") as report:
        warmup = document(args.font, args.offset - 1)
        for endpoint in args.endpoints:
            recognize(endpoint, warmup, args.model, args.limit)
        index = args.offset
        for iteration in range(args.rounds):
            for lanes in args.lanes:
                pages = [document(args.font, index + i) for i in range(args.pages)]
                index += args.pages
                for endpoint in args.endpoints[::(-1 if iteration % 2 else 1)]:
                    result = measure(args, endpoint, pages, lanes)
                    print(json.dumps(result["summary"]), flush=True)
                    print(json.dumps(result), file=report, flush=True)


if __name__ == "__main__":
    main()
