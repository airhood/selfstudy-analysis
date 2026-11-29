import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE_URL = "https://api.cbsh.edu-set.com"
ENDPOINT = "/selfstudy/search"
AUTH_KEY_FILE = Path(__file__).parent / "auth.key"
OUT_DIR = Path(__file__).parent / "data" / "raw"
LOG_FILE = OUT_DIR / "_fetch_log.json"

START_DATE = date(2026, 1, 1)
END_DATE = date(2026, 11, 20)

REQUEST_DELAY_S = 0.3
MAX_RETRIES = 3
TIMEOUT_S = 30


def load_token():
    if not AUTH_KEY_FILE.exists():
        sys.exit(f"[Error] {AUTH_KEY_FILE} file missing. access token required.")
    raw = AUTH_KEY_FILE.read_text(encoding="utf-8").strip()
    if not raw:
        sys.exit(f"[Error] {AUTH_KEY_FILE} is empty.")
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    return raw


def daterange(start, end):
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)


def fetch_day(token, day):
    body = json.dumps({"date": f"{day}T00:00:00.000Z"}).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + ENDPOINT,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "x-jwt": token,
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.status, resp.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-request and override already saved dates")
    parser.add_argument("--start", type=date.fromisoformat, default=START_DATE)
    parser.add_argument("--end", type=date.fromisoformat, default=END_DATE)
    args = parser.parse_args()

    token = load_token()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    saved, skipped, failed = [], [], []

    for d in daterange(args.start, args.end):
        day = d.isoformat()
        out_path = OUT_DIR / f"{day}.json"

        if out_path.exists() and out_path.stat().st_size > 0 and not args.force:
            skipped.append(day)
            print(f"skip  {day} (already exists)")
            continue

        last_err = None
        ok = False
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                _status, raw = fetch_day(token, day)
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = None

                if parsed is not None:
                    out_path.write_text(
                        json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                else:
                    out_path.write_bytes(raw)

                count = len(parsed) if isinstance(parsed, list) else "?"
                saved.append(day)
                ok = True
                print(f"ok    {day}  ({count} entries)")
                break
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}"
                if e.code == 401:
                    _write_log(saved, skipped, failed)
                    sys.exit("[Error] 401 Unauthorized — token in auth.key is invalid or expired.")
                if e.code == 429 or 500 <= e.code < 600:
                    time.sleep(2 * attempt)
                    continue
                break
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = str(e)
                time.sleep(2 * attempt)

        if not ok:
            failed.append({"date": day, "error": last_err})
            print(f"FAIL  {day}  ({last_err})")

        time.sleep(REQUEST_DELAY_S)

    _write_log(saved, skipped, failed)
    print(f"\nCompleted: saved {len(saved)} / skipped {len(skipped)} / failed {len(failed)}")
    if failed:
        print("failed dates will be retried on re-run", ", ".join(f["date"] for f in failed))


def _write_log(saved, skipped, failed):
    LOG_FILE.write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "saved": saved,
                "skipped": skipped,
                "failed": failed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
