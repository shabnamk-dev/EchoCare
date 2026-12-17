#!/usr/bin/env bash
set -euo pipefail

# Inject deployed backend HTTPS URL into index.html meta tag during static site build
if [ -n "${ECHOCARE_API_URL:-}" ]; then
  echo "Configuring EchoCare frontend API URL..."
  python3 -c '
import html as html_lib
import os
import pathlib
import re

candidates = [pathlib.Path("frontend/index.html"), pathlib.Path("index.html")]
index_path = next((p for p in candidates if p.exists()), None)
if index_path is None:
    raise SystemExit("Could not locate frontend/index.html for API URL injection.")

content = index_path.read_text(encoding="utf-8")
api_url = os.environ["ECHOCARE_API_URL"].strip().rstrip("/")
escaped_url = html_lib.escape(api_url, quote=True)
replacement = f"<meta name=\"echocare-api-url\" content=\"{escaped_url}\" />"

updated, count = re.subn(
    r"<meta\s+name=\"echocare-api-url\"\s+content=\"[^\"]*\"\s*/?>",
    lambda _match: replacement,
    content,
    count=1,
)
if count != 1:
    raise SystemExit(f"Expected 1 echocare-api-url meta tag in {index_path}, found {count}.")

index_path.write_text(updated, encoding="utf-8")
print(f"Injected {api_url} into {index_path}")
'
else
  echo "ECHOCARE_API_URL not set; keeping default meta tag (can be set via footer modal)."
fi
