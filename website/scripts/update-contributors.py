"""Refresh the static repository star count and contributor snapshot from the GitHub repository."""
from pathlib import Path
import json
import os
import ssl
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
REPO = "johnmaxrin/avial"
API = "https://api.github.com"
CONTEXT = ssl.create_default_context(cafile=os.environ.get("CODEX_PROXY_CERT"))
HEADERS = {"User-Agent": "DHIR website contributor sync"}
API_HEADERS = {**HEADERS, "Accept": "application/vnd.github+json"}
if os.environ.get("GITHUB_TOKEN"):
    API_HEADERS["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]


def get_json(url):
    with urlopen(Request(url, headers=API_HEADERS), context=CONTEXT, timeout=30) as response:
        return json.load(response)


def download_avatar(user):
    url = user["avatar_url"]
    url += ("&" if "?" in url else "?") + "s=96"
    with urlopen(Request(url, headers=HEADERS), context=CONTEXT, timeout=30) as response:
        extension = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/webp": "webp",
            "image/gif": "gif",
        }.get(response.headers.get_content_type())
        if extension is None:
            raise ValueError("GitHub returned an unsupported avatar image type")
        data = response.read()
    path = Path("contributors") / (user["login"] + "." + extension)
    (ROOT / "static" / path).write_bytes(data)
    return path.as_posix()


def main():
    (ROOT / "static/contributors").mkdir(parents=True, exist_ok=True)
    star_count = get_json(f"{API}/repos/{REPO}")["stargazers_count"]
    if type(star_count) is not int or star_count < 0:
        raise ValueError("Invalid GitHub star count")
    users = []
    page = 1
    while True:
        batch = get_json(f"{API}/repos/{REPO}/contributors?per_page=100&page={page}")
        users.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    contributors = []
    for user in users:
        if user.get("type") == "Bot" or user.get("login", "").endswith("[bot]"):
            continue
        profile = get_json(f"{API}/users/{quote(user['login'], safe='')}")
        contributors.append({
            "login": user["login"],
            "name": profile.get("name") or user["login"],
            "profile": user["html_url"],
            "avatar": download_avatar(user),
        })

    (ROOT / "data/contributors.json").write_text(
        json.dumps({"stars": star_count, "contributors": contributors}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Refreshed {len(contributors)} GitHub contributors and {star_count} stars.")


if __name__ == "__main__":
    main()
