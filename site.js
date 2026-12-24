document.querySelectorAll(".matrix").forEach((matrix) => {
  const style = getComputedStyle(matrix);
  const count = Number(style.getPropertyValue("--cols")) * Number(style.getPropertyValue("--rows"));
  for (let i = 0; i < count; i++) matrix.appendChild(document.createElement("i"));
});
document.querySelectorAll(".copy-btn").forEach((button) => {
  button.addEventListener("click", async () => {
    const text = button.closest(".code-box").querySelector("code").textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
      setTimeout(() => { button.textContent = "Copy"; }, 1600);
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(button.closest(".code-box").querySelector("code"));
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
      setTimeout(() => { button.textContent = "Copy"; }, 1600);
    }
  });
});

// Fetch the public star count on each page load. Keep the rendered snapshot
// if the request is unavailable, rate-limited, or returns unexpected data.
async function refreshGitHubStars() {
  const repoLink = document.querySelector("[data-github-stars-url]");
  const count = repoLink?.querySelector("[data-star-count]");
  if (!count) return;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(repoLink.dataset.githubStarsUrl, {
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal: controller.signal
    });
    if (!response.ok) return;
    const { stargazers_count: stars } = await response.json();
    if (!Number.isSafeInteger(stars) || stars < 0) return;

    count.textContent = String(stars);
    repoLink.setAttribute("aria-label", `GitHub repository, ${stars} ${stars === 1 ? "star" : "stars"}`);
  } catch {
    // The static count remains available even when GitHub cannot be reached.
  } finally {
    clearTimeout(timeout);
  }
}


// GitHub's contributor list includes usernames, avatar URLs and profile URLs.
// Reuse the existing rendered cards for known users (with their saved names)
// and create cards for new users without issuing individual profile lookups.
function createContributorCard(user) {
  const item = document.createElement("li");
  item.dataset.contributorLogin = user.login;

  const link = document.createElement("a");
  link.className = "contributor";
  link.href = "https://github.com/" + encodeURIComponent(user.login);

  const image = document.createElement("img");
  image.alt = "";
  image.width = 44;
  image.height = 44;
  image.loading = "lazy";
  image.referrerPolicy = "no-referrer";
  try {
    const avatar = new URL(user.avatar_url);
    if (avatar.protocol === "https:" && avatar.hostname === "avatars.githubusercontent.com") {
      avatar.searchParams.set("s", "96");
      image.src = avatar.href;
    }
  } catch {
    // A missing or invalid avatar should not prevent showing the contributor.
  }

  const info = document.createElement("span");
  info.className = "contributor-info";
  const name = document.createElement("strong");
  name.textContent = "@" + user.login;
  info.append(name);
  link.append(image, info);
  item.append(link);
  return item;
}

async function refreshGitHubContributors() {
  const list = document.querySelector("[data-github-contributors-url]");
  if (!list) return;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const users = [];
    const url = new URL(list.dataset.githubContributorsUrl);
    let page = 1;
    // With the current contributor count, this loop makes just one request.
    while (true) {
      url.searchParams.set("page", String(page));
      const response = await fetch(url.href, {
        cache: "no-store",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        signal: controller.signal
      });
      if (!response.ok) return;
      const batch = await response.json();
      if (!Array.isArray(batch)) return;
      users.push(...batch);
      if (batch.length < 100) break;
      page++;
    }

    const validUsers = new Map();
    for (const user of users) {
      if (user?.type === "Bot" || typeof user?.login !== "string" ||
          !/^[A-Za-z0-9][A-Za-z0-9-]{0,38}$/.test(user.login)) continue;
      validUsers.set(user.login.toLowerCase(), user);
    }
    if (!validUsers.size) return;

    const existing = Array.from(list.children);
    const cached = new Map(existing.map(item => [
      item.dataset.contributorLogin?.toLowerCase(), item
    ]));
    const items = Array.from(validUsers, ([login, user]) =>
      cached.get(login) || createContributorCard(user)
    );

    // Do not disturb focus or reload avatars when the list has not changed.
    if (items.length === existing.length && items.every((item, i) => item === existing[i])) return;
    list.replaceChildren(...items);
  } catch {
    // Keep the complete static snapshot on API, network or rate-limit errors.
  } finally {
    clearTimeout(timeout);
  }
}

refreshGitHubStars();
refreshGitHubContributors();
window.addEventListener("pageshow", (event) => {
  if (event.persisted) {
    refreshGitHubStars();
    refreshGitHubContributors();
  }
});
