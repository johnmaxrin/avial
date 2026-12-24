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

refreshGitHubStars();
window.addEventListener("pageshow", (event) => {
  if (event.persisted) refreshGitHubStars();
});
