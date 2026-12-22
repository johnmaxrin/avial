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
