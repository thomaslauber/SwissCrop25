// Leaderboard: show the scores of the chosen test year.
const viewButtons = document.querySelectorAll('[data-show]');

viewButtons.forEach((button) => {
  button.addEventListener('click', () => {
    document.querySelectorAll('tbody[data-view]').forEach((body) => {
      body.hidden = body.dataset.view !== button.dataset.show;
    });
    viewButtons.forEach((other) => {
      const active = other === button;
      other.classList.toggle('is-dark', active);
      other.setAttribute('aria-pressed', String(active));
    });
  });
});

// Copy buttons.
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch (error) {
    // Clipboard API missing or refused: use the older method below.
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.style.position = 'fixed';
  document.body.appendChild(area);
  area.select();
  const copied = document.execCommand('copy');
  area.remove();
  if (!copied) throw new Error('copy failed');
}

document.querySelectorAll('[data-copy]').forEach((button) => {
  button.addEventListener('click', async () => {
    const text = document.getElementById(button.dataset.copy).textContent;
    try {
      await copyText(text);
      button.textContent = 'Copied';
    } catch (error) {
      button.textContent = 'Copy failed';
    }
    setTimeout(() => { button.textContent = 'Copy'; }, 2000);
  });
});
