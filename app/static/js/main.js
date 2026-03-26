// Explain modal logic
document.addEventListener('DOMContentLoaded', () => {
  function showExplainModal(text) {
    const modal = document.getElementById('explain-modal');
    const body = document.getElementById('explain-modal-body');
    body.textContent = text;
    modal.style.display = 'flex';
  }
  function hideExplainModal() {
    document.getElementById('explain-modal').style.display = 'none';
  }
  document.querySelectorAll('.explain-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const team = btn.getAttribute('data-team');
      const feature = btn.getAttribute('data-feature');
      showExplainModal('Loading...');
      fetch('/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ team, feature })
      })
        .then(res => res.json())
        .then(data => showExplainModal(data.explanation || 'No explanation available.'))
        .catch(() => showExplainModal('Error fetching explanation.'));
    });
  });
  document.querySelectorAll('.explain-modal-close').forEach(el => {
    el.addEventListener('click', hideExplainModal);
  });
  document.getElementById('explain-modal').addEventListener('click', (e) => {
    if (e.target.id === 'explain-modal') hideExplainModal();
  });
});
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.metric-card, .panel, .list-card, .signal-card').forEach((el) => {
    el.addEventListener('mouseenter', () => {
      el.style.transform = 'translateY(-2px)';
      el.style.transition = 'all 180ms ease';
    });
    el.addEventListener('mouseleave', () => {
      el.style.transform = 'translateY(0px)';
    });
  });

  const counters = document.querySelectorAll('.count-up');
  counters.forEach((counter) => {
    const targetRaw = counter.dataset.target || counter.textContent || '0';
    const target = parseFloat(String(targetRaw).replace('%', ''));
    const isPercent = String(targetRaw).includes('%') || counter.textContent.includes('%');
    const hasDecimal = String(targetRaw).includes('.');
    let current = 0;
    const steps = 36;
    const increment = target / steps;
    const duration = 900;
    const stepTime = duration / steps;

    const timer = setInterval(() => {
      current += increment;
      if (current >= target) {
        current = target;
        clearInterval(timer);
      }
      const rendered = hasDecimal ? current.toFixed(1) : Math.round(current).toString();
      counter.textContent = isPercent ? `${rendered}%` : rendered;
    }, stepTime);
  });
});
