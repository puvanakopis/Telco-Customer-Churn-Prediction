/**
 * Telco Churn Predictor — Client-Side Logic
 * Handles API communication, gauge animation, SHAP rendering, gallery, and toasts.
 */

const API_BASE = 'http://localhost:8000';

// ============ DOM REFS ============
const healthBadge    = document.getElementById('healthBadge');
const healthText     = document.getElementById('healthText');
const versionBadge   = document.getElementById('versionBadge');
const predictForm    = document.getElementById('predictForm');
const predictBtn     = document.getElementById('predictBtn');
const resultPlaceholder = document.getElementById('resultPlaceholder');
const resultContent  = document.getElementById('resultContent');
const gaugeFill      = document.getElementById('gaugeFill');
const gaugeValue     = document.getElementById('gaugeValue');
const verdictBadge   = document.getElementById('verdictBadge');
const verdictIcon    = document.getElementById('verdictIcon');
const verdictText    = document.getElementById('verdictText');
const thresholdValue = document.getElementById('thresholdValue');
const shapFactors    = document.getElementById('shapFactors');
const galleryTabs    = document.getElementById('galleryTabs');
const galleryImage   = document.getElementById('galleryImage');
const toastContainer = document.getElementById('toastContainer');


// ============ HEALTH CHECK ============
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    healthBadge.classList.add('online');
    healthBadge.classList.remove('offline');
    healthText.textContent = 'API Online';

    if (data.model_version) {
      versionBadge.textContent = data.model_version;
      versionBadge.style.display = 'inline-block';
    }
  } catch (err) {
    healthBadge.classList.add('offline');
    healthBadge.classList.remove('online');
    healthText.textContent = 'API Offline';
    versionBadge.style.display = 'none';
  }
}

// Check immediately and then every 30 seconds
checkHealth();
setInterval(checkHealth, 30000);


// ============ FORM SUBMISSION ============
predictForm.addEventListener('submit', async (e) => {
  e.preventDefault();

  // Collect form data
  const formData = new FormData(predictForm);
  const payload = {};

  for (const [key, value] of formData.entries()) {
    if (key === 'SeniorCitizen') {
      payload[key] = parseInt(value, 10);
    } else if (key === 'tenure') {
      payload[key] = parseInt(value, 10);
    } else if (key === 'MonthlyCharges' || key === 'TotalCharges') {
      payload[key] = parseFloat(value);
    } else {
      payload[key] = value;
    }
  }

  // Validate
  if (isNaN(payload.tenure) || payload.tenure < 0 || payload.tenure > 100) {
    showToast('Tenure must be between 0 and 100 months', 'error');
    return;
  }
  if (isNaN(payload.MonthlyCharges) || payload.MonthlyCharges < 0) {
    showToast('Monthly charges must be a positive number', 'error');
    return;
  }
  if (isNaN(payload.TotalCharges) || payload.TotalCharges < 0) {
    showToast('Total charges must be a positive number', 'error');
    return;
  }

  // Start loading
  predictBtn.classList.add('loading');
  predictBtn.disabled = true;

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `API returned ${res.status}`);
    }

    const data = await res.json();
    renderResult(data);
    showToast('Prediction complete!', 'success');
  } catch (err) {
    showToast(`Prediction failed: ${err.message}`, 'error');
    console.error('Prediction error:', err);
  } finally {
    predictBtn.classList.remove('loading');
    predictBtn.disabled = false;
  }
});


// ============ RENDER RESULT ============
function renderResult(data) {
  // Show result, hide placeholder
  resultPlaceholder.style.display = 'none';
  resultContent.classList.remove('visible');

  // Force reflow for re-animation
  void resultContent.offsetWidth;
  resultContent.classList.add('visible');

  // Scroll result into view on mobile
  resultContent.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  // -- Gauge --
  const probability = data.churn_probability;
  const percentage = Math.round(probability * 100);
  animateGauge(probability);
  animateCounter(gaugeValue, percentage);

  // -- Gauge color --
  let gaugeColor;
  if (probability >= 0.7) gaugeColor = 'var(--risk-high)';
  else if (probability >= 0.4) gaugeColor = 'var(--risk-medium)';
  else gaugeColor = 'var(--risk-low)';
  gaugeFill.style.stroke = gaugeColor;

  // -- Verdict --
  const isChurn = data.churn_prediction === 'Yes';
  verdictBadge.className = `verdict-badge ${isChurn ? 'churn-yes' : 'churn-no'}`;
  verdictIcon.textContent = isChurn ? '⚠️' : '✅';
  verdictText.textContent = isChurn ? 'WILL CHURN' : 'WON\'T CHURN';

  // -- Threshold --
  thresholdValue.textContent = data.decision_threshold.toFixed(3);

  // -- SHAP Factors --
  renderShapFactors(data.top_contributing_factors);
}


// ============ GAUGE ANIMATION ============
function animateGauge(probability) {
  const circumference = 2 * Math.PI * 80; // r=80
  const offset = circumference - (probability * circumference);

  // Reset first
  gaugeFill.style.transition = 'none';
  gaugeFill.style.strokeDashoffset = circumference;

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      gaugeFill.style.transition =
        'stroke-dashoffset 1.5s cubic-bezier(0.4, 0, 0.2, 1), stroke 0.5s ease';
      gaugeFill.style.strokeDashoffset = offset;
    });
  });
}


// ============ COUNTER ANIMATION ============
function animateCounter(element, target) {
  const duration = 1500;
  const start = performance.now();

  function update(now) {
    const elapsed = now - start;
    const progress = Math.min(elapsed / duration, 1);
    // Ease-out quad
    const eased = 1 - (1 - progress) * (1 - progress);
    const current = Math.round(eased * target);
    element.textContent = `${current}%`;

    if (progress < 1) {
      requestAnimationFrame(update);
    }
  }

  requestAnimationFrame(update);
}


// ============ SHAP FACTORS ============
function renderShapFactors(factors) {
  shapFactors.innerHTML = '';

  // Find max absolute value for scaling bars
  const maxAbs = Math.max(...factors.map(f => Math.abs(f.shap_value)), 0.01);

  factors.forEach((factor) => {
    const isRisk = factor.impact === 'increases_risk';
    const barWidth = (Math.abs(factor.shap_value) / maxAbs) * 100;
    const cssClass = isRisk ? 'risk' : 'safe';

    const el = document.createElement('div');
    el.className = 'shap-factor';
    el.innerHTML = `
      <div class="shap-factor-header">
        <span class="shap-feature-name">${formatFeatureName(factor.feature)}</span>
        <span class="shap-impact-label ${cssClass}">
          ${isRisk ? '▲ Risk' : '▼ Safe'}
        </span>
      </div>
      <div class="shap-bar-track">
        <div class="shap-bar-fill ${cssClass}" style="width: 0%;" data-width="${barWidth}"></div>
      </div>
      <div class="shap-value">SHAP: ${factor.shap_value > 0 ? '+' : ''}${factor.shap_value.toFixed(4)}</div>
    `;
    shapFactors.appendChild(el);
  });

  // Animate bars after a brief delay for the slide-in animation
  setTimeout(() => {
    document.querySelectorAll('.shap-bar-fill').forEach((bar) => {
      bar.style.width = bar.dataset.width + '%';
    });
  }, 200);
}


// ============ FORMAT FEATURE NAME ============
function formatFeatureName(name) {
  // Make feature names more human-readable
  return name
    .replace(/_/g, ' ')
    .replace(/([A-Z])/g, ' $1')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .map(w => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}


// ============ GALLERY TABS ============
galleryTabs.addEventListener('click', (e) => {
  const tab = e.target.closest('.gallery-tab');
  if (!tab) return;

  // Update active tab
  galleryTabs.querySelectorAll('.gallery-tab').forEach(t => t.classList.remove('active'));
  tab.classList.add('active');

  // Update image with fade transition
  const figure = tab.dataset.figure;
  galleryImage.style.opacity = '0';

  setTimeout(() => {
    galleryImage.src = `/reports/figures/${figure}`;
    galleryImage.alt = tab.textContent;
    galleryImage.style.opacity = '1';
  }, 300);
});


// ============ TOAST NOTIFICATIONS ============
function showToast(message, type = 'info') {
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;

  const icons = { error: '❌', success: '✅', info: 'ℹ️' };
  toast.innerHTML = `<span>${icons[type] || ''}</span> <span>${message}</span>`;

  toastContainer.appendChild(toast);

  // Auto-remove after animation
  setTimeout(() => {
    toast.remove();
  }, 4000);
}
