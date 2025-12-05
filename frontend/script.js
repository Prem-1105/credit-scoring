const API_BASE = "http://127.0.0.1:8000";

let gaugeChart = null;
let componentsChart = null;

function getRiskBand(score) {
  if (score >= 780) return { band: "Very Low Risk", note: "Excellent profile." };
  if (score >= 720) return { band: "Low Risk", note: "Strong and stable profile." };
  if (score >= 660) return { band: "Moderate Risk", note: "Generally good, with a few watch points." };
  if (score >= 600) return { band: "High Risk", note: "Several risk factors present." };
  return { band: "Very High Risk", note: "Profile is considered risky." };
}

async function getAdvancedScore(event) {
  event.preventDefault();

  // ---------- STATIC FEATURES ----------
  const static_features = {
    age: Number(document.getElementById("age").value),
    income: Number(document.getElementById("income").value),
    employment_years: Number(
      document.getElementById("employment_years").value
    ),
    existing_loans: Number(document.getElementById("existing_loans").value),
  };

  // ---------- COMMON MAN INPUTS ----------
  const creditLimit = Number(document.getElementById("credit_limit").value);
  const amountSpent = Number(document.getElementById("amount_spent").value);
  const paymentsDue = Number(document.getElementById("payments_due").value);
  const paymentsOnTime = Number(
    document.getElementById("payments_on_time").value
  );
  const latePayments30d = Number(
    document.getElementById("late_payments_30d").value
  );
  const avgTxnAmount = Number(
    document.getElementById("avg_txn_amount_30d").value
  );

  // ---------- CONVERT TO MODEL FEATURES ----------
  let utilization_rate = 0.0;
  if (creditLimit > 0) {
    utilization_rate = amountSpent / creditLimit;
  }
  utilization_rate = Math.max(0, Math.min(utilization_rate, 2)); // clamp

  let on_time_payment_ratio = 1.0;
  if (paymentsDue > 0) {
    on_time_payment_ratio = paymentsOnTime / paymentsDue;
  }
  on_time_payment_ratio = Math.max(0, Math.min(on_time_payment_ratio, 1));

  const recent_delinquencies_30d = latePayments30d;
  const avg_txn_amount_30d = avgTxnAmount;

  const behavior_features = {
    utilization_rate,
    on_time_payment_ratio,
    recent_delinquencies_30d,
    avg_txn_amount_30d,
  };

  const statusEl = document.getElementById("status");
  const scoreEl = document.getElementById("score-value");
  const explList = document.getElementById("explanation-list");
  const suggList = document.getElementById("suggestion-list");

  statusEl.textContent = "Scoring...";
  scoreEl.textContent = "—";
  explList.innerHTML = "";
  suggList.innerHTML = "";

  try {
    const res = await fetch(`${API_BASE}/score/advanced`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ static_features, behavior_features }),
    });

    const data = await res.json();

    if (!res.ok || data.status === "error") {
      statusEl.textContent =
        "Error: " + (data.detail || data.message || "Unknown error");
      return;
    }

    const result = data.result;
    const score = result.credit_score;
    const { base_score, behavior_score, anomaly_score } = result.components;
    const explanation = result.explanation || {};

    // update text
    scoreEl.textContent = score;
    statusEl.textContent = "Score generated successfully.";

    // update charts
    updateGauge(score);
    updateComponents(base_score, behavior_score, anomaly_score);
    updateExplanation(score, explanation);
    updateSuggestions(behavior_features, explanation, score);
  } catch (err) {
    console.error(err);
    statusEl.textContent = "Network error. Is backend running?";
  }
}

function updateGauge(score) {
  const minScore = 300;
  const maxScore = 900;
  const safeScore = Math.min(Math.max(score, minScore), maxScore);
  const filled = safeScore - minScore;
  const remaining = maxScore - safeScore;

  const ctx = document.getElementById("gaugeChart").getContext("2d");

  if (gaugeChart) {
    gaugeChart.data.datasets[0].data = [filled, remaining];
    gaugeChart.update();
    return;
  }

  gaugeChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Score", "Remaining"],
      datasets: [
        {
          data: [filled, remaining],
        },
      ],
    },
    options: {
      cutout: "70%",
      plugins: {
        legend: { display: false },
      },
    },
  });
}

function updateComponents(base, behavior, anomaly) {
  const ctx = document.getElementById("componentsChart").getContext("2d");

  if (componentsChart) {
    componentsChart.data.datasets[0].data = [base, behavior, anomaly];
    componentsChart.update();
    return;
  }

  componentsChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["Base", "Behavior", "Anomaly"],
      datasets: [
        {
          data: [base, behavior, anomaly],
        },
      ],
    },
    options: {
      plugins: {
        legend: { display: false },
      },
      scales: {
        y: {
          min: 300,
          max: 900,
        },
      },
    },
  });
}

function updateExplanation(score, explanation) {
  const explList = document.getElementById("explanation-list");
  explList.innerHTML = "";

  const { band, note } = getRiskBand(score);

  const overallLi = document.createElement("li");
  overallLi.className = "neutral";
  overallLi.textContent = `Overall risk level: ${band} (score ${score}). ${note}`;
  explList.appendChild(overallLi);

  const behavior = explanation.behavior || {};
  const contribs = behavior.feature_contributions || {};

  const featureLabels = {
    utilization_rate: "How much of your credit limit you used",
    on_time_payment_ratio: "How often you pay bills on time",
    recent_delinquencies_30d: "Bills/EMIs very late (30+ days)",
    avg_txn_amount_30d: "Average transaction size",
  };

  Object.entries(contribs).forEach(([key, delta]) => {
    const li = document.createElement("li");
    let impactClass = "neutral";
    let impactWord = "neutral for your score";

    if (delta > 0) {
      impactClass = "positive";
      impactWord = "helping your score";
    } else if (delta < 0) {
      impactClass = "negative";
      impactWord = "hurting your score";
    }

    li.className = impactClass;
    const label = featureLabels[key] || key;
    li.textContent = `${label} is ${impactWord} (impact ${delta >= 0 ? "+" : ""}${delta}).`;
    explList.appendChild(li);
  });

  const anomaly = explanation.anomaly || {};
  if (anomaly.is_anomalous === true) {
    const li = document.createElement("li");
    li.className = "negative";
    li.textContent =
      "Recent behavior looks unusual compared to typical patterns, so the anomaly engine reduced your score slightly.";
    explList.appendChild(li);
  } else if (anomaly.is_anomalous === false) {
    const li = document.createElement("li");
    li.className = "positive";
    li.textContent =
      "Behavior pattern looks normal; no anomaly penalty applied to your score.";
    explList.appendChild(li);
  }
}

function updateSuggestions(behavior_features, explanation, score) {
  const suggList = document.getElementById("suggestion-list");
  suggList.innerHTML = "";

  const {
    utilization_rate,
    on_time_payment_ratio,
    recent_delinquencies_30d,
    avg_txn_amount_30d,
  } = behavior_features;

  const anomaly = explanation.anomaly || {};
  const suggestions = [];

  // Utilization suggestions
  if (utilization_rate > 0.8) {
    suggestions.push({
      cls: "negative",
      text:
        "Your card/loan usage is very high. Try to bring your spending down or increase your total credit limit so that usage is below 40% of your limit.",
    });
  } else if (utilization_rate > 0.5) {
    suggestions.push({
      cls: "negative",
      text:
        "You are using more than half of your available credit. If possible, keep usage closer to 30–40% to improve your score.",
    });
  } else {
    suggestions.push({
      cls: "positive",
      text:
        "Your credit usage is at a healthy level. Keep using less than 40% of your total limit.",
    });
  }

  // On-time payment suggestions
  if (on_time_payment_ratio < 0.7) {
    suggestions.push({
      cls: "negative",
      text:
        "Many of your bills/EMIs are late. Turn on auto-pay or reminders so that at least 90% of your payments are on time.",
    });
  } else if (on_time_payment_ratio < 0.95) {
    suggestions.push({
      cls: "neutral",
      text:
        "Most payments are on time, but a few are late. Try to pay all EMIs before the due date to push your score higher.",
    });
  } else {
    suggestions.push({
      cls: "positive",
      text:
        "Excellent payment discipline. Keep paying all EMIs and bills on time.",
    });
  }

  // Delinquency suggestions
  if (recent_delinquencies_30d > 0) {
    suggestions.push({
      cls: "negative",
      text:
        "You have EMIs/bills that were more than 30 days late. Avoid any serious delays for the next 6–12 months to recover your score.",
    });
  }

  // Anomaly suggestions
  if (anomaly.is_anomalous === true) {
    suggestions.push({
      cls: "neutral",
      text:
        "Your recent spending pattern looks unusual. Try to keep your monthly spending and repayment patterns stable.",
    });
  }

  // If no strong negatives, give a generic encouragement
  if (suggestions.length === 0) {
    suggestions.push({
      cls: "positive",
      text:
        "You are already managing credit well. Continue the same habits to slowly push your score higher.",
    });
  }

  suggestions.forEach((s) => {
    const li = document.createElement("li");
    li.className = s.cls;
    li.textContent = s.text;
    suggList.appendChild(li);
  });
}

// attach form handler
document
  .getElementById("score-form")
  .addEventListener("submit", getAdvancedScore);
