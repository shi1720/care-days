"use strict";

const model = window.CARE_DAYS_MODEL;
const get = id => document.getElementById(id);
const funds = new Intl.NumberFormat("en-MY", {
  style: "currency", currency: "MYR", minimumFractionDigits: 2,
});
const days = new Intl.NumberFormat("en-MY", { maximumFractionDigits: 1 });
const money = cents => funds.format(cents / 100);
const rangeCut = value => Math.min(model.horizon, Math.max(0, value));
let pledges = [];
let plan;

function predict({ species, age, intakeType, condition, month }) {
  const angle = month / 12 * 2 * Math.PI;
  const features = [
    age, Number(species === "Cat"),
    ...model.types.map(type => Number(type === intakeType)),
    ...model.conditions.map(type => Number(type === condition)),
    Math.cos(angle), Math.sin(angle),
  ].map(Math.fround);
  const values = model.trees.map(tree => {
    let node = tree[0];
    while (node[0] >= 0) {
      const [feature, threshold, left, right] = node;
      node = tree[features[feature] <= threshold ? left : right];
    }
    return node[4];
  });
  return rangeCut(values.reduce((sum, value) => sum + value, 0) / values.length + model.offsetDays);
}

function renderPledges() {
  const received = pledges.reduce((sum, pledge) => sum + pledge, 0);
  const remainder = plan.total - received;
  get("raised").textContent = money(received) + " simulated";
  get("remaining").textContent = remainder >= 0
    ? money(remainder) + " remaining" : money(-remainder) + " above goal";
  get("progress").max = Math.max(1, plan.total);
  get("progress").value = Math.min(plan.total, received);
  get("pledge-count").textContent = pledges.length + (pledges.length === 1 ? " pledge" : " pledges");
  get("clear").disabled = !pledges.length;
}

function updatePlan() {
  const profile = {
    species: get("species").value,
    age: get("age").valueAsNumber,
    intakeType: get("intake-type").value,
    condition: get("condition").value,
    month: get("month").selectedIndex,
  };
  const daily = Math.round(100 * get("daily").valueAsNumber);
  const initial = Math.round(100 * get("one-time").valueAsNumber);
  const perAnimal = predict(profile);
  const careDays = Math.round(perAnimal * 10) / 10;
  const variable = Math.round(careDays * daily);
  const fixed = initial;
  const interval = [rangeCut(perAnimal - model.radiusDays), rangeCut(perAnimal + model.radiusDays)];
  plan = { ...profile, careDays, perAnimal, interval, variable, fixed, total: variable + fixed };
  get("goal").textContent = money(plan.total);
  get("days").textContent = days.format(careDays);
  get("variable").textContent = money(variable);
  get("fixed").textContent = money(fixed);
  get("range").textContent = "Planning range per animal based on Austin data: "
    + days.format(interval[0]) + "–" + days.format(interval[1]) + " days of the first 30.";
  renderPledges();
}

function campaignBrief() {
  const text = [
    "Care Days campaign brief",
    "",
    "Planning scenario only. No payment has been taken.",
    "Intake profile: one " + plan.species.toLowerCase() + ", " + plan.intakeType.toLowerCase() + " intake.",
    "Modeled care days in the first 30 days: " + days.format(plan.careDays),
    "Daily care total: " + money(plan.variable),
    "One-time costs: " + money(plan.fixed),
    "Proposed campaign goal: " + money(plan.total),
    "",
    "The model uses City of Austin shelter intake and exit records. The estimate is a planning proxy.",
    "No validation for Malaysian shelter outcomes or donation conversion has been completed.",
    "Costs are supplied by the shelter. A production campaign would need an authorized beneficiary and payment provider.",
  ].join("\n");
  const target = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const link = document.createElement("a");
  link.href = target;
  link.download = "care-days-campaign.txt";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(target), 1000);
  get("status").textContent = "Campaign brief ready.";
}

get("intake").addEventListener("submit", event => {
  event.preventDefault();
  updatePlan();
  get("status").textContent = "Care plan updated.";
});
get("pledge-form").addEventListener("submit", event => {
  event.preventDefault();
  const cents = Math.round(100 * get("pledge-amount").valueAsNumber);
  if (!Number.isSafeInteger(cents) || cents < 100 || cents > 10_000_000) return;
  pledges.push(cents);
  renderPledges();
  get("status").textContent = "Simulated pledge added.";
});
get("clear").addEventListener("click", () => {
  pledges = [];
  renderPledges();
  get("status").textContent = "Simulated pledges cleared.";
});
get("save").addEventListener("click", campaignBrief);
updatePlan();
