const API_BASE = window.location.origin.startsWith("http")
  ? window.location.origin
  : "http://127.0.0.1:5000";

const charts = {};
let latestPayload = null;
let vehicleMode = "type"; // "type" | "condition"
let orderMode = "order"; // "order" | "multiple"

const FILTER_IDS = [
  { id: "filter-city", param: "city", key: "cities", defaultLabel: "All Zones" },
  { id: "filter-hub", param: "city_hub", key: "city_hubs", defaultLabel: "All Hubs" },
  { id: "filter-weather", param: "weather", key: "weather_conditions", defaultLabel: "All Weather" },
  { id: "filter-traffic", param: "traffic", key: "road_traffic_density", defaultLabel: "All Traffic" },
  { id: "filter-vehicle", param: "vehicle", key: "type_of_vehicle", defaultLabel: "All Vehicles" },
  { id: "filter-order", param: "order_type", key: "type_of_order", defaultLabel: "All Orders" },
  { id: "filter-festival", param: "festival", key: "festival", defaultLabel: "All Days" },
];

function renderOrUpdateChart(canvasId, config) {
  const ctx = document.getElementById(canvasId).getContext("2d");
  if (charts[canvasId]) {
    charts[canvasId].destroy();
  }
  charts[canvasId] = new Chart(ctx, config);
}

function updateKPIs(kpis) {
  const pct = kpis.total_dataset_records
    ? ((kpis.total_deliveries / kpis.total_dataset_records) * 100).toFixed(1)
    : "0.0";
  document.getElementById("kpi-total").textContent = kpis.total_deliveries.toLocaleString();
  document.getElementById("kpi-share").textContent = `${pct}% of ${kpis.total_dataset_records.toLocaleString()} orders`;

  document.getElementById("kpi-avg-time").textContent = `${kpis.avg_delivery_time} min`;
  document.getElementById("kpi-median-time").textContent = `Median: ${kpis.median_delivery_time} min`;

  document.getElementById("kpi-rating").textContent = `${kpis.avg_rating} / 5.0`;
  document.getElementById("kpi-distance").textContent = `Avg Distance: ${kpis.avg_distance_km} km`;

  document.getElementById("kpi-fast-sla").textContent = `${kpis.fast_sla_pct}%`;
  document.getElementById("kpi-slow-sla").textContent = `Slow (>30 min): ${kpis.slow_sla_pct}%`;
}

function renderAllCharts(data) {
  latestPayload = data;

  // 1. City Zone Performance
  renderOrUpdateChart("cityChart", {
    type: "bar",
    data: {
      labels: data.city_performance.labels,
      datasets: [
        {
          label: "Avg Delivery Time (min)",
          data: data.city_performance.avg_time,
          backgroundColor: ["#dc2626", "#1d4ed8", "#0d9488"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "Minutes" } } },
    },
  });

  // 2. City Hub Performance
  renderOrUpdateChart("cityHubChart", {
    type: "bar",
    data: {
      labels: data.city_hub_performance.labels,
      datasets: [
        {
          label: "Avg Time (min)",
          data: data.city_hub_performance.avg_time,
          backgroundColor: "#2563eb",
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, title: { display: true, text: "Minutes" } } },
    },
  });

  // 3. Weather Impact
  renderOrUpdateChart("weatherChart", {
    type: "bar",
    data: {
      labels: data.weather_impact.labels,
      datasets: [
        {
          label: "Avg Time (min)",
          data: data.weather_impact.avg_time,
          backgroundColor: ["#475569", "#64748b", "#0284c7", "#d97706", "#0d9488", "#eab308"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "Minutes" } } },
    },
  });

  // 4. Traffic Impact (Combined Bar + Line for Order Count)
  renderOrUpdateChart("trafficChart", {
    type: "bar",
    data: {
      labels: data.traffic_impact.labels,
      datasets: [
        {
          label: "Avg Time (min)",
          data: data.traffic_impact.avg_time,
          backgroundColor: ["#dc2626", "#f97316", "#eab308", "#10b981"],
          borderRadius: 6,
          yAxisID: "y",
        },
        {
          label: "Order Count",
          data: data.traffic_impact.counts,
          type: "line",
          borderColor: "#1e293b",
          backgroundColor: "#1e293b",
          tension: 0.3,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, position: "left", title: { display: true, text: "Minutes" } },
        y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Orders" } },
      },
    },
  });

  // 5. Vehicle Performance (toggleable)
  renderVehicleChart();

  // 6. Order Type / Batching (toggleable)
  renderOrderChart();

  // 7. Delivery Time Distribution
  renderOrUpdateChart("distributionChart", {
    type: "bar",
    data: {
      labels: data.delivery_time_distribution.labels,
      datasets: [
        {
          label: "Order Volume",
          data: data.delivery_time_distribution.counts,
          backgroundColor: "#0284c7",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "Number of Deliveries" } },
        x: { title: { display: true, text: "Delivery Time Bucket" } },
      },
    },
  });
}

function renderVehicleChart() {
  if (!latestPayload) return;
  const dataset =
    vehicleMode === "type"
      ? latestPayload.vehicle_performance
      : latestPayload.vehicle_condition;

  renderOrUpdateChart("vehicleChart", {
    type: "bar",
    data: {
      labels: dataset.labels,
      datasets: [
        {
          label: "Avg Time (min)",
          data: dataset.avg_time,
          backgroundColor: ["#0d9488", "#0284c7", "#6366f1", "#f59e0b"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "Minutes" } } },
    },
  });
}

function renderOrderChart() {
  if (!latestPayload) return;
  const isOrder = orderMode === "order";
  const src = isOrder ? latestPayload.order_type_analysis : latestPayload.multiple_deliveries;

  renderOrUpdateChart("orderChart", {
    type: isOrder ? "bar" : "line",
    data: {
      labels: isOrder ? src.labels : src.labels.map((l) => `${l} Batched`),
      datasets: [
        {
          label: "Avg Time (min)",
          data: src.avg_time,
          backgroundColor: isOrder ? ["#2563eb", "#0d9488", "#d97706", "#7c3aed"] : "rgba(220, 38, 38, 0.15)",
          borderColor: "#dc2626",
          fill: !isOrder,
          tension: 0.25,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "Minutes" } } },
    },
  });
}

function renderTable(records) {
  const tbody = document.getElementById("records-table-body");
  if (!records.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="empty-msg">No delivery records match these filters.</td></tr>';
    return;
  }

  tbody.innerHTML = records
    .map(
      (r) => `
      <tr>
        <td>${r.order_id}</td>
        <td>${r.city}</td>
        <td>${r.city_hub}</td>
        <td>${r.weather_conditions}</td>
        <td>${r.road_traffic_density}</td>
        <td>${r.type_of_vehicle}</td>
        <td>${r.type_of_order}</td>
        <td>${r.delivery_person_ratings}</td>
        <td>${r.delivery_distance_km}</td>
        <td>${r.multiple_deliveries}</td>
        <td><strong>${r.time_taken_min}</strong></td>
      </tr>`
    )
    .join("");
}

async function populateFilters() {
  const res = await fetch(`${API_BASE}/api/filters`);
  const options = await res.json();
  FILTER_IDS.forEach(({ id, key, defaultLabel }) => {
    const sel = document.getElementById(id);
    sel.innerHTML = `<option value="all">${defaultLabel}</option>`;
    (options[key] || []).forEach((val) => {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = val;
      sel.appendChild(opt);
    });
  });
}

async function fetchDashboardData() {
  const params = new URLSearchParams();
  FILTER_IDS.forEach(({ id, param }) => {
    const val = document.getElementById(id).value;
    if (val && val !== "all") params.set(param, val);
  });

  const statusText = document.getElementById("api-status-text");
  try {
    const res = await fetch(`${API_BASE}/api/dashboard?${params.toString()}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    updateKPIs(data.kpis);
    renderAllCharts(data);
    renderTable(data.sample_records);
    statusText.textContent = "Flask API Connected";
  } catch (err) {
    statusText.textContent = "API Connection Error";
    console.error("Dashboard load error:", err);
  }
}

function setupEventListeners() {
  FILTER_IDS.forEach(({ id }) => {
    document.getElementById(id).addEventListener("change", fetchDashboardData);
  });

  document.getElementById("reset-filters-btn").addEventListener("click", () => {
    FILTER_IDS.forEach(({ id }) => {
      document.getElementById(id).value = "all";
    });
    fetchDashboardData();
  });

  document.getElementById("toggle-vehicle-type").addEventListener("click", (e) => {
    vehicleMode = "type";
    e.target.classList.add("active");
    document.getElementById("toggle-vehicle-cond").classList.remove("active");
    renderVehicleChart();
  });

  document.getElementById("toggle-vehicle-cond").addEventListener("click", (e) => {
    vehicleMode = "condition";
    e.target.classList.add("active");
    document.getElementById("toggle-vehicle-type").classList.remove("active");
    renderVehicleChart();
  });

  document.getElementById("toggle-order-type").addEventListener("click", (e) => {
    orderMode = "order";
    e.target.classList.add("active");
    document.getElementById("toggle-multi-deliv").classList.remove("active");
    renderOrderChart();
  });

  document.getElementById("toggle-multi-deliv").addEventListener("click", (e) => {
    orderMode = "multiple";
    e.target.classList.add("active");
    document.getElementById("toggle-order-type").classList.remove("active");
    renderOrderChart();
  });

  document.getElementById("menu-toggle").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
      document.querySelectorAll(".nav-link").forEach((n) => n.classList.remove("active"));
      link.classList.add("active");
      document.getElementById("sidebar").classList.remove("open");
    });
  });
}

async function initDashboard() {
  setupEventListeners();
  await populateFilters();
  await fetchDashboardData();
}

document.addEventListener("DOMContentLoaded", initDashboard);
