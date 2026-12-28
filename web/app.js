const byId = (id) => document.getElementById(id);
const form = byId("repair-form");
const number = (value, digits = 1) => Number(value).toLocaleString("ru-RU", {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});
const fields = {
  train_id: "Номер состава", repair_type: "Вид ремонта", series: "Серия состава", start_date: "Дата начала",
  mileage_km: "Пробег", age_years: "Возраст", days_since_repair: "Дней после ремонта", car_count: "Количество вагонов"
};

async function request(url, options = {}) {
  let response;
  try { response = await fetch(url, options); }
  catch { throw new Error("Нет соединения с приложением. Проверьте, запущен ли python web_app.py."); }
  if (!response.ok) {
    let data;
    try { data = await response.json(); } catch { data = {}; }
    if (Array.isArray(data.detail)) {
      const invalid = [...new Set(data.detail.map((e) => fields[e.loc?.[1]] || "Данные заявки"))];
      throw new Error("Проверьте поля: " + invalid.join(", ") + ".");
    }
    throw new Error(typeof data.detail === "string" ? data.detail : "Не удалось выполнить расчёт.");
  }
  return response.json();
}

function message(id, text, error = false) {
  const element = byId(id);
  element.textContent = text;
  element.classList.toggle("error", error);
  element.hidden = !text;
}

function formatDate(value) {
  // Даты расписания локальные; не переводим их в другой часовой пояс браузера.
  const [day, time] = value.split("T");
  return day.split("-").reverse().join(".") + " " + time.slice(0, 5);
}

async function initialize() {
  try {
    const data = await request("/jobs");
    if (data.jobs.length) {
      for (const [key, value] of Object.entries(data.jobs[0])) {
        if (form.elements.namedItem(key)) form.elements.namedItem(key).value =
          key === "age_years" ? Number(value).toFixed(2) : value;
      }
    }
    const info = await request("/model-info");
    byId("model-status").textContent = "Модель готова. MAE на Test: " + number(info.test_mae_hours, 2) +
      " ч; RMSE: " + number(info.test_rmse_hours, 2) + " ч.";
    byId("interval-label").textContent = "Диапазон длительности (покрытие " + number(info.coverage * 100, 0) + "%)";
    byId("risk-label").textContent = "Оценка риска ошибки больше " + number(info.risk_threshold_hours, 0) + " ч";
    byId("predict-button").disabled = false;
    byId("schedule-button").disabled = false;
    byId("analysis-button").disabled = false;
  } catch (error) { message("model-status", error.message, true); }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = byId("predict-button");
  button.disabled = true;
  byId("prediction").hidden = true;
  message("predict-message", "Выполняется расчёт…");
  const payload = Object.fromEntries(new FormData(form));
  for (const key of ["mileage_km", "age_years", "days_since_repair", "car_count"]) payload[key] = Number(payload[key]);
  try {
    const result = await request("/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
    byId("result-title").textContent = result.train_id + " · " + result.repair_type;
    byId("result-hours").textContent = number(result.predicted_hours) + " ч";
    byId("result-interval").textContent = number(result.lower_hours) + "–" + number(result.upper_hours) + " ч";
    byId("result-risk").textContent = number(result.risk_exceed_threshold * 100) + "%";
    byId("prediction").hidden = false;
    message("predict-message", "");
  } catch (error) { message("predict-message", error.message, true); }
  finally { button.disabled = false; }
});

byId("schedule-button").addEventListener("click", async () => {
  const button = byId("schedule-button");
  button.disabled = true;
  byId("schedule-result").hidden = true;
  message("schedule-message", "Выполняется расчёт…");
  try {
    const result = await request("/schedule", {method: "POST"});
    byId("schedule-rows").replaceChildren();
    for (const job of result.jobs) {
      const row = document.createElement("tr");
      const values = [job.train_id, job.repair_type, number(job.predicted_hours),
        number(job.lower_hours) + "–" + number(job.upper_hours), number(job.risk_exceed_threshold * 100) + "%",
        job.position, formatDate(job.start), formatDate(job.end)];
      for (const value of values) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      byId("schedule-rows").append(row);
    }
    byId("schedule-result").hidden = false;
    message("schedule-message", "");
  } catch (error) { message("schedule-message", error.message, true); }
  finally { button.disabled = false; }
});

initialize();

function appendCells(body, values) {
  const row = document.createElement("tr");
  for (const value of values) {
    const cell = document.createElement("td");
    cell.textContent = value;
    row.append(cell);
  }
  body.append(row);
  return row;
}

function showCase(item) {
  byId("case-title").textContent = item.train_id + " · " + item.repair_type + " · " + item.date.split("-").reverse().join(".");
  byId("case-features").textContent = item.series + "; пробег " + number(item.mileage_km, 0) + " км; возраст " +
    number(item.age_years, 2) + " лет; дней после ремонта: " + item.days_since_repair + "; вагонов: " + item.car_count + ".";
  byId("case-comment").textContent = item.comment;
  byId("case-interval").textContent = "Прогноз " + number(item.predicted_hours) + " ч; факт " + number(item.actual_hours) +
    " ч; диапазон " + number(item.lower_hours) + "–" + number(item.upper_hours) + " ч.";
  const contributions = [...item.shap.contributions].sort((a, b) => Math.abs(b.hours) - Math.abs(a.hours));
  const maximum = Math.max(...contributions.map((value) => Math.abs(value.hours)), 1);
  const total = contributions.reduce((sum, value) => sum + value.hours, 0);
  byId("case-shap-base").textContent = "Базовое значение " + number(item.shap.base_hours, 2) + " ч + сумма вкладов (" +
    number(total, 2) + " ч) = прогноз " + number(item.predicted_hours, 2) + " ч. Отдельные значения округлены.";
  byId("case-shap").replaceChildren();
  for (const value of contributions) {
    const row = document.createElement("div");
    row.className = "shap-row";
    const label = document.createElement("span");
    label.textContent = value.feature;
    const track = document.createElement("span");
    track.className = "shap-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = "shap-bar " + (value.hours < 0 ? "negative" : "positive");
    bar.style.width = (Math.abs(value.hours) / maximum * 50) + "%";
    track.append(bar);
    const amount = document.createElement("span");
    amount.textContent = (value.hours >= 0 ? "+" : "") + number(value.hours, 2) + " ч";
    row.append(label, track, amount);
    byId("case-shap").append(row);
  }
}

byId("analysis-button").addEventListener("click", async () => {
  const button = byId("analysis-button");
  button.disabled = true;
  message("analysis-message", "Готовится анализ Test и влияние признаков. Первый расчёт может занять несколько секунд…");
  try {
    const result = await request("/analysis");
    const overall = result.overall;
    byId("analysis-overall").textContent = "Test: " + overall.count + " ремонтов; MAE " + number(overall.mae, 2) +
      " ч; RMSE " + number(overall.rmse, 2) + " ч. Ошибка больше " + number(result.risk_threshold_hours, 0) +
      " ч: " + result.threshold_exceeded_count + " из " + overall.count + ".";
    for (const [id, file] of [["actual-chart", "actual_predicted.png"], ["group-chart", "errors_by_repair.png"], ["shap-chart", "shap_global.png"]]) {
      byId(id).src = "/analysis/files/" + file + "?v=" + result.fingerprint;
    }
    byId("analysis-groups").replaceChildren();
    for (const group of result.groups) appendCells(byId("analysis-groups"), [group.repair_type, group.count, number(group.mae, 2), number(group.rmse, 2)]);
    byId("analysis-summary").textContent = result.summary;
    byId("analysis-cases").replaceChildren();
    for (const item of result.cases) {
      const row = appendCells(byId("analysis-cases"), [item.train_id, item.date.split("-").reverse().join("."), item.repair_type,
        number(item.actual_hours), number(item.predicted_hours), number(item.absolute_error), number(item.relative_error_percent),
        item.signed_error < 0 ? "Занижение" : "Завышение"]);
      const cell = document.createElement("td");
      const detail = document.createElement("button");
      detail.type = "button";
      detail.textContent = "Разобрать";
      detail.setAttribute("aria-label", "Разобрать " + item.train_id + " от " + item.date);
      detail.addEventListener("click", () => {
        showCase(item);
        byId("case-detail").scrollIntoView({behavior: "smooth", block: "start"});
      });
      cell.append(detail);
      row.append(cell);
    }
    showCase(result.cases[0]);
    byId("shap-method").textContent = "Средний модуль вклада в часах по " + result.shap.global_count +
      " случайным ремонтам Test. Базовое значение и вклады рассчитаны с фоном из " + result.shap.background_count +
      " ремонтов Train. Все 128 комбинаций семи групп признаков учтены; календарная пара sin/cos месяца заменяется вместе. " +
      "Результат зависит от выбранного фона; он описывает модель, а не причинную связь.";
    byId("analysis-result").hidden = false;
    message("analysis-message", "");
    button.textContent = "Обновить анализ";
  } catch (error) { message("analysis-message", error.message, true); }
  finally { button.disabled = false; }
});
