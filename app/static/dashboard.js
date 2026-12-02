const form = document.querySelector("#prediction-form");
const submit = document.querySelector("#submit");
const errorMessage = document.querySelector("#form-error");
const waitValue = document.querySelector("#wait-value");
const waitContext = document.querySelector("#wait-context");

const sample = {
  department: "General",
  wing: "Annexe",
  patients_ahead: 12,
  doctors_on_duty: 4,
  arrival_hour: 11,
  avg_consult_min: 8,
  lab_tests_pending: 15,
  distance_km: 3.1,
};

function resetEstimate() {
  waitValue.textContent = "—";
  waitContext.textContent = "Your estimate will appear here.";
  errorMessage.hidden = true;
}

document.querySelector("#example").addEventListener("click", () => {
  for (const [field, value] of Object.entries(sample)) {
    form.elements.namedItem(field).value = value;
  }
  resetEstimate();
});

form.addEventListener("input", resetEstimate);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  resetEstimate();
  waitContext.textContent = "Calculating your estimate…";
  submit.disabled = true;
  const data = Object.fromEntries(new FormData(form));
  const fields = form.querySelectorAll('input[type="number"]');
  for (const field of fields) {
    data[field.name] = field.valueAsNumber;
  }

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (response.status === 422) {
      throw new Error("Check the visit details and try again.");
    }
    if (!response.ok) {
      throw new Error("The prediction service is unavailable. Try again in a moment.");
    }
    const { prediction } = await response.json();
    if (!Number.isFinite(prediction)) {
      throw new Error("The service did not return a wait time. Try again in a moment.");
    }
    const changed = Object.entries(data).some(([name, value]) => {
      const field = form.elements.namedItem(name);
      return (field.type === "number" ? field.valueAsNumber : field.value) !== value;
    });
    if (changed) return;
    waitValue.textContent = Math.round(prediction).toLocaleString();
    waitContext.textContent = data.department + " · " + data.wing;
    if (window.matchMedia("(max-width: 650px)").matches) {
      document.querySelector(".ticket").scrollIntoView({ block: "nearest" });
    }
  } catch (error) {
    resetEstimate();
    errorMessage.textContent = error instanceof TypeError
      ? "Could not reach the prediction service. Check the server and try again."
      : error.message;
    errorMessage.hidden = false;
  } finally {
    submit.disabled = false;
  }
});
