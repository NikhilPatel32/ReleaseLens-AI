const API_URL = (
  import.meta.env.VITE_API_URL ||
  "http://localhost:8000"
).replace(/\/$/, "");

export async function askQuestion({
  query,
  mode = "hybrid",
  versionAware = true,
  topK = 4,
}) {
  const controller = new AbortController();

  const timeout = setTimeout(
    () => controller.abort(),
    120000
  );

  try {
    const response = await fetch(`${API_URL}/api/ask`, {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
      },

      signal: controller.signal,

      body: JSON.stringify({
        query,
        product: "payment-api",
        mode,
        version_aware: versionAware,
        top_k: topK,
      }),
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const detail = data?.detail;

      throw new Error(
        typeof detail === "string"
          ? detail
          : `Request failed (${response.status})`
      );
    }

    if (!data) {
      throw new Error("Invalid server response");
    }

    return data;

  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("The request timed out. Please try again.");
    }

    throw error;

  } finally {
    clearTimeout(timeout);
  }
}