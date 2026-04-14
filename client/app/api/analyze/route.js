/**
 * POST /api/analyze
 *
 * Forwards the analyzer request to the FastAPI backend and returns the
 * full analysis payload (summary, retrieval scores, optional model
 * prediction, similar CVEs).
 *
 * The backend URL is taken from `API_BASE_URL` (server-side env var) and
 * defaults to `http://127.0.0.1:8000`.
 */

export const dynamic = "force-dynamic";

const API_BASE_URL = process.env.API_BASE_URL || "http://127.0.0.1:8000";

export async function POST(request) {
  let body;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  const text = (body?.text || body?.description || "").trim();
  if (!text) {
    return Response.json({ error: "Text is required" }, { status: 400 });
  }
  if (text.length < 10) {
    return Response.json(
      { error: "Description must be at least 10 characters." },
      { status: 400 }
    );
  }

  try {
    const upstream = await fetch(`${API_BASE_URL}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        description: text,
        cve_id: body?.cve_id ?? null,
      }),
      cache: "no-store",
    });

    const payload = await upstream.json().catch(() => null);

    if (!upstream.ok) {
      return Response.json(
        {
          error: payload?.detail || payload?.error || "Inference backend error",
          status: upstream.status,
        },
        { status: upstream.status }
      );
    }

    return Response.json(payload);
  } catch (err) {
    return Response.json(
      {
        error: `Cannot reach inference backend at ${API_BASE_URL}. Start it with 'python main.py --mode serve'.`,
        detail: String(err?.message || err),
      },
      { status: 502 }
    );
  }
}
