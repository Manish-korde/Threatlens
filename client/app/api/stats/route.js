/**
 * GET /api/stats
 *
 * Proxies dataset aggregates from the FastAPI backend so the dashboard can
 * render real charts over the loaded NVD CVE corpus.
 */

export const dynamic = "force-dynamic";

const API_BASE_URL = process.env.API_BASE_URL || "http://127.0.0.1:8000";

export async function GET() {
  try {
    const upstream = await fetch(`${API_BASE_URL}/stats`, {
      cache: "no-store",
    });

    const payload = await upstream.json().catch(() => null);
    if (!upstream.ok) {
      return Response.json(
        {
          error: payload?.detail || payload?.error || "Stats backend error",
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
