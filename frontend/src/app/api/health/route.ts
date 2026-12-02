import { NextResponse } from 'next/server';
import { getBackendUrl } from '@/lib/backend';

export async function GET() {
  const backendUrl = getBackendUrl();

  try {
    const res = await fetch(`${backendUrl}/health`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(3000),
    });

    if (!res.ok) {
      return NextResponse.json({
        frontend: 'ok',
        backend: {
          connected: false,
          detail: `Backend returned HTTP ${res.status}`,
        },
      });
    }

    const data = (await res.json()) as {
      status?: string;
      model?: string;
      llm?: { modelLabel?: string };
      mlflow?: { enabled?: boolean; uiUrl?: string; prompt?: string };
    };

    return NextResponse.json({
      frontend: 'ok',
      backend: {
        connected: true,
        modelLabel: data.llm?.modelLabel || data.model || 'Backend Connected',
      },
      mlflow: data.mlflow ?? null,
    });
  } catch {
    return NextResponse.json({
      frontend: 'ok',
      backend: {
        connected: false,
        detail: `Waiting for backend at ${backendUrl}`,
      },
    });
  }
}
