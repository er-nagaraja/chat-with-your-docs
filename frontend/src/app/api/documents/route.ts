import { NextResponse } from 'next/server';
import {
  buildForwardedHeaders,
  copyUpstreamResponseHeaders,
  getBackendUrl,
} from '@/lib/backend';

export async function GET(request: Request) {
  return (await import('@/lib/backend')).proxyBackendJson('/api/documents', request, {
    method: 'GET',
  });
}

export async function POST(request: Request) {
  const targetUrl = `${getBackendUrl()}/api/documents`;
  try {
    const incomingFormData = await request.formData();
    const outgoingFormData = new FormData();

    for (const [key, value] of incomingFormData.entries()) {
      outgoingFormData.append(key, value);
    }

    const upstream = await fetch(targetUrl, {
      method: 'POST',
      headers: buildForwardedHeaders(request),
      body: outgoingFormData,
      cache: 'no-store',
    });

    const responseHeaders = new Headers();
    copyUpstreamResponseHeaders(upstream, responseHeaders);
    if (!responseHeaders.has('content-type')) {
      responseHeaders.set('content-type', 'application/json');
    }

    const text = await upstream.text();
    return new Response(text, {
      status: upstream.status,
      headers: responseHeaders,
    });
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'Upload failed';
    return NextResponse.json(
      {
        error: `Backend is unreachable (${getBackendUrl()}). Start the backend service to upload documents.`,
        detail,
      },
      { status: 503 }
    );
  }
}
