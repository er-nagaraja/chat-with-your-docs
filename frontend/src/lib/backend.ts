import { NextResponse } from 'next/server';

export function getBackendUrl(): string {
  const raw =
    process.env.BACKEND_URL ||
    process.env.NEXT_PUBLIC_BACKEND_URL ||
    'http://localhost:8000';
  return raw.replace(/\/+$/, '');
}

export function buildForwardedHeaders(
  incomingRequest: Request,
  extra: Record<string, string> = {}
): Headers {
  const headers = new Headers(extra);
  const cookie = incomingRequest.headers.get('cookie');
  if (cookie) headers.set('cookie', cookie);
  const correlationId = incomingRequest.headers.get('x-correlation-id');
  if (correlationId) headers.set('x-correlation-id', correlationId);
  return headers;
}

export function copyUpstreamResponseHeaders(
  upstream: Response,
  target: Headers
): void {
  const contentType = upstream.headers.get('content-type');
  if (contentType) target.set('content-type', contentType);

  const correlationId = upstream.headers.get('x-correlation-id');
  if (correlationId) target.set('x-correlation-id', correlationId);

  const getSetCookie = (
    upstream.headers as Headers & { getSetCookie?: () => string[] }
  ).getSetCookie;
  if (typeof getSetCookie === 'function') {
    for (const cookie of getSetCookie.call(upstream.headers)) {
      target.append('set-cookie', cookie);
    }
  } else {
    const singleCookie = upstream.headers.get('set-cookie');
    if (singleCookie) target.set('set-cookie', singleCookie);
  }
}

export async function proxyBackendJson(
  path: string,
  incomingRequest: Request,
  init: RequestInit = {}
): Promise<Response> {
  const targetUrl = `${getBackendUrl()}${path}`;
  try {
    const headers = buildForwardedHeaders(incomingRequest);
    if (init.headers) {
      new Headers(init.headers).forEach((v, k) => headers.set(k, v));
    }

    const upstream = await fetch(targetUrl, {
      ...init,
      headers,
      cache: 'no-store',
    });

    const responseHeaders = new Headers();
    copyUpstreamResponseHeaders(upstream, responseHeaders);
    if (!responseHeaders.has('content-type')) {
      responseHeaders.set('content-type', 'application/json');
    }

    const bodyText = await upstream.text();
    return new Response(bodyText, {
      status: upstream.status,
      headers: responseHeaders,
    });
  } catch (error) {
    const reason =
      error instanceof Error ? error.message : 'Unable to reach backend service.';
    return NextResponse.json(
      {
        error: `Backend is unreachable (${getBackendUrl()}). Start the backend service to load documents and answers.`,
        detail: reason,
      },
      { status: 503 }
    );
  }
}
