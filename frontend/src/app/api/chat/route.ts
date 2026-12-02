import { NextResponse } from 'next/server';
import {
  buildForwardedHeaders,
  copyUpstreamResponseHeaders,
  getBackendUrl,
} from '@/lib/backend';

export const maxDuration = 90;

export async function POST(request: Request) {
  const targetUrl = `${getBackendUrl()}/api/chat`;

  try {
    const bodyText = await request.text();
    const upstream = await fetch(targetUrl, {
      method: 'POST',
      headers: buildForwardedHeaders(request, {
        'content-type': 'application/json',
      }),
      body: bodyText,
      signal: request.signal,
      cache: 'no-store',
    });

    const responseHeaders = new Headers();
    copyUpstreamResponseHeaders(upstream, responseHeaders);

    const aiStreamHeader = upstream.headers.get('x-vercel-ai-ui-message-stream');
    if (aiStreamHeader) {
      responseHeaders.set('x-vercel-ai-ui-message-stream', aiStreamHeader);
    }

    const cacheControl = upstream.headers.get('cache-control');
    responseHeaders.set('cache-control', cacheControl || 'no-cache');

    return new Response(upstream.body, {
      status: upstream.status,
      headers: responseHeaders,
    });
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'Backend chat failed';
    return NextResponse.json(
      {
        error: `Backend is unreachable (${getBackendUrl()}). Start the backend service to chat with your documents.`,
        detail,
      },
      { status: 503 }
    );
  }
}
