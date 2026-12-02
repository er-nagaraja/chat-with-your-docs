import { proxyBackendJson } from '@/lib/backend';

export async function GET(
  request: Request,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  return proxyBackendJson(
    `/api/conversations/${encodeURIComponent(id)}`,
    request,
    { method: 'GET' }
  );
}

export async function DELETE(
  request: Request,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  return proxyBackendJson(
    `/api/conversations/${encodeURIComponent(id)}`,
    request,
    { method: 'DELETE' }
  );
}
