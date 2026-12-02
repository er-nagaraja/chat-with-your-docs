import { proxyBackendJson } from '@/lib/backend';

export async function GET(request: Request) {
  return proxyBackendJson('/api/observability/summary', request, {
    method: 'GET',
  });
}
