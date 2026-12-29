/**
 * Calls that touch no evidence, and so carry no case reference.
 *
 * Kept apart from {@link ViflapClient}, which cannot be built without one.
 */

import { ApiRefusal, requestJson } from './request';
import type {
  AuditEntry,
  AuditVerification,
  Demonstration,
  HealthStatus,
  Session,
  SignIn,
} from './types';

export interface AuditFilter {
  actorId?: string;
  caseReference?: string;
  before?: number;
  limit?: number;
}

export class ServiceClient {
  constructor(
    private readonly baseUrl: string,
    private readonly token?: string,
    private readonly fetchImpl: typeof fetch = globalThis.fetch.bind(globalThis),
  ) {}

  private request<T>(path: string, init?: RequestInit): Promise<T> {
    return requestJson<T>(this.fetchImpl, `${this.baseUrl}${path}`, {
      ...init,
      headers: this.token ? { Authorization: `Bearer ${this.token}` } : {},
    });
  }

  health(): Promise<HealthStatus> {
    return this.request<HealthStatus>('/health');
  }

  /** The demonstration's sign-in choices, or null where there are none. */
  async demonstration(): Promise<Demonstration | null> {
    try {
      return await this.request<Demonstration>('/api/v1/demonstration');
    } catch (error) {
      if (error instanceof ApiRefusal && error.status === 404) return null;
      throw error;
    }
  }

  session(): Promise<Session> {
    return this.request<Session>('/api/v1/session');
  }

  signIn(identity: string): Promise<SignIn> {
    const params = new URLSearchParams({ identity });
    return this.request<SignIn>(`/api/v1/demonstration/sign-in?${params.toString()}`, {
      method: 'POST',
    });
  }

  audit(filter: AuditFilter): Promise<AuditEntry[]> {
    const params = new URLSearchParams({ limit: String(filter.limit ?? 50) });
    if (filter.actorId) params.set('actor_id', filter.actorId);
    if (filter.caseReference) params.set('case_reference', filter.caseReference);
    if (filter.before !== undefined) params.set('before', String(filter.before));
    return this.request<AuditEntry[]>(`/api/v1/audit?${params.toString()}`);
  }

  verifyAudit(): Promise<AuditVerification> {
    return this.request<AuditVerification>('/api/v1/audit/verification');
  }
}
