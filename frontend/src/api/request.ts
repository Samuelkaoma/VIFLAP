/** One place where a response becomes either a value or a refusal. */

import type { ApiError } from './types';

/** Status used when no answer came back at all. */
export const NO_ANSWER = 0;

export class ApiRefusal extends Error {
  constructor(
    readonly status: number,
    readonly detail: ApiError,
  ) {
    super(detail.message);
    this.name = 'ApiRefusal';
  }

  /** Whether this refusal is a governance constraint rather than a fault. */
  get isGovernance(): boolean {
    return this.status === 403;
  }

  /** Whether the system declined because the data could not support an answer. */
  get isDeclined(): boolean {
    return this.status === 422 && this.detail.error_type !== 'InvalidRequest';
  }

  /** Whether the caller has to sign in again. */
  get isSignedOut(): boolean {
    return this.status === 401;
  }

  /**
   * Whether no usable answer came back. A service that answers with a reason has
   * answered, whatever the status, and asking again would not change it.
   */
  get isOutage(): boolean {
    return this.detail.error_type === 'TransportError';
  }

  /** Whether the service answered that it could not do the work. */
  get isFault(): boolean {
    return !this.isOutage && this.status >= 500;
  }
}

function isApiError(body: unknown): body is ApiError {
  return (
    typeof body === 'object' &&
    body !== null &&
    typeof (body as Partial<ApiError>).message === 'string'
  );
}

function outage(status: number, message: string): ApiRefusal {
  return new ApiRefusal(status, {
    error_type: 'TransportError',
    message,
    context: {},
    remedy: 'Check that the service is running, then try again. This page cannot tell whether the request was recorded.',
  });
}

/** Whether an error only means that the reader stopped waiting. */
export function isAbort(error: unknown): boolean {
  return error instanceof Error && error.name === 'AbortError';
}

export async function requestJson<T>(
  fetchImpl: typeof fetch,
  url: string,
  init?: RequestInit,
): Promise<T> {
  let response: Response;
  try {
    response = await fetchImpl(url, init);
  } catch (error) {
    // A wrong receiver is a defect here and not an outage, so it is not hidden.
    if (isAbort(error)) throw error;
    if (error instanceof Error && /illegal invocation/i.test(error.message)) throw error;
    throw outage(NO_ANSWER, 'The service could not be reached.');
  }

  // `unknown`, not the `any` that `Response.json()` yields. The value is
  // whatever crossed the network, and typing it as `any` would let it be
  // destructured as a result without anything having checked that it is one,
  // including the `prior` the types exist to guarantee is present.
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    throw isApiError(body)
      ? new ApiRefusal(response.status, body)
      : outage(response.status, `The service gave no usable answer (${response.status}).`);
  }
  if (body === null) {
    throw outage(response.status, 'The service gave an answer that could not be read.');
  }
  return body as T;
}
