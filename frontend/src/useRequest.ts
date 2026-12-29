/**
 * One request at a time, with a way to stop waiting for it.
 *
 * Starting a request clears what the last one left. A reader must never see an
 * old result under a new question.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import { ApiRefusal, isAbort } from './api/request';

export type RequestState<T> =
  | { phase: 'idle' }
  | { phase: 'waiting' }
  | { phase: 'stopped' }
  | { phase: 'refused'; refusal: ApiRefusal }
  | { phase: 'done'; value: T };

export interface RequestControl<T> {
  state: RequestState<T>;
  run: (send: (signal: AbortSignal) => Promise<T>) => Promise<void>;
  stop: () => void;
}

export function asRefusal(error: unknown): ApiRefusal {
  if (error instanceof ApiRefusal) return error;
  return new ApiRefusal(500, {
    error_type: 'InterfaceError',
    message:
      error instanceof Error
        ? `The answer was withheld, because this page could not show it safely: ${error.name}`
        : 'The answer was withheld, because this page could not show it safely',
    context: {},
    remedy: 'Report this. It is a fault in the system and not in your request.',
  });
}

export function useRequest<T>(onSignedOut: () => void): RequestControl<T> {
  const [state, setState] = useState<RequestState<T>>({ phase: 'idle' });
  const current = useRef<AbortController | null>(null);

  useEffect(() => () => current.current?.abort(), []);

  const run = useCallback(
    async (send: (signal: AbortSignal) => Promise<T>) => {
      current.current?.abort();
      const controller = new AbortController();
      current.current = controller;
      setState({ phase: 'waiting' });
      try {
        const value = await send(controller.signal);
        if (current.current === controller) setState({ phase: 'done', value });
      } catch (error) {
        if (current.current !== controller || isAbort(error)) return;
        const refusal = asRefusal(error);
        if (refusal.isSignedOut) onSignedOut();
        else setState({ phase: 'refused', refusal });
      }
    },
    [onSignedOut],
  );

  const stop = useCallback(() => {
    current.current?.abort();
    current.current = null;
    setState({ phase: 'stopped' });
  }, []);

  return { state, run, stop };
}
