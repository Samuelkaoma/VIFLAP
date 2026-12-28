/** Messages about a request: refused, declined, or never answered. */

import React from 'react';

import type { ApiRefusal } from '../api/request';
import { sentence } from '../domain';
import { assertPermitted } from '../safety/language';
import { StreamBreakdown } from './StreamBreakdown';

const FAULTS: Record<string, string> = {
  AuditIntegrityError: 'Work has stopped',
  OutputConstraintViolation: 'The answer was withheld',
  InterfaceError: 'The answer was withheld',
};

function headline(refusal: ApiRefusal): string {
  if (refusal.isOutage) return 'No answer from the service';
  if (refusal.isFault) return FAULTS[refusal.detail.error_type] ?? 'The service failed';
  if (refusal.isSignedOut) return 'Sign in again';
  if (refusal.isGovernance) return 'Not allowed';
  if (refusal.isDeclined) return 'No result can be given';
  if (refusal.status === 404) return 'Not found';
  return 'Check what you entered';
}

/**
 * The service's words are written for whoever calls it, and name headers and
 * internals. Where a person at this screen needs different words, they are here.
 */
const PLAIN: Record<string, { message?: string; remedy: string }> = {
  CaseBindingViolation: {
    remedy: 'Enter the reference of a complaint that has been filed. Every request is recorded under one.',
  },
  NoContributingStreamError: {
    message: 'The system had no evidence it could use for this pair.',
    remedy:
      'It gives no number, because a neutral number would look like a finding. The reasons are below.',
  },
};

export const RefusalNotice: React.FC<{ refusal: ApiRefusal; onRetry?: () => void }> = ({
  refusal,
  onRetry,
}) => {
  const { streams, context, error_type } = refusal.detail;
  const message = PLAIN[error_type]?.message ?? refusal.detail.message;
  const remedy = PLAIN[error_type]?.remedy ?? refusal.detail.remedy;
  const named = context?.value ?? context?.incident;
  return (
    <div
      className={`notice notice--${refusal.isDeclined ? 'declined' : 'refused'}`}
      role="alert"
    >
      <h2 className="notice__title">{headline(refusal)}</h2>
      <p>
        {assertPermitted(sentence(message), 'RefusalNotice.message')}
        {named && (
          <>
            {' '}
            <span className="id">{named}</span>
          </>
        )}
      </p>
      {remedy && <p>{assertPermitted(sentence(remedy), 'RefusalNotice.remedy')}</p>}
      {streams && streams.length > 0 && <StreamBreakdown streams={streams} />}
      {refusal.isOutage && onRetry && (
        <button type="button" className="button button--quiet" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
};

/** Waiting, with the time so far and a way to stop. */
export const Waiting: React.FC<{ label: string; onStop?: () => void }> = ({ label, onStop }) => {
  const [seconds, setSeconds] = React.useState(0);
  React.useEffect(() => {
    const timer = setInterval(() => setSeconds((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="waiting">
      <p role="status">{label}</p>
      <div className="waiting__track" aria-hidden="true" />
      {/* Outside the live region, or a screen reader would count aloud. */}
      <p className="waiting__time" aria-hidden="true">
        {seconds >= 2 && `${seconds} s`}
      </p>
      {onStop && seconds >= 2 && (
        <button type="button" className="button button--quiet" onClick={onStop}>
          Stop waiting
        </button>
      )}
    </div>
  );
};
