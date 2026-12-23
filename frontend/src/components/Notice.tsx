/** Messages about a request: refused, declined, or never answered. */

import React from 'react';

import type { ApiRefusal } from '../api/request';
import { assertPermitted } from '../safety/language';
import { StreamBreakdown } from './StreamBreakdown';

function headline(refusal: ApiRefusal): string {
  if (refusal.isOutage) return 'No answer from the service';
  if (refusal.isSignedOut) return 'Sign in again';
  if (refusal.isGovernance) return 'Not allowed';
  if (refusal.isDeclined) return 'No result can be given';
  if (refusal.status === 404) return 'Not found';
  return 'Check what you entered';
}

function sentence(text: string): string {
  const trimmed = text.trim();
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1) + (/[.!?]$/.test(trimmed) ? '' : '.');
}

export const RefusalNotice: React.FC<{ refusal: ApiRefusal; onRetry?: () => void }> = ({
  refusal,
  onRetry,
}) => {
  const { message, remedy, streams, context } = refusal.detail;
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
