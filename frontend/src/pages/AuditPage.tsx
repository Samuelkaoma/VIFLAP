/** The record of what was asked, by whom, and whether that record holds together. */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { ServiceClient } from '../api/service';
import type { AuditEntry, AuditVerification } from '../api/types';
import { Field } from '../components/fields';
import { RefusalNotice, Waiting } from '../components/Notice';
import { actionName, formatTime, plural, sentence } from '../domain';
import { useRequest } from '../useRequest';

const PAGE = 50;

interface Loaded {
  entries: AuditEntry[];
  more: boolean;
}

export const VerificationResult: React.FC<{ value: AuditVerification }> = ({ value }) => {
  const [tone, title, text] = !value.is_intact
    ? [
        'refused',
        'The trail has been damaged',
        value.first_broken_index === null
          ? value.detail
          : `The first problem is at entry ${value.first_broken_index + 1}: ${value.detail}. ${
              value.first_broken_index > 0
                ? 'Entries before this point are consistent with each other, but this check cannot show they are original.'
                : 'This check supports nothing in the trail.'
            }`,
      ]
    : value.end_checked
      ? [
          'good',
          'The trail agrees with its separate record',
          `All ${plural(value.n_entries, 'entry', 'entries')} follow from the first, and the last one is where the separate record says it should be. This does not show the entries are original if one person could write both.`,
        ]
      : [
          'declined',
          'The entries are consistent, but nothing shows they are original',
          sentence(value.detail),
        ];
  return (
    <div className={`notice notice--${tone}`} role="status">
      <h3 className="notice__title">{title}</h3>
      <p>{text}</p>
    </div>
  );
};

/** The few parameters that say what was asked, in the order a reader wants them. */
export function describeEntry(entry: AuditEntry): string {
  const p = entry.parameters;
  if (entry.action === 'search_database') {
    const found =
      p.n_candidates_compared !== undefined
        ? `: ${p.n_candidates_compared} compared, ${p.n_declined ?? 0} not comparable`
        : '';
    return `From ${p.probe ?? 'an unnamed incident'}${found}`;
  }
  if (entry.action === 'compare_incidents') {
    return `${p.incident_a ?? '?'} with ${p.incident_b ?? '?'}`;
  }
  if (entry.action === 'refused_request') {
    const claimed = p.claimed_id ? ` Claimed to be “${p.claimed_id}”.` : '';
    const asked = [p.probe, p.incident_a, p.incident_b].filter(Boolean).join(', ');
    return `${sentence(p.message ?? '')}${asked ? ` Asked for ${asked}.` : ''}${claimed}`;
  }
  if (entry.action === 'unreadable_entry') {
    return 'This line of the log is damaged. It is shown whatever you filter by.';
  }
  if (entry.action === 'read_audit') {
    return p.actor_id || p.case_reference
      ? `Only ${[p.actor_id, p.case_reference].filter(Boolean).join(', ')}`
      : '';
  }
  return '';
}

function outcomeOf(entry: AuditEntry): { text: string; bad: boolean } {
  if (entry.outcome === 'ok') return { text: 'Done', bad: false };
  if (entry.action === 'unreadable_entry') return { text: 'Unreadable', bad: true };
  if (entry.outcome.includes('NoContributingStreamError')) {
    return { text: 'No usable evidence', bad: false };
  }
  if (entry.outcome.startsWith('refused')) return { text: 'Refused', bad: true };
  return { text: entry.outcome.replace(/^(\w)/, (c) => c.toUpperCase()), bad: true };
}

interface Props {
  token: string | undefined;
  onSignedOut: () => void;
}

export const AuditPage: React.FC<Props> = ({ token, onSignedOut }) => {
  const client = useMemo(() => new ServiceClient('', token), [token]);
  const [actorId, setActorId] = useState('');
  const [caseReference, setCaseReference] = useState('');
  const [applied, setApplied] = useState({ actorId: '', caseReference: '' });
  const [older, setOlder] = useState<Loaded>({ entries: [], more: true });

  const first = useRequest<Loaded>(onSignedOut);
  const next = useRequest<Loaded>(onSignedOut);
  const check = useRequest<AuditVerification>(onSignedOut);
  const runFirst = first.run;
  const stopNext = next.stop;

  const load = useCallback(
    (filter: { actorId: string; caseReference: string }) => {
      // Older entries still on their way belong to the last filter.
      stopNext();
      setOlder({ entries: [], more: true });
      setApplied(filter);
      void runFirst(async () => {
        const entries = await client.audit({ ...filter, limit: PAGE });
        return { entries, more: entries.length === PAGE };
      });
    },
    [client, runFirst, stopNext],
  );

  // Reading the trail is itself recorded, so it is read once on arrival and
  // then only when asked. It never refreshes on a timer, and the guard keeps
  // React's development double-mount from writing a second entry.
  const arrived = useRef(false);
  useEffect(() => {
    if (arrived.current) return;
    arrived.current = true;
    load({ actorId: '', caseReference: '' });
  }, [load]);

  const shown =
    first.state.phase === 'done' ? [...first.state.value.entries, ...older.entries] : [];
  const more =
    first.state.phase === 'done' &&
    (older.entries.length > 0 ? older.more : first.state.value.more);

  const loadOlder = (): void => {
    const last = shown[shown.length - 1];
    if (!last) return;
    void next.run(async (signal) => {
      const entries = await client.audit({ ...applied, before: last.sequence, limit: PAGE });
      const page = { entries, more: entries.length === PAGE };
      if (!signal.aborted) {
        setOlder((held) => ({ entries: [...held.entries, ...entries], more: page.more }));
      }
      return page;
    });
  };

  return (
    <div className="audit">
      <header className="audit__header">
        <div>
          <h1 className="page-title">Audit trail</h1>
          <p className="section-intro">
            Everything that was asked, including what was refused. Newest first. Reading
            this page is recorded too.
          </p>
        </div>
        <button
          type="button"
          className="button"
          disabled={check.state.phase === 'waiting'}
          onClick={() => void check.run(() => client.verifyAudit())}
        >
          Check the trail
        </button>
      </header>

      {check.state.phase === 'waiting' && <Waiting label="Reading every entry" />}
      {check.state.phase === 'refused' && <RefusalNotice refusal={check.state.refusal} />}
      {check.state.phase === 'done' && <VerificationResult value={check.state.value} />}

      <form
        className="audit__filter"
        onSubmit={(event) => {
          event.preventDefault();
          load({ actorId: actorId.trim(), caseReference: caseReference.trim() });
        }}
      >
        <Field label="Person" value={actorId} onChange={setActorId} required={false} />
        <Field
          label="Case reference"
          value={caseReference}
          onChange={setCaseReference}
          required={false}
        />
        <button type="submit" className="button button--quiet">
          Show
        </button>
      </form>

      {first.state.phase === 'waiting' && <Waiting label="Loading entries" />}
      {first.state.phase === 'refused' && (
        <RefusalNotice refusal={first.state.refusal} onRetry={() => load(applied)} />
      )}
      {first.state.phase === 'done' && shown.length === 0 && (
        <p className="placeholder" role="status">
          No entries for that person or case.
        </p>
      )}
      {shown.length > 0 && (
        <table className="trail">
          <caption className="visually-hidden">Audit entries, newest first</caption>
          <thead>
            <tr>
              <th scope="col">Entry</th>
              <th scope="col">When</th>
              <th scope="col">Who</th>
              <th scope="col">What</th>
              <th scope="col">Outcome</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((entry) => {
              const outcome = outcomeOf(entry);
              return (
                <tr key={entry.sequence} className={outcome.bad ? 'trail__row--bad' : ''}>
                  <td className="trail__number">{entry.sequence}</td>
                  <td className="trail__when">
                    <time dateTime={entry.timestamp}>{formatTime(entry.timestamp)}</time>
                  </td>
                  <td className="id">{entry.actor_id}</td>
                  <td>
                    <span className="trail__action">{actionName(entry.action)}</span>
                    <span className="trail__detail">{describeEntry(entry)}</span>
                    {entry.case_reference && (
                      <span className="trail__detail">
                        Case <span className="id">{entry.case_reference}</span>
                      </span>
                    )}
                    {!entry.case_reference && entry.parameters.claimed_case && (
                      <span className="trail__detail">
                        Case claimed, not confirmed:{' '}
                        <span className="id">{entry.parameters.claimed_case}</span>
                      </span>
                    )}
                  </td>
                  <td className="trail__outcome">{outcome.text}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {next.state.phase === 'refused' && <RefusalNotice refusal={next.state.refusal} />}
      {more && (
        <button
          type="button"
          className="button button--quiet"
          disabled={next.state.phase === 'waiting'}
          onClick={loadOlder}
        >
          {next.state.phase === 'waiting' ? 'Loading older entries' : 'Show older entries'}
        </button>
      )}
      {shown.length > 0 && !more && (
        <p className="section-intro">
          {applied.actorId || applied.caseReference
            ? 'There are no older entries for that person or case.'
            : 'That is the beginning of the trail.'}
        </p>
      )}
    </div>
  );
};
