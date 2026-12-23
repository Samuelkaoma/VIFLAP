import React, { useState } from 'react';

import { ViflapClient } from '../api/client';
import type { Demonstration, SearchResults, Session } from '../api/types';
import {
  Field,
  NO_RESTRICTION,
  RestrictionFields,
  toRestriction,
} from '../components/fields';
import { RefusalNotice, Waiting } from '../components/Notice';
import { SearchView } from '../components/SearchView';
import { useFocusOnArrival } from '../useFocusOnArrival';
import { useRequest } from '../useRequest';

export interface QueryPageProps {
  session: Session;
  token: string | undefined;
  demonstration: Demonstration | null;
  onSignedOut: () => void;
}

export const SearchPage: React.FC<QueryPageProps> = ({
  session,
  token,
  demonstration,
  onSignedOut,
}) => {
  const [caseReference, setCaseReference] = useState('');
  const [probe, setProbe] = useState('');
  const [restriction, setRestriction] = useState(NO_RESTRICTION);
  const { state, run, stop } = useRequest<SearchResults>(onSignedOut);
  const answer = useFocusOnArrival<HTMLDivElement>(state.phase === 'done');

  const search = (): void => {
    const client = new ViflapClient(
      '',
      { id: session.actor_id, roles: session.roles },
      caseReference.trim(),
      undefined,
      token,
    );
    void run((signal) =>
      client.search(probe.trim(), 25, toRestriction(restriction), signal),
    );
  };

  return (
    <div className="workspace">
      <form
        className="query"
        onSubmit={(event) => {
          event.preventDefault();
          search();
        }}
      >
        <h1 className="query__title">Search from one incident</h1>
        <p className="section-intro">
          Compares it with every other enrolled incident.
        </p>
        <Field
          label="Case reference"
          value={caseReference}
          onChange={setCaseReference}
          help="A filed complaint. Every search is recorded under one."
        />
        <Field
          label="Incident to search from"
          value={probe}
          onChange={setProbe}
          options={demonstration?.example_incidents}
        />
        <RestrictionFields draft={restriction} onChange={setRestriction} />
        <div className="query__actions">
          <button type="submit" className="button" disabled={state.phase === 'waiting'}>
            Search
          </button>
          {demonstration && (
            <button
              type="button"
              className="button button--quiet"
              onClick={() => {
                setCaseReference(demonstration.example_case_reference);
                setProbe(demonstration.example_incidents[0] ?? '');
              }}
            >
              Fill in an example
            </button>
          )}
        </div>
      </form>

      <div className="answer" ref={answer}>
        {state.phase === 'idle' && (
          <div className="placeholder">
            <h2>What you will get</h2>
            <p>
              Each incident that can be compared, with the odds before the evidence, how far
              the evidence moves them, and where that leaves them.
            </p>
            <p>
              Incidents that cannot be compared are listed too, with the reason. They have
              not been ruled out.
            </p>
          </div>
        )}
        {state.phase === 'waiting' && (
          <Waiting label="Comparing with every enrolled incident" onStop={stop} />
        )}
        {state.phase === 'stopped' && (
          <p className="placeholder" role="status">
            You stopped waiting. The service may still finish the search, and it is
            recorded either way.
          </p>
        )}
        {state.phase === 'refused' && (
          <RefusalNotice refusal={state.refusal} onRetry={search} />
        )}
        {state.phase === 'done' && <SearchView results={state.value} />}
      </div>
    </div>
  );
};
