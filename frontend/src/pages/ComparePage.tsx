import React, { useState } from 'react';

import { ViflapClient } from '../api/client';
import type { ComparisonResult } from '../api/types';
import {
  Field,
  NO_RESTRICTION,
  RestrictionFields,
  toRestriction,
} from '../components/fields';
import { RefusalNotice, Waiting } from '../components/Notice';
import { ResultCard } from '../components/ResultCard';
import { oddsDomain } from '../domain';
import { useFocusOnArrival } from '../useFocusOnArrival';
import { useRequest } from '../useRequest';
import type { QueryPageProps } from './SearchPage';

export const ComparePage: React.FC<QueryPageProps> = ({
  session,
  token,
  demonstration,
  onSignedOut,
}) => {
  const [caseReference, setCaseReference] = useState('');
  const [first, setFirst] = useState('');
  const [second, setSecond] = useState('');
  const [restriction, setRestriction] = useState(NO_RESTRICTION);
  const { state, run, stop } = useRequest<ComparisonResult>(onSignedOut);
  const answer = useFocusOnArrival<HTMLDivElement>(state.phase === 'done');

  const compare = (): void => {
    const client = new ViflapClient(
      '',
      { id: session.actor_id, roles: session.roles },
      caseReference.trim(),
      undefined,
      token,
    );
    void run((signal) =>
      client.compare(first.trim(), second.trim(), toRestriction(restriction), signal),
    );
  };

  return (
    <div className="workspace">
      <form
        className="query"
        onSubmit={(event) => {
          event.preventDefault();
          compare();
        }}
      >
        <h1 className="query__title">Compare two incidents</h1>
        <p className="section-intro">
          The odds still start from the whole enrolled population, unless you narrow it.
        </p>
        <Field
          label="Case reference"
          value={caseReference}
          onChange={setCaseReference}
          help="The complaint one of these incidents was filed under. The comparison is recorded under it."
        />
        <Field
          label="First incident"
          value={first}
          onChange={setFirst}
          options={demonstration?.example_incidents}
        />
        <Field
          label="Second incident"
          value={second}
          onChange={setSecond}
          options={demonstration?.example_incidents}
        />
        <RestrictionFields draft={restriction} onChange={setRestriction} />
        <div className="query__actions">
          <button type="submit" className="button" disabled={state.phase === 'waiting'}>
            Compare
          </button>
          {demonstration && (
            <button
              type="button"
              className="button button--quiet"
              onClick={() => {
                setCaseReference(demonstration.example_case_reference);
                setFirst(demonstration.example_incidents[0] ?? '');
                setSecond(demonstration.example_incidents[1] ?? '');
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
            <h2>One pair, in full</h2>
            <p>
              Use this when a person has already picked the two incidents. If any kind of
              evidence is missing, the reason is given.
            </p>
          </div>
        )}
        {state.phase === 'waiting' && <Waiting label="Comparing" onStop={stop} />}
        {state.phase === 'stopped' && (
          <p className="placeholder" role="status">
            You stopped waiting. The comparison may still finish and be recorded.
          </p>
        )}
        {state.phase === 'refused' && (
          <RefusalNotice refusal={state.refusal} onRetry={compare} />
        )}
        {state.phase === 'done' && (
          <>
            <h2 className="page-title" tabIndex={-1} data-focus-target>
              Comparison
            </h2>
            <ResultCard result={state.value} domain={oddsDomain([state.value])} />
          </>
        )}
      </div>
    </div>
  );
};
