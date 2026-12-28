/**
 * Search results.
 *
 * What the search covered comes before the ranking. Read afterwards, it arrives
 * once the reader has already formed a view from the first entry.
 */

import React from 'react';

import type { SearchResults } from '../api/types';
import { oddsDomain, plural } from '../domain';
import { assertPermitted, formatPriorOdds } from '../safety/language';
import { DeclinedList } from './DeclinedList';
import { ResultCard } from './ResultCard';

export const SearchView: React.FC<{ results: SearchResults }> = ({ results }) => {
  const domain = oddsDomain(results.results);
  const compared = results.n_candidates_compared;
  return (
    <div className="search">
      <section className="search__context" aria-label="What this search covered">
        <h2 className="page-title" tabIndex={-1} data-focus-target>
          {compared === 0
            ? 'No candidate could be compared'
            : `${plural(compared, 'candidate')} compared`}
        </h2>
        <p className="search__probe">
          Search from <span className="id">{results.probe_incident_id}</span> under case{' '}
          <span className="id">{results.case_reference}</span>
        </p>
        <dl className="stats">
          <div>
            <dt>Considered</dt>
            <dd>{results.n_candidates_considered.toLocaleString('en-GB')}</dd>
          </div>
          <div>
            <dt>Compared</dt>
            <dd>{compared.toLocaleString('en-GB')}</dd>
          </div>
          <div>
            <dt>Not comparable</dt>
            <dd>{results.n_declined.toLocaleString('en-GB')}</dd>
          </div>
          <div>
            <dt>Chance before evidence</dt>
            <dd>{formatPriorOdds(results.prior.log_odds)}</dd>
          </div>
        </dl>
        {compared === 0 && (
          <p className="search__empty">
            This does not mean that the incident is unrelated to the others. It means the
            system had no evidence it could use.
          </p>
        )}
        <p className="search__caveat">
          {assertPermitted(results.mandatory_caveat, 'SearchView.caveat')}
        </p>
      </section>

      {results.results.length > 0 && (
        <section aria-labelledby="ranked-title">
          <h3 id="ranked-title" className="section-title">
            Compared, most probable first
          </h3>
          <p className="section-intro">
            A list of things to look into, not a list of answers. All are drawn on one
            scale.
            {compared > results.results.length &&
              ` The first ${results.results.length} are shown.`}
          </p>
          <ol className="results">
            {results.results.map((result, index) => (
              <li key={`${result.incident_a}|${result.incident_b}`}>
                <ResultCard
                  result={result}
                  rank={index + 1}
                  domain={domain}
                  startedFrom={results.probe_incident_id}
                />
              </li>
            ))}
          </ol>
        </section>
      )}

      <DeclinedList declined={results.declined} total={results.n_declined} />
    </div>
  );
};
