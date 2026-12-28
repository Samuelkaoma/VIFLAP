/**
 * One comparison, arranged so that it is hard to misread.
 *
 * Four rules from section 7.5 of the research proposal shape it:
 *
 * 1. The prior sits beside every result, in the same figure as the evidence and
 *    the probability it leads to. A likelihood ratio shown without its prior is
 *    the raw material of the prosecutor's fallacy.
 * 2. The probability appears only with the prior that produced it.
 * 3. Every kind of evidence is listed. A result resting on one kind is marked by
 *    a label and a border as well as by a written condition.
 * 4. The statement of strength is the service's own sentence. Composing one here
 *    from a size and a sign risks getting the direction backwards, which would
 *    look entirely correct.
 */

import React from 'react';

import type { ComparisonResult } from '../api/types';
import { describeRatio, formatTime } from '../domain';
import { assertPermitted } from '../safety/language';
import { CaveatList } from './CaveatList';
import { OddsScale } from './OddsScale';
import { StreamBreakdown } from './StreamBreakdown';

interface Props {
  result: ComparisonResult;
  domain: [number, number];
  rank?: number;
  /** The incident a search began from. The card is then headed by the other one. */
  startedFrom?: string;
}

export const ResultCard: React.FC<Props> = ({ result, domain, rank, startedFrom }) => {
  // The service orders a pair by reference, not by which one was asked about.
  const [subject, other] =
    startedFrom === result.incident_b
      ? [result.incident_a, result.incident_b]
      : [result.incident_b, result.incident_a];
  const undecided = result.interval_lower_log10 <= 0 && result.interval_upper_log10 >= 0;
  return (
    <article
      className={`card result${result.rests_on_single_stream ? ' result--single' : ''}`}
      aria-label={`Comparison of ${result.incident_a} and ${result.incident_b}`}
    >
      <header className="result__header">
        <h3 className="result__title">
          {rank !== undefined && <span className="result__rank">{rank}</span>}
          <span className="id">{subject}</span>
          <span className="result__with">
            compared with <span className="id">{other}</span>
          </span>
        </h3>
        <ul className="tags">
          {result.rests_on_single_stream && <li className="tag">One kind of evidence only</li>}
          {undecided && <li className="tag">Could point either way</li>}
          {result.posterior_log_odds < 0 && (
            <li className="tag">Still less likely than not</li>
          )}
        </ul>
      </header>

      <p className="result__summary">
        {assertPermitted(result.verbal_summary, 'ResultCard.summary')}
      </p>
      <p className="result__plain">{describeRatio(result.fused_log10_lr)}</p>

      <OddsScale result={result} domain={domain} />
      <CaveatList caveats={result.caveats} />
      <StreamBreakdown streams={result.streams} />

      <footer className="result__footer">
        <p>{assertPermitted(result.prior.justification, 'ResultCard.priorJustification')}</p>
        {result.independence_inflation_log10 !== null && (
          <p>
            Treating the kinds of evidence as independent would have moved the ratio by{' '}
            {result.independence_inflation_log10 >= 0 ? '+' : '−'}
            {Math.abs(result.independence_inflation_log10).toFixed(2)} orders of magnitude.
          </p>
        )}
        <p>
          Likelihood ratio 10<sup>{result.fused_log10_lr.toFixed(2)}</sup>. Case{' '}
          <span className="id">{result.case_reference}</span>. Computed{' '}
          {formatTime(result.computed_at)} with{' '}
          <span className="id">{result.fusion_model_id}</span>.
        </p>
      </footer>
    </article>
  );
};
