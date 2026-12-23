/**
 * Where the odds stood before the evidence, and where they stand after it.
 *
 * The one picture on a result, because the commonest misreading is to take a
 * strong likelihood ratio for a likely linkage. Drawn on a scale with even odds
 * marked, a strong ratio that starts far to the left visibly fails to arrive.
 *
 * The band is the uncertainty and is drawn at the weight of the marks, not as a
 * faint extra: a point without it claims a precision nobody has.
 */

import React from 'react';

import type { ComparisonResult } from '../api/types';
import { formatOdds, formatShift, oddsPosition, oddsTicks, place } from '../domain';
import { formatPosterior } from '../safety/language';

interface Props {
  result: ComparisonResult;
  domain: [number, number];
}

export const OddsScale: React.FC<Props> = ({ result, domain }) => {
  const at = oddsPosition(result);
  const x = (value: number): string => `${place(value, domain)}%`;
  const direction = at.posterior >= at.prior ? 'same' : 'different';
  const from = Math.min(at.prior, at.posterior);
  const to = Math.max(at.prior, at.posterior);
  const { posterior_probability_lower: low, posterior_probability_upper: high } = result;

  return (
    <section className="odds" aria-label="Odds before and after the evidence">
      <dl className="odds__figures">
        <div>
          <dt>
            <span className="key key--before" aria-hidden="true" /> Before the evidence
          </dt>
          <dd>{formatOdds(at.prior)}</dd>
          <dd className="odds__note">
            {result.prior.population_size !== null
              ? `one of ${result.prior.population_size.toLocaleString('en-GB')} incidents`
              : result.prior.basis.replace(/_/g, ' ')}
            , set by {result.prior.supplied_by}
          </dd>
        </div>
        <div>
          <dt>
            <span className={`key key--${direction}`} aria-hidden="true" /> The evidence
          </dt>
          <dd>{formatShift(result.fused_log10_lr)}</dd>
          <dd className="odds__note">
            likelihood ratio, {formatShift(result.interval_lower_log10)} to{' '}
            {formatShift(result.interval_upper_log10)}
          </dd>
        </div>
        <div>
          <dt>
            <span className="key key--after" aria-hidden="true" /> After the evidence
          </dt>
          <dd>{formatPosterior(result.posterior_probability)}</dd>
          <dd className="odds__note">
            {low !== null && high !== null
              ? `probability, ${formatPosterior(low)} to ${formatPosterior(high)}`
              : `probability, odds ${formatOdds(at.posterior)}`}
          </dd>
        </div>
      </dl>

      {/* The figures above say the same in words, so the drawing is hidden from
          a screen reader instead of being read out as a list of positions. */}
      <div className="scale" aria-hidden="true">
        <div className="scale__plot">
          <div className="scale__even" style={{ left: x(0) }} />
          <div
            className="scale__band"
            style={{ left: x(at.lower), right: `calc(100% - ${x(at.upper)})` }}
          />
          <div
            className={`scale__shift scale__shift--${direction}`}
            style={{ left: x(from), right: `calc(100% - ${x(to)})` }}
          />
          <div className="scale__before" style={{ left: x(at.prior) }} />
          <div className="scale__after" style={{ left: x(at.posterior) }} />
        </div>
        <ol className="scale__ticks">
          {oddsTicks(domain).map((tick) => (
            <li
              key={tick}
              style={{ left: x(tick) }}
              className={tick === 0 ? 'scale__tick scale__tick--even' : 'scale__tick'}
            >
              {formatOdds(tick)}
            </li>
          ))}
        </ol>
        <p className="scale__caption">
          <span>less likely one actor</span>
          <span>more likely one actor</span>
        </p>
      </div>
    </section>
  );
};
