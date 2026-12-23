/**
 * What each kind of evidence said, or why it said nothing.
 *
 * Always shown, never behind a control. Nobody opens a panel to check whether
 * the answer they have already read was sound.
 *
 * Bars grow from a centre line, because the sign matters as much as the size:
 * evidence that two actors were involved must not look like weak evidence that
 * one was. Missing streams are listed with their reason and get no bar, since a
 * bar of no length would read as "measured, and neutral".
 */

import React from 'react';

import type { StreamContribution } from '../api/types';
import { absenceOf, formatShift, streamName } from '../domain';
import { assertPermitted } from '../safety/language';

/** Orders of magnitude at the edge of the drawing. Larger values are cut there. */
const EDGE = 6;

function percent(log10Lr: number): number {
  return 50 + (Math.max(-EDGE, Math.min(EDGE, log10Lr)) / EDGE) * 50;
}

const Present: React.FC<{ stream: StreamContribution }> = ({ stream }) => {
  const value = stream.log10_lr ?? 0;
  const low = stream.interval_lower_log10 ?? value;
  const high = stream.interval_upper_log10 ?? value;
  const side = value >= 0 ? 'same' : 'different';
  return (
    <li className="stream">
      <span className="stream__name">{streamName(stream.stream)}</span>
      <span className="stream__plot" aria-hidden="true">
        <span
          className={`stream__bar stream__bar--${side}`}
          style={{
            left: `${Math.min(50, percent(value))}%`,
            right: `${100 - Math.max(50, percent(value))}%`,
          }}
        />
        <span
          className="stream__whisker"
          style={{ left: `${percent(low)}%`, right: `${100 - percent(high)}%` }}
        />
      </span>
      <span className="stream__value">
        <strong>{formatShift(value)}</strong>
        <span className="stream__range">
          {formatShift(low)} to {formatShift(high)}
        </span>
        <span className="stream__says">
          {low <= 0 && high >= 0
            ? 'could point either way'
            : value >= 0
              ? 'towards one actor'
              : 'towards different actors'}
        </span>
      </span>
    </li>
  );
};

const Absent: React.FC<{ stream: StreamContribution; detailed: boolean }> = ({
  stream,
  detailed,
}) => {
  const absence = absenceOf(stream.absence_reason);
  // A missing model is the same fact for every pair, so the general words do.
  const own = detailed && stream.absence_reason !== 'model_unavailable';
  const detail = (own && stream.absence_detail) || absence.explanation;
  return (
    <li className="stream stream--absent">
      <span className="stream__name">{streamName(stream.stream)}</span>
      <span className="stream__why">
        <strong>{absence.label}</strong>
        <span>{assertPermitted(detail, 'StreamBreakdown.detail')}</span>
      </span>
    </li>
  );
};

interface Props {
  streams: StreamContribution[];
  /** Show the service's own detail, which names incidents, not the general reason. */
  detailed?: boolean;
}

export const StreamBreakdown: React.FC<Props> = ({ streams, detailed = true }) => {
  const present = streams.filter((stream) => stream.status === 'evidence');
  const absent = streams.filter((stream) => stream.status === 'absent');
  return (
    <section className="streams" aria-label="Evidence by kind">
      <h4 className="streams__title">
        {present.length > 0
          ? `Evidence by kind: ${present.length} of ${streams.length} available`
          : 'Why there is no result, by kind of evidence'}
      </h4>
      {present.length > 0 && (
        <p className="streams__legend" aria-hidden="true">
          <span>different actors</span>
          <span>one actor</span>
        </p>
      )}
      <ul className="streams__list">
        {present.map((stream) => (
          <Present key={stream.stream} stream={stream} />
        ))}
        {absent.map((stream) => (
          <Absent key={stream.stream} stream={stream} detailed={detailed} />
        ))}
      </ul>
      {absent.length > 0 && (
        <p className="streams__note">
          Missing evidence counts neither for nor against one actor.
        </p>
      )}
    </section>
  );
};
