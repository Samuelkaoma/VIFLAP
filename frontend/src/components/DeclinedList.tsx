/**
 * Candidates that could not be compared, and why.
 *
 * Shown at the same level as results. Leaving them out would imply that they
 * were considered and set aside on the evidence, which nobody did.
 */

import React from 'react';

import type { DeclinedCandidate } from '../api/types';
import { groupDeclined, plural } from '../domain';
import { assertPermitted } from '../safety/language';
import { StreamBreakdown } from './StreamBreakdown';

interface Props {
  declined: DeclinedCandidate[];
  total: number;
}

export const DeclinedList: React.FC<Props> = ({ declined, total }) => {
  if (total === 0) return null;
  return (
    <section className="declined" aria-labelledby="declined-title">
      <h3 id="declined-title" className="section-title">
        Could not be compared
      </h3>
      <p className="section-intro">
        These were not ruled out. The system had too little to say anything about them.
      </p>
      {groupDeclined(declined).map((group) => (
        <article key={group.incidents[0]} className="card">
          <h4 className="declined__count">
            {plural(group.incidents.length, 'incident')}
            {group.incidents.length > 1 && ', for the same reasons'}
          </h4>
          <ul className="chips">
            {group.incidents.map((incident) => (
              <li key={incident} className="id chip">
                {incident}
              </li>
            ))}
          </ul>
          {group.streams.length > 0 ? (
            <StreamBreakdown
              streams={group.streams}
              detailed={group.incidents.length === 1}
            />
          ) : (
            <p>{assertPermitted(group.reason, 'DeclinedList.reason')}</p>
          )}
        </article>
      ))}
      {total > declined.length && (
        <p className="section-intro">
          Reasons are shown for {declined.length.toLocaleString('en-GB')} of{' '}
          {total.toLocaleString('en-GB')}.
        </p>
      )}
    </section>
  );
};
