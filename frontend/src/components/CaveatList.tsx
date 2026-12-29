/**
 * Conditions that must accompany a result.
 *
 * The list comes from the service, derived from the result's own structure, so
 * the interface cannot omit one by forgetting it exists. It is set at reading
 * size under the figure and not as small print: "remains less probable than not"
 * is often the most useful sentence on the card.
 */

import React from 'react';

import { assertPermitted } from '../safety/language';

export const CaveatList: React.FC<{ caveats: string[] }> = ({ caveats }) => {
  if (caveats.length === 0) return null;
  return (
    <section className="caveats" aria-label="Read this with the result">
      <h4 className="caveats__title">Read this with the result</h4>
      <ul>
        {caveats.map((caveat, index) => (
          <li key={index}>{assertPermitted(caveat, `CaveatList[${index}]`)}</li>
        ))}
      </ul>
    </section>
  );
};
