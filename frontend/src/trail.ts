/** Older audit entries, held together with the filter they were asked under. */

import type { AuditEntry } from './api/types';

export const PAGE = 50;

export interface TrailFilter {
  actorId: string;
  caseReference: string;
}

export interface OlderEntries {
  filter: TrailFilter;
  entries: AuditEntry[];
  /** Whether still older ones may exist. Null until a page has been fetched. */
  more: boolean | null;
}

export const noOlderEntries = (filter: TrailFilter): OlderEntries => ({
  filter,
  entries: [],
  more: null,
});

/**
 * Add a page, unless it was asked for under another filter.
 *
 * Filters are compared by identity: each press of "Show" is a new one, even with
 * the same words in it, because what is on screen starts again.
 */
export function withOlderPage(
  held: OlderEntries,
  askedUnder: TrailFilter,
  page: AuditEntry[],
): OlderEntries {
  if (held.filter !== askedUnder) return held;
  return {
    filter: held.filter,
    entries: [...held.entries, ...page],
    more: page.length === PAGE,
  };
}
