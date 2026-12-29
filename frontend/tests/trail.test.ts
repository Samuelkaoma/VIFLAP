/** Older audit entries must belong to the filter on screen. */

import { describe, expect, it } from 'vitest';

import type { AuditEntry } from '../src/api/types';
import { noOlderEntries, PAGE, withOlderPage } from '../src/trail';

const page = (length: number): AuditEntry[] =>
  Array.from({ length }, (_, index) => ({ sequence: index + 1 }) as AuditEntry);

describe('older audit entries', () => {
  const everyone = { actorId: '', caseReference: '' };

  it('drops a page that was asked for under the last filter', () => {
    const shown = noOlderEntries({ actorId: 'demo-auditor', caseReference: '' });
    expect(withOlderPage(shown, everyone, page(3))).toBe(shown);
  });

  it('drops it after the same filter was applied again', () => {
    const shown = noOlderEntries({ ...everyone });
    expect(withOlderPage(shown, everyone, page(3)).entries).toEqual([]);
  });

  it('adds a page of the filter on screen', () => {
    const once = withOlderPage(noOlderEntries(everyone), everyone, page(PAGE));
    expect(once.more).toBe(true);
    const twice = withOlderPage(once, everyone, page(3));
    expect(twice.entries).toHaveLength(PAGE + 3);
    expect(twice.more).toBe(false);
  });

  it('knows the end even when the last page is empty', () => {
    expect(withOlderPage(noOlderEntries(everyone), everyone, []).more).toBe(false);
  });
});
