/** What the screens say, checked without a browser. */

import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';

import { ApiRefusal, requestJson } from '../src/api/request';
import type {
  ComparisonResult,
  DeclinedCandidate,
  SearchResults,
  StreamContribution,
} from '../src/api/types';
import { RefusalNotice } from '../src/components/Notice';
import { SearchView } from '../src/components/SearchView';
import {
  ABSENCES,
  actionName,
  describeRatio,
  formatOdds,
  formatShift,
  groupDeclined,
  oddsDomain,
  oddsPosition,
  oddsTicks,
  place,
} from '../src/domain';
import { VerificationResult } from '../src/pages/AuditPage';
import { SignInPage } from '../src/pages/SignInPage';
import { findViolations, formatPosterior } from '../src/safety/language';

const text = (node: React.ReactElement): string =>
  renderToStaticMarkup(node)
    .replace(/<[^>]+>/g, ' ')
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, ' ');

const absent = (stream: string, reason: string): StreamContribution => ({
  stream,
  status: 'absent',
  log10_lr: null,
  interval_lower_log10: null,
  interval_upper_log10: null,
  model_id: null,
  absence_reason: reason,
  absence_detail: `Detail about ${stream}.`,
  diagnostics: {},
});

const LN10 = Math.log(10);

function comparison(log10: number, priorLog10 = -2): ComparisonResult {
  const posterior = 10 ** (priorLog10 + log10);
  return {
    incident_a: 'A-1',
    incident_b: 'B-1',
    case_reference: 'ZP-2025-01847',
    fused_log10_lr: log10,
    interval_lower_log10: log10 - 1,
    interval_upper_log10: log10 + 1,
    verbal_summary: 'The evidence provides support for one proposition.',
    prior: {
      log_odds: priorLog10 * LN10,
      odds_description: '1 : 100',
      basis: 'uniform_over_database',
      justification: 'Every enrolled incident is equally likely.',
      supplied_by: 'system',
      population_size: 101,
    },
    posterior_log_odds: (priorLog10 + log10) * LN10,
    posterior_probability: posterior / (1 + posterior),
    posterior_probability_lower: null,
    posterior_probability_upper: null,
    streams: [
      {
        ...absent('acoustic', ''),
        status: 'evidence',
        log10_lr: log10,
        interval_lower_log10: log10 - 1,
        interval_upper_log10: log10 + 1,
        absence_reason: null,
        absence_detail: null,
      },
      absent('device', 'model_unavailable'),
    ],
    contributing_stream_count: 1,
    rests_on_single_stream: true,
    acoustic_excluded_by_validity_gate: false,
    fusion_method: 'linear_logistic',
    fusion_model_id: 'fusion-1',
    naive_log10_lr: null,
    independence_inflation_log10: null,
    caveats: ['It does not survive a failure of that one model.'],
    computed_at: '2026-01-01T00:00:00+00:00',
  };
}

const candidate = (id: string, reason = 'model_unavailable'): DeclinedCandidate => ({
  incident_id: id,
  reason: 'no evidence stream produced a result',
  streams: [absent('acoustic', reason), absent('device', 'model_unavailable')],
});

function search(results: ComparisonResult[], declined: DeclinedCandidate[]): SearchResults {
  return {
    probe_incident_id: 'A-1',
    case_reference: 'ZP-2025-01847',
    results,
    n_candidates_considered: results.length + declined.length,
    n_candidates_compared: results.length,
    n_declined: declined.length,
    declined,
    prior: comparison(1).prior,
    mandatory_caveat: 'The prior odds were 1 : 100.',
    searched_at: '2026-01-01T00:00:00+00:00',
  };
}

describe('a result', () => {
  const shown = text(<SearchView results={search([comparison(3)], [])} />);

  it('shows the odds before the evidence with the probability after it', () => {
    expect(shown).toContain('Before the evidence 1 to 100');
    expect(shown).toContain('The evidence × 1,000');
    expect(shown).toContain('90.9%');
  });

  it('shows its conditions, and lists evidence that is missing', () => {
    expect(shown).toContain('It does not survive a failure of that one model.');
    expect(shown).toContain('One kind of evidence only');
    expect(shown).toContain('No trained model');
    expect(shown).toContain('neither for nor against');
  });

  it('says so when a strong ratio still leaves the link improbable', () => {
    const weak = text(<SearchView results={search([comparison(1)], [])} />);
    expect(weak).toContain('Still less likely than not');
    expect(shown).not.toContain('Still less likely than not');
  });

  it('heads each card with the candidate, whichever way round the pair is', () => {
    const low = { ...comparison(1), incident_a: 'A-1', incident_b: 'M-5' };
    const high = { ...comparison(1), incident_a: 'M-5', incident_b: 'Z-9' };
    const results = { ...search([low, high], []), probe_incident_id: 'M-5' };
    const page = text(<SearchView results={results} />);
    expect(page).toMatch(/A-1\s+compared with\s+M-5/);
    expect(page).toMatch(/Z-9\s+compared with\s+M-5/);
  });

  it('describes the evidence and not the actor', () => {
    expect(describeRatio(2)).toBe(
      'This evidence is about 100 times more probable if one actor was behind both incidents than if different actors were.',
    );
    expect(describeRatio(-2)).toContain('if different actors were behind both');
    expect(describeRatio(0)).toContain('equally probable');
  });
});

describe('a search with nothing to compare', () => {
  const shown = text(
    <SearchView results={search([], [candidate('B-1'), candidate('B-2'), candidate('B-3')])} />,
  );

  it('says that nothing was ruled out', () => {
    expect(shown).toContain('No candidate could be compared');
    expect(shown).toContain('does not mean that the incident is unrelated');
    expect(shown).toContain('These were not ruled out');
  });

  it('names every candidate and gives shared reasons once', () => {
    ['B-1', 'B-2', 'B-3'].forEach((id) => expect(shown).toContain(id));
    expect(shown).toContain('3 incidents, for the same reasons');
    expect(shown.split('Handset')).toHaveLength(2);
  });

  it('keeps candidates with different reasons apart', () => {
    const groups = groupDeclined([
      candidate('B-1'),
      candidate('B-2', 'validity_undetermined'),
      candidate('B-3'),
    ]);
    expect(groups.map((group) => group.incidents)).toEqual([['B-1', 'B-3'], ['B-2']]);
  });
});

describe('the synthetic-speech check', () => {
  it('never presents an undecided or missing check as a finding', () => {
    for (const reason of ['validity_undetermined', 'validity_not_assessed']) {
      expect(ABSENCES[reason]?.label).toMatch(/^Withheld/);
      expect(ABSENCES[reason]?.label).not.toMatch(/judged|synthetic/i);
    }
    expect(ABSENCES.excluded_by_validity_gate?.explanation).toContain('can be wrong');
  });
});

describe('the odds scale', () => {
  it('always contains even odds and both ends of the uncertainty', () => {
    const results = [comparison(1), comparison(-3, -5)];
    const [low, high] = oddsDomain(results);
    expect(low).toBeLessThan(0);
    expect(high).toBeGreaterThan(0);
    for (const result of results) {
      const at = oddsPosition(result);
      expect(at.lower).toBeGreaterThan(low);
      expect(at.upper).toBeLessThan(high);
    }
    expect(oddsTicks([low, high])).toContain(0);
    expect(oddsTicks([-12, 4]).length).toBeLessThanOrEqual(6);
  });

  it('places the ends at the ends', () => {
    expect(place(-2, [-2, 2])).toBe(0);
    expect(place(0, [-2, 2])).toBe(50);
    expect(place(9, [-2, 2])).toBe(100);
  });

  it('writes odds and shifts so that a direction cannot be lost', () => {
    expect(formatOdds(-2)).toBe('1 to 100');
    expect(formatOdds(2)).toBe('100 to 1');
    expect(formatOdds(0)).toBe('even');
    expect(formatShift(2)).toBe('× 100');
    expect(formatShift(-2)).toBe('÷ 100');
  });
});

describe('requests that go wrong', () => {
  const refusalOf = async (fetchImpl: typeof fetch): Promise<ApiRefusal> => {
    try {
      await requestJson(fetchImpl, '/x');
    } catch (error) {
      return error as ApiRefusal;
    }
    throw new Error('should have refused');
  };

  it('turns an unreachable service into a message with a next step', async () => {
    const refusal = await refusalOf(() => Promise.reject(new TypeError('Failed to fetch')));
    expect(refusal.isOutage).toBe(true);
    const shown = text(<RefusalNotice refusal={refusal} onRetry={() => undefined} />);
    expect(shown).toContain('No answer from the service');
    expect(shown).toContain('Try again');
  });

  it('does not mistake a proxy error page for an answer', async () => {
    const page = { ok: false, status: 502, json: () => Promise.reject(new Error('html')) };
    const refusal = await refusalOf(() => Promise.resolve(page as unknown as Response));
    expect(refusal.isOutage).toBe(true);
  });

  it.each([
    [503, 'AuditIntegrityError', 'Work has stopped'],
    [500, 'OutputConstraintViolation', 'The answer was withheld'],
    [500, 'InterfaceError', 'The answer was withheld'],
    [500, 'ViflapError', 'The service failed'],
  ])('does not call an answer of %i %s no answer', (status, error_type, title) => {
    const refusal = new ApiRefusal(status, {
      error_type,
      message: 'something went wrong',
      context: {},
      remedy: 'do this next',
    });
    const shown = text(<RefusalNotice refusal={refusal} onRetry={() => undefined} />);
    expect(shown).toContain(title);
    expect(shown).not.toContain('No answer');
    expect(shown).not.toContain('Try again');
    expect(shown).toContain('Do this next');
  });

  it('says that an incident belongs to another case, not that the case is wrong', () => {
    const refusal = new ApiRefusal(403, {
      error_type: 'IncidentOutsideCase',
      message: 'the incident was not filed under this case',
      context: { value: 'DEMO-2026-00005' },
      remedy: 'Start from an incident filed under the case you name.',
    });
    const shown = text(<RefusalNotice refusal={refusal} />);
    expect(shown).toContain('Not allowed');
    expect(shown).toContain('Start from an incident filed under the case');
  });

  it('shows why each kind of evidence was missing from a declined pair', () => {
    const refusal = new ApiRefusal(422, {
      error_type: 'NoContributingStreamError',
      message: 'no evidence stream produced a result',
      context: {},
      remedy: '',
      streams: [absent('acoustic', 'validity_not_assessed')],
    });
    const shown = text(<RefusalNotice refusal={refusal} />);
    expect(shown).toContain('No result can be given');
    expect(shown).toContain('Withheld: never checked');
  });
});

describe('checking the trail', () => {
  const base = { n_entries: 5, first_broken_index: null, detail: '' };

  it('does not call the trail whole when its end was not checked', () => {
    const shown = text(
      <VerificationResult value={{ ...base, is_intact: true, end_checked: false }} />,
    );
    expect(shown).toContain('nothing shows they are original');
    expect(shown).not.toMatch(/whole|in order/);
  });

  it('says which entries nothing vouches for', () => {
    const detail = 'nothing vouches for the entries after 5';
    const shown = text(
      <VerificationResult
        value={{ ...base, is_intact: true, end_checked: false, detail }}
      />,
    );
    expect(shown).toContain('Nothing vouches for the entries after 5');
    expect(shown).not.toContain('agrees');
    expect(actionName('audit_head_behind')).toBe('Found entries after the recorded end');
  });

  it('claims agreement and no more when the separate record matches', () => {
    // A forger who can write both files produces exactly this.
    const shown = text(
      <VerificationResult value={{ ...base, is_intact: true, end_checked: true }} />,
    );
    expect(shown).toContain('The trail agrees with its separate record');
    expect(shown).toContain('does not show the entries are original');
    expect(shown).not.toMatch(/whole|in order/);
  });

  it('says where a damaged trail breaks', () => {
    const value = { ...base, is_intact: false, end_checked: true, first_broken_index: 2 };
    const shown = text(<VerificationResult value={value} />);
    expect(shown).toContain('entry 3');
    // Anyone who can write the file can rebuild every entry before a break.
    expect(shown).not.toContain('relied on');
    expect(shown).toContain('consistent with each other');
    expect(shown).toContain('cannot show');
  });
});

it('never rounds a probability up to certainty, or a weak ratio up to support', () => {
  expect(formatPosterior(0.99996)).toBe('more than 99.9%');
  expect(formatPosterior(0.998)).toBe('99.8%');
  expect(describeRatio(0.25)).toContain('too weak');
  expect(describeRatio(1)).not.toContain('too weak');
});

it('no screen uses the vocabulary of identity', () => {
  const pages = [
    <SearchView key="a" results={search([comparison(3), comparison(-3)], [candidate('B')])} />,
    <SignInPage
      key="b"
      demonstration={{
        notice: '',
        identities: [{ identifier: 'x', role: 'investigator', description: 'Searches.' }],
        example_case_reference: '',
        example_incidents: [],
      }}
      refusal={null}
      expired
      busy={false}
      onChoose={() => undefined}
    />,
  ];
  const words = [
    ...pages.map(text),
    ...Object.values(ABSENCES).flatMap((item) => [item.label, item.explanation]),
    actionName('search_database'),
  ];
  words.forEach((item) => expect(findViolations(item)).toEqual([]));
});
