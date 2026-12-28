/**
 * Plain words and geometry for what the service returns.
 *
 * Pure functions, so that the claims the interface makes can be tested without
 * a browser.
 */

import type { ComparisonResult, DeclinedCandidate, StreamContribution } from './api/types';

const LN10 = Math.log(10);

export const STREAM_NAMES: Record<string, string> = {
  acoustic: 'Voice',
  behavioural: 'Wording',
  temporal: 'Call timing',
  transactional: 'Payments',
  device: 'Handset',
};

export function streamName(stream: string): string {
  return STREAM_NAMES[stream] ?? stream;
}

interface Absence {
  label: string;
  explanation: string;
}

/** Why a stream is missing. Three of these are easily confused and are kept apart. */
export const ABSENCES: Record<string, Absence> = {
  no_data: {
    label: 'No data',
    explanation: 'Nothing of this kind was collected for one or both incidents.',
  },
  insufficient_data: {
    label: 'Too little data',
    explanation: 'There was some, but too little to measure reliably.',
  },
  excluded_by_validity_gate: {
    label: 'Excluded: judged synthetic',
    explanation:
      'The detector judged a recording to be computer-made or altered. It can be wrong.',
  },
  validity_undetermined: {
    label: 'Withheld: check undecided',
    explanation:
      'The synthetic-speech check could not decide. This is not a finding that the recording is synthetic.',
  },
  validity_not_assessed: {
    label: 'Withheld: never checked',
    explanation: 'Nobody has checked whether the recording is synthetic speech.',
  },
  quality_below_threshold: {
    label: 'Recording too poor',
    explanation: 'The recording is not good enough to measure.',
  },
  model_unavailable: {
    label: 'No trained model',
    explanation: 'This deployment has no trained model for this kind of evidence.',
  },
  out_of_calibration_domain: {
    label: 'Outside tested conditions',
    explanation: 'The recording is unlike anything the model was tested on.',
  },
};

export function absenceOf(reason: string | null): Absence {
  return (
    ABSENCES[reason ?? ''] ?? { label: 'Absent', explanation: 'No reason was given.' }
  );
}

/** Two significant figures, in words a person can say. */
function roundNumber(value: number): string {
  if (value < 10) return Number(value.toPrecision(2)).toString();
  if (value >= 1e15) return `10^${Math.round(Math.log10(value))}`;
  return Number(value.toPrecision(2)).toLocaleString('en-GB');
}

/** Odds given as a base-10 logarithm: "1 to 59", "even", "3.4 to 1". */
export function formatOdds(log10Odds: number): string {
  if (Math.abs(log10Odds) < 0.02) return 'even';
  const size = roundNumber(10 ** Math.abs(log10Odds));
  return log10Odds < 0 ? `1 to ${size}` : `${size} to 1`;
}

/**
 * What the ratio says, as a complete statement.
 *
 * It is about the evidence and never about the actor. "200 times more likely
 * that one actor was behind both" would be the prosecutor's fallacy.
 */
export function describeRatio(log10Lr: number): string {
  const size = roundNumber(10 ** Math.abs(log10Lr));
  if (Math.abs(log10Lr) < 0.02) {
    return 'This evidence is equally probable whether one actor or two were involved.';
  }
  const [likelier, other] =
    log10Lr > 0 ? ['one actor was', 'different actors were'] : ['different actors were', 'one actor was'];
  return `This evidence is about ${size} times more probable if ${likelier} behind both incidents than if ${other}.${
    Math.abs(log10Lr) < 0.3 ? ' That is too weak to help either way.' : ''
  }`;
}

/** How the evidence moves the odds: "× 200" or "÷ 50". */
export function formatShift(log10Lr: number): string {
  return `${log10Lr < 0 ? '÷' : '×'} ${roundNumber(10 ** Math.abs(log10Lr))}`;
}

export interface OddsPosition {
  prior: number;
  posterior: number;
  lower: number;
  upper: number;
}

/** Where a result sits on a base-10 log-odds scale. */
export function oddsPosition(result: ComparisonResult): OddsPosition {
  const prior = result.prior.log_odds / LN10;
  return {
    prior,
    posterior: result.posterior_log_odds / LN10,
    lower: prior + result.interval_lower_log10,
    upper: prior + result.interval_upper_log10,
  };
}

/**
 * One scale for a whole set of results, always including even odds.
 *
 * Shared, because two results drawn on scales of their own cannot be compared
 * by eye, and a weak result stretched to fill its box looks like a strong one.
 */
export function oddsDomain(results: ComparisonResult[]): [number, number] {
  const ends = results.flatMap((result) => Object.values(oddsPosition(result)) as number[]);
  return [
    Math.floor(Math.min(-1, ...ends) - 0.35),
    Math.ceil(Math.max(1, ...ends) + 0.35),
  ];
}

/** Whole-number ticks, thinned so that labels do not collide on a phone. */
export function oddsTicks([low, high]: [number, number]): number[] {
  const step = Math.max(1, Math.ceil((high - low) / 5));
  const ticks: number[] = [];
  for (let tick = Math.ceil(low / step) * step; tick <= high; tick += step) {
    ticks.push(tick === 0 ? 0 : tick);
  }
  return ticks;
}

export function place(value: number, [low, high]: [number, number]): number {
  return (Math.min(Math.max(value, low), high) - low) / (high - low) * 100;
}

export interface DeclinedGroup {
  incidents: string[];
  streams: StreamContribution[];
  reason: string;
}

/** Declined candidates that share every reason, so the reasons are said once. */
export function groupDeclined(declined: DeclinedCandidate[]): DeclinedGroup[] {
  const groups = new Map<string, DeclinedGroup>();
  for (const candidate of declined) {
    const key = [
      candidate.reason,
      ...candidate.streams.map((s) => `${s.stream}:${s.absence_reason ?? s.status}`),
    ].join('|');
    const group = groups.get(key);
    if (group) group.incidents.push(candidate.incident_id);
    else {
      groups.set(key, {
        incidents: [candidate.incident_id],
        streams: candidate.streams,
        reason: candidate.reason,
      });
    }
  }
  return [...groups.values()];
}

const ACTIONS: Record<string, string> = {
  search_database: 'Searched',
  compare_incidents: 'Compared two incidents',
  ingest_incident: 'Enrolled an incident',
  refused_request: 'Asked, and was refused',
  unreadable_entry: 'Cannot be read',
  read_audit: 'Read the audit trail',
  verify_audit: 'Checked the audit trail',
  demonstration_sign_in: 'Signed in',
  load_demonstration: 'Loaded the demonstration',
  load_corpus: 'Loaded recordings',
  audit_tail_repaired: 'Set aside a half-written entry',
  audit_head_behind: 'Found entries after the recorded end',
  audit_head_missing: 'Found no record of where the trail ended',
  retention_delete: 'Deleted expired data',
  retention_sweep: 'Checked for expired data',
};

export function actionName(action: string): string {
  return ACTIONS[action] ?? action.replace(/_/g, ' ');
}

const ROLES: Record<string, string> = {
  investigator: 'Investigator',
  oversight_auditor: 'Auditor',
  enrolment_officer: 'Enrolment officer',
  disclosure_officer: 'Disclosure officer',
  system_administrator: 'Administrator',
};

export function roleName(role: string): string {
  return ROLES[role] ?? role.replace(/_/g, ' ');
}

/** Service text as a sentence. It is written without a capital or a full stop. */
export function sentence(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return '';
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1) + (/[.!?]$/.test(trimmed) ? '' : '.');
}

export function plural(count: number, one: string, many = `${one}s`): string {
  return `${count.toLocaleString('en-GB')} ${count === 1 ? one : many}`;
}

export function formatTime(iso: string): string {
  const moment = new Date(iso);
  if (Number.isNaN(moment.getTime())) return iso;
  return moment.toLocaleString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    timeZoneName: 'short',
  });
}
