/** Form fields shared by the search and compare screens. */

import React from 'react';

import type { Restriction } from '../api/client';

interface FieldProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  help?: string;
  options?: string[];
  type?: 'text' | 'number';
  required?: boolean;
}

export const Field: React.FC<FieldProps> = ({
  label,
  value,
  onChange,
  help,
  options,
  type = 'text',
  required = true,
}) => {
  const id = React.useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        value={value}
        type={type}
        min={type === 'number' ? 2 : undefined}
        required={required}
        autoComplete="off"
        autoCapitalize="characters"
        spellCheck={false}
        list={options?.length ? `${id}-options` : undefined}
        aria-describedby={help ? `${id}-help` : undefined}
        onChange={(event) => onChange(event.target.value)}
      />
      {options && options.length > 0 && (
        <datalist id={`${id}-options`}>
          {options.map((option) => (
            <option key={option} value={option} />
          ))}
        </datalist>
      )}
      {help && (
        <p id={`${id}-help`} className="field__help">
          {help}
        </p>
      )}
    </div>
  );
};

export interface RestrictionDraft {
  population: string;
  justification: string;
}

export const NO_RESTRICTION: RestrictionDraft = { population: '', justification: '' };

/** The restriction to send, or undefined when none was entered. */
export function toRestriction(draft: RestrictionDraft): Restriction | undefined {
  const population = Number(draft.population);
  if (!draft.population.trim() || !Number.isInteger(population)) return undefined;
  return { population, justification: draft.justification.trim() };
}

/**
 * Narrowing the population changes the odds before the evidence, and so the
 * probability after it. It is offered, but closed, and the form says what it does.
 */
export const RestrictionFields: React.FC<{
  draft: RestrictionDraft;
  onChange: (draft: RestrictionDraft) => void;
}> = ({ draft, onChange }) => {
  const started = Boolean(draft.population || draft.justification);
  const reasonId = React.useId();
  return (
    <details className="restriction">
      <summary>Narrow who it could have been{started ? ' (in use)' : ''}</summary>
      <p className="field__help">
        Use this only if other evidence limits the possibilities. It changes every
        probability shown, and it is recorded under your name with your reason.
      </p>
      <Field
        label="Number of possible incidents"
        type="number"
        value={draft.population}
        required={started}
        onChange={(population) => onChange({ ...draft, population })}
      />
      <div className="field">
        <label htmlFor={reasonId}>Reason</label>
        <textarea
          id={reasonId}
          rows={2}
          value={draft.justification}
          required={started}
          onChange={(event) => onChange({ ...draft, justification: event.target.value })}
        />
      </div>
    </details>
  );
};
