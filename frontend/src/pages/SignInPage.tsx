/** Choosing an invented person. Shown only where the service offers it. */

import React from 'react';

import type { Demonstration } from '../api/types';
import type { ApiRefusal } from '../api/request';
import { roleName } from '../domain';
import { RefusalNotice } from '../components/Notice';

interface Props {
  demonstration: Demonstration;
  refusal: ApiRefusal | null;
  expired: boolean;
  busy: boolean;
  onChoose: (identity: string) => void;
}

export const SignInPage: React.FC<Props> = ({
  demonstration,
  refusal,
  expired,
  busy,
  onChoose,
}) => (
  <div className="sign-in">
    <h1 className="page-title" tabIndex={-1} data-focus-target>
      How strongly does the evidence link two incidents?
    </h1>
    <p className="lead">
      VIFLAP compares reported fraud incidents and says how far the evidence shifts the
      odds that one actor was behind both. It never says who that was.
    </p>
    {expired && (
      <p className="notice notice--declined" role="status">
        Your sign-in has ended. Sign in again to carry on.
      </p>
    )}
    {refusal && <RefusalNotice refusal={refusal} />}
    <h2 className="section-title">Sign in as an invented person</h2>
    <p className="section-intro">
      No password. Two people are needed, because whoever searches may not check the
      record of searches.
    </p>
    <ul className="people">
      {demonstration.identities.map((identity) => (
        <li key={identity.identifier}>
          <button
            type="button"
            className="person"
            disabled={busy}
            onClick={() => onChoose(identity.identifier)}
          >
            <span className="person__role">{roleName(identity.role)}</span>
            <span className="person__about">{identity.description}</span>
          </button>
        </li>
      ))}
    </ul>
  </div>
);
