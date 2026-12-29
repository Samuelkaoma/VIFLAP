/**
 * Application shell: who is signed in, which screen is open, and what this
 * deployment is.
 *
 * The deployment's notice and the statement of what the system does stay on every
 * screen. Reviewers tend to accept what a system tells them, and a reminder shown
 * once at sign-in is forgotten by the first result.
 */

import React, { useCallback, useEffect, useRef, useState } from 'react';

import type { ApiRefusal } from './api/request';
import { ServiceClient } from './api/service';
import type { Demonstration, HealthStatus, Session } from './api/types';
import { RefusalNotice, Waiting } from './components/Notice';
import { roleName } from './domain';
import { AuditPage } from './pages/AuditPage';
import { ComparePage } from './pages/ComparePage';
import { SearchPage } from './pages/SearchPage';
import { SignInPage } from './pages/SignInPage';
import { asRefusal } from './useRequest';

interface Service {
  health: HealthStatus;
  demonstration: Demonstration | null;
}

interface SignedIn {
  session: Session;
  /** Held in memory only, so closing or reloading the page signs out. */
  token: string | undefined;
}

type Screen = 'search' | 'compare' | 'audit';

const SCREENS: { id: Screen; label: string; authority: string }[] = [
  { id: 'search', label: 'Search', authority: 'query' },
  { id: 'compare', label: 'Compare two', authority: 'query' },
  { id: 'audit', label: 'Audit trail', authority: 'audit' },
];

export const App: React.FC = () => {
  const [service, setService] = useState<Service | null>(null);
  const [signedIn, setSignedIn] = useState<SignedIn | null>(null);
  const [refusal, setRefusal] = useState<ApiRefusal | null>(null);
  const [expired, setExpired] = useState(false);
  const [busy, setBusy] = useState(false);
  const [screen, setScreen] = useState<Screen>('search');

  // The button that was pressed is gone after signing in, out or expiring. Without
  // this, a keyboard user is sent back to the top of the page and told nothing.
  const main = useRef<HTMLElement>(null);
  const wasSignedIn = useRef(false);
  useEffect(() => {
    const isSignedIn = signedIn !== null;
    if (wasSignedIn.current !== isSignedIn) main.current?.focus();
    wasSignedIn.current = isSignedIn;
  }, [signedIn]);

  const connect = useCallback(async () => {
    setRefusal(null);
    try {
      const client = new ServiceClient('');
      const [health, demonstration] = await Promise.all([
        client.health(),
        client.demonstration(),
      ]);
      // Without a demonstration sign-in, whoever runs the service signs people in
      // before the request reaches it, so the session is already known.
      if (!demonstration) {
        setSignedIn({ session: await client.session(), token: undefined });
      }
      setService({ health, demonstration });
    } catch (error) {
      setRefusal(asRefusal(error));
    }
  }, []);

  useEffect(() => {
    void connect();
  }, [connect]);

  const signIn = useCallback(async (identity: string) => {
    setBusy(true);
    setRefusal(null);
    try {
      const { token } = await new ServiceClient('').signIn(identity);
      const session = await new ServiceClient('', token).session();
      setSignedIn({ session, token });
      setExpired(false);
      setScreen(session.authorities.includes('audit') ? 'audit' : 'search');
    } catch (error) {
      setRefusal(asRefusal(error));
    } finally {
      setBusy(false);
    }
  }, []);

  const signedOut = useCallback(() => {
    setSignedIn(null);
    setExpired(true);
  }, []);

  const screens = SCREENS.filter((item) =>
    signedIn?.session.authorities.includes(item.authority),
  );
  const notice = service?.health.notice;

  return (
    <>
      <a className="skip" href="#main">
        Skip to the main part
      </a>
      <header className="masthead">
        <div className="masthead__inner">
          <p className="masthead__name">VIFLAP</p>
          {signedIn && screens.length > 0 && (
            <nav aria-label="Screens" className="masthead__nav">
              {screens.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  aria-current={screen === item.id ? 'page' : undefined}
                  onClick={() => {
                    setScreen(item.id);
                    window.scrollTo(0, 0);
                  }}
                >
                  {item.label}
                </button>
              ))}
            </nav>
          )}
          {signedIn && (
            <p className="masthead__who">
              <span>
                <span className="id">{signedIn.session.actor_id}</span>
                <span className="masthead__role">
                  {signedIn.session.roles.map(roleName).join(', ')}
                </span>
              </span>
              {signedIn.token && (
                <button
                  type="button"
                  className="button button--quiet button--small"
                  onClick={() => {
                    setSignedIn(null);
                    setExpired(false);
                  }}
                >
                  Sign out
                </button>
              )}
            </p>
          )}
        </div>
      </header>
      {(notice || service?.health.audit_chain_intact === false) && (
        <div className="deployment" role="note">
          {service?.health.audit_chain_intact === false && (
            <p className="deployment__alarm">
              The audit trail failed its check, so searches and comparisons are stopped.
              An auditor can still read it, but nothing new is being recorded. Someone
              must investigate.
            </p>
          )}
          {notice && <p>{notice}</p>}
        </div>
      )}

      <main id="main" className="page" ref={main} tabIndex={-1}>
        {!service && !refusal && <Waiting label="Connecting to the service" />}
        {!service && refusal && (
          <RefusalNotice refusal={refusal} onRetry={() => void connect()} />
        )}
        {service && !signedIn && service.demonstration && (
          <SignInPage
            demonstration={service.demonstration}
            refusal={refusal}
            expired={expired}
            busy={busy}
            onChoose={(identity) => void signIn(identity)}
          />
        )}
        {service && !signedIn && !service.demonstration && (
          <p className="notice notice--declined" role="status">
            Your sign-in has ended. Sign in where you normally do, then reload this page.
          </p>
        )}
        {service && signedIn && screens.length === 0 && (
          <p className="notice notice--declined" role="status">
            Your role has no screen here.
          </p>
        )}
        {service && signedIn && screens.length > 0 && (
          // Keyed by person, so nothing one person typed or saw is left for the next.
          <React.Fragment key={signedIn.token ?? signedIn.session.actor_id}>
            {screen === 'search' && (
              <SearchPage
                session={signedIn.session}
                token={signedIn.token}
                demonstration={service.demonstration}
                onSignedOut={signedOut}
              />
            )}
            {screen === 'compare' && (
              <ComparePage
                session={signedIn.session}
                token={signedIn.token}
                demonstration={service.demonstration}
                onSignedOut={signedOut}
              />
            )}
            {screen === 'audit' && (
              <AuditPage token={signedIn.token} onSignedOut={signedOut} />
            )}
          </React.Fragment>
        )}
      </main>

      <footer className="foot">
        <p>
          VIFLAP reports the weight of evidence. It never says who someone is, and a strong
          ratio is not a high probability.
        </p>
      </footer>
    </>
  );
};
