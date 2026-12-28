# Before real use: four decisions

Written on 28 December 2026. Viflap is a research prototype. This page answers four
questions that anyone who wants to use it on real complaints would have to settle.
The first is now built. The other three are recommendations: they need people and
agreements that code cannot supply. It is not legal advice.

| Question | Decision | State |
|---|---|---|
| What may a search reach? | It starts from an incident of its own case, and reaches every case | Built |
| Who signs identities? | A sign-in service run by the agency, with a second factor | To arrange |
| Who keeps the audit head? | A licensed data auditor from outside the agency | To agree |
| Where is the case register? | A small register in the agency, fed from the police docket | To build |

## 1. What a search may reach

**Decision.** The incident a search starts from must be filed under the case the
request names. The candidates may belong to any case. A comparison needs at least one
incident of the named case. A refusal does not say whose case the incident is in.

**Why not limit candidates too.** The purpose is to link separate complaints. A search
kept inside one complaint could never find such a link.

**What others do.** The European rules for police searches of each other's biometric
databases follow the same shape ([Regulation (EU) 2024/982][prum]):

- Searches run "in the framework of individual cases" (Articles 6, 11 and 20), against
  the other state's reference data.
- The reason is recorded, with a reference to the case (Article 33).
- Names follow only after a qualified person has confirmed the result by hand, and a
  person decides to release them (Article 47).

That regulation covers DNA, fingerprints, faces, vehicles and police records. It does
not cover voices, and it does not bind Zambia. It is a model, not an authority.

**Still missing.** Nothing ties an investigator to a case. Someone refused under one
case can try again under another they know of, and so also learn which case an incident
is in. Every attempt is recorded. Preventing it needs a list of who works on which case,
which belongs in the case register of section 4.

A second person also does not have to review a result before it is used.
Viflap shows incident numbers and no names, so the step belongs in the agency's
procedure until the software supports it.

## 2. Who signs identities

**Decision.** A sign-in service that the agency runs itself, in Zambia, with one account
per officer and a second factor. [Keycloak][keycloak] is a sound default: it is open
source, it can read an existing staff directory, and it can later pass sign-in to
another provider. The agency, and not Viflap, decides who holds which role.

**Why not ZamPass now.** ZamPass is the government's single sign-on, run by the Smart
Zambia Institute. Nothing public that we could read says that an agency can use it for
its staff, how one would connect, or that it carries roles. If the institute confirms
those, connect it behind the agency's service. Viflap would not change.

**Work needed first.** Viflap checks tokens with a shared key, so whoever can check one
can also make one. The standard for access tokens [recommends][rfc9068] key pairs
instead: the sign-in service keeps the private half. Until that is built, let only the
sign-in service and Viflap hold the key, and keep tokens short-lived.

## 3. Who keeps the audit head

**Decision.** Someone who can write neither the log nor the service, and who does not
answer to the people being audited. The best fit is an independent data auditor
licensed under Zambia's [Data Protection Act][dpa]. Section 81 already has the
Commissioner or such an auditor audit a data controller every year. For the research
itself, the doctoral supervisor can do it.

The Act does not give an auditor this task, so it needs a written agreement. The
Police Public Complaints Commission is a possible second keeper, because its work is
police conduct. It has not been asked.

**How.** Each day the keeper fetches a copy of the log and its head, and keeps both.
They run the check on the new log against the head from the day before:

```bash
viflap verify-audit audit.jsonl --head yesterday.head
```

- A failure means that entries the keeper already vouched for were changed or removed.
- A pass names the entries added since, which only today's head can vouch for from now
  on. `end_checked` is false on such a day, and that is expected.

This is how [witnesses for public logs][witness] work: each new state must extend the
last one seen. Two keepers are better than one. A change made and hidden between two
visits can still go unseen, so fetch often.

## 4. Where the case register lives

**Decision.** A small register that the agency owns, on a server in Zambia. An
enrolment officer copies in the station and docket number. A second officer checks it
against the docket. Investigators can read it and not write to it.

**Why not connect to a national system now.** We found none that is live, national and
open to other software:

- The police Electronic Occurrence Book creates dockets and crime register entries. The
  only [description we found][eob] has it at stations in Chipata, and is undated.
- The National Prosecution Authority's system was [a pilot in Lusaka][npa] in February
  2026. It also begins later: a complaint exists before any docket reaches a
  prosecutor.

**When one opens up.** Write an adapter for the `CaseRegister` port
(`viflap/application/ports.py`). Nothing else has to change. Keep the prosecution number
as a second reference and not as the key.

Until then "filed" means only that an incident was enrolled under the reference.

## What the law asks before any of this

From the [Data Protection Act, 2021][dpa]. Have a Zambian lawyer confirm each point, and
check for later amendments.

- Biometric data is sensitive personal data (section 2).
- Processing to investigate offences must be authorised by a written law, and be
  necessary and proportionate (section 40(1)). **We have not found a law that authorises
  voice comparison. Without one, this should not be used on real complaints.**
- Even then, data must be limited to what is needed, accurate, kept no longer than
  needed, and secure (sections 12 and 40).
- Large-scale processing of sensitive data needs an impact assessment first
  (section 46).
- Sensitive personal data must be stored and processed in Zambia (section 70(3)). A
  foreign cloud service is therefore ruled out.
- Research on sensitive data by a body that is not public needs the Commissioner's
  authorisation (section 42(2)).

[prum]: https://eur-lex.europa.eu/eli/reg/2024/982/oj
[keycloak]: https://www.keycloak.org/
[rfc9068]: https://www.rfc-editor.org/rfc/rfc9068.html
[dpa]: https://www.icnl.org/wp-content/uploads/Act-No.-3-The-Data-Protection-Act-2021.pdf
[witness]: https://github.com/C2SP/C2SP/blob/main/tlog-cosignature.md
[eob]: https://weblog.iom.int/iom-supports-modernization-zambia-polices-case-flow-management-systems
[npa]: https://hrc.org.zm/digital-case-management-system-roll-out-to-enhance-respect-for-human-rights-standards-in-public-prosecutions/
