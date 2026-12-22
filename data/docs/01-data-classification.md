# Data Classification Policy

> Synthetic demo document for a fictional company, Northwind Analytics Sdn Bhd. Not a real policy.

## Classification levels

Northwind classifies all information into four levels: Public, Internal, Confidential and Restricted.

- **Public**: approved for release outside the company, such as marketing pages and published reports.
- **Internal**: day-to-day working material that staff may share inside the company, such as meeting notes.
- **Confidential**: client data, contracts and financial records. Access is limited to staff who need it for their work.
- **Restricted**: personal data covered by the Personal Data Protection Act 2010 (PDPA), credentials, encryption keys and unreleased financial results. Access needs written approval from the data owner.

## Handling rules

Confidential and Restricted data must be encrypted at rest with AES-256 and in transit with TLS 1.2 or higher.
Restricted data must never be pasted into an external AI service, chat tool or search engine.
Confidential files shared outside the company must go through the approved file-transfer portal, never personal email.

## Retention

Client project data is kept for seven years after the contract ends, then securely deleted.
Recruitment records for unsuccessful candidates are deleted after 12 months.

## Ownership

Every dataset has a named data owner, normally the head of the department that created it. The data owner reviews access to Restricted data every quarter.
