- Fixed: while pictures were being tagged, captioned or scored, each batch
  looked its pictures up in the library one at a time before saving them,
  which could hold an import waiting behind it for tens of seconds. Each batch
  now reads them in one step.
