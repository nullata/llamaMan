// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// An API key's Last used label in Settings (#211), from plain values so it can
// be tested without a browser (tests/test_api_key_last_used_ui.py runs it
// under Node).
//
//   lastUsedOn - the stored date, 'YYYY-MM-DD' (UTC), or null if never used
//   today      - today's UTC date, 'YYYY-MM-DD'
//
// Returns {text, title}: 'Today', 'Yesterday', 'N days ago' or 'Never', and
// the date itself for the hover title.
function keyLastUsed(lastUsedOn, today) {
  if (!lastUsedOn) return { text: 'Never', title: 'Never used' };
  const days = Math.round((Date.parse(today) - Date.parse(lastUsedOn)) / 86400000);
  let text = `${days} days ago`;
  if (days <= 0) text = 'Today';          // also another node's clock running ahead
  else if (days === 1) text = 'Yesterday';
  return { text, title: lastUsedOn };
}

if (typeof module !== 'undefined') module.exports = { keyLastUsed };
