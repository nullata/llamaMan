// Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

// Where an info-tip's tooltip opens, from plain numbers so it can be tested
// without a browser (tests/test_info_tip_placement.py runs it under Node).
//
//   icon   - the icon's box: {left, right, top, bottom}
//   tip    - the tooltip's size: {width, height}; height 0 when unmeasured
//   bounds - the area it must stay in: the viewport narrowed to every
//            clipping ancestor (e.g. the launch form's scrolling pane)
//
// Returns {horizontal: 'center' | 'right' | 'left', below: bool}:
//   horizontal - centered on the icon, or anchored on its right (or left)
//                edge when half the tooltip would cross that side (right first)
//   below      - open under the icon instead of above it, when it doesn't fit
//                above and there is more room below
const INFO_TIP_GAP = 6;  // .info-tip::after sits 6px off the icon

function infoTipPlacement(icon, tip, bounds) {
  const center = (icon.left + icon.right) / 2;
  const half = tip.width / 2;
  let horizontal = 'center';
  if (center + half > bounds.right) horizontal = 'right';
  else if (center - half < bounds.left) horizontal = 'left';

  const roomAbove = icon.top - INFO_TIP_GAP - bounds.top;
  const roomBelow = bounds.bottom - (icon.bottom + INFO_TIP_GAP);
  const below = tip.height > roomAbove && roomBelow > roomAbove;
  return { horizontal, below };
}

if (typeof module !== 'undefined') module.exports = { infoTipPlacement };
