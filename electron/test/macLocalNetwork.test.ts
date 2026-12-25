import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { it } from 'node:test';

const { build } = JSON.parse(readFileSync(join(__dirname, '..', '..', 'package.json'), 'utf8'));

it('tells macOS why PixlStash connects to other computers', () => {
  // macOS shows this sentence when it asks whether PixlStash may use the local
  // network. A ComfyUI on another computer is refused until the answer is yes.
  const why = build.mac.extendInfo?.NSLocalNetworkUsageDescription;
  assert.match(String(why), /^PixlStash [^.]*ComfyUI[^.]*\.$/);
});
