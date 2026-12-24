import assert from 'node:assert/strict';
import { existsSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { after, before, describe, it } from 'node:test';
import {
  alive,
  app,
  enableServerItem,
  endMainProcess,
  errorBoxes,
  folderDialog,
  hold,
  invoke,
  loaded,
  quits,
  settle,
  startMainProcess,
  starts,
  until,
  writeConfig,
} from './mainProcess';

const packIn = (root: string) => existsSync(join(root, 'cu128', 'OVERLAY.json'));
const packRoot = async () => ((await invoke('backend:getLocation')) as { dir: string }).dir;

/** Pick `folder` for the GPU packs while a restart is under way: the move waits for its turn. */
async function moveDuringRestart(folder: string): Promise<{ moved: Promise<unknown> }> {
  folderDialog.picked = folder;
  const picked = await invoke('backend:pickLocation');
  writeFileSync(hold, '');
  const before = starts();
  enableServerItem().click();
  await until('the restart is under way', () => starts() === before + 1);
  return { moved: invoke('backend:setLocation', picked) };
}

describe('moving the GPU packs while the server restarts', { skip: process.platform === 'win32' }, () => {
  const first = app.getPath('first');
  const second = app.getPath('second');

  before(async () => {
    writeConfig();
    await startMainProcess();
    rmSync(hold);
    await until('the window is on a server', () => loaded.some((url) => url.startsWith('http')));
  });
  after(endMainProcess);

  it('moves them when the restart is done, and starts the server on them again', async () => {
    const old = await packRoot();
    const { moved } = await moveDuringRestart(first);
    await settle();
    assert.ok(packIn(old), 'the move did not wait for the restart');
    rmSync(hold);
    await moved;

    assert.ok(packIn(first), 'the pack is not in the new folder');
    assert.equal(packIn(old), false, 'the pack is still in the old folder');
    assert.equal(await packRoot(), first);
    assert.deepEqual([alive().now.length, alive().most], [1, 1]);
    assert.deepEqual(errorBoxes, []);
  });

  it('leaves them where they are when the app quits before the move had its turn', async () => {
    const { moved } = await moveDuringRestart(second);
    const outcome = moved.then(
      () => 'moved',
      (error: Error) => error.name,
    );
    const before = starts();
    app.emit('before-quit', { preventDefault: () => undefined });
    await until('the app quits', () => quits.length > 0);
    await settle();

    assert.ok(packIn(first), 'the pack was moved after the quit');
    assert.equal(packIn(second), false, 'the pack was moved after the quit');
    assert.equal(await packRoot(), first);
    assert.equal(await outcome, 'StartStoppedError');
    assert.equal(starts(), before, 'a server was started after the quit');
    assert.deepEqual(alive().now, []);
    assert.deepEqual(errorBoxes, []);
  });
});
