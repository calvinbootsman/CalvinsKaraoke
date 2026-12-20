import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createKaraokeControlController } = require('../static/js/control_sync.js');
const { createKaraokeViewerController } = require('../static/js/viewer_sync.js');

const ROOT = resolve(process.cwd());
const PYTHON_EXE = process.platform === 'win32'
    ? join(ROOT, '.venv', 'Scripts', 'python.exe')
    : join(ROOT, '.venv', 'bin', 'python');

class FakeEventSource {
    constructor(url) {
        this.url = url;
        this.listeners = new Map();
        this.closed = false;
        this.abortController = new AbortController();
        this._connect();
    }
    addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
    }
    _emit(type, data) {
        const fns = this.listeners.get(type) || [];
        for (const fn of fns) fn({ data });
    }
    async _connect() {
        try {
            const resp = await fetch(this.url, { signal: this.abortController.signal });
            if (!resp.ok || !resp.body) return;
            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            while (!this.closed) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                let idx;
                while ((idx = buffer.indexOf('\n\n')) !== -1) {
                    const rawBlock = buffer.slice(0, idx);
                    buffer = buffer.slice(idx + 2);
                    const lines = rawBlock.split(/\r?\n/);
                    let eventType = 'message';
                    const dataLines = [];
                    for (const line of lines) {
                        if (line.startsWith(':')) continue;
                        if (line.startsWith('event:')) eventType = line.slice(6).trim();
                        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
                    }
                    if (dataLines.length) {
                        this._emit(eventType, dataLines.join('\n'));
                    }
                }
            }
        } catch (err) {
            if (!this.closed && typeof this.onerror === 'function') this.onerror(err);
        }
    }
    close() {
        this.closed = true;
        this.abortController.abort();
    }
}

class FakeAudioElement {
    constructor() {
        this.src = '';
        this.currentTime = 0;
        this.duration = 120;
        this.volume = 1;
        this.paused = true;
        this.shouldBlockPlay = false;
        this.playCalls = 0;
        this.pauseCalls = 0;
        this.listeners = new Map();
    }
    addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
    }
    emit(type) {
        for (const fn of (this.listeners.get(type) || [])) fn();
    }
    load() {}
    play() {
        this.playCalls += 1;
        if (this.shouldBlockPlay) {
            return Promise.reject(new Error('NotAllowedError'));
        }
        this.paused = false;
        return Promise.resolve();
    }
    pause() {
        this.pauseCalls += 1;
        this.paused = true;
    }
}

async function waitFor(fn, timeoutMs = 3000, label = 'condition') {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
        if (fn()) return;
        await new Promise((r) => setTimeout(r, 25));
    }
    throw new Error(`Timed out waiting for ${label}`);
}

async function startTestServer() {
    const tmpDir = mkdtempSync(join(tmpdir(), 'karaoke-sync-'));
    for (const song of ['Song Alpha', 'Song Beta']) {
        const sdir = join(tmpDir, song);
        mkdirSync(sdir, { recursive: true });
        writeFileSync(join(sdir, 'no_vocals.mp3'), Buffer.alloc(64, 1));
        writeFileSync(join(sdir, 'vocals.mp3'), Buffer.alloc(64, 2));
        writeFileSync(join(sdir, 'song.lrc'), `[00:00.00]${song} line 1\n[00:10.00]${song} line 2\n`);
        writeFileSync(join(sdir, 'pitch.csv'), 'time,frequency,confidence\n0.0,440,0.9\n');
    }

    const script = [
        'import sys, signal',
        `sys.path.insert(0, ${JSON.stringify(join(ROOT, 'src', 'calvinskaraoke'))})`,
        'from pathlib import Path',
        'from core.server import create_media_server',
        'from core.sync_state import PlaybackSyncState',
        'state = PlaybackSyncState()',
        `srv = create_media_server(Path(${JSON.stringify(tmpDir)}), state, port=0)`,
        'print(srv.base_url, flush=True)',
        'def _stop(*_):',
        '    state.close()',
        '    srv.shutdown()',
        'signal.signal(signal.SIGTERM, _stop)',
        'try:',
        '    srv.serve_forever()',
        'finally:',
        '    state.close()',
        '    srv.server_close()',
    ].join('\n');

    const proc = spawn(PYTHON_EXE, ['-u', '-c', script], { stdio: ['ignore', 'pipe', 'pipe'] });
    const baseUrl = await new Promise((resolveUrl, rejectUrl) => {
        let buf = '';
        proc.stdout.on('data', (chunk) => {
            buf += chunk.toString('utf-8');
            const line = buf.split(/\r?\n/)[0].trim();
            if (line.startsWith('http://')) resolveUrl(line);
        });
        proc.once('exit', (code) => rejectUrl(new Error(`Server exited early with code ${code}`)));
    });

    return {
        baseUrl,
        async stop() {
            proc.kill('SIGTERM');
            await new Promise((r) => proc.once('exit', r));
            rmSync(tmpDir, { recursive: true, force: true });
        },
    };
}

test('full control panel <-> viewer sync lifecycle and edge cases', async () => {
    const server = await startTestServer();
    const { baseUrl } = server;
    const controllers = [];
    const viewers = [];

    function makeViewer() {
        const loadedSongs = [];
        const renderedTimes = [];
        const states = [];
        const v = createKaraokeViewerController({
            baseUrl,
            EventSourceImpl: FakeEventSource,
            sendBeaconImpl: (url) => {
                fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }).catch(() => {});
                return true;
            },
            onLoadSong: (song) => loadedSongs.push(song),
            onRender: (t) => renderedTimes.push(t),
            onStateChange: (s) => states.push(s),
        });
        v.start();
        viewers.push(v);
        return { v, loadedSongs, renderedTimes, states };
    }

    let activePopup = null;
    let activeViewerObj = null;
    const openCalls = [];

    function makeControl(audioInst, audioVoc) {
        const warnings = [];
        const states = [];
        const c = createKaraokeControlController({
            baseUrl,
            EventSourceImpl: FakeEventSource,
            instrumentalAudio: audioInst,
            vocalsAudio: audioVoc,
            openWindowImpl: (url) => {
                openCalls.push(url);
                activeViewerObj = makeViewer();
                activePopup = { closed: false, focus() {} };
                return activePopup;
            },
            onWarning: (msg) => warnings.push(msg),
            onStateChange: (s) => states.push(s),
        });
        c.start();
        controllers.push(c);
        return { c, warnings, states };
    }

    try {
        // 1. Startup idle state
        const instAudio = new FakeAudioElement();
        const vocAudio = new FakeAudioElement();
        const ctrl = makeControl(instAudio, vocAudio);
        await waitFor(() => ctrl.c.getState() !== null, 3000, 'initial idle state');
        assert.equal(ctrl.c.getState().status, 'idle');
        assert.equal(ctrl.c.getState().viewerConnected, false);

        // 2. Add first song -> loads paused/ready; Play opens viewer & plays audio
        await fetch(`${baseUrl}/api/command`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ command: 'enqueue', songTitle: 'Song Alpha' }),
        });
        await waitFor(() => ctrl.c.getState().songId === 'Song Alpha', 3000, 'Song Alpha loaded');
        assert.equal(ctrl.c.getState().status, 'paused');

        await ctrl.c.playFromUserGesture();
        assert.equal(openCalls.length, 1);
        await waitFor(() => ctrl.c.getState().status === 'playing', 3000, 'playing status');
        assert.equal(instAudio.paused, false);
        await waitFor(
            () => ctrl.c.getState().viewerConnected && ctrl.c.getState().viewerAckVersion >= ctrl.c.getState().version,
            3000,
            'viewer connected and acked play',
        );
        assert.equal(activeViewerObj.v.getState().songId, 'Song Alpha');
        assert.equal(activeViewerObj.v.getState().status, 'playing');

        // 3. Pause & Resume toggle
        await ctrl.c.togglePlayPauseFromUserGesture();
        await waitFor(() => activeViewerObj.v.getState().status === 'paused', 3000, 'viewer paused');
        assert.equal(instAudio.paused, true);

        await ctrl.c.togglePlayPauseFromUserGesture();
        await waitFor(() => activeViewerObj.v.getState().status === 'playing', 3000, 'viewer resumed');
        assert.equal(instAudio.paused, false);

        // 4. Scrubbing while playing & while paused does NOT reload song
        const loadCountBeforeScrub = activeViewerObj.loadedSongs.length;
        ctrl.c.beginScrub(45.0);
        assert.equal(ctrl.c.isSeeking(), true);
        await ctrl.c.commitScrub(45.0);
        assert.equal(ctrl.c.isSeeking(), false);
        assert.equal(instAudio.currentTime, 45.0);
        assert.equal(vocAudio.currentTime, 45.0);
        await waitFor(() => Math.abs(activeViewerObj.v.getTimelineTime() - 45.0) < 1.5, 3000, 'viewer jumped to 45s');
        assert.equal(activeViewerObj.loadedSongs.length, loadCountBeforeScrub, 'scrub must not reload song');

        await ctrl.c.pause();
        await waitFor(() => activeViewerObj.v.getState().status === 'paused', 3000, 'paused before second scrub');
        await ctrl.c.commitScrub(72.0);
        await waitFor(() => Math.abs(activeViewerObj.v.getTimelineTime() - 72.0) < 0.5, 3000, 'viewer jumped to 72s paused');
        assert.equal(activeViewerObj.v.getState().status, 'paused');
        assert.equal(activeViewerObj.loadedSongs.length, loadCountBeforeScrub, 'paused scrub must not reload song');

        // 5. Autoplay-blocked edge case: both control and viewer revert to paused
        instAudio.shouldBlockPlay = true;
        await ctrl.c.playFromUserGesture();
        await waitFor(() => ctrl.c.getState().audioBlocked === true, 3000, 'audioBlocked flag set');
        assert.equal(ctrl.c.getState().status, 'paused');
        await waitFor(() => activeViewerObj.v.getState().status === 'paused', 3000, 'viewer reverted to paused');
        instAudio.shouldBlockPlay = false;

        await ctrl.c.playFromUserGesture();
        await waitFor(() => ctrl.c.getState().status === 'playing' && !ctrl.c.getState().audioBlocked, 3000, 'recovered play');
        await waitFor(() => activeViewerObj.v.getState().status === 'playing', 3000, 'viewer playing after recovery');

        // 6. Viewer closed by user -> control detects -> reopen hydrates to current state
        await ctrl.c.setConfidenceThreshold(0.8);
        await waitFor(() => Math.abs(activeViewerObj.v.getConfidenceThreshold() - 0.8) < 0.01, 3000, 'confidence synced');
        activePopup.closed = true;
        activeViewerObj.v.destroy(true);
        await waitFor(() => ctrl.c.getState().viewerConnected === false, 3000, 'control detected viewer close');

        ctrl.c.openOrFocusViewer();
        await waitFor(() => ctrl.c.getState().viewerConnected === true, 3000, 'reopened viewer connected');
        await waitFor(() => activeViewerObj.v.getState() && activeViewerObj.v.getState().songId === 'Song Alpha', 3000, 'reopened viewer hydrated song');
        assert.equal(activeViewerObj.v.getState().status, 'playing');
        assert.ok(Math.abs(activeViewerObj.v.getConfidenceThreshold() - 0.8) < 0.01);

        // 7. Control panel reload mid-song hydrates cleanly without losing viewer sync
        ctrl.c.destroy();
        const reloadedInst = new FakeAudioElement();
        const reloadedVoc = new FakeAudioElement();
        const ctrl2 = makeControl(reloadedInst, reloadedVoc);
        await waitFor(() => ctrl2.c.getState() && ctrl2.c.getState().songId === 'Song Alpha', 3000, 'reloaded control hydrated');
        assert.equal(ctrl2.c.getState().viewerConnected, true);

        // 8. Next song & song ended
        await fetch(`${baseUrl}/api/command`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ command: 'enqueue', songTitle: 'Song Beta' }),
        });
        await waitFor(() => ctrl2.c.getState().queue.length === 1, 3000, 'Song Beta queued');

        await ctrl2.c.nextSong();
        await waitFor(() => activeViewerObj.v.getState().songId === 'Song Beta', 3000, 'viewer switched to Song Beta');
        assert.equal(ctrl2.c.getState().queue.length, 0);

        reloadedInst.emit('ended');
        await waitFor(() => ctrl2.c.getState().status === 'stopped', 3000, 'stopped after queue drained');
        await waitFor(() => activeViewerObj.v.getState().status === 'stopped', 3000, 'viewer stopped after queue drained');
    } finally {
        for (const v of viewers) v.destroy(false);
        for (const c of controllers) c.destroy();
        await server.stop();
    }
});

test('viewer updates lyrics live on lyricsVersion change without reloading song', async () => {
    const loadedSongs = [];
    const lyricUpdates = [];
    const snapshots = [
        {
            version: 1,
            songVersion: 1,
            lyricsVersion: 1,
            seekVersion: 1,
            status: 'playing',
            songId: 'Song One',
            song: { title: 'Song One', lyrics: [{ time: 10, text: 'Original' }] },
            position: 10,
            effectivePosition: 10,
            duration: 120,
            confidenceThreshold: 0.5,
        },
        {
            version: 2,
            songVersion: 1,
            lyricsVersion: 2,
            seekVersion: 1,
            status: 'playing',
            songId: 'Song One',
            song: { title: 'Song One', lyrics: [{ time: 12.5, text: 'Original' }] },
            position: 10.2,
            effectivePosition: 10.2,
            duration: 120,
            confidenceThreshold: 0.5,
        },
    ];
    let callIdx = 0;
    const v = createKaraokeViewerController({
        EventSourceImpl: null,
        fetchImpl: async () => ({
            ok: true,
            json: async () => snapshots[Math.min(callIdx++, snapshots.length - 1)],
        }),
        onLoadSong: (song) => loadedSongs.push(song),
        onLyricsUpdate: (lyrics) => lyricUpdates.push(lyrics),
    });
    await v.hydrate();
    assert.equal(loadedSongs.length, 1);
    assert.equal(lyricUpdates.length, 0);
    await v.hydrate();
    assert.equal(loadedSongs.length, 1, 'lyrics update must not call onLoadSong');
    assert.equal(lyricUpdates.length, 1);
    assert.deepEqual(lyricUpdates[0], [{ time: 12.5, text: 'Original' }]);
    v.destroy(false);
});

test('control controller in native audio mode skips browser audio and forwards mic settings/telemetry', async () => {
    const instAudio = new FakeAudioElement();
    const vocAudio = new FakeAudioElement();
    const sentCommands = [];
    const micEvents = [];
    let sseInstance = null;

    class ManualEventSource {
        constructor() {
            this.listeners = new Map();
            sseInstance = this;
        }
        addEventListener(type, fn) {
            if (!this.listeners.has(type)) this.listeners.set(type, []);
            this.listeners.get(type).push(fn);
        }
        emit(type, payload) {
            for (const fn of (this.listeners.get(type) || [])) fn({ data: JSON.stringify(payload) });
        }
        close() {}
    }

    const baseSnapshot = {
        version: 1,
        songVersion: 1,
        seekVersion: 1,
        status: 'playing',
        songId: 'Native Song',
        song: { title: 'Native Song', instrumentalUrl: 'http://127.0.0.1/no_vocals.mp3' },
        position: 12.3,
        effectivePosition: 12.3,
        duration: 180,
        audioMode: 'native',
        audioBackend: 'WASAPI Excl',
        audioLatencyMs: 7.5,
        audioHasInput: true,
        micEnabled: false,
        micVolume: 0.8,
        viewerConnected: true,
    };

    const ctrl = createKaraokeControlController({
        EventSourceImpl: ManualEventSource,
        instrumentalAudio: instAudio,
        vocalsAudio: vocAudio,
        fetchImpl: async (url, init) => {
            if (url === '/api/state') {
                return { ok: true, json: async () => baseSnapshot };
            }
            if (url === '/api/command') {
                const body = JSON.parse(init.body);
                sentCommands.push(body);
                return {
                    ok: true,
                    json: async () => Object.assign({}, baseSnapshot, {
                        version: baseSnapshot.version + sentCommands.length,
                        micEnabled: body.enabled ?? baseSnapshot.micEnabled,
                        micVolume: body.volume ?? baseSnapshot.micVolume,
                    }),
                };
            }
            return { ok: true, json: async () => ({}) };
        },
        onMicTelemetry: (data) => micEvents.push(data),
    });

    ctrl.start();
    await waitFor(() => ctrl.getState() !== null, 2000, 'native state hydrated');
    assert.equal(ctrl.isNativeAudio(), true);
    assert.equal(instAudio.playCalls, 0, 'native mode must never play browser instrumental <audio>');
    assert.equal(vocAudio.playCalls, 0, 'native mode must never play browser vocals <audio>');

    await ctrl.pause();
    const pauseCmd = sentCommands.find((c) => c.command === 'pause');
    assert.ok(pauseCmd);
    assert.equal(pauseCmd.position, undefined, 'native pause must not send browser currentTime');

    await ctrl.setMicSettings({ enabled: true, volume: 1.5 });
    const micCmd = sentCommands.find((c) => c.command === 'set_mic');
    assert.deepEqual(micCmd, { command: 'set_mic', enabled: true, volume: 1.5 });

    sseInstance.emit('mic', { rms: 0.25, frequencyHz: 440, note: 'A4' });
    assert.equal(micEvents.length, 1);
    assert.equal(micEvents[0].note, 'A4');

    ctrl.destroy();
});
